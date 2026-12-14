"""Decode only after every request in the concurrent wave has finished prefill.

SGLang removes a request from ``waiting_queue`` as soon as its prefill batch
is built. In the overlap loop that request is not in ``running_batch`` yet,
so a waiting-queue-only hold lets finished prefills start decoding while the
last 128k prefill is still running.

Rules:
- Always allow extend (prefill).
- While the waiting queue is non-empty, hold decode.
- Once any request in this wave has been parked, hold decode until
  ``parked == cohort`` (default: max_running_requests).
- Server warmup is a single short request with parked==0 and waiting==0;
  that must be allowed to decode so the server can become ready.
"""

from __future__ import annotations

import os
import time

_INSTALLED = False


def _env_flag(name: str) -> bool | None:
    if name not in os.environ:
        return None
    return os.environ[name] not in ("0", "false", "False", "")


def prefill_all_first_enabled() -> bool:
    """Prefill one wave to the end, then decode that wave together.

    ``SGLANG_ZOOMKV_SERIAL_PREFILL`` is the name used by the decode sweep.
    ``SGLANG_ZOOMKV_PREFILL_ALL_FIRST`` is the original switch. Either one
    set to 0 turns the hold off. When both are unset, the hold stays on.
    """
    serial = _env_flag("SGLANG_ZOOMKV_SERIAL_PREFILL")
    if serial is not None:
        return serial
    legacy = _env_flag("SGLANG_ZOOMKV_PREFILL_ALL_FIRST")
    if legacy is not None:
        return legacy
    return True


def parked_cache_count(scheduler) -> int:
    try:
        from sglang_zoomkv.attention.cuda_graph import _zoomkv_decode_backend

        runner = scheduler.tp_worker.model_runner
        zoomkv = _zoomkv_decode_backend(getattr(runner, "attn_backend", None))
        parked = getattr(zoomkv, "_parked_caches", None) or {}
        return len(parked)
    except Exception:
        return 0


def cohort_size(scheduler) -> int:
    env = os.environ.get("SGLANG_ZOOMKV_PREFILL_COHORT", "").strip()
    if env:
        return max(1, int(env))
    return max(1, int(getattr(scheduler, "max_running_requests", 1) or 1))


def suppress_decode(
    waiting: int,
    is_extend: bool,
    *,
    parked: int = 0,
    cohort: int = 0,
    running: int = 0,
) -> bool:
    """Hold decode only while another question is still waiting to prefill."""
    if is_extend:
        return False
    # The partner is already in the queue. Wait for its prefill.
    # waiting==0 means nothing else is coming: the last odd question, or a
    # one-request wave, decodes on its own.
    if waiting > 0:
        return True
    return False


def _assign_capacity(obj, new_size: int) -> None:
    """Write the field even when the holder is a frozen dataclass."""
    if obj is None or not hasattr(obj, "max_total_num_tokens"):
        return
    object.__setattr__(obj, "max_total_num_tokens", int(new_size))


def _sanitize_kv_free_list(scheduler) -> None:
    """Drop page ids that are outside the live pool.

    Releasing retrieval pages after a compact appends the old ids. The free
    list then grows past the pool, token usage goes negative, and the next
    prefill is handed indices that do not exist.
    """
    allocator = getattr(scheduler, "token_to_kv_pool_allocator", None)
    if allocator is None:
        return
    size = int(getattr(allocator, "size", 0) or 0)
    free = getattr(allocator, "free_pages", None)
    if free is None or size <= 0:
        return
    released = getattr(allocator, "release_pages", None)
    extra = 0 if released is None else int(released.numel())
    if int(free.numel()) + extra <= size:
        return
    import torch

    pages = free if extra == 0 else torch.cat((free, released))
    pages = pages[(pages > 0) & (pages <= size)].unique()
    allocator.free_pages = pages
    allocator.release_pages = pages[:0]
    print(
        f"[ZoomKV] dropped out-of-range KV pages, free={int(pages.numel())} size={size}",
        flush=True,
    )


def _decode_already_started(running_batch) -> bool:
    for req in getattr(running_batch, "reqs", []) or []:
        if len(getattr(req, "output_ids", ()) or ()) > 0:
            return True
    return False


def hold_skips_decode_alloc(waiting: int, parked: int, decode_started: bool) -> bool:
    """A hold must not call prepare_for_decode.

    get_next_batch_to_run still invokes the original scheduler, and that path
    allocates one KV page per running request before we throw the decode batch
    away. Leaving the allocation in place walks seq lens off the end of the
    token table. A generation that has already started, with nothing parked,
    is the one case that is allowed to keep decoding.
    """
    if waiting <= 0:
        return False
    if parked == 0 and decode_started:
        return False
    return True


def _grow_pool_for_waiting_prefill(scheduler) -> None:
    """The compacted pool cannot hold the next question. Grow it in place."""
    waiting = getattr(scheduler, "waiting_queue", None) or []
    if not waiting:
        return
    allocator = getattr(scheduler, "token_to_kv_pool_allocator", None)
    if allocator is None:
        return
    need = len(getattr(waiting[0], "origin_input_ids", ()) or ()) + 256
    if need <= int(allocator.available_size()):
        return
    try:
        from sglang_zoomkv.attention.cuda_graph import _zoomkv_decode_backend

        runner = scheduler.tp_worker.model_runner
        zoomkv = _zoomkv_decode_backend(getattr(runner, "attn_backend", None))
        grow = getattr(zoomkv, "_grow_kv_pool_to_full", None)
        if grow is None:
            return
        grow()
    except Exception as exc:
        print(f"[ZoomKV] KV pool grow failed ({exc})", flush=True)
        return
    full = int(getattr(allocator, "size", 0) or 0)
    old = int(getattr(scheduler, "max_total_num_tokens", 0) or 0)
    if full <= old:
        return
    _assign_capacity(scheduler, full)
    for obj_name in ("invariant_checker", "pool_stats_observer", "load_inquirer"):
        _assign_capacity(getattr(scheduler, obj_name, None), full)
    runner = getattr(getattr(scheduler, "tp_worker", None), "model_runner", None)
    _assign_capacity(runner, full)


def restore_kv_pool_for_next_prefill(scheduler, running_batch) -> None:
    """Undo a decode compact once that wave is finished and another prefill is waiting."""
    if len(getattr(scheduler, "waiting_queue", []) or []) <= 0:
        return
    if len(getattr(running_batch, "reqs", []) or []) > 0:
        return
    if parked_cache_count(scheduler) > 0:
        return
    try:
        from sglang_zoomkv.attention.cuda_graph import _zoomkv_decode_backend

        runner = scheduler.tp_worker.model_runner
        zoomkv = _zoomkv_decode_backend(getattr(runner, "attn_backend", None))
        restore = getattr(zoomkv, "_restore_full_kv_pool", None)
        if restore is None:
            return
        restore()
    except Exception as exc:
        print(f"[ZoomKV] KV pool restore failed ({exc})", flush=True)
        return
    full = int(getattr(scheduler, "token_to_kv_pool_allocator", None) and scheduler.token_to_kv_pool_allocator.size or 0)
    old = int(getattr(scheduler, "max_total_num_tokens", 0) or 0)
    if full <= old:
        return
    _assign_capacity(scheduler, full)
    for obj_name in ("invariant_checker", "pool_stats_observer", "load_inquirer"):
        _assign_capacity(getattr(scheduler, obj_name, None), full)
    runner = getattr(getattr(scheduler, "tp_worker", None), "model_runner", None)
    _assign_capacity(runner, full)
    print(f"[ZoomKV] synced scheduler KV capacity {old} -> {full}", flush=True)


def sync_compacted_pool_capacity(scheduler) -> None:
    """Keep leak-check totals in sync after ZoomKV shrinks the KV pool.

    Compact drops the physical pool from 144000 to ~17k. Idle invariant
    still uses the original max_total_num_tokens, sees available=17456,
    and kills the server. That abort is what resets /server_info.
    """
    allocator = getattr(scheduler, "token_to_kv_pool_allocator", None)
    if allocator is None:
        return
    new_size = int(getattr(allocator, "size", 0) or 0)
    old = int(getattr(scheduler, "max_total_num_tokens", 0) or 0)
    if new_size <= 0 or new_size >= old:
        return
    _assign_capacity(scheduler, new_size)
    for obj_name in ("invariant_checker", "pool_stats_observer", "load_inquirer"):
        _assign_capacity(getattr(scheduler, obj_name, None), new_size)
    runner = getattr(getattr(scheduler, "tp_worker", None), "model_runner", None)
    _assign_capacity(runner, new_size)
    print(
        f"[ZoomKV] synced scheduler KV capacity {old} -> {new_size}",
        flush=True,
    )


def install_prefill_all_first() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from sglang.srt.managers.scheduler import Scheduler

    original = Scheduler.get_next_batch_to_run
    original_idle = Scheduler.on_idle
    original_update = Scheduler.update_running_batch
    if (
        getattr(original, "_zoomkv_prefill_all_first", False)
        and getattr(original_idle, "_zoomkv_prefill_all_first", False)
        and getattr(original_update, "_zoomkv_prefill_all_first", False)
    ):
        _INSTALLED = True
        return

    def get_next_batch_to_run(self, running_batch, last_batch=None):
        restore_kv_pool_for_next_prefill(self, running_batch)
        sync_compacted_pool_capacity(self)
        _sanitize_kv_free_list(self)
        cohort = cohort_size(self)
        parked = parked_cache_count(self)
        waiting = len(self.waiting_queue)
        # The first question of a pair already has one sampled token, but its
        # partner is still queued. Marking the batch full there blocks that
        # prefill forever and the hold loop leaks one KV page per sleep.
        # A generation with nothing parked still owns the sidecar: keep the
        # batch full until it finishes, then the next question may enter.
        filling_cohort = waiting > 0 and 0 < parked < cohort
        if filling_cohort or (
            prefill_all_first_enabled()
            and (waiting > 0 or (parked > 0 and parked < cohort))
            and not _decode_already_started(running_batch)
        ):
            running_batch.batch_is_full = False
            _grow_pool_for_waiting_prefill(self)
        elif _decode_already_started(running_batch) and parked == 0:
            running_batch.batch_is_full = True
        self._zoomkv_block_decode_alloc = hold_skips_decode_alloc(
            waiting,
            parked,
            _decode_already_started(running_batch),
        )
        try:
            plan = original(self, running_batch, last_batch)
        finally:
            self._zoomkv_block_decode_alloc = False
        if not prefill_all_first_enabled():
            return plan
        waiting = len(self.waiting_queue)
        parked = parked_cache_count(self)
        running_n = len(plan.running_batch.reqs)
        batch = plan.batch_to_run
        is_extend = batch is not None and batch.forward_mode.is_extend()
        if suppress_decode(
            waiting,
            is_extend,
            parked=parked,
            cohort=cohort,
            running=running_n,
        ):
            # A question that just finished prefill already has one sampled
            # token. Decoding it before its partner is parked launches a
            # batch-1 query against the cohort-width Quest buffers.
            # Only a generation that is already running, with nothing parked,
            # may continue while the next prefill waits for KV pages.
            if (
                parked == 0
                and waiting > 0
                and _decode_already_started(plan.running_batch)
            ):
                return plan
            now = time.monotonic()
            last = float(getattr(self, "_zoomkv_hold_logged_at", 0.0))
            if now - last >= 5.0:
                self._zoomkv_hold_logged_at = now
                available = self.token_to_kv_pool_allocator.available_size()
                print(
                    "[ZoomKV] holding decode until every prefill finishes "
                    f"(waiting={waiting}, running={running_n}, "
                    f"parked={parked}/{cohort}, available_tokens={available})",
                    flush=True,
                )
            from sglang.srt.managers.schedule_batch import NextBatchPlan

            time.sleep(0.05)
            return NextBatchPlan(
                batch_to_run=None, running_batch=plan.running_batch
            )
        self._zoomkv_hold_logged_at = 0.0
        if (
            waiting == 0
            and 0 < parked < cohort
            and not getattr(self, "_zoomkv_partial_cohort_announced", False)
        ):
            self._zoomkv_partial_cohort_announced = True
            print(
                "[ZoomKV] no partner left in queue; "
                f"decoding {parked} parked request(s) alone",
                flush=True,
            )
        if waiting > 0 and running_n > 0:
            print(
                "[ZoomKV] prefill before decode "
                f"(running={running_n}, waiting={waiting}, parked={parked}/{cohort})",
                flush=True,
            )
        return plan

    if not getattr(original, "_zoomkv_prefill_all_first", False):
        get_next_batch_to_run._zoomkv_prefill_all_first = True
        Scheduler.get_next_batch_to_run = get_next_batch_to_run

    if not getattr(original_idle, "_zoomkv_prefill_all_first", False):

        def on_idle(self):
            sync_compacted_pool_capacity(self)
            return original_idle(self)

        on_idle._zoomkv_prefill_all_first = True
        Scheduler.on_idle = on_idle

    if not getattr(original_update, "_zoomkv_prefill_all_first", False):

        def update_running_batch(self, batch):
            if getattr(self, "_zoomkv_block_decode_alloc", False):
                return batch
            return original_update(self, batch)

        update_running_batch._zoomkv_prefill_all_first = True
        Scheduler.update_running_batch = update_running_batch

    _INSTALLED = True
