"""NVTX stage names for decode.

Python ranges are not replayed by a CUDA graph. Set
``SGLANG_ZOOMKV_NVTX_HOST=1`` to compile host-node ranges that nsys shows on
every decode step: zoomkv_attn, uva_read, sparse_attn, decode_kv_write.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import torch.cuda.nvtx as nvtx

COARSE_FILTER = 0
TOPK_SELECT = 1
FINE_RERANK = 2
UVA_READ = 3
SPARSE_ATTN = 4
DECODE_KV_WRITE = 5
ZOOMKV_ATTN = 6

# Older call sites.
LARGE_CHUNK_SELECT = COARSE_FILTER
SMALL_CHUNK_SELECT = TOPK_SELECT

_NAMES = (
    "large_chunk_select",
    "small_chunk_select",
    "fine_rerank",
    "uva_read",
    "sparse_attn",
    "decode_kv_write",
    "zoomkv_attn",
)
_ext = None
_ext_failed = False


def host_ranges_requested() -> bool:
    return os.environ.get("SGLANG_ZOOMKV_NVTX_HOST", "0") == "1"


def _nvtx_include_dir() -> str | None:
    """Directory that contains nvtx3/nvToolsExt.h. The toolkit copy is often absent."""
    roots: list[Path] = []
    for module_name in ("nvidia.nvtx", "nvtx"):
        try:
            module = __import__(module_name, fromlist=["__file__"])
        except Exception:
            continue
        file = getattr(module, "__file__", None)
        if not file:
            continue
        package_dir = Path(file).resolve().parent
        roots.append(package_dir)
        roots.append(package_dir / "include")
    try:
        import torch

        site = Path(torch.__file__).resolve().parent.parent
        roots.extend(site.glob("nvidia/*/include"))
        roots.extend(site.glob("nvidia/*/*/include"))
    except Exception:
        pass
    for root in roots:
        if (root / "nvtx3" / "nvToolsExt.h").is_file():
            return str(root)
    return None


def preload_stage_nvtx():
    """Load the host-node NVTX extension before decode graph capture.

    Ranges pushed with torch.cuda.nvtx during capture are not replayed.
    cudaLaunchHostFunc is, so nsys shows these names on every decode step.
    The extension is compiled only when ``SGLANG_ZOOMKV_NVTX_HOST=1``.
    """
    global _ext, _ext_failed
    if not host_ranges_requested():
        return None
    if _ext is not None or _ext_failed:
        return _ext
    try:
        from sglang_zoomkv.kernels.jit import load_jit

        nvtx_include = _nvtx_include_dir()
        if nvtx_include is None:
            raise RuntimeError("nvtx3/nvToolsExt.h was not found in the Python environment")
        includes = [f"-I{nvtx_include}"]
        # .cu so nvcc, not gcc, compiles cuda_runtime_api.h.
        _ext = load_jit(
            "stage_nvtx",
            "stage_nvtx.cu",
            source_dir=Path(__file__).parent,
            cflags=["-O3", "-std=c++17", *includes],
            cuda_flags=["-O3", "-std=c++17", *includes],
            with_cuda=True,
        )
        _ext.warmup()
    except Exception as exc:
        _ext_failed = True
        _ext = None
        print(
            f"[ZoomKV] NVTX host ranges unavailable ({exc})",
            flush=True,
        )
    if _ext is None:
        raise RuntimeError(
            "SGLANG_ZOOMKV_NVTX_HOST=1 but the decode NVTX host ranges failed to build"
        )
    print("[ZoomKV] decode NVTX host ranges enabled", flush=True)
    return _ext


@contextmanager
def nvtx_range(name: str):
    """Host range for work outside the decode graph.

    These calls run on the Python thread, so nsys shows them on every token
    that reaches this code. Work recorded inside the CUDA graph uses
    ``nvtx_stage`` instead.
    """
    if not host_ranges_requested():
        yield
        return
    nvtx.range_push(name)
    try:
        yield
    finally:
        nvtx.range_pop()


@contextmanager
def nvtx_stage(stage: int):
    stage = int(stage)
    if host_ranges_requested():
        ext = _ext if _ext is not None else preload_stage_nvtx()
        ext.range_begin(stage)
        try:
            yield
        finally:
            ext.range_end(stage)
        return
    nvtx.range_push(_NAMES[stage])
    try:
        yield
    finally:
        nvtx.range_pop()
