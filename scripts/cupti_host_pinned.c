/* CUDA 13.0 CUPTI segfaults while allocating a new device-side activity
 * buffer in a long CUDA-graph run when HOST_PINNED is left at 0. nsys
 * 2025.3.1 ships that CUPTI. Pin the buffers before the context exists.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stddef.h>

enum {
    ATTR_DEVICE_BUFFER_SIZE = 0,
    ATTR_DEVICE_BUFFER_PRE_ALLOCATE_VALUE = 6,
    ATTR_MEM_ALLOCATION_TYPE_HOST_PINNED = 8
};

typedef int (*set_attr_fn)(int attr, size_t *value_size, void *value);
typedef int (*cuda_set_device_fn)(int device);

static set_attr_fn real_set_attr;
static cuda_set_device_fn real_cuda_set_device;
static int applied;

static set_attr_fn resolve_set_attr(void) {
    if (real_set_attr)
        return real_set_attr;
    real_set_attr = (set_attr_fn)dlsym(RTLD_NEXT, "cuptiActivitySetAttribute");
    if (real_set_attr)
        return real_set_attr;
    void *lib = dlopen("libcupti.so.13", RTLD_NOW | RTLD_GLOBAL);
    if (!lib)
        lib = dlopen("libcupti.so", RTLD_NOW | RTLD_GLOBAL);
    if (!lib)
        return NULL;
    real_set_attr = (set_attr_fn)dlsym(lib, "cuptiActivitySetAttribute");
    return real_set_attr;
}

static void apply_pinned(void) {
    set_attr_fn set_attr = resolve_set_attr();
    if (!set_attr)
        return;
    uint8_t pinned = 1;
    size_t pinned_size = sizeof(pinned);
    size_t bytes = 16u * 1024u * 1024u;
    size_t bytes_size = sizeof(bytes);
    size_t prealloc = 8;
    size_t prealloc_size = sizeof(prealloc);
    int rc = set_attr(ATTR_MEM_ALLOCATION_TYPE_HOST_PINNED, &pinned_size, &pinned);
    set_attr(ATTR_DEVICE_BUFFER_SIZE, &bytes_size, &bytes);
    set_attr(ATTR_DEVICE_BUFFER_PRE_ALLOCATE_VALUE, &prealloc_size, &prealloc);
    if (!applied) {
        fprintf(stderr, "[ZoomKV] CUPTI activity buffers pinned on host (rc=%d)\n", rc);
        applied = 1;
    }
}

__attribute__((constructor)) static void init_cupti_pinned(void) {
    apply_pinned();
}

int cuptiActivitySetAttribute(int attr, size_t *value_size, void *value) {
    set_attr_fn set_attr = resolve_set_attr();
    if (!set_attr)
        return 1;
    if (attr == ATTR_MEM_ALLOCATION_TYPE_HOST_PINNED) {
        uint8_t pinned = 1;
        size_t pinned_size = sizeof(pinned);
        return set_attr(attr, &pinned_size, &pinned);
    }
    return set_attr(attr, value_size, value);
}

int cudaSetDevice(int device) {
    if (!real_cuda_set_device)
        real_cuda_set_device = (cuda_set_device_fn)dlsym(RTLD_NEXT, "cudaSetDevice");
    apply_pinned();
    return real_cuda_set_device(device);
}
