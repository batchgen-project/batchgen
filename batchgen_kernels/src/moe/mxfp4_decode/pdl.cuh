// Programmatic dependent launch helpers shared by the decode kernels.
#pragma once
#include <cuda_runtime.h>

namespace mxfp4_decode {

template <class T>
__device__ __forceinline__ T* pdl_acquire_ptr(T* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // A post-wait pointer dependency prevents producer loads from being
    // hoisted above griddepcontrol.wait, including after helper inlining.
    asm volatile("" : "+l"(ptr) :: "memory");
#endif
    return ptr;
}

}  // namespace mxfp4_decode
