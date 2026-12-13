// HIP backend (GPU_BACKEND=hip, -DSTBL_HIP; Makefile): the CUDA names the portable kernels use,
// mapped to HIP equivalents so the units compile unchanged. Loaded by kernels.h before anything
// else; a HIP build never sees <cuda.h> (model.cu guards its include).
//
// What maps how (docs/strix-halo.md has the full status):
//   streams/events/memory/copy/launch  -> hip* equivalents (plain launches: HIP has no
//     programmatic dependent launch, so pdl_wait/pdl_prefetch below are no-ops and stream
//     order alone serializes kernels, exactly as a plain CUDA launch does)
//   cudaFuncSetAttribute               -> shim: the dynamic-shared-memory limit goes to HIP,
//     the L1 carveout preference (no HIP equivalent) is accepted and ignored
//   __nv_bfloat16 / __nv_fp8_e4m3      -> HIP native types when the headers provide them;
//     the FP8 type otherwise falls back to the software codec here (exact E4M3, RNE,
//     saturating at +-448 as cvt.rn.satfinite does; slower, same codes)
//   driver-API band mapping (cuMem*)   -> the call sites are compiled out on HIP (memguard,
//     pf_devtmp, direct slots stay off); the opaque types here only let the headers parse
// PTX tensor-core units (mma.sync block-scaled/BF16/FP8, cp.async) are not mapped at all:
// the HIP link excludes them and core/hip_stubs.cpp fails their entry points clearly.
#pragma once
#ifdef STBL_HIP
#include <hip/hip_bfloat16.hpp>
#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>

typedef hipStream_t cudaStream_t;
typedef hipEvent_t cudaEvent_t;
typedef hipError_t cudaError_t;
typedef hipMemcpyKind cudaMemcpyKind;
typedef hipDeviceProp_t cudaDeviceProp;
typedef hipGraph_t cudaGraph_t;
typedef hipGraphExec_t cudaGraphExec_t;
typedef int CUresult;
typedef hipStream_t CUstream;
typedef hipStreamCaptureStatus cudaStreamCaptureStatus;
typedef hipFuncAttributes cudaFuncAttributes;
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorMemoryAllocation hipErrorOutOfMemory
#define cudaErrorUnknown hipErrorUnknown
#define cudaFuncGetAttributes hipFuncGetAttributes
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaDevAttrL2CacheSize hipDeviceAttributeL2CacheSize
#define cudaDevAttrWarpSize hipDeviceAttributeWarpSize
// ROCm's hipGraphInstantiate takes a node/log buffer; the flags form is hipGraphInstantiateWithFlags.
inline hipError_t stbl_hip_graph_instantiate(hipGraphExec_t *exec, hipGraph_t graph, unsigned long long flags) {
    return hipGraphInstantiateWithFlags(exec, graph, flags);
}
#define cudaGraphInstantiate stbl_hip_graph_instantiate
// hipEventRecordWithFlags returns hipErrorNotSupported on some ROCm versions; the flags are a capture
// hint only, so fall back to a plain record there (graphs stay off on HIP regardless, issue #4).
inline hipError_t stbl_hip_event_record_flags(hipEvent_t e, hipStream_t st, int flags) {
    hipError_t err = hipEventRecordWithFlags(e, st, flags);
    return err == hipErrorNotSupported ? hipEventRecord(e, st) : err;
}
#define cudaEventRecordWithFlags stbl_hip_event_record_flags
#define cudaSuccess hipSuccess
#define cudaErrorNotReady hipErrorNotReady
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeMaxSharedMemoryPerBlockOptin
#define cudaDevAttrMaxThreadsPerMultiProcessor hipDeviceAttributeMaxThreadsPerMultiProcessor
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventQuery hipEventQuery
#define cudaEventRecordExternal hipEventRecordExternal
#define cudaStreamQuery hipStreamQuery
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaGetErrorString hipGetErrorString
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphDestroy hipGraphDestroy
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaHostAllocDefault hipHostAllocDefault
#define cudaHostAllocPortable hipHostAllocPortable
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMallocHost hipHostMalloc
#define cudaFreeHost hipHostFree
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyFromSymbol hipMemcpyFromSymbol
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamCreateWithPriority hipStreamCreateWithPriority
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamDestroy hipStreamDestroy
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDeviceGetStreamPriorityRange hipDeviceGetStreamPriorityRange
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaGetErrorName hipGetErrorName
#define cudaGetLastError hipGetLastError
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
enum { cudaFuncAttributePreferredSharedMemoryCarveout = 1000001, cudaSharedmemCarveoutMaxL1 = 100 };
template <typename F>
inline hipError_t stbl_hip_func_attr(F *f, int attr, int v) {
    if (attr == cudaFuncAttributePreferredSharedMemoryCarveout) return hipSuccess;  // no HIP equivalent
    return hipFuncSetAttribute((const void *)f, (hipFunctionAttribute)attr, v);
}
#define cudaFuncSetAttribute stbl_hip_func_attr
// Driver-API types the band-mapping headers name (bodies compiled out on HIP, see above).
typedef uint64_t CUdeviceptr;
typedef uint64_t CUmemGenericAllocationHandle;
struct CUmemAllocationProp {
    uint64_t a[8];
};
struct CUmemAccessDesc {
    uint64_t a[4];
};
enum { CUDA_SUCCESS = 0 };
// __grid_constant__ is an optional qualifier; dropping it changes no layout or value.
#define __grid_constant__
// BF16: HIP's native type and conversions (same bits as CUDA's). ROCm's header spells the scalar
// rounding conversion without the _rn suffix; the macro after the include is safe either way.
typedef __hip_bfloat16 __nv_bfloat16;
#define __float2bfloat16_rn __float2bfloat16
#if __has_include(<hip/hip_fp16.hpp>)
#include <hip/hip_fp16.hpp>
#endif
#if __has_include(<hip/hip_fp8.hpp>)
#include <hip/hip_fp8.hpp>
typedef __hip_fp8_e4m3 __nv_fp8_e4m3;
typedef __hip_fp8x2_storage_t __nv_fp8x2_storage_t;
#else
// Software E4M3 (bias 7, S.1111.111 = NaN): every finite E4M3 value is exact in binary32, and
// the float->code direction rounds to nearest even, saturating at +-448 (the codes' in-range
// inputs are already within +-448 where the engine converts).
__host__ __device__ __forceinline__ uint32_t stbl_f2u(float f) {
    union { float f; uint32_t u; } c;
    c.f = f;
    return c.u;
}
__host__ __device__ __forceinline__ float stbl_u2f(uint32_t u) {
    union { float f; uint32_t u; } c;
    c.u = u;
    return c.f;
}
struct __nv_fp8_e4m3 {
    uint8_t __x;
    __host__ __device__ __nv_fp8_e4m3() : __x(0) {}
    __host__ __device__ __nv_fp8_e4m3(float v) : __x(stbl_e4m3_code(v)) {}
    __host__ __device__ operator float() const { return stbl_e4m3_value(__x); }
    __host__ __device__ static uint8_t stbl_e4m3_code(float v) {
        uint32_t s = (stbl_f2u(v) >> 24) & 0x80u;
        float a = v < 0.f ? -v : v;
        if (a != a) return (uint8_t)(s | 0x7fu);  // NaN
        if (a >= 464.f) return (uint8_t)(s | 0x7eu);  // saturate (448 is the largest finite code)
        if (a < 0x1p-6f) {  // subnormal step 2^-9; rounding up to 8 lands on the smallest normal's code
            float t = a * 512.f;
            uint32_t n = (uint32_t)t;
            float d = t - (float)n;
            if (d > 0.5f || (d == 0.5f && (n & 1u))) n++;
            return (uint8_t)(s | (n > 8u ? 8u : n));
        }
        uint32_t u = stbl_f2u(a), m = u & 0x7fffffu;
        uint32_t code = ((((u >> 23) & 0xff) - 120u) << 3) | (m >> 20);  // exponent field (bias 7) << 3 | mantissa
        uint32_t rem = m & 0xfffffu;  // dropped bits: half is 0x80000
        if (rem > 0x80000u || (rem == 0x80000u && (code & 1u))) code++;
        return (uint8_t)(s | (code > 0x7eu ? 0x7eu : code));
    }
    __host__ __device__ static float stbl_e4m3_value(uint8_t c) {
        uint32_t s = (c & 0x80u) ? 0x80000000u : 0u, e = (c >> 3) & 0xf, m = c & 7u;
        if (e == 15 && m == 7) return stbl_u2f(s | 0x7fc00000u);
        if (!e) {
            float r = (float)m * 0x1p-9f;
            return (c & 0x80u) ? -r : r;  // negating +0.0 gives -0.0, keeping code 0x80's sign
        }
        return stbl_u2f(s | ((e + 120u) << 23) | (m << 20));
    }
};
typedef uint16_t __nv_fp8x2_storage_t;
#endif
#endif  // STBL_HIP
