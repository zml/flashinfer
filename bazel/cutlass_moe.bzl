"""Bazel targets for the standalone FlashInfer CUTLASS fused-MoE backend."""

load("@rules_cuda//cuda:defs.bzl", "cuda_library")

def _cuda_driver_stub_impl(ctx):
    stubs = []
    for linker_input in ctx.attr.cuda[CcInfo].linking_context.linker_inputs.to_list():
        for library in linker_input.libraries:
            interface_library = library.interface_library
            if interface_library != None and interface_library.basename == "libcuda.so":
                stubs.append(interface_library)

    if len(stubs) != 1:
        fail("expected exactly one CUDA driver stub, found {}".format(len(stubs)))

    return DefaultInfo(
        files = depset(stubs),
        runfiles = ctx.runfiles(files = stubs),
    )

_cuda_driver_stub = rule(
    implementation = _cuda_driver_stub_impl,
    attrs = {
        "cuda": attr.label(
            default = "@cuda//:cuda",
            providers = [CcInfo],
        ),
    },
)

_FIXED_SOURCES = [
    "csrc/fused_moe/cutlass_backend/cutlass_fused_moe_instantiation.cu",
    "csrc/nv_internal/cpp/common/envUtils.cpp",
    "csrc/nv_internal/cpp/common/logger.cpp",
    "csrc/nv_internal/cpp/common/memoryUtils.cu",
    "csrc/nv_internal/cpp/common/stringUtils.cpp",
    "csrc/nv_internal/cpp/common/tllmException.cpp",
    "csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/cutlass_heuristic.cpp",
    "csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/fp8_blockscale_gemm/fp8_blockscale_gemm.cu",
    "csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_bf16_bf16.cu",
    "csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_bf16_fp4.cu",
    "csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_bf16_fp8.cu",
    "csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_bf16_uint4.cu",
    "csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_bf16_uint8.cu",
    "csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_fp16_fp16.cu",
    "csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_fp16_fp4.cu",
    "csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_fp16_uint4.cu",
    "csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_fp16_uint8.cu",
    "csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_fp32_fp32.cu",
    "csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_fp4_fp4.cu",
    "csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_fp8_fp4.cu",
    "csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_fp8_fp8.cu",
    "csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_kernels_fp8_uint4.cu",
    "csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_mixed_utils.cu",
    "csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_gemm_tma_warp_specialized_input.cu",
    "csrc/nv_internal/tensorrt_llm/kernels/lora/lora.cpp",
    "csrc/nv_internal/tensorrt_llm/kernels/preQuantScaleKernel.cu",
]

_COMMON_DEFINES = [
    "ENABLE_BF16",
    "ENABLE_FP4",
    "ENABLE_FP8",
    "FLASHINFER_ENABLE_BF16",
    "FLASHINFER_ENABLE_F16",
    "FLASHINFER_ENABLE_FP4_E2M1",
    "FLASHINFER_ENABLE_FP8_E4M3",
    "FLASHINFER_ENABLE_FP8_E5M2",
    "FLASHINFER_ENABLE_FP8_E8M0",
    "TLLM_ENABLE_CUDA",
    "USING_OSS_CUTLASS_MOE_GEMM",
]

_COMMON_COPTS = [
    "--std=c++17",
    "-O3",
    "-use_fast_math",
    "-Xfatbin=-compress-all",
]

_COMMON_INCLUDES = [
    "3rdparty/cutlass/include",
    "3rdparty/cutlass/tools/util/include",
    "3rdparty/spdlog/include",
    "csrc/fused_moe/cutlass_backend",
    "csrc/nv_internal",
    "csrc/nv_internal/include",
    "csrc/nv_internal/tensorrt_llm/cutlass_extensions/include",
    "csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels",
    "csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/include",
    "include",
]

def _headers():
    return native.glob(
        [
            "3rdparty/cutlass/include/**/*.h",
            "3rdparty/cutlass/include/**/*.hpp",
            "3rdparty/cutlass/include/**/*.inl",
            "3rdparty/cutlass/tools/util/include/**/*.h",
            "3rdparty/cutlass/tools/util/include/**/*.hpp",
            "3rdparty/cutlass/tools/util/include/**/*.inl",
            "3rdparty/spdlog/include/**/*.h",
            "3rdparty/spdlog/include/**/*.hpp",
            "3rdparty/spdlog/include/**/*.inl",
            "csrc/fused_moe/cutlass_backend/**/*.cuh",
            "csrc/nv_internal/include/**/*.cuh",
            "csrc/nv_internal/include/**/*.h",
            "csrc/nv_internal/include/**/*.hpp",
            "csrc/nv_internal/include/**/*.inl",
            "csrc/nv_internal/tensorrt_llm/**/*.cuh",
            "csrc/nv_internal/tensorrt_llm/**/*.h",
            "csrc/nv_internal/tensorrt_llm/**/*.hpp",
            "csrc/nv_internal/tensorrt_llm/**/*.inl",
            "include/flashinfer/**/*.cuh",
            "include/flashinfer/**/*.h",
            "include/flashinfer/**/*.hpp",
            "include/flashinfer/**/*.inl",
        ],
        allow_empty = True,
    )

def flashinfer_cutlass_moe_arch(
        name,
        sm,
        arch,
        generated,
        architecture_defines):
    """Defines one architecture-specific CUTLASS MoE shared library."""
    core = name + "_core"
    capi = name + "_capi"
    driver_stub = name + "_cuda_driver_stub"

    _cuda_driver_stub(name = driver_stub)

    cuda_library(
        name = core,
        srcs = _FIXED_SOURCES + [generated],
        hdrs = _headers(),
        alwayslink = True,
        archs = [arch],
        copts = _COMMON_COPTS,
        defines = _COMMON_DEFINES + architecture_defines,
        includes = _COMMON_INCLUDES,
        deps = [
            "@cuda//:cublas_headers",
            "@cuda//:cub",
            "@cuda//:cuda",
            "@cuda//:curand_headers",
            "@cuda//:libcudacxx",
            "@cuda//:nvrtc_headers",
        ],
    )

    cuda_library(
        name = capi,
        srcs = ["capi/flashinfer_cutlass_moe.cu"],
        hdrs = ["capi/flashinfer_cutlass_moe.h"],
        alwayslink = True,
        archs = [arch],
        copts = ["--std=c++17"],
        defines = ["ZML_FI_CUTLASS_MOE_COMPILED_SM={}".format(sm)],
        deps = [":" + core],
    )

    native.cc_shared_library(
        name = name + "_so",
        additional_linker_inputs = ["capi/flashinfer_cutlass_moe.map"],
        shared_lib_name = "libflashinfer_cutlass_moe_sm{}.so".format(sm),
        deps = [":" + capi],
        user_link_flags = [
            "-Wl,--as-needed",
            "-Wl,--no-undefined",
            "-Wl,--version-script=$(location capi/flashinfer_cutlass_moe.map)",
        ],
    )

    native.cc_test(
        name = name + "_abi_test",
        srcs = [
            "capi/flashinfer_cutlass_moe.h",
            "capi/flashinfer_cutlass_moe_abi_test.cc",
        ],
        args = [
            "$(location :{}_so)".format(name),
            str(sm),
            "$(location :{})".format(driver_stub),
        ],
        data = [
            ":" + name + "_so",
            ":" + driver_stub,
        ],
        linkopts = ["-ldl"],
        size = "small",
    )

    native.cc_test(
        name = name + "_runtime_test",
        srcs = [
            "capi/flashinfer_cutlass_moe.h",
            "capi/flashinfer_cutlass_moe_runtime_test.cc",
        ],
        args = [
            "$(location :{}_so)".format(name),
            str(sm),
        ],
        data = [":" + name + "_so"],
        linkopts = ["-ldl"],
        size = "small",
        deps = ["@cuda//:cuda_runtime"],
    )
