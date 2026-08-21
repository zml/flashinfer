#include "flashinfer_cutlass_moe.h"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cutlass_kernel_selector.h"
#include "moe_gemm_kernels.h"
#include "moe_kernels.h"
#include "tensorrt_llm/common/workspace.h"

#ifndef ZML_FI_CUTLASS_MOE_COMPILED_SM
#error "ZML_FI_CUTLASS_MOE_COMPILED_SM must identify this architecture build"
#endif

namespace {

namespace common = tensorrt_llm::common;
namespace kernels = CUTLASS_MOE_GEMM_KERNELS_NAMESPACE;
using ActivationParams = CUTLASS_MOE_GEMM_NAMESPACE::ActivationParams;
using ActivationType = CUTLASS_MOE_GEMM_NAMESPACE::ActivationType;
using Profile = tensorrt_llm::cutlass_extensions::CutlassGemmConfig;
using Scale = kernels::TmaWarpSpecializedGroupedGemmInput::ElementSF;

thread_local std::string last_error;

class CudaError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class UnsupportedError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

void set_error(std::string message) { last_error = std::move(message); }

void check(bool condition, const char* message) {
  if (!condition) {
    throw std::invalid_argument(message);
  }
}

void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw CudaError(std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

template <typename Function>
zml_fi_cutlass_moe_status translate_errors(Function&& function) {
  try {
    function();
    last_error.clear();
    return ZML_FI_CUTLASS_MOE_STATUS_SUCCESS;
  } catch (const std::invalid_argument& error) {
    set_error(error.what());
    return ZML_FI_CUTLASS_MOE_STATUS_INVALID_ARGUMENT;
  } catch (const UnsupportedError& error) {
    set_error(error.what());
    return ZML_FI_CUTLASS_MOE_STATUS_UNSUPPORTED;
  } catch (const CudaError& error) {
    set_error(error.what());
    return ZML_FI_CUTLASS_MOE_STATUS_CUDA_ERROR;
  } catch (const std::exception& error) {
    set_error(error.what());
    return ZML_FI_CUTLASS_MOE_STATUS_INTERNAL_ERROR;
  } catch (...) {
    set_error("unknown C++ exception");
    return ZML_FI_CUTLASS_MOE_STATUS_INTERNAL_ERROR;
  }
}

bool compiled_arch_supports(int major, int minor) {
#if ZML_FI_CUTLASS_MOE_COMPILED_SM == 90
  return major == 9 && minor == 0;
#elif ZML_FI_CUTLASS_MOE_COMPILED_SM == 100
  return major == 10 && minor == 0;
#elif ZML_FI_CUTLASS_MOE_COMPILED_SM == 103
  return major == 10 && minor == 3;
#elif ZML_FI_CUTLASS_MOE_COMPILED_SM == 120
  return major == 12 && minor == 0;
#else
  return false;
#endif
}

bool device_is_supported(int device) {
  cudaDeviceProp properties{};
  check_cuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
  return compiled_arch_supports(properties.major, properties.minor);
}

class DeviceGuard {
 public:
  explicit DeviceGuard(int device) {
    check_cuda(cudaGetDevice(&previous_), "cudaGetDevice");
    if (previous_ != device) {
      check_cuda(cudaSetDevice(device), "cudaSetDevice");
      changed_ = true;
    }
  }

  ~DeviceGuard() {
    if (changed_) {
      cudaSetDevice(previous_);
    }
  }

 private:
  int previous_ = 0;
  bool changed_ = false;
};

ActivationType activation_type(zml_fi_cutlass_moe_activation activation) {
  switch (activation) {
    case ZML_FI_CUTLASS_MOE_ACTIVATION_GELU:
      return ActivationType::Gelu;
    case ZML_FI_CUTLASS_MOE_ACTIVATION_RELU:
      return ActivationType::Relu;
    case ZML_FI_CUTLASS_MOE_ACTIVATION_SILU:
      return ActivationType::Silu;
    case ZML_FI_CUTLASS_MOE_ACTIVATION_SWIGLU:
      return ActivationType::Swiglu;
    case ZML_FI_CUTLASS_MOE_ACTIVATION_GEGLU:
      return ActivationType::Geglu;
    case ZML_FI_CUTLASS_MOE_ACTIVATION_RELU2:
      return ActivationType::Relu2;
    case ZML_FI_CUTLASS_MOE_ACTIVATION_SWIGLU_STEP:
      return ActivationType::SwigluStep;
    case ZML_FI_CUTLASS_MOE_ACTIVATION_GEGLU_TANH:
      return ActivationType::GegluTanh;
    case ZML_FI_CUTLASS_MOE_ACTIVATION_IDENTITY:
      return ActivationType::Identity;
    default:
      throw std::invalid_argument("invalid activation");
  }
}

template <typename TypeAct, typename TypeWeight, bool NeedQuant = false, bool IsMXFPX = false>
std::shared_ptr<kernels::CutlassMoeFCRunnerInterface> make_output_runner(
    zml_fi_cutlass_moe_dtype output_dtype) {
  switch (output_dtype) {
    case ZML_FI_CUTLASS_MOE_DTYPE_F16:
      if constexpr (NeedQuant) {
        return std::make_shared<
            kernels::CutlassMoeFCRunner<TypeAct, TypeWeight, half, half, half, IsMXFPX>>();
      } else {
        return std::make_shared<
            kernels::CutlassMoeFCRunner<TypeAct, TypeWeight, half, TypeAct, half, IsMXFPX>>();
      }
#ifdef ENABLE_BF16
    case ZML_FI_CUTLASS_MOE_DTYPE_BF16:
      if constexpr (NeedQuant) {
        return std::make_shared<kernels::CutlassMoeFCRunner<
            TypeAct, TypeWeight, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, IsMXFPX>>();
      } else {
        return std::make_shared<kernels::CutlassMoeFCRunner<
            TypeAct, TypeWeight, __nv_bfloat16, TypeAct, __nv_bfloat16, IsMXFPX>>();
      }
#endif
    default:
      throw std::invalid_argument("quantized CUTLASS MoE output must be F16 or BF16");
  }
}

struct Runner {
  explicit Runner(const zml_fi_cutlass_moe_runner_options& input_options)
      : options(input_options) {
    DeviceGuard guard(options.device);
    if (!device_is_supported(options.device)) {
      throw UnsupportedError("shared library does not match the CUDA device architecture");
    }
    construct_kernel();
    kernel->use_fused_finalize_ = options.use_fused_finalize != 0;
    gemm1_tactics = kernel->getTactics(kernels::MoeGemmId::GEMM_1);
    gemm2_tactics = kernel->getTactics(kernels::MoeGemmId::GEMM_2);
    if (gemm1_tactics.empty() || gemm2_tactics.empty()) {
      throw UnsupportedError("no CUTLASS MoE tactics for the requested dtype combination");
    }
  }

  bool is_fp8() const {
    return !options.use_deepseek_fp8_block_scale &&
           options.activation_dtype == ZML_FI_CUTLASS_MOE_DTYPE_FP8_E4M3 &&
           options.weight_dtype == ZML_FI_CUTLASS_MOE_DTYPE_FP8_E4M3 &&
           !options.use_mxfp8_act_scaling;
  }

  bool is_mxfp8_mxfp8() const {
    return !options.use_deepseek_fp8_block_scale &&
           options.activation_dtype == ZML_FI_CUTLASS_MOE_DTYPE_FP8_E4M3 &&
           options.weight_dtype == ZML_FI_CUTLASS_MOE_DTYPE_FP8_E4M3 &&
           options.use_mxfp8_act_scaling;
  }

  bool is_nvfp4() const {
    return options.weight_dtype == ZML_FI_CUTLASS_MOE_DTYPE_PACKED_FP4 &&
           options.activation_dtype != ZML_FI_CUTLASS_MOE_DTYPE_FP8_E4M3;
  }

  bool is_wfp4_a16() const {
    return options.use_w4_group_scaling &&
           options.weight_dtype == ZML_FI_CUTLASS_MOE_DTYPE_PACKED_UINT4 &&
           !options.use_packed_weights;
  }

  bool is_int4() const {
    return options.weight_dtype == ZML_FI_CUTLASS_MOE_DTYPE_PACKED_UINT4 &&
           options.use_packed_weights;
  }

  bool is_mxfp4_fp8() const {
    return options.activation_dtype == ZML_FI_CUTLASS_MOE_DTYPE_FP8_E4M3 &&
           options.weight_dtype == ZML_FI_CUTLASS_MOE_DTYPE_PACKED_FP4 &&
           !options.use_mxfp8_act_scaling;
  }

  bool is_mxfp4_mxfp8() const {
    return options.activation_dtype == ZML_FI_CUTLASS_MOE_DTYPE_FP8_E4M3 &&
           options.weight_dtype == ZML_FI_CUTLASS_MOE_DTYPE_PACKED_FP4 &&
           options.use_mxfp8_act_scaling;
  }

  void construct_kernel() {
    if (options.activation_dtype == ZML_FI_CUTLASS_MOE_DTYPE_F32 &&
        options.weight_dtype == ZML_FI_CUTLASS_MOE_DTYPE_F32 &&
        options.output_dtype == ZML_FI_CUTLASS_MOE_DTYPE_F32) {
      kernel = std::make_shared<kernels::CutlassMoeFCRunner<float, float>>();
    } else if (options.activation_dtype == ZML_FI_CUTLASS_MOE_DTYPE_F16 &&
               options.weight_dtype == ZML_FI_CUTLASS_MOE_DTYPE_F16 &&
               options.output_dtype == ZML_FI_CUTLASS_MOE_DTYPE_F16) {
      kernel = std::make_shared<kernels::CutlassMoeFCRunner<half, half>>();
#ifdef ENABLE_BF16
    } else if (options.activation_dtype == ZML_FI_CUTLASS_MOE_DTYPE_BF16 &&
               options.weight_dtype == ZML_FI_CUTLASS_MOE_DTYPE_BF16 &&
               options.output_dtype == ZML_FI_CUTLASS_MOE_DTYPE_BF16) {
      kernel = std::make_shared<kernels::CutlassMoeFCRunner<__nv_bfloat16, __nv_bfloat16>>();
    } else if (options.activation_dtype == ZML_FI_CUTLASS_MOE_DTYPE_BF16 &&
               options.weight_dtype == ZML_FI_CUTLASS_MOE_DTYPE_FP8_E4M3 &&
               options.output_dtype == ZML_FI_CUTLASS_MOE_DTYPE_BF16) {
      kernel =
          std::make_shared<kernels::CutlassMoeFCRunner<__nv_bfloat16, __nv_fp8_e4m3>>();
#endif
#ifdef ENABLE_FP8
    } else if (is_mxfp8_mxfp8()) {
      kernel = make_output_runner<__nv_fp8_e4m3, __nv_fp8_e4m3, false, true>(
          options.output_dtype);
    } else if (is_fp8()) {
      kernel =
          make_output_runner<__nv_fp8_e4m3, __nv_fp8_e4m3>(options.output_dtype);
#endif
#ifdef ENABLE_FP4
    } else if (is_mxfp4_fp8() || is_mxfp4_mxfp8()) {
      kernel = make_output_runner<__nv_fp8_e4m3, __nv_fp4_e2m1>(options.output_dtype);
    } else if (is_nvfp4()) {
      bool quantize_input = options.activation_dtype == ZML_FI_CUTLASS_MOE_DTYPE_F16 ||
                            options.activation_dtype == ZML_FI_CUTLASS_MOE_DTYPE_BF16;
      if (quantize_input) {
        kernel = make_output_runner<__nv_fp4_e2m1, __nv_fp4_e2m1, true>(
            options.output_dtype);
      } else {
        check(options.activation_dtype == ZML_FI_CUTLASS_MOE_DTYPE_PACKED_FP4,
              "NVFP4 activation must be F16, BF16, or pre-quantized FP4");
        kernel =
            make_output_runner<__nv_fp4_e2m1, __nv_fp4_e2m1>(options.output_dtype);
      }
    } else if (is_wfp4_a16()) {
      if (options.activation_dtype == ZML_FI_CUTLASS_MOE_DTYPE_F16) {
        kernel = std::make_shared<kernels::CutlassMoeFCRunner<half, __nv_fp4_e2m1>>();
#ifdef ENABLE_BF16
      } else if (options.activation_dtype == ZML_FI_CUTLASS_MOE_DTYPE_BF16) {
        kernel =
            std::make_shared<kernels::CutlassMoeFCRunner<__nv_bfloat16, __nv_fp4_e2m1>>();
#endif
      }
#endif
    } else if (is_int4()) {
      if (options.activation_dtype == ZML_FI_CUTLASS_MOE_DTYPE_F16) {
#ifdef ENABLE_FP8
        if (options.use_w4_group_scaling) {
          kernel = std::make_shared<
              kernels::CutlassMoeFCRunner<__nv_fp8_e4m3, cutlass::uint4b_t, half, half>>();
        } else
#endif
        {
          kernel = std::make_shared<kernels::CutlassMoeFCRunner<half, cutlass::uint4b_t>>();
        }
#ifdef ENABLE_BF16
      } else if (options.activation_dtype == ZML_FI_CUTLASS_MOE_DTYPE_BF16) {
#ifdef ENABLE_FP8
        if (options.use_w4_group_scaling) {
          kernel = std::make_shared<kernels::CutlassMoeFCRunner<
              __nv_fp8_e4m3, cutlass::uint4b_t, __nv_bfloat16, __nv_bfloat16>>();
        } else
#endif
        {
          kernel =
              std::make_shared<kernels::CutlassMoeFCRunner<__nv_bfloat16, cutlass::uint4b_t>>();
        }
#endif
      }
    }
    check(kernel != nullptr, "unsupported CUTLASS MoE dtype/quantization combination");
  }

  kernels::QuantParams quant_params(const zml_fi_cutlass_moe_io& io) const {
    auto require_scales = [&](uint32_t count) {
      check(io.quant_scale_count == count, "wrong quant_scale_count for selected variant");
      for (uint32_t index = 0; index < count; ++index) {
        check(io.quant_scales[index] != nullptr, "quant scale pointer is null");
      }
    };
    auto per_expert = [&](uint32_t index) {
      return (io.quant_scale_per_expert_mask & (1u << index)) != 0;
    };

    if (is_mxfp8_mxfp8()) {
      require_scales(4);
      return kernels::QuantParams::MXFP8MXFP8(
          static_cast<const Scale*>(io.quant_scales[0]),
          static_cast<const float*>(io.quant_scales[1]),
          static_cast<const Scale*>(io.quant_scales[2]),
          static_cast<const float*>(io.quant_scales[3]));
    }
    if (is_fp8()) {
      require_scales(4);
      return kernels::QuantParams::FP8(
          static_cast<const float*>(io.quant_scales[0]),
          static_cast<const float*>(io.quant_scales[1]),
          static_cast<const float*>(io.quant_scales[2]), nullptr,
          static_cast<const float*>(io.quant_scales[3]), per_expert(1));
    }
    if (is_mxfp4_fp8()) {
      require_scales(5);
      return kernels::QuantParams::FP8MXFP4(
          nullptr, static_cast<const Scale*>(io.quant_scales[0]),
          static_cast<const float*>(io.quant_scales[1]),
          static_cast<const float*>(io.quant_scales[2]),
          static_cast<const Scale*>(io.quant_scales[3]),
          static_cast<const float*>(io.quant_scales[4]), false, per_expert(2));
    }
    if (is_mxfp4_mxfp8()) {
      require_scales(4);
      return kernels::QuantParams::MXFP8MXFP4(
          static_cast<const Scale*>(io.quant_scales[0]),
          static_cast<const float*>(io.quant_scales[1]),
          static_cast<const Scale*>(io.quant_scales[2]),
          static_cast<const float*>(io.quant_scales[3]));
    }
    if (is_nvfp4()) {
      require_scales(6);
      return kernels::QuantParams::FP4(
          static_cast<const float*>(io.quant_scales[0]),
          static_cast<const Scale*>(io.quant_scales[1]),
          static_cast<const float*>(io.quant_scales[2]),
          static_cast<const float*>(io.quant_scales[3]),
          static_cast<const Scale*>(io.quant_scales[4]),
          static_cast<const float*>(io.quant_scales[5]), per_expert(0), per_expert(3));
    }
    if (options.use_deepseek_fp8_block_scale) {
      require_scales(2);
      return kernels::QuantParams::FP8BlockScaling(
          static_cast<const float*>(io.quant_scales[0]),
          static_cast<const float*>(io.quant_scales[1]));
    }
    if (is_wfp4_a16()) {
      require_scales(2);
      int group_size =
          kernels::TmaWarpSpecializedGroupedGemmInput::INT4GroupwiseParams::wfp4a16_group_size;
      return kernels::QuantParams::GroupWise(group_size, io.quant_scales[0],
                                             io.quant_scales[1]);
    }
    if (is_int4()) {
      require_scales(8);
      int group_size =
          kernels::TmaWarpSpecializedGroupedGemmInput::INT4GroupwiseParams::int4_group_size;
      return kernels::QuantParams::GroupWise(
          group_size, io.quant_scales[0], io.quant_scales[1], io.quant_scales[2],
          io.quant_scales[3], io.quant_scales[4], io.quant_scales[5],
          static_cast<const float*>(io.quant_scales[6]),
          static_cast<const float*>(io.quant_scales[7]));
    }
    check(io.quant_scale_count == 0, "unquantized MoE does not accept quant scales");
    return kernels::QuantParams{};
  }

  kernels::MOEParallelismConfig parallelism(
      const zml_fi_cutlass_moe_context& context) const {
    return kernels::MOEParallelismConfig(context.tp_size, context.tp_rank, context.ep_size,
                                         context.ep_rank);
  }

  void validate_context(const zml_fi_cutlass_moe_context& context) const {
    check(context.struct_size >= sizeof(context), "context struct is too small");
    check(context.num_tokens > 0, "num_tokens must be positive");
    check(context.hidden_size > 0, "hidden_size must be positive");
    check(context.intermediate_size > 0, "intermediate_size must be positive");
    check(context.num_experts > 0, "num_experts must be positive");
    check(context.num_experts_on_rank > 0, "num_experts_on_rank must be positive");
    check(context.top_k > 0 && context.top_k <= context.num_experts,
          "top_k is outside the expert range");
    check(context.num_experts_on_rank * context.ep_size == context.num_experts,
          "num_experts_on_rank * ep_size must equal num_experts");
    check(context.tp_size > 0 && context.tp_rank >= 0 && context.tp_rank < context.tp_size,
          "invalid tensor-parallel configuration");
    check(context.ep_size > 0 && context.ep_rank >= 0 && context.ep_rank < context.ep_size,
          "invalid expert-parallel configuration");
    (void)activation_type(context.activation);
  }

  zml_fi_cutlass_moe_workspace_requirements workspace_requirements(
      const zml_fi_cutlass_moe_context& context) {
    validate_context(context);
    auto activation = activation_type(context.activation);
    auto config = parallelism(context);
    size_t moe_bytes = kernel->getWorkspaceSize(
        context.num_tokens, context.hidden_size, context.intermediate_size,
        context.num_experts, context.top_k, activation, config, false,
        options.use_deepseek_fp8_block_scale, options.use_mxfp8_act_scaling, false,
        options.use_w4_group_scaling);
    size_t source_map_bytes =
        static_cast<size_t>(context.num_tokens) * context.top_k * sizeof(int32_t);
    size_t parts[] = {moe_bytes, source_map_bytes};
    return {
        sizeof(zml_fi_cutlass_moe_workspace_requirements),
        moe_bytes,
        source_map_bytes,
        common::calculateTotalWorkspaceSize(parts, 2),
        common::kCudaMemAlign,
    };
  }

  void set_tactics(int32_t gemm1_tactic, int32_t gemm2_tactic) {
    if (options.use_deepseek_fp8_block_scale) {
      auto config = Profile(
          tensorrt_llm::cutlass_extensions::CutlassTileConfigSM90::
              CtaShape128x16x128B,
          tensorrt_llm::cutlass_extensions::MainloopScheduleType::AUTO,
          tensorrt_llm::cutlass_extensions::EpilogueScheduleType::AUTO,
          tensorrt_llm::cutlass_extensions::ClusterShape::ClusterShape_1x1x1);
      kernel->setTactic(config, config);
      return;
    }

    Profile gemm1 = gemm1_tactics.front();
    Profile gemm2 = gemm2_tactics.front();
    if (gemm1_tactic != ZML_FI_CUTLASS_MOE_AUTO_TACTIC) {
      check(gemm1_tactic >= 0 &&
                static_cast<size_t>(gemm1_tactic) < gemm1_tactics.size(),
            "GEMM1 tactic index is out of range");
      gemm1 = gemm1_tactics[gemm1_tactic];
    }
    if (gemm2_tactic != ZML_FI_CUTLASS_MOE_AUTO_TACTIC) {
      int32_t relative = gemm2_tactic - static_cast<int32_t>(gemm1_tactics.size());
      check(relative >= 0 && static_cast<size_t>(relative) < gemm2_tactics.size(),
            "GEMM2 tactic index is out of range");
      gemm2 = gemm2_tactics[relative];
    }
    kernel->setTactic(gemm1, gemm2);
  }

  zml_fi_cutlass_moe_runner_options options{};
  std::shared_ptr<kernels::CutlassMoeFCRunnerInterface> kernel;
  std::vector<Profile> gemm1_tactics;
  std::vector<Profile> gemm2_tactics;
  std::mutex mutex;
};

void validate_options(const zml_fi_cutlass_moe_runner_options& options) {
  check(options.struct_size >= sizeof(options), "runner options struct is too small");
  check(options.device >= 0, "device must be non-negative");
  check(options.activation_dtype >= ZML_FI_CUTLASS_MOE_DTYPE_F32 &&
            options.activation_dtype <= ZML_FI_CUTLASS_MOE_DTYPE_PACKED_UINT4,
        "invalid activation dtype");
  check(options.weight_dtype >= ZML_FI_CUTLASS_MOE_DTYPE_F32 &&
            options.weight_dtype <= ZML_FI_CUTLASS_MOE_DTYPE_PACKED_UINT4,
        "invalid weight dtype");
  check(options.output_dtype >= ZML_FI_CUTLASS_MOE_DTYPE_F32 &&
            options.output_dtype <= ZML_FI_CUTLASS_MOE_DTYPE_BF16,
        "output dtype must be F32, F16, or BF16");
}

}  // namespace

struct zml_fi_cutlass_moe_runner {
  explicit zml_fi_cutlass_moe_runner(const zml_fi_cutlass_moe_runner_options& options)
      : implementation(options) {}
  Runner implementation;
};

extern "C" {

uint32_t zml_fi_cutlass_moe_abi_version(void) {
  return ZML_FI_CUTLASS_MOE_ABI_VERSION;
}

int32_t zml_fi_cutlass_moe_compiled_sm(void) {
  return ZML_FI_CUTLASS_MOE_COMPILED_SM;
}

const char* zml_fi_cutlass_moe_last_error(void) {
  return last_error.empty() ? nullptr : last_error.c_str();
}

zml_fi_cutlass_moe_status zml_fi_cutlass_moe_device_is_supported(int32_t device,
                                                                  uint8_t* supported) {
  return translate_errors([&] {
    check(supported != nullptr, "supported output is null");
    *supported = device_is_supported(device) ? 1 : 0;
  });
}

zml_fi_cutlass_moe_status zml_fi_cutlass_moe_runner_create(
    const zml_fi_cutlass_moe_runner_options* options,
    zml_fi_cutlass_moe_runner** runner) {
  return translate_errors([&] {
    check(options != nullptr, "runner options are null");
    check(runner != nullptr, "runner output is null");
    *runner = nullptr;
    validate_options(*options);
    auto value = std::make_unique<zml_fi_cutlass_moe_runner>(*options);
    *runner = value.release();
  });
}

void zml_fi_cutlass_moe_runner_destroy(zml_fi_cutlass_moe_runner* runner) {
  delete runner;
}

zml_fi_cutlass_moe_status zml_fi_cutlass_moe_get_tactic_counts(
    const zml_fi_cutlass_moe_runner* runner, int32_t* gemm1_count,
    int32_t* gemm2_count) {
  return translate_errors([&] {
    check(runner != nullptr, "runner is null");
    check(gemm1_count != nullptr, "gemm1_count is null");
    check(gemm2_count != nullptr, "gemm2_count is null");
    *gemm1_count = static_cast<int32_t>(runner->implementation.gemm1_tactics.size());
    *gemm2_count = static_cast<int32_t>(runner->implementation.gemm2_tactics.size());
  });
}

zml_fi_cutlass_moe_status zml_fi_cutlass_moe_get_tactic_occupancy(
    zml_fi_cutlass_moe_runner* runner, int32_t tactic, int32_t* occupancy) {
  return translate_errors([&] {
    check(runner != nullptr, "runner is null");
    check(occupancy != nullptr, "occupancy is null");
    DeviceGuard guard(runner->implementation.options.device);
    const auto& gemm1 = runner->implementation.gemm1_tactics;
    const auto& gemm2 = runner->implementation.gemm2_tactics;
    if (tactic >= 0 && static_cast<size_t>(tactic) < gemm1.size()) {
      *occupancy = runner->implementation.kernel->queryOccupancyForConfig(gemm1[tactic]);
      return;
    }
    int32_t relative = tactic - static_cast<int32_t>(gemm1.size());
    check(relative >= 0 && static_cast<size_t>(relative) < gemm2.size(),
          "tactic index is out of range");
    *occupancy = runner->implementation.kernel->queryOccupancyForConfig(gemm2[relative]);
  });
}

zml_fi_cutlass_moe_status zml_fi_cutlass_moe_get_workspace_requirements(
    zml_fi_cutlass_moe_runner* runner, const zml_fi_cutlass_moe_context* context,
    zml_fi_cutlass_moe_workspace_requirements* requirements) {
  return translate_errors([&] {
    check(runner != nullptr, "runner is null");
    check(context != nullptr, "context is null");
    check(requirements != nullptr, "workspace requirements are null");
    check(requirements->struct_size >= sizeof(*requirements),
          "workspace requirements struct is too small");
    std::lock_guard<std::mutex> lock(runner->implementation.mutex);
    DeviceGuard guard(runner->implementation.options.device);
    *requirements = runner->implementation.workspace_requirements(*context);
  });
}

zml_fi_cutlass_moe_status zml_fi_cutlass_moe_run(
    zml_fi_cutlass_moe_runner* runner, const zml_fi_cutlass_moe_context* context,
    const zml_fi_cutlass_moe_io* io, const zml_fi_cutlass_moe_workspace* workspace,
    void* cuda_stream, int32_t gemm1_tactic, int32_t gemm2_tactic) {
  return translate_errors([&] {
    check(runner != nullptr, "runner is null");
    check(context != nullptr, "context is null");
    check(io != nullptr, "io is null");
    check(workspace != nullptr, "workspace is null");
    check(io->struct_size >= sizeof(*io), "io struct is too small");
    check(workspace->struct_size >= sizeof(*workspace), "workspace struct is too small");
    check(io->input != nullptr, "input is null");
    check(io->token_selected_experts != nullptr, "token_selected_experts is null");
    check(io->fc1_expert_weights != nullptr, "fc1_expert_weights is null");
    check(io->fc2_expert_weights != nullptr, "fc2_expert_weights is null");
    check(io->output != nullptr, "output is null");
    check(workspace->data != nullptr, "workspace data is null");
    check(cuda_stream != nullptr, "CUDA stream is null");

    std::lock_guard<std::mutex> lock(runner->implementation.mutex);
    DeviceGuard guard(runner->implementation.options.device);
    runner->implementation.validate_context(*context);
    auto requirements = runner->implementation.workspace_requirements(*context);
    check(workspace->data_bytes >= requirements.total_bytes, "workspace is too small");
    check(reinterpret_cast<uintptr_t>(workspace->data) % requirements.alignment == 0,
          "workspace does not meet the required alignment");

    runner->implementation.set_tactics(gemm1_tactic, gemm2_tactic);
    auto activation = activation_type(context->activation);
    if (activation == ActivationType::Swiglu &&
        (io->swiglu_alpha != nullptr || io->swiglu_beta != nullptr ||
         io->swiglu_limit != nullptr)) {
      activation = ActivationType::SwigluBias;
    }
    ActivationParams activation_params(activation, io->swiglu_alpha, io->swiglu_beta,
                                       io->swiglu_limit);
    auto quant = runner->implementation.quant_params(*io);
    auto parallelism = runner->implementation.parallelism(*context);
    kernels::MoeMinLatencyParams min_latency;
    tensorrt_llm::kernels::LoraParams lora;

    auto* workspace_base = static_cast<int8_t*>(workspace->data);
    auto* source_map = reinterpret_cast<int*>(
        common::nextWorkspacePtr(workspace_base, requirements.moe_bytes));
    runner->implementation.kernel->runMoe(
        io->input, io->input_sf, context->swizzled_input_sf != 0,
        io->token_selected_experts, io->token_final_scales, io->fc1_expert_weights,
        io->fc1_expert_biases, activation_params, io->fc2_expert_weights,
        io->fc2_expert_biases, quant, context->num_tokens, context->hidden_size,
        context->hidden_size, context->intermediate_size, context->num_experts,
        context->top_k, reinterpret_cast<char*>(workspace_base), io->output, source_map,
        parallelism, context->enable_alltoall != 0, false, lora,
        runner->implementation.options.use_deepseek_fp8_block_scale != 0,
        runner->implementation.options.use_mxfp8_act_scaling != 0, false, min_latency,
        context->enable_pdl != 0, static_cast<cudaStream_t>(cuda_stream));
  });
}

}  // extern "C"
