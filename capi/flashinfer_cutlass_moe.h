#ifndef FLASHINFER_CAPI_FLASHINFER_CUTLASS_MOE_H_
#define FLASHINFER_CAPI_FLASHINFER_CUTLASS_MOE_H_

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define ZML_FI_CUTLASS_MOE_EXPORT __declspec(dllexport)
#else
#define ZML_FI_CUTLASS_MOE_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define ZML_FI_CUTLASS_MOE_ABI_VERSION 1u
#define ZML_FI_CUTLASS_MOE_AUTO_TACTIC (-1)
#define ZML_FI_CUTLASS_MOE_MAX_QUANT_SCALES 8u

typedef enum zml_fi_cutlass_moe_status {
  ZML_FI_CUTLASS_MOE_STATUS_SUCCESS = 0,
  ZML_FI_CUTLASS_MOE_STATUS_INVALID_ARGUMENT = 1,
  ZML_FI_CUTLASS_MOE_STATUS_UNSUPPORTED = 2,
  ZML_FI_CUTLASS_MOE_STATUS_CUDA_ERROR = 3,
  ZML_FI_CUTLASS_MOE_STATUS_INTERNAL_ERROR = 4,
} zml_fi_cutlass_moe_status;

/*
 * PACKED_FP4 uses two E2M1 values per byte. FlashInfer presents FP4 weights
 * through int64 tensors, so the physical innermost dimension contains 16
 * logical FP4 values per int64. PACKED_UINT4 is the uint8 carrier used by the
 * W4A16 and INT4 paths.
 */
typedef enum zml_fi_cutlass_moe_dtype {
  ZML_FI_CUTLASS_MOE_DTYPE_F32 = 0,
  ZML_FI_CUTLASS_MOE_DTYPE_F16 = 1,
  ZML_FI_CUTLASS_MOE_DTYPE_BF16 = 2,
  ZML_FI_CUTLASS_MOE_DTYPE_FP8_E4M3 = 3,
  ZML_FI_CUTLASS_MOE_DTYPE_PACKED_FP4 = 4,
  ZML_FI_CUTLASS_MOE_DTYPE_PACKED_UINT4 = 5,
} zml_fi_cutlass_moe_dtype;

typedef enum zml_fi_cutlass_moe_activation {
  ZML_FI_CUTLASS_MOE_ACTIVATION_GELU = 0,
  ZML_FI_CUTLASS_MOE_ACTIVATION_RELU = 1,
  ZML_FI_CUTLASS_MOE_ACTIVATION_SILU = 2,
  ZML_FI_CUTLASS_MOE_ACTIVATION_SWIGLU = 3,
  ZML_FI_CUTLASS_MOE_ACTIVATION_GEGLU = 4,
  ZML_FI_CUTLASS_MOE_ACTIVATION_RELU2 = 5,
  ZML_FI_CUTLASS_MOE_ACTIVATION_SWIGLU_STEP = 6,
  ZML_FI_CUTLASS_MOE_ACTIVATION_GEGLU_TANH = 7,
  ZML_FI_CUTLASS_MOE_ACTIVATION_IDENTITY = 8,
} zml_fi_cutlass_moe_activation;

/*
 * These options deliberately mirror FlashInfer FusedMoeRunner's dispatch
 * tuple. Together, the dtype fields and four quantization flags select all
 * CUTLASS variants exposed by flashinfer.fused_moe.cutlass_fused_moe.
 */
typedef struct zml_fi_cutlass_moe_runner_options {
  size_t struct_size;
  zml_fi_cutlass_moe_dtype activation_dtype;
  zml_fi_cutlass_moe_dtype weight_dtype;
  zml_fi_cutlass_moe_dtype output_dtype;
  int32_t device;
  uint8_t use_deepseek_fp8_block_scale;
  uint8_t use_w4_group_scaling;
  uint8_t use_mxfp8_act_scaling;
  uint8_t use_packed_weights;
  uint8_t use_fused_finalize;
  uint8_t reserved[7];
} zml_fi_cutlass_moe_runner_options;

typedef struct zml_fi_cutlass_moe_problem {
  size_t struct_size;
  int64_t num_tokens;
  int64_t hidden_size;
  int64_t intermediate_size;
  int32_t num_experts;
  int32_t num_experts_on_rank;
  int32_t top_k;
  int32_t tp_size;
  int32_t tp_rank;
  int32_t ep_size;
  int32_t ep_rank;
  zml_fi_cutlass_moe_activation activation;
  uint8_t enable_alltoall;
  uint8_t enable_pdl;
  uint8_t swizzled_input_sf;
  uint8_t reserved[5];
} zml_fi_cutlass_moe_problem;

/*
 * Device pointers consumed by one after-routing MoE invocation.
 *
 * quant_scales follows FlashInfer's order:
 *   FP8:       w1 dequant, a2 quant, w2 dequant, a1 dequant
 *   MXFP8:     w1 block, w1 global, w2 block, w2 global
 *   MXFP4/FP8: w1 block, w1 global, a2 global, w2 block, w2 global
 *   MXFP4/MX8: w1 block, w1 global, w2 block, w2 global
 *   NVFP4:     a1 global, w1 block, w1 global,
 *              a2 global, w2 block, w2 global
 *   W4A16:     w1 group scale, w2 group scale
 *   INT4:      w1 scale, w2 scale, a1 scale, a2 scale,
 *              w1 zero, w2 zero, w1 alpha, w2 alpha
 *
 * quant_scale_per_expert_mask bit i states that quant_scales[i] has one value
 * per local expert rather than one global value, where that distinction is
 * supported by the selected variant.
 */
typedef struct zml_fi_cutlass_moe_io {
  size_t struct_size;
  const void* input;
  const void* input_sf;
  const int32_t* token_selected_experts;
  const float* token_final_scales;
  const void* fc1_expert_weights;
  const void* fc1_expert_biases;
  const void* fc2_expert_weights;
  const void* fc2_expert_biases;
  const void* quant_scales[ZML_FI_CUTLASS_MOE_MAX_QUANT_SCALES];
  uint32_t quant_scale_count;
  uint32_t quant_scale_per_expert_mask;
  const float* swiglu_alpha;
  const float* swiglu_beta;
  const float* swiglu_limit;
  void* output;
} zml_fi_cutlass_moe_io;

typedef struct zml_fi_cutlass_moe_workspace_requirements {
  size_t struct_size;
  size_t moe_bytes;
  size_t source_map_bytes;
  size_t total_bytes;
  size_t alignment;
} zml_fi_cutlass_moe_workspace_requirements;

typedef struct zml_fi_cutlass_moe_workspace {
  size_t struct_size;
  void* data;
  size_t data_bytes;
} zml_fi_cutlass_moe_workspace;

typedef struct zml_fi_cutlass_moe_runner zml_fi_cutlass_moe_runner;

ZML_FI_CUTLASS_MOE_EXPORT uint32_t zml_fi_cutlass_moe_abi_version(void);
ZML_FI_CUTLASS_MOE_EXPORT int32_t zml_fi_cutlass_moe_compiled_sm(void);
ZML_FI_CUTLASS_MOE_EXPORT const char* zml_fi_cutlass_moe_last_error(void);

ZML_FI_CUTLASS_MOE_EXPORT zml_fi_cutlass_moe_status
zml_fi_cutlass_moe_device_is_supported(int32_t device, uint8_t* supported);

ZML_FI_CUTLASS_MOE_EXPORT zml_fi_cutlass_moe_status zml_fi_cutlass_moe_runner_create(
    const zml_fi_cutlass_moe_runner_options* options, zml_fi_cutlass_moe_runner** runner);

ZML_FI_CUTLASS_MOE_EXPORT void zml_fi_cutlass_moe_runner_destroy(
    zml_fi_cutlass_moe_runner* runner);

ZML_FI_CUTLASS_MOE_EXPORT zml_fi_cutlass_moe_status
zml_fi_cutlass_moe_get_tactic_counts(const zml_fi_cutlass_moe_runner* runner,
                                     int32_t* gemm1_count, int32_t* gemm2_count);

/*
 * GEMM1 indices are [0, gemm1_count). GEMM2 uses FlashInfer's absolute index
 * convention: [gemm1_count, gemm1_count + gemm2_count).
 */
ZML_FI_CUTLASS_MOE_EXPORT zml_fi_cutlass_moe_status
zml_fi_cutlass_moe_get_tactic_occupancy(zml_fi_cutlass_moe_runner* runner,
                                        int32_t tactic, int32_t* occupancy);

ZML_FI_CUTLASS_MOE_EXPORT zml_fi_cutlass_moe_status
zml_fi_cutlass_moe_get_workspace_requirements(
    zml_fi_cutlass_moe_runner* runner, const zml_fi_cutlass_moe_problem* problem,
    zml_fi_cutlass_moe_workspace_requirements* requirements);

ZML_FI_CUTLASS_MOE_EXPORT zml_fi_cutlass_moe_status zml_fi_cutlass_moe_run(
    zml_fi_cutlass_moe_runner* runner, const zml_fi_cutlass_moe_problem* problem,
    const zml_fi_cutlass_moe_io* io, const zml_fi_cutlass_moe_workspace* workspace,
    void* cuda_stream, int32_t gemm1_tactic, int32_t gemm2_tactic);

#ifdef __cplusplus
}
#endif

#endif  // FLASHINFER_CAPI_FLASHINFER_CUTLASS_MOE_H_
