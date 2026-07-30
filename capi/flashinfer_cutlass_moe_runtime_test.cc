#include "flashinfer_cutlass_moe.h"

#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

template <typename Function>
Function load_symbol(void* library, const char* name) {
  auto* symbol = dlsym(library, name);
  if (symbol == nullptr) {
    std::cerr << "missing symbol " << name << ": " << dlerror() << '\n';
    std::exit(1);
  }
  return reinterpret_cast<Function>(symbol);
}

struct Symbols {
  explicit Symbols(void* library)
      : device_is_supported(load_symbol<decltype(device_is_supported)>(
            library, "zml_fi_cutlass_moe_device_is_supported")),
        runner_create(load_symbol<decltype(runner_create)>(
            library, "zml_fi_cutlass_moe_runner_create")),
        runner_destroy(load_symbol<decltype(runner_destroy)>(
            library, "zml_fi_cutlass_moe_runner_destroy")),
        workspace_requirements(load_symbol<decltype(workspace_requirements)>(
            library, "zml_fi_cutlass_moe_get_workspace_requirements")),
        run(load_symbol<decltype(run)>(library, "zml_fi_cutlass_moe_run")),
        last_error(load_symbol<decltype(last_error)>(
            library, "zml_fi_cutlass_moe_last_error")) {}

  zml_fi_cutlass_moe_status (*device_is_supported)(int32_t, uint8_t*);
  zml_fi_cutlass_moe_status (*runner_create)(
      const zml_fi_cutlass_moe_runner_options*, zml_fi_cutlass_moe_runner**);
  void (*runner_destroy)(zml_fi_cutlass_moe_runner*);
  zml_fi_cutlass_moe_status (*workspace_requirements)(
      zml_fi_cutlass_moe_runner*, const zml_fi_cutlass_moe_context*,
      zml_fi_cutlass_moe_workspace_requirements*);
  zml_fi_cutlass_moe_status (*run)(
      zml_fi_cutlass_moe_runner*, const zml_fi_cutlass_moe_context*,
      const zml_fi_cutlass_moe_io*, const zml_fi_cutlass_moe_workspace*, void*,
      int32_t, int32_t);
  const char* (*last_error)();
};

void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::cerr << operation << ": " << cudaGetErrorString(status) << '\n';
    std::exit(1);
  }
}

void check_status(const Symbols& symbols, zml_fi_cutlass_moe_status status,
                  const char* operation) {
  if (status != ZML_FI_CUTLASS_MOE_STATUS_SUCCESS) {
    const char* detail = symbols.last_error();
    std::cerr << operation << ": " << (detail == nullptr ? "unknown error" : detail)
              << '\n';
    std::exit(1);
  }
}

class DeviceBuffers {
 public:
  ~DeviceBuffers() {
    for (void* pointer : pointers_) {
      cudaFree(pointer);
    }
  }

  void* allocate(size_t bytes, int value = 0) {
    void* pointer = nullptr;
    check_cuda(cudaMalloc(&pointer, bytes), "cudaMalloc");
    check_cuda(cudaMemset(pointer, value, bytes), "cudaMemset");
    pointers_.push_back(pointer);
    return pointer;
  }

  template <typename T>
  T* copy(const std::vector<T>& values) {
    auto* pointer = static_cast<T*>(allocate(values.size() * sizeof(T)));
    check_cuda(cudaMemcpy(pointer, values.data(), values.size() * sizeof(T),
                          cudaMemcpyHostToDevice),
               "cudaMemcpy");
    return pointer;
  }

 private:
  std::vector<void*> pointers_;
};

zml_fi_cutlass_moe_runner* create_runner(
    const Symbols& symbols, zml_fi_cutlass_moe_dtype weight_dtype) {
  zml_fi_cutlass_moe_runner_options options{};
  options.struct_size = sizeof(options);
  options.activation_dtype = ZML_FI_CUTLASS_MOE_DTYPE_BF16;
  options.weight_dtype = weight_dtype;
  options.output_dtype = ZML_FI_CUTLASS_MOE_DTYPE_BF16;
  options.device = 0;
  options.use_fused_finalize = 1;

  zml_fi_cutlass_moe_runner* runner = nullptr;
  check_status(symbols, symbols.runner_create(&options, &runner), "runner_create");
  if (runner == nullptr) {
    std::cerr << "runner_create returned a null runner\n";
    std::exit(1);
  }
  return runner;
}

void run_zero_context(const Symbols& symbols, zml_fi_cutlass_moe_runner* runner,
                      zml_fi_cutlass_moe_io& io, DeviceBuffers& buffers,
                      cudaStream_t stream) {
  constexpr int64_t kTokens = 4;
  constexpr int64_t kHidden = 128;
  constexpr int64_t kIntermediate = 128;
  constexpr int32_t kExperts = 2;

  zml_fi_cutlass_moe_context context{};
  context.struct_size = sizeof(context);
  context.num_tokens = kTokens;
  context.hidden_size = kHidden;
  context.intermediate_size = kIntermediate;
  context.num_experts = kExperts;
  context.num_experts_on_rank = kExperts;
  context.top_k = 1;
  context.tp_size = 1;
  context.ep_size = 1;
  context.activation = ZML_FI_CUTLASS_MOE_ACTIVATION_SWIGLU;
  context.swizzled_input_sf = 1;

  zml_fi_cutlass_moe_workspace_requirements requirements{};
  requirements.struct_size = sizeof(requirements);
  check_status(symbols,
               symbols.workspace_requirements(runner, &context, &requirements),
               "get_workspace_requirements");

  zml_fi_cutlass_moe_workspace workspace{};
  workspace.struct_size = sizeof(workspace);
  workspace.data = buffers.allocate(requirements.total_bytes);
  workspace.data_bytes = requirements.total_bytes;

  check_status(symbols,
               symbols.run(runner, &context, &io, &workspace,
                           reinterpret_cast<void*>(stream),
                           ZML_FI_CUTLASS_MOE_AUTO_TACTIC,
                           ZML_FI_CUTLASS_MOE_AUTO_TACTIC),
               "run");
  check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");

  std::vector<uint16_t> output(kTokens * kHidden);
  check_cuda(cudaMemcpy(output.data(), io.output, output.size() * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost),
             "cudaMemcpy");
  for (uint16_t value : output) {
    if (value != 0) {
      std::cerr << "zero-input smoke test produced a nonzero output\n";
      std::exit(1);
    }
  }
}

void test_bf16(const Symbols& symbols, cudaStream_t stream) {
  constexpr size_t kTokens = 4;
  constexpr size_t kHidden = 128;
  constexpr size_t kIntermediate = 128;
  constexpr size_t kExperts = 2;

  DeviceBuffers buffers;
  zml_fi_cutlass_moe_io io{};
  io.struct_size = sizeof(io);
  io.input = buffers.allocate(kTokens * kHidden * sizeof(uint16_t));
  io.token_selected_experts =
      buffers.copy<int32_t>(std::vector<int32_t>(kTokens, 0));
  io.token_final_scales = buffers.copy<float>(std::vector<float>(kTokens, 1.0f));
  io.fc1_expert_weights =
      buffers.allocate(kExperts * 2 * kIntermediate * kHidden * sizeof(uint16_t));
  io.fc2_expert_weights =
      buffers.allocate(kExperts * kHidden * kIntermediate * sizeof(uint16_t));
  io.output = buffers.allocate(kTokens * kHidden * sizeof(uint16_t));

  auto* runner = create_runner(symbols, ZML_FI_CUTLASS_MOE_DTYPE_BF16);
  run_zero_context(symbols, runner, io, buffers, stream);
  symbols.runner_destroy(runner);
}

void test_nvfp4(const Symbols& symbols, cudaStream_t stream) {
  constexpr size_t kTokens = 4;
  constexpr size_t kHidden = 128;
  constexpr size_t kIntermediate = 128;
  constexpr size_t kExperts = 2;
  constexpr size_t kFc1BlockScaleBytes =
      kExperts * (2 * kIntermediate) * (kHidden / 16);
  constexpr size_t kFc2BlockScaleBytes =
      kExperts * kHidden * (kIntermediate / 16);

  DeviceBuffers buffers;
  zml_fi_cutlass_moe_io io{};
  io.struct_size = sizeof(io);
  io.input = buffers.allocate(kTokens * kHidden * sizeof(uint16_t));
  io.token_selected_experts =
      buffers.copy<int32_t>(std::vector<int32_t>(kTokens, 0));
  io.token_final_scales = buffers.copy<float>(std::vector<float>(kTokens, 1.0f));
  io.fc1_expert_weights =
      buffers.allocate(kExperts * 2 * kIntermediate * kHidden / 2);
  io.fc2_expert_weights =
      buffers.allocate(kExperts * kHidden * kIntermediate / 2);
  io.quant_scales[0] = buffers.copy<float>({1.0f});
  io.quant_scales[1] = buffers.allocate(kFc1BlockScaleBytes, 0x38);
  io.quant_scales[2] =
      buffers.copy<float>(std::vector<float>(kExperts, 1.0f));
  io.quant_scales[3] = buffers.copy<float>({1.0f});
  io.quant_scales[4] = buffers.allocate(kFc2BlockScaleBytes, 0x38);
  io.quant_scales[5] =
      buffers.copy<float>(std::vector<float>(kExperts, 1.0f));
  io.quant_scale_count = 6;
  io.output = buffers.allocate(kTokens * kHidden * sizeof(uint16_t));

  auto* runner = create_runner(symbols, ZML_FI_CUTLASS_MOE_DTYPE_PACKED_FP4);
  run_zero_context(symbols, runner, io, buffers, stream);
  symbols.runner_destroy(runner);
}

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: runtime_test LIBRARY EXPECTED_SM\n";
    return 1;
  }
  void* library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (library == nullptr) {
    std::cerr << "dlopen failed: " << dlerror() << '\n';
    return 1;
  }
  Symbols symbols(library);
  uint8_t supported = 0;
  check_status(symbols, symbols.device_is_supported(0, &supported),
               "device_is_supported");
  if (supported == 0) {
    dlclose(library);
    return 0;
  }

  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate");
  test_bf16(symbols, stream);
  if (std::atoi(argv[2]) >= 100) {
    test_nvfp4(symbols, stream);
  }
  check_cuda(cudaStreamDestroy(stream), "cudaStreamDestroy");
  dlclose(library);
  return 0;
}
