#include "flashinfer_cutlass_moe.h"

#include <dlfcn.h>

#include <cstdlib>
#include <iostream>

template <typename Function>
Function load_symbol(void* library, const char* name) {
  auto* symbol = dlsym(library, name);
  if (symbol == nullptr) {
    std::cerr << "missing symbol " << name << ": " << dlerror() << '\n';
    std::exit(1);
  }
  return reinterpret_cast<Function>(symbol);
}

void check_runner(void* library, zml_fi_cutlass_moe_dtype activation_dtype,
                  zml_fi_cutlass_moe_dtype weight_dtype, const char* name) {
  auto device_is_supported =
      load_symbol<zml_fi_cutlass_moe_status (*)(int32_t, uint8_t*)>(
          library, "zml_fi_cutlass_moe_device_is_supported");
  uint8_t supported = 0;
  auto status = device_is_supported(0, &supported);
  if (status != ZML_FI_CUTLASS_MOE_STATUS_SUCCESS || supported == 0) {
    return;
  }

  auto runner_create =
      load_symbol<zml_fi_cutlass_moe_status (*)(
          const zml_fi_cutlass_moe_runner_options*, zml_fi_cutlass_moe_runner**)>(
          library, "zml_fi_cutlass_moe_runner_create");
  auto runner_destroy =
      load_symbol<void (*)(zml_fi_cutlass_moe_runner*)>(
          library, "zml_fi_cutlass_moe_runner_destroy");
  auto get_tactic_counts =
      load_symbol<zml_fi_cutlass_moe_status (*)(
          const zml_fi_cutlass_moe_runner*, int32_t*, int32_t*)>(
          library, "zml_fi_cutlass_moe_get_tactic_counts");
  auto last_error =
      load_symbol<const char* (*)()>(library, "zml_fi_cutlass_moe_last_error");

  zml_fi_cutlass_moe_runner_options options{};
  options.struct_size = sizeof(options);
  options.activation_dtype = activation_dtype;
  options.weight_dtype = weight_dtype;
  options.output_dtype = ZML_FI_CUTLASS_MOE_DTYPE_BF16;
  options.device = 0;
  options.use_fused_finalize = 1;

  zml_fi_cutlass_moe_runner* runner = nullptr;
  status = runner_create(&options, &runner);
  if (status != ZML_FI_CUTLASS_MOE_STATUS_SUCCESS || runner == nullptr) {
    std::cerr << name << " runner creation failed: "
              << (last_error() == nullptr ? "unknown error" : last_error()) << '\n';
    std::exit(1);
  }

  int32_t gemm1_count = 0;
  int32_t gemm2_count = 0;
  status = get_tactic_counts(runner, &gemm1_count, &gemm2_count);
  if (status != ZML_FI_CUTLASS_MOE_STATUS_SUCCESS || gemm1_count <= 0 ||
      gemm2_count <= 0) {
    std::cerr << name << " tactic enumeration failed: "
              << (last_error() == nullptr ? "unknown error" : last_error()) << '\n';
    std::exit(1);
  }
  runner_destroy(runner);
}

void check_runners_on_matching_device(void* library, int32_t compiled_sm) {
  check_runner(library, ZML_FI_CUTLASS_MOE_DTYPE_BF16,
               ZML_FI_CUTLASS_MOE_DTYPE_BF16, "BF16");
  if (compiled_sm >= 100) {
    check_runner(library, ZML_FI_CUTLASS_MOE_DTYPE_BF16,
                 ZML_FI_CUTLASS_MOE_DTYPE_PACKED_FP4, "NVFP4");
  }
}

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: abi_test LIBRARY EXPECTED_SM CUDA_DRIVER_STUB\n";
    return 1;
  }

  // Prefer a real driver when the test runs on a CUDA host. CPU-only release
  // builders instead preload the toolkit's link-time driver stub. Its SONAME
  // is libcuda.so.1, so it satisfies the shared library's driver dependency
  // without bundling a driver in the release artifact.
  void* driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
  if (driver == nullptr) {
    dlerror();
    driver = dlopen(argv[3], RTLD_NOW | RTLD_GLOBAL);
    if (driver == nullptr) {
      std::cerr << "CUDA driver stub dlopen failed: " << dlerror() << '\n';
      return 1;
    }
  }

  void* library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (library == nullptr) {
    std::cerr << "dlopen failed: " << dlerror() << '\n';
    return 1;
  }

  auto abi_version =
      load_symbol<uint32_t (*)()>(library, "zml_fi_cutlass_moe_abi_version");
  auto compiled_sm =
      load_symbol<int32_t (*)()>(library, "zml_fi_cutlass_moe_compiled_sm");
  if (abi_version() != ZML_FI_CUTLASS_MOE_ABI_VERSION) {
    std::cerr << "unexpected ABI version " << abi_version() << '\n';
    return 1;
  }
  if (compiled_sm() != std::atoi(argv[2])) {
    std::cerr << "unexpected compiled SM " << compiled_sm() << '\n';
    return 1;
  }

  check_runners_on_matching_device(library, compiled_sm());
  dlclose(library);
  dlclose(driver);
  return 0;
}
