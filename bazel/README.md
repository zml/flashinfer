# Standalone CUTLASS fused MoE

Build the architecture-specific shared libraries with:

```shell
bazel build -c opt //:flashinfer_cutlass_moe_so
```

The target produces:

```text
bazel-bin/libflashinfer_cutlass_moe_sm90.so
bazel-bin/libflashinfer_cutlass_moe_sm100.so
bazel-bin/libflashinfer_cutlass_moe_sm120.so
```

Each library exports the same framework-neutral C ABI from
`capi/flashinfer_cutlass_moe.h`. They are separate because FlashInfer generates
different CUTLASS template instantiations and compiler definitions for Hopper,
Blackwell datacenter, and Blackwell consumer GPUs. ZML loads all three and
selects the one matching each CUDA device.

The `@cutlass_moe_generated` repository runs FlashInfer's checked-in,
standard-library-only Python generator during Bazel repository setup. It
generates source translation units; it does not download cubins. `rules_cuda`
then compiles those sources with the pinned CUDA 13.1 toolkit.

Run the ABI and execution smoke tests with:

```shell
bazel test -c opt \
  //:flashinfer_cutlass_moe_sm90_abi_test \
  //:flashinfer_cutlass_moe_sm100_abi_test \
  //:flashinfer_cutlass_moe_sm120_abi_test \
  //:flashinfer_cutlass_moe_sm90_runtime_test \
  //:flashinfer_cutlass_moe_sm100_runtime_test \
  //:flashinfer_cutlass_moe_sm120_runtime_test
```

Each execution test skips when its library does not match CUDA device 0. On a
matching device it launches BF16 MoE; SM100 and SM120 additionally launch the
dynamic-BF16-input NVFP4 W4A4 path.
