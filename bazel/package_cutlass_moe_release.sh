#!/usr/bin/env bash
set -euo pipefail

host_platform="${1:?Usage: $0 <linux-amd64|linux-arm64> <linux-x86_64|linux-sbsa> [jobs]}"
cuda_platform="${2:?Missing rules_cuda platform}"
build_jobs="${3:-8}"

case "${host_platform}" in
    linux-amd64)
        expected_elf="x86-64"
        ;;
    linux-arm64)
        expected_elf="ARM aarch64"
        ;;
    *)
        echo "Unsupported host platform: ${host_platform}" >&2
        exit 1
        ;;
esac

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
cd "${repo_root}"

bazel_output_root="${BAZEL_OUTPUT_ROOT:-/tmp/flashinfer-bazel-output}"
symlink_prefix="/tmp/flashinfer-bazel-links/"

platform_flags=(
    "--@rules_cuda//cuda:exec_platform=${cuda_platform}"
    "--@rules_cuda//cuda:target_platform=${cuda_platform}"
)

bazel \
    "--output_user_root=${bazel_output_root}" \
    build \
    "--symlink_prefix=${symlink_prefix}" \
    --local_resources="cpu=${build_jobs}" \
    --jobs="${build_jobs}" \
    -c opt \
    //:flashinfer_cutlass_moe_so \
    "${platform_flags[@]}"

# These tests inspect the C ABI and compiled-SM value. On CPU-only builders,
# they preload the CUDA toolkit's driver stub and do not require GPUs.
bazel \
    "--output_user_root=${bazel_output_root}" \
    test \
    "--symlink_prefix=${symlink_prefix}" \
    --jobs="${build_jobs}" \
    -c opt \
    //:flashinfer_cutlass_moe_sm90_abi_test \
    //:flashinfer_cutlass_moe_sm100_abi_test \
    //:flashinfer_cutlass_moe_sm103_abi_test \
    //:flashinfer_cutlass_moe_sm120_abi_test \
    "${platform_flags[@]}"

bazel_bin="$(
    bazel \
        "--output_user_root=${bazel_output_root}" \
        info \
        -c opt \
        "${platform_flags[@]}" \
        bazel-bin
)"

artifact_name="flashinfer-cutlass-moe_${host_platform}"
stage_dir="$(mktemp -d)"
trap 'rm -rf "${stage_dir}"' EXIT

mkdir -p \
    "${stage_dir}/include" \
    "${stage_dir}/lib" \
    "${repo_root}/dist"

install -m 0644 \
    capi/flashinfer_cutlass_moe.h \
    "${stage_dir}/include/flashinfer_cutlass_moe.h"

for sm in 90 100 103 120; do
    install -m 0755 \
        "${bazel_bin}/libflashinfer_cutlass_moe_sm${sm}.so" \
        "${stage_dir}/lib/libflashinfer_cutlass_moe_sm${sm}.so"
done

for library in "${stage_dir}"/lib/*.so; do
    echo "Checking ${library}"

    file "${library}" | grep -F "${expected_elf}"

    # Remove paths pointing into the producer's Bazel output tree.
    patchelf --remove-rpath "${library}"

    # Keep symbols needed by the versioned C ABI, but remove debug information.
    strip --strip-debug "${library}"

    if readelf -d "${library}" |
        grep -Eq 'libcurand|libcublas|libnvrtc'; then
        echo "Unexpected CUDA library dependency in ${library}" >&2
        readelf -d "${library}" | grep NEEDED >&2
        exit 1
    fi

    if readelf -d "${library}" | grep -Eq 'RPATH|RUNPATH'; then
        echo "Unexpected RPATH/RUNPATH in ${library}" >&2
        exit 1
    fi

    readelf -d "${library}" | grep NEEDED
done

archive="${repo_root}/dist/${artifact_name}.tar.gz"

tar \
    --sort=name \
    --mtime='UTC 1970-01-01' \
    --owner=0 \
    --group=0 \
    --numeric-owner \
    -czf "${archive}" \
    -C "${stage_dir}" \
    .

(
    cd "${repo_root}/dist"
    sha256sum "${artifact_name}.tar.gz" \
        > "${artifact_name}.tar.gz.sha256"
)

echo
echo "Created:"
ls -lh \
    "${archive}" \
    "${archive}.sha256"
