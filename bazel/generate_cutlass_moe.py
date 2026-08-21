"""Generate FlashInfer's architecture-specific CUTLASS MoE instantiations."""

import argparse
import importlib.util
from pathlib import Path
import sys
import types


def _load_generator(source_root: Path):
    package_names = (
        "flashinfer",
        "flashinfer.jit",
        "flashinfer.jit.gemm",
        "flashinfer.jit.gemm.cutlass",
    )
    for name in package_names:
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module

    # generate_kernels.py only uses this query to decide whether CUDA supports
    # the SM90 FP4 instantiations. The Bazel toolchain is pinned to CUDA 13.1.
    cpp_ext = types.ModuleType("flashinfer.jit.cpp_ext")
    cpp_ext.is_cuda_version_at_least = lambda _version: True
    sys.modules["flashinfer.jit.cpp_ext"] = cpp_ext

    source_dir = source_root / "flashinfer/jit/gemm/cutlass"
    for leaf in ("cutlass_library", "generate_kernels"):
        name = f"flashinfer.jit.gemm.cutlass.{leaf}"
        spec = importlib.util.spec_from_file_location(name, source_dir / f"{leaf}.py")
        if spec is None or spec.loader is None:
            raise RuntimeError(f"could not load {name}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)

    return sys.modules["flashinfer.jit.gemm.cutlass.generate_kernels"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    generator = _load_generator(args.source_root.resolve())
    for arch in ("90", "100", "103", "120"):
        output = args.output.resolve() / arch
        output.mkdir(parents=True, exist_ok=True)
        generator.generate_gemm_operations(output, f"{arch};{arch}-real")


if __name__ == "__main__":
    main()
