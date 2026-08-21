"""Repository containing generated CUTLASS fused-MoE translation units."""

def _cutlass_moe_generated_repository_impl(repository_ctx):
    python = repository_ctx.which("python3")
    if python == None:
        fail("python3 is required to generate the CUTLASS MoE instantiations")

    generator = repository_ctx.path(repository_ctx.attr._generator)
    source_root = repository_ctx.path(repository_ctx.attr._source_marker).dirname
    result = repository_ctx.execute(
        [
            python,
            generator,
            "--source-root",
            source_root,
            "--output",
            repository_ctx.path("."),
        ],
        environment = {"PYTHONHASHSEED": "0"},
        quiet = False,
    )
    if result.return_code != 0:
        fail(
            "CUTLASS MoE source generation failed:\n{}\n{}".format(
                result.stdout,
                result.stderr,
            ),
        )

    repository_ctx.file(
        "BUILD.bazel",
        """
package(default_visibility = ["//visibility:public"])

filegroup(
    name = "sm90",
    srcs = glob(["90/**/*.generated.cu"]),
)

filegroup(
    name = "sm100",
    srcs = glob(["100/**/*.generated.cu"]),
)

filegroup(
    name = "sm103",
    srcs = glob(["103/**/*.generated.cu"]),
)

filegroup(
    name = "sm120",
    srcs = glob(["120/**/*.generated.cu"]),
)
""",
    )

_cutlass_moe_generated_repository = repository_rule(
    implementation = _cutlass_moe_generated_repository_impl,
    attrs = {
        "_generator": attr.label(
            allow_single_file = True,
            default = Label("//bazel:generate_cutlass_moe.py"),
        ),
        "_source_marker": attr.label(
            allow_single_file = True,
            default = Label("//:version.txt"),
        ),
    },
    local = True,
)

def _cutlass_moe_generated_extension_impl(_module_ctx):
    _cutlass_moe_generated_repository(name = "cutlass_moe_generated")

cutlass_moe_generated = module_extension(
    implementation = _cutlass_moe_generated_extension_impl,
)
