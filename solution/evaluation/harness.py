"""Architecture-aware wrapper around the SWE-bench evaluation harness.

The published SWE-bench images are x86_64 only, and the harness always asks
for x86_64 specs. This wrapper matches the host instead:

- arm64 hosts (Apple Silicon, Graviton): build arm64 images locally.
- x86_64 hosts: pull the prebuilt images from the `swebench` namespace.

All other arguments are passed straight through to
`swebench.harness.run_evaluation`.
"""

import inspect
import platform
import runpy
import sys

from swebench.harness.test_spec import test_spec

ARM64_MACHINES = {"arm64", "aarch64"}


def host_arch() -> str:
    return "arm64" if platform.machine().lower() in ARM64_MACHINES else "x86_64"


def set_default_arch(arch: str) -> None:
    """Make every make_test_spec() call default to `arch`.

    All harness modules import the same function object, so patching its
    defaults reaches every call site without touching them individually.
    """
    fn = test_spec.make_test_spec
    names = [
        p.name for p in inspect.signature(fn).parameters.values()
        if p.default is not inspect.Parameter.empty
    ]
    defaults = list(fn.__defaults__)
    defaults[names.index("arch")] = arch
    fn.__defaults__ = tuple(defaults)


def main() -> None:
    arch = host_arch()
    set_default_arch(arch)

    argv = sys.argv[1:]
    if arch == "arm64" and not {"--namespace", "-n"} & set(argv):
        # No prebuilt arm64 images exist; "none" makes the harness build locally.
        argv += ["--namespace", "none"]

    mode = "building images locally" if arch == "arm64" else "using prebuilt images"
    print(f"SWE-bench harness: host arch {arch}, {mode}", flush=True)
    sys.argv = ["swebench.harness.run_evaluation", *argv]
    runpy.run_module("swebench.harness.run_evaluation", run_name="__main__")


if __name__ == "__main__":
    main()
