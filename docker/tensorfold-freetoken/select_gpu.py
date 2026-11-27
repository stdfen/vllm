"""Select the A1 runtime for the CUDA devices visible to this container."""

import json
import os
import sys
from pathlib import Path

SERVE = "/opt/tree-dflash2/serve"
CUDA_ARCHES = {(12, 1): ("gb10", "sm121"), (11, 0): ("thor", "sm110")}


def select_runtime(capabilities, cache_root):
    devices = set(capabilities)
    if not devices:
        raise ValueError("No CUDA device is visible. Expose a GB10 or Thor GPU.")

    if len(devices) != 1 or not devices <= CUDA_ARCHES.keys():
        shown = ", ".join(f"SM{major}{minor}" for major, minor in sorted(devices))
        raise ValueError(f"Expected homogeneous SM110 or SM121 devices, got {shown}.")

    (capability,) = devices
    device, arch = CUDA_ARCHES[capability]
    workspace = cache_root / arch
    cache = workspace / ".cache"
    environment = {
        "TORCH_CUDA_ARCH_LIST": f"{capability[0]}.{capability[1]}",
        "XDG_CACHE_HOME": str(cache),
        "TORCH_EXTENSIONS_DIR": str(cache / "torch_extensions"),
        "TRITON_CACHE_DIR": str(cache / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache / "torchinductor"),
        "VLLM_CACHE_ROOT": str(cache / "vllm"),
        "FLASHINFER_WORKSPACE_BASE": str(workspace),
        "FLASHINFER_AUTOTUNE_CACHE_DIR": str(cache / "flashinfer" / "autotune"),
    }
    return device, arch, environment


def main():
    args = sys.argv[1:]
    if args in (["--print-config"], ["--help"], ["-h"]):
        os.execv(SERVE, [SERVE, *args])

    import torch

    cache_root = Path(
        os.environ.get("TREE_DFLASH2_CACHE_ROOT", "/root/.cache/tensorfold")
    )
    try:
        if not cache_root.is_absolute():
            raise ValueError("TREE_DFLASH2_CACHE_ROOT must be an absolute path.")
        device, arch, environment = select_runtime(
            [
                torch.cuda.get_device_capability(index)
                for index in range(torch.cuda.device_count())
            ],
            cache_root,
        )
    except (RuntimeError, ValueError) as error:
        raise SystemExit(f"Tree-DFlash2 GPU selection failed: {error}") from error

    report = {
        "gpu": device,
        "arch": arch,
        "profile": os.environ.get("TREE_DFLASH2_PROFILE") or "gb10-auto",
        "environment": environment,
    }
    if args == ["--print-gpu-config"]:
        print(json.dumps(report, sort_keys=True))
        return

    print(f"TREE_DFLASH2_GPU {json.dumps(report, sort_keys=True)}", file=sys.stderr)
    os.environ.update(environment)
    os.execv(SERVE, [SERVE, *args])


if __name__ == "__main__":
    main()
