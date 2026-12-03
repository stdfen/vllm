"""Extend the pinned A1 runtime overlay to GB10 and Thor."""

import hashlib
import importlib.util
import json
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

OVERLAY = Path("/opt/tree-overlay")
BOOT = OVERLAY / "boot.py"
MANIFEST = OVERLAY / "overlay-manifest.json"
LOCK = Path("/opt/tree-dflash2/release-lock.json")
ROUND = "vllm/v1/worker/gpu/spec_decode/dflash2/tensorfold_round.py"
ATTENTION = "vllm/v1/attention/ops/triton_unified_attention.py"
ATTENTION_BEFORE = "9202e5ba1be4243bc9310c7af415153738e44baa98cef4cff3e4c39425085be1"
ATTENTION_AFTER = "7c2b0ced3f572ad3a55d42893e3a136d874f46fe5f2ed9f0e2ee47662c9ab3d8"
TARGET = "vllm/v1/worker/gpu/spec_decode/dflash2/tensorfold_target.py"
TARGET_BEFORE = "ab06a4747f020d3b65176e469a7b83370b56c21fec3e5602cbbc55c8d8d5ee7b"
TARGET_AFTER = "ecfd474118b4e4e5c1e531e174f1321104e2634b0bb2adcff0ef846e052f3123"


def patch_source(path, source, patch, before, after):
    if hashlib.sha256(source).hexdigest() != before:
        raise ValueError(f"Unexpected source for {patch.name}")
    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp) / path.name
        subprocess.run(
            [
                "patch",
                "--batch",
                "--forward",
                "--fuzz=0",
                "--output",
                str(result),
                str(path),
                str(patch),
            ],
            check=True,
        )
        source = result.read_bytes()
    if hashlib.sha256(source).hexdigest() != after:
        raise ValueError(f"Patched {patch.name} source differs from the locked result")
    return source


def replace_once(data, before, after):
    if data.count(before) != 1:
        raise ValueError(f"Expected one match for {before!r}")
    return data.replace(before, after, 1)


def main(prefill_patch):
    blob = runpy.run_path(str(BOOT))["blob"]
    package = Path(importlib.util.find_spec("vllm").submodule_search_locations[0])
    entries = json.loads(MANIFEST.read_bytes())
    release = json.loads(LOCK.read_bytes())
    manifest = {entry["path"]: entry for entry in entries}

    def read_verified(relative):
        path = package.joinpath(*Path(relative).parts[1:])
        data = path.read_bytes()
        if blob(data) != manifest[relative]["after"]:
            raise ValueError(f"Unexpected A1 source for {relative}")
        return path, data

    round_path, round_source = read_verified(ROUND)
    round_source = replace_once(
        round_source,
        b"if torch.cuda.get_device_capability(device) != (12, 1):\n"
        b'            raise ValueError("The TensorFold tree mode currently targets '
        b'NVIDIA GB10.")',
        b"if torch.cuda.get_device_capability(device) not in ((11, 0), (12, 1)):\n"
        b'            raise ValueError("TensorFold tree mode requires NVIDIA Thor or '
        b'GB10.")',
    )
    boot_source = replace_once(
        BOOT.read_bytes(),
        b"assert torch.cuda.is_available() and torch.cuda.get_device_capability() "
        b"== (12, 1)",
        b"assert torch.cuda.is_available() and torch.cuda.get_device_capability() "
        b"in ((11, 0), (12, 1))",
    )
    attention_path, attention_source = read_verified(ATTENTION)
    attention_source = patch_source(
        attention_path,
        attention_source,
        prefill_patch,
        ATTENTION_BEFORE,
        ATTENTION_AFTER,
    )
    w4a4_patch = prefill_patch.with_name("thor-w4a4-tree-verify.patch")
    target_path, target_source = read_verified(TARGET)
    target_source = patch_source(
        target_path, target_source, w4a4_patch, TARGET_BEFORE, TARGET_AFTER
    )
    release["thor_w4a4_patch_sha256"] = hashlib.sha256(
        w4a4_patch.read_bytes()
    ).hexdigest()

    for path, source in (
        (BOOT, boot_source),
        (round_path, round_source),
        (attention_path, attention_source),
        (target_path, target_source),
    ):
        compile(source, str(path), "exec")
        path.write_bytes(source)
        for compiled in path.parent.glob(f"__pycache__/{path.stem}.*.pyc"):
            compiled.unlink()

    for relative, source in (
        (ROUND, round_source),
        (ATTENTION, attention_source),
        (TARGET, target_source),
    ):
        manifest[relative]["after"] = blob(source)
        release["runtime_overrides"][relative] = hashlib.sha256(source).hexdigest()
    release["cuda_capabilities"] = ["11.0", "12.1"]
    MANIFEST.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    LOCK.write_text(json.dumps(release, indent=2) + "\n", encoding="utf-8")
    print("DUAL_ARCH_OVERLAY_OK sm110 sm121")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
