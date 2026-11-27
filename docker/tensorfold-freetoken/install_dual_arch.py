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
        b'            raise ValueError("The TensorFold tree mode currently targets NVIDIA GB10.")',
        b"if torch.cuda.get_device_capability(device) not in ((11, 0), (12, 1)):\n"
        b'            raise ValueError("TensorFold tree mode requires NVIDIA Thor or GB10.")',
    )
    boot_source = replace_once(
        BOOT.read_bytes(),
        b"assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 1)",
        b"assert torch.cuda.is_available() and torch.cuda.get_device_capability() "
        b"in ((11, 0), (12, 1))",
    )
    attention_path, attention_source = read_verified(ATTENTION)
    if hashlib.sha256(attention_source).hexdigest() != ATTENTION_BEFORE:
        raise ValueError("Unexpected source for Thor FP8 prefill")
    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp) / attention_path.name
        subprocess.run(
            [
                "patch", "--batch", "--forward", "--fuzz=0",
                "--output", str(result), str(attention_path), str(prefill_patch),
            ],
            check=True,
        )
        attention_source = result.read_bytes()
    if hashlib.sha256(attention_source).hexdigest() != ATTENTION_AFTER:
        raise ValueError("Thor FP8 prefill differs from the validated source")

    for path, source in (
        (BOOT, boot_source),
        (round_path, round_source),
        (attention_path, attention_source),
    ):
        compile(source, str(path), "exec")
        path.write_bytes(source)
        for compiled in path.parent.glob(f"__pycache__/{path.stem}.*.pyc"):
            compiled.unlink()

    for relative, source in ((ROUND, round_source), (ATTENTION, attention_source)):
        manifest[relative]["after"] = blob(source)
        release["runtime_overrides"][relative] = hashlib.sha256(source).hexdigest()
    release["cuda_capabilities"] = ["11.0", "12.1"]
    MANIFEST.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    LOCK.write_text(json.dumps(release, indent=2) + "\n", encoding="utf-8")
    print("DUAL_ARCH_OVERLAY_OK sm110 sm121")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
