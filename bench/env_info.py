"""Record software/hardware versions for the report (no hostnames or user info)."""
import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {e}"


def version(mod):
    try:
        m = __import__(mod)
        return getattr(m, "__version__", "?")
    except Exception as e:  # noqa: BLE001
        return f"not importable: {e.__class__.__name__}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    info = dict(
        python=sys.version.split()[0],
        platform=platform.platform(),
        vllm=version("vllm"),
        torch=version("torch"),
        transformers=version("transformers"),
        flashinfer=version("flashinfer"),
        pynvml=version("pynvml"),
    )
    try:
        import torch
        info["torch_cuda"] = torch.version.cuda
    except Exception:  # noqa: BLE001
        pass
    q = ("name,memory.total,power.limit,power.default_limit,power.max_limit,"
         "clocks.max.sm,clocks.max.mem,driver_version,compute_cap,pcie.link.gen.max,"
         "pcie.link.width.max")
    info["nvidia_smi"] = sh(["nvidia-smi", f"--query-gpu={q}", "--format=csv"])
    info["nvcc"] = sh(["nvcc", "--version"]).splitlines()[-1:] or ""
    (out / "env.json").write_text(json.dumps(info, indent=2))
    # Full device query, minus serial/UUID/bus identifiers
    full = sh(["nvidia-smi", "-q"])
    keep = [ln for ln in full.splitlines()
            if not any(k in ln for k in ("Serial Number", "GPU UUID", "Board Id", "Bus Id",
                                          "Minor Number", "GPU Part Number"))]
    (out / "nvidia_smi_q.txt").write_text("\n".join(keep) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
