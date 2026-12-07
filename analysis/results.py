"""Load a results/<tag>/ directory and reduce raw rows to per-point summaries."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import perfmodel as pm
from bench import configs as C

KV_RE = re.compile(r"KV cache size:\s*([\d,]+)\s*tokens")
BLOCKS_RE = re.compile(r"# (?:GPU|cuda) blocks:\s*(\d+)")


@dataclass
class Run:
    tag: str
    path: Path
    raw: pd.DataFrame
    meta: dict
    env: dict
    gpu: pm.GPU | None
    simulated: bool
    kv_tokens: dict = field(default_factory=dict)  # config -> KV capacity in tokens

    @property
    def gpu_label(self):
        return self.gpu.name if self.gpu else self.tag


def _kv_tokens_from_log(log: Path):
    if not log.exists():
        return None
    txt = log.read_text(errors="ignore")
    m = KV_RE.findall(txt)
    if m:
        return int(m[-1].replace(",", ""))
    m = BLOCKS_RE.findall(txt)
    if m:
        return int(m[-1]) * 16
    return None


def load(path) -> Run:
    path = Path(path)
    frames, meta = [], {}
    for csv in sorted(path.glob("*.csv")):
        frames.append(pd.read_csv(csv))
    for mj in path.glob("*.meta.json"):
        m = json.loads(mj.read_text())
        meta[m["config"]] = m
    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    env = json.loads((path / "env.json").read_text()) if (path / "env.json").exists() else {}
    names = [m.get("gpu", {}).get("name") for m in meta.values() if m.get("gpu")]
    gpu = pm.gpu_from_name(names[0]) if names else None
    sim = any(m.get("dry_run") for m in meta.values())
    run = Run(path.name, path, raw, meta, env, gpu, sim)
    for cfg, m in meta.items():
        kv = _kv_tokens_from_log(path / "logs" / f"{cfg}.log")
        if kv is None:
            kv = m.get("capacity_inprocess", {}).get("kv_cache_size_tokens")
        if kv is not None:
            run.kv_tokens[cfg] = int(kv)
    return run


def arch_of(cfg):
    c = C.CONFIGS[cfg]
    w, kv = pm.precision_bytes(c.get("quantization"), c["kv_cache_dtype"])
    return pm.ARCHS[c["arch"]], w, kv


def prefill(run: Run) -> pd.DataFrame:
    d = run.raw[run.raw.phase == "prefill"]
    if d.empty:
        return d
    g = d.groupby(["config", "b", "P"], as_index=False).time_s.median()
    g["tokens"] = g.b * g.P
    g["tok_s"] = g.tokens / g.time_s
    rows = []
    for r in g.itertuples():
        a, w, kv = arch_of(r.config)
        f, by = pm.prefill_flops(a, r.b, r.P), pm.prefill_bytes(a, r.b, r.P, w, kv)
        rows.append(dict(flops=f, bytes=by, ai=f / by, tflops=f / r.time_s / 1e12,
                         gbps=by / r.time_s / 1e9))
    return pd.concat([g, pd.DataFrame(rows, index=g.index)], axis=1)


def decode(run: Run) -> pd.DataFrame:
    d = run.raw[run.raw.phase == "decode"]
    if d.empty:
        return d
    parts = []
    for cfg, dd in d.groupby("config"):  # N1/N2 can differ per config (smoke)
        med = dd.groupby(["b", "ctx", "N"]).time_s.median().unstack("N")
        n1, n2 = sorted(med.columns)[:2]
        o = med.reset_index()
        o.insert(0, "config", cfg)
        o["N1"], o["N2"], o["T_N1"], o["T_N2"] = n1, n2, o[n1], o[n2]
        parts.append(o.drop(columns=[n1, n2]))
    out = pd.concat(parts, ignore_index=True)
    out.columns.name = None
    out = out.dropna(subset=["T_N1", "T_N2"])
    out["tbt_s"] = (out.T_N2 - out.T_N1) / (out.N2 - out.N1)
    out["tok_s"] = out.b / out.tbt_s
    rows = []
    for r in out.itertuples():
        a, w, kv = arch_of(r.config)
        ctx = r.ctx + (r.N1 + r.N2) / 2
        cap_tokens = run.kv_tokens.get(r.config)
        cap_seqs = cap_tokens / (r.ctx + r.N2) if cap_tokens else np.nan
        f, by = pm.decode_flops(a, r.b, ctx), pm.decode_bytes(a, r.b, ctx, w, kv)
        rows.append(dict(ctx_avg=ctx, cap_seqs=cap_seqs, over_capacity=r.b > cap_seqs,
                         flops=f, bytes=by, ai=f / by, tflops=f / r.tbt_s / 1e12,
                         gbps=by / r.tbt_s / 1e9,
                         bytes_ratio=by / pm.decode_bytes(a, 1, ctx, w, kv),
                         bw_wall_b=pm.bandwidth_wall_batch(a, ctx, w, kv)))
    out = pd.concat([out, pd.DataFrame(rows, index=out.index)], axis=1)
    base = out[out.b == 1].set_index("config").tbt_s
    out["tbt_norm"] = out.tbt_s / out.config.map(base)
    return out


def power(run: Run) -> pd.DataFrame:
    return run.raw[run.raw.phase.astype(str).str.startswith("power")].copy()


def ttft_interp(pf: pd.DataFrame, config: str):
    """TTFT(P) at batch 1, linearly interpolated in P (clamped to measured range)."""
    s = pf[(pf.config == config) & (pf.b == 1)].sort_values("P")
    if s.empty:
        return lambda P: np.full_like(np.asarray(P, dtype=float), np.nan)
    hi = s.P.max()
    return lambda P: np.where(np.asarray(P) <= hi, np.interp(P, s.P, s.time_s), np.nan)
