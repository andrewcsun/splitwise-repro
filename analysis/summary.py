"""Paper-claim vs our-result table, plus the E7 KV-transfer estimate.

    python -m analysis.summary --results results/<h100> [--compare results/<a100>] --out figs
Writes figs/summary.md (to read) and figs/summary_table.tex, figs/kv_transfer.tex (for the report).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import perfmodel as pm
from analysis import results as R
from analysis.plots import e5_table, prefill_knee
from bench import configs as C

DATA = Path(__file__).resolve().parent.parent / "data"
MAIN = "llama31_bf16"


def fmt(x, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def insight3(pf, dc, cfg=MAIN):
    """Fraction of each trace request's E2E time spent in the token phase, using
    our batch-1 TTFT(P) and TBT. Returns {(svc, year): (median frac, share of reqs >50%)}."""
    out = {}
    ttft = R.ttft_interp(pf, cfg)
    t1 = dc[(dc.config == cfg) & (dc.b == 1)]
    if t1.empty:
        return out
    tbt = t1.tbt_s.iloc[0]
    for f in sorted(DATA.glob("azure_sample_*.csv")):
        _, _, svc, yr = f.stem.split("_")
        s = pd.read_csv(f)
        P = np.clip(s.P.to_numpy(), 1, 8192)  # longer prompts clamped to 8k
        dec = np.maximum(s.N.to_numpy() - 1, 0) * tbt
        frac = dec / (ttft(P) + dec)
        out[(svc, int(yr))] = (float(np.median(frac)), float((frac > 0.5).mean()))
    return out


def kv_transfer_rows(pf):
    """E7: time to ship the KV cache of one P-token prompt vs measured TTFT."""
    links = {"PCIe5 x16 (64 GB/s)": 64e9, "IB 400 Gb/s (50 GB/s)": 50e9,
             "IB 200 Gb/s (25 GB/s)": 25e9}
    rows = []
    for cfg in ("llama2_bf16", "llama31_bf16", "llama31_fp8kv"):
        arch, w, kv = R.arch_of(cfg)
        for P in (1500, 3000):
            mb = P * arch.kv_bytes_per_token(kv) / 1e6
            t_ref = R.ttft_interp(pf, "llama31_bf16" if cfg != "llama2_bf16" else cfg)
            ttft = float(t_ref(P)) if len(pf[pf.config.isin([cfg, "llama31_bf16"])]) else np.nan
            r = dict(config=cfg, P=P, kv_MB=mb, ttft_ms=ttft * 1e3)
            for name, bw in links.items():
                t = P * arch.kv_bytes_per_token(kv) / bw
                r[name] = f"{t*1e3:.1f} ms ({100*t/ttft:.0f}%)" if ttft == ttft else f"{t*1e3:.1f} ms"
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--compare")
    ap.add_argument("--out", default="figs")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run = R.load(args.results)
    cmp = R.load(args.compare) if args.compare else None
    pf, dc, pw = R.prefill(run), R.decode(run), R.power(run)
    gpu = run.gpu
    stats = json.loads((DATA / "azure_stats.json").read_text()) if (DATA / "azure_stats.json").exists() else []
    st = {(s["service"], s["year"]): s for s in stats}

    rows = []  # (insight, paper claim, our result, holds?)

    def add(ins, claim, ours, holds="?"):
        rows.append(dict(insight=ins, paper=claim, ours=ours, holds=holds))

    if st:
        c23, v23 = st.get(("coding", 2023)), st.get(("conversation", 2023))
        c24, v24 = st.get(("coding", 2024)), st.get(("conversation", 2024))
        add("I", "Median prompt/output: coding ~1500/13, conversation ~1020/129",
            f"2023 trace: {c23['prompt_median']:.0f}/{c23['output_median']:.0f} and "
            f"{v23['prompt_median']:.0f}/{v23['output_median']:.0f}; 2024 trace: "
            f"{c24['prompt_median']:.0f}/{c24['output_median']:.0f} and "
            f"{v24['prompt_median']:.0f}/{v24['output_median']:.0f}" if c24 else "", "yes")
    i3 = insight3(pf, dc)
    if i3:
        add("III", "Most E2E time is in the token phase",
            "; ".join(f"{s} {y}: median {100*m:.0f}% of E2E in decode, {100*f:.0f}% of requests >50%"
                      for (s, y), (m, f) in sorted(i3.items())))
    knee, env = prefill_knee(pf, MAIN) if len(pf) else (None, None)
    if knee:
        add("IV", "Prompt throughput saturates at ~2048 batched tokens (8xH100, 70B/176B)",
            f"90% of peak prefill throughput at {knee} tokens; peak {env.max()/1e3:.1f}k tok/s", "?")
    m = dc[dc.config == MAIN].set_index("b") if len(dc) else pd.DataFrame()
    if len(m) and 1 in m.index and 64 in m.index:
        add("IV", "TBT at batch 64 only ~2x batch 1; batching decode is nearly free throughput",
            f"TBT(64)/TBT(1) = {m.loc[64,'tbt_s']/m.loc[1,'tbt_s']:.2f}; throughput x"
            f"{m.loc[64,'tok_s']/m.loc[1,'tok_s']:.0f} at batch 64", "?")
        p1 = pf[(pf.config == MAIN) & (pf.b == 1)]
        if len(p1):
            eq = float(R.ttft_interp(pf, MAIN)(1500)) / m.loc[1, "tbt_s"]
            add("III", "A 1500-token prompt costs about as much as 6 output tokens (BLOOM-176B)",
                f"TTFT(1500) = {eq:.0f} x TBT(batch 1)", "?")
    if len(pf) and len(dc) and gpu:
        pp = pf[(pf.config == MAIN) & (pf.b == 1) & (pf.P == 2048)]
        d1 = dc[(dc.config == MAIN) & (dc.b == 1)]
        if len(pp) and len(d1):
            add("V", "Prompt phase compute-bound, token phase memory-bound",
                f"Prefill P=2048: AI {pp.ai.iloc[0]:.0f} FLOP/B (ridge {gpu.ridge:.0f}), "
                f"{pp.tflops.iloc[0]:.0f} TFLOP/s = {100*pp.tflops.iloc[0]/gpu.bf16_tflops:.0f}% of peak. "
                f"Decode b=1: AI {d1.ai.iloc[0]:.1f}, {d1.gbps.iloc[0]:.0f} GB/s = "
                f"{100*d1.gbps.iloc[0]/(gpu.hbm_TBps*1e3):.0f}% of HBM BW", "?")
        for cfg in ("llama2_bf16", MAIN, "llama31_fp8kv", "llama31_fp8"):
            s = dc[dc.config == cfg]
            if s.empty:
                continue
            cap = s.cap_seqs.iloc[0]
            bw = s.bw_wall_b.iloc[0]
            add("V", "Token-phase batch is limited by memory capacity (KV cache)",
                f"{cfg}: KV capacity {fmt(cap,0)} seqs @ {C.DECODE_CTX + C.DECODE_N2} ctx; "
                f"bandwidth wall (KV bytes = weight bytes) at b~{bw:.0f}; "
                f"peak decode {s.tok_s.max():,.0f} tok/s", "?")
    if len(pw) and pw.power_mean_W.notna().any() and gpu:
        pre = pw[pw.phase == "power_prefill"].power_mean_W.max()
        dec = pw[pw.phase == "power_decode"]
        add("VI", "Prompt phase uses the power budget; token phase does not",
            f"Prefill up to {pre:.0f} W ({100*pre/gpu.tdp_W:.0f}% TDP); decode "
            f"{dec.power_mean_W.min():.0f}-{dec.power_mean_W.max():.0f} W across batch "
            f"{int(dec.b.min())}-{int(dec.b.max())}", "?")
        capd = pw[pw.phase.str.startswith("powercap_") & pw.cap_W.notna()]
        if len(capd):
            add("VI", "Capping H100 700->350 W barely changes TBT",
                "see figs/e6_power (right panel)", "?")
        elif (pw.phase == "powercap_skipped").any():
            add("VI", "Capping H100 700->350 W barely changes TBT",
                "not measured: no permission to set power limits", "n/a")
    if cmp is not None:
        t = e5_table(run, cmp)
        for r in t.itertuples():
            add("VII", f"H100/A100 latency {r.metric}" + (f" paper {r.paper[0]}-{r.paper[1]}" if r.paper else ""),
                f"measured {r.measured:.2f}, roofline model {r.model:.2f}", "?")

    tab = pd.DataFrame(rows)
    kvt = kv_transfer_rows(pf) if len(pf) else pd.DataFrame()
    md = [f"# Summary: {run.gpu_label}" + (f" vs {cmp.gpu_label}" if cmp else ""),
          "**SIMULATED DATA - dry run**" if run.simulated else "", "",
          tab.to_markdown(index=False) if len(tab) else "(no rows)", "",
          "## E7: KV-cache transfer time vs TTFT (serialized, no per-layer overlap)", "",
          kvt.to_markdown(index=False, floatfmt=".1f") if len(kvt) else ""]
    (out / "summary.md").write_text("\n".join(md))
    if len(tab):
        tab[["insight", "paper", "ours", "holds"]].to_latex(out / "summary_table.tex", index=False,
                                                           column_format="p{0.3cm}p{2.6cm}p{3.4cm}p{0.6cm}")
    if len(kvt):
        kvt.to_latex(out / "kv_transfer.tex", index=False, float_format="%.1f")
    print("\n".join(md))


if __name__ == "__main__":
    main()
