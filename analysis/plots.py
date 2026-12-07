"""All report figures.

    python -m analysis.plots --results results/<h100-tag> [--compare results/<a100-tag>] --out figs

Writes figs/e*.pdf (for LaTeX) and figs/e*.png (for previewing). Figures made
from --dry-run data carry a SIMULATED watermark.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis import perfmodel as pm  # noqa: E402
from analysis import results as R  # noqa: E402
from bench import configs as C  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"

# ---- style: one column = 3.33 in, full width = 7 in --------------------------
COL, FULL, H = 3.33, 7.0, 2.1
INK, INK2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
# Categorical slots, fixed order (blue, orange, aqua, yellow, magenta, green, violet)
S1, S2, S3, S4, S5, S6, S7 = ("#257de0", "#f47230", "#00b894", "#f2a600",
                              "#ee7fac", "#008a17", "#6a4ce2")
CFG = {  # entity -> (label, color, marker); colour follows the config everywhere
    "llama31_bf16": ("Llama-3.1-8B GQA bf16", S1, "o"),
    "llama2_bf16": ("Llama-2-7B MHA bf16", S2, "s"),
    "llama31_fp8kv": ("Llama-3.1-8B GQA, FP8 KV", S3, "^"),
    "llama31_fp8": ("Llama-3.1-8B GQA, FP8 W+KV", S4, "D"),
    "smoke": ("Qwen2.5-0.5B (smoke)", S7, "v"),
}
PHASE = {"prefill": S1, "decode": S2}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.4, "lines.markersize": 4, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150,
})


def _save(fig, out, name, simulated=False):
    if simulated:
        fig.text(0.5, 0.5, "SIMULATED (dry run) - not measured", ha="center", va="center",
                 fontsize=16, color="#ec4647", alpha=0.35, rotation=20, zorder=100)
    fig.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


def _log2x(ax):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{int(v)}" if v < 1024 else f"{int(v)//1024}k"))


def _configs(df):
    present = set(df.config) if len(df) else set()
    out = [c for c in CFG if c in present and c != "smoke"]
    return out or [c for c in CFG if c in present]


# ---- E0 ---------------------------------------------------------------------
def fig_e0(out):
    p = DATA / "azure_cdf.csv"
    if not p.exists():
        print("E0: run `python -m analysis.traces` first")
        return
    cdf = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.7), sharey=True)
    colors = {"coding": S1, "conversation": S2}
    for ax, col, title in zip(axes, ["prompt", "output"], ["Prompt tokens", "Output tokens"]):
        for (svc, yr), g in cdf.groupby(["service", "year"]):
            ax.plot(np.maximum(g[col], 1), g.q, color=colors[svc], ls="-" if yr == 2023 else "--",
                    label=f"{svc.capitalize()} {yr}")
        ax.set_xscale("log")
        ax.set_xlabel(title)
    axes[0].set_ylabel("CDF")
    axes[0].legend(loc="upper left", handlelength=1.8, fontsize=5.5)
    _save(fig, out, "e0_token_cdf")


# ---- E1 ---------------------------------------------------------------------
def fig_e1(run, cmp, out):
    pf, dc = R.prefill(run), R.decode(run)
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL, 3.7))
    for cfg in _configs(pf):
        lab, col, mk = CFG[cfg]
        s = pf[(pf.config == cfg) & (pf.b == 1)].sort_values("P")
        a.plot(s.P, s.time_s * 1e3, marker=mk, color=col, label=lab)
    if cmp is not None:
        pc = R.prefill(cmp)
        s = pc[(pc.config == "llama31_bf16") & (pc.b == 1)].sort_values("P")
        if len(s):
            a.plot(s.P, s.time_s * 1e3, marker="o", color=S1, ls="--", mfc="white",
                   label=f"{cmp.gpu_label.split()[0]}: Llama-3.1 bf16")
    s = pf[(pf.config == "llama31_bf16") & (pf.b == 1)].sort_values("P")
    if len(s):
        ref = s[s.P == 2048].time_s.iloc[0] * 1e3 if (s.P == 2048).any() else s.time_s.iloc[-1] * 1e3
        xs = np.array([s.P.min(), s.P.max()])
        a.plot(xs, ref * xs / 2048, color=REF, ls=":", lw=1, label="linear in P")
    _log2x(a)
    a.set_yscale("log")
    a.set_xlabel("Prompt length P (tokens), batch 1")
    a.set_ylabel("TTFT (ms)")
    a.set_title("(a) Prompt phase: TTFT vs. prompt length", loc="left")
    a.legend(loc="upper left", fontsize=6)

    for cfg in _configs(dc):
        lab, col, mk = CFG[cfg]
        s = dc[dc.config == cfg].sort_values("b")
        ok = s[~s.over_capacity]
        b.plot(ok.b, ok.tbt_s * 1e3, marker=mk, color=col, label=lab)
        over = s[s.over_capacity]
        if len(over):
            b.plot(pd.concat([ok.tail(1), over]).b, pd.concat([ok.tail(1), over]).tbt_s * 1e3,
                   marker=mk, color=col, ls=":", mfc="white")
    m = dc[dc.config == "llama31_bf16"].set_index("b")
    if 1 in m.index and 64 in m.index:
        r = m.loc[64, "tbt_s"] / m.loc[1, "tbt_s"]
        b.text(0.02, 0.84, f"Llama-3.1 bf16: TBT(64) / TBT(1) = {r:.2f}", transform=b.transAxes,
               va="top", fontsize=6, color=INK2)
    _log2x(b)
    b.set_xlabel(f"Batch size (context {C.DECODE_CTX})")
    b.set_ylabel("TBT (ms)")
    b.set_title("(b) Token phase: TBT vs. batch size", loc="left")
    b.text(0.02, 0.97, "hollow/dotted: beyond KV capacity", transform=b.transAxes, va="top",
           fontsize=6, color=INK2)
    _save(fig, out, "e1_latency", run.simulated)


# ---- E2 ---------------------------------------------------------------------
def prefill_knee(pf, cfg, frac=0.9):
    s = pf[pf.config == cfg].groupby("tokens").tok_s.max().sort_index()
    if s.empty:
        return None, None
    return int(s[s >= frac * s.max()].index[0]), s


def fig_e2(run, out):
    pf, dc = R.prefill(run), R.decode(run)
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL, 3.7))
    for cfg in _configs(pf):
        lab, col, mk = CFG[cfg]
        knee, env = prefill_knee(pf, cfg)
        a.plot(env.index, env.values / 1e3, marker=mk, color=col, label=lab)
        if cfg == "llama31_bf16":
            pts = pf[pf.config == cfg]
            a.scatter(pts.tokens, pts.tok_s / 1e3, s=6, color=col, alpha=0.35, lw=0)
            a.axvline(knee, color=col, ls=":", lw=1)
            a.annotate(f"90% of peak\nat {knee} tok", (knee, 0.97), xycoords=("data", "axes fraction"),
                       xytext=(-3, 0), textcoords="offset points", fontsize=6, color=INK2,
                       ha="right", va="top")
    _log2x(a)
    a.set_xlabel("Batched prompt tokens per step (b x P)")
    a.set_ylabel("Prefill throughput (k tok/s)")
    a.set_title("(a) Prompt phase: throughput vs. batched tokens", loc="left")
    a.legend(loc="lower right", fontsize=6)

    for cfg in _configs(dc):
        lab, col, mk = CFG[cfg]
        s = dc[dc.config == cfg].sort_values("b")
        b.plot(s.b, s.tok_s / 1e3, marker=mk, color=col, label=lab)
        cap = s.cap_seqs.dropna()
        if len(cap):
            b.axvline(cap.iloc[0], color=col, ls=":", lw=1)
    _log2x(b)
    b.set_xlabel(f"Batch size (context {C.DECODE_CTX})")
    b.set_ylabel("Decode throughput (k tok/s)")
    b.set_title("(b) Token phase: throughput vs. batch size", loc="left")
    b.legend(loc="center left", fontsize=6)
    b.text(0.02, 0.97, "dotted: KV-cache capacity", transform=b.transAxes, va="top",
           fontsize=6, color=INK2)
    _save(fig, out, "e2_throughput", run.simulated)


# ---- E3 ---------------------------------------------------------------------
def fig_e3(run, out):
    dc = R.decode(run)
    gpu = run.gpu
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL, 4.0))
    ctxs = np.geomspace(256, 32768, 60)
    for cfg in [c for c in CFG if c in run.meta or c in set(dc.config)]:
        if cfg == "smoke":
            continue
        lab, col, mk = CFG[cfg]
        arch, w, kv = R.arch_of(cfg)
        if gpu:
            a.plot(ctxs, pm.capacity_batch(arch, ctxs, gpu.mem_GB, w, kv), color=col, label=lab)
        a.plot(ctxs, pm.bandwidth_wall_batch(arch, ctxs, w, kv), color=col, ls="--", lw=1)
        if cfg in run.kv_tokens:
            c0 = C.DECODE_CTX + C.DECODE_N2
            a.plot([c0], [run.kv_tokens[cfg] / c0], marker=mk, color=col, ms=6, mec="white", mew=0.8)
    a.set_xscale("log", base=2)
    a.set_yscale("log", base=2)
    a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v)//1024}k" if v >= 1024 else f"{int(v)}"))
    a.set_xlabel("Context length (tokens)")
    a.set_ylabel("Max concurrent sequences")
    a.set_title("(a) Capacity (solid) vs bandwidth wall (dashed)", loc="left", fontsize=7)
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=6, bbox_to_anchor=(0.5, -0.07))

    for cfg in _configs(dc):
        lab, col, mk = CFG[cfg]
        s = dc[dc.config == cfg].sort_values("b")
        ok = s[~s.over_capacity]
        b.plot(ok.b, ok.tbt_norm, marker=mk, color=col, label=lab)
        b.plot(ok.b, ok.bytes_ratio, color=col, ls="--", lw=1)
    b.axhline(2, color=REF, lw=0.8, ls=":")
    _log2x(b)
    b.set_yscale("log", base=2)
    b.set_xlabel(f"Batch size (context {C.DECODE_CTX})")
    b.set_ylabel("TBT / TBT(batch 1)")
    b.set_title("(b) TBT growth: measured (solid), bytes model (dashed)", loc="left", fontsize=7)
    _save(fig, out, "e3_kv_capacity", run.simulated)


# ---- E4 ---------------------------------------------------------------------
def _roofline_panel(ax, run):
    gpu = run.gpu
    pf, dc = R.prefill(run), R.decode(run)
    x = np.geomspace(0.5, 3e4, 200)
    ax.plot(x, np.minimum(gpu.bf16_tflops, x * gpu.hbm_TBps), color=INK, lw=1.2)
    ax.annotate(f"bf16 {gpu.bf16_tflops:.0f} TFLOP/s", (gpu.ridge * 1.15, gpu.bf16_tflops * 1.08), ha="left",
                va="bottom", fontsize=6.5, color=INK2)
    if gpu.fp8_tflops:
        ax.plot(x, np.minimum(gpu.fp8_tflops, x * gpu.hbm_TBps), color=INK, lw=0.8, ls="--")
        ax.annotate("fp8", (gpu.ridge * 2.3, gpu.fp8_tflops * 1.08), ha="left", va="bottom", fontsize=6.5, color=INK2)
    ax.axvline(gpu.ridge, color=REF, ls=":", lw=0.8)
    ax.annotate(f"ridge {gpu.ridge:.0f}", (gpu.ridge, 0.6), rotation=90, fontsize=6, color=INK2,
                ha="right", va="bottom")
    ax.annotate(f"HBM {gpu.hbm_TBps:.2f} TB/s", (0.6, 40), fontsize=6.5,
                color=INK2, va="bottom")
    for cfg in _configs(pf):
        mk = CFG[cfg][2]
        s = pf[pf.config == cfg]
        if cfg != "llama31_bf16":
            s = s[s.b == 1]
        ax.scatter(s.ai, s.tflops, marker=mk, s=14, color=PHASE["prefill"], edgecolor="white",
                   lw=0.4, zorder=3)
    for cfg in _configs(dc):
        mk = CFG[cfg][2]
        s = dc[(dc.config == cfg) & (~dc.over_capacity)]
        ax.scatter(s.ai, s.tflops, marker=mk, s=14, color=PHASE["decode"], edgecolor="white",
                   lw=0.4, zorder=3)
    main = dc[(dc.config == "llama31_bf16") & (~dc.over_capacity)]
    for bb in (1, int(main.b.max()) if len(main) else None):
        r = main[main.b == bb]
        if len(r):
            ax.annotate(f"b={bb}", (r.ai.iloc[0], r.tflops.iloc[0]), xytext=(3, -8),
                        textcoords="offset points", fontsize=6, color=INK2)
    p1 = pf[(pf.config == "llama31_bf16") & (pf.b == 1)]
    for P in (128, 8192):
        r = p1[p1.P == P]
        if len(r):
            ax.annotate(f"P={P}", (r.ai.iloc[0], r.tflops.iloc[0]),
                        xytext=(-6, 6) if P == 128 else (0, -11), ha="right" if P == 128 else "center",
                        textcoords="offset points", fontsize=6, color=INK2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.5, 3e4)
    ax.set_ylim(0.5, 4000)
    ax.set_xlabel("Arithmetic intensity (FLOP/byte)")
    ax.set_title(gpu.name, loc="left")


def fig_e4(run, cmp, out):
    runs = [r for r in (run, cmp) if r is not None and r.gpu is not None]
    fig, axes = plt.subplots(1, len(runs), figsize=(COL if len(runs) == 1 else 5.6, 2.4),
                             squeeze=False)
    for ax, r in zip(axes[0], runs):
        _roofline_panel(ax, r)
    axes[0][0].set_ylabel("Achieved TFLOP/s")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls="", marker="o", color=PHASE["prefill"], label="prefill"),
          Line2D([], [], ls="", marker="o", color=PHASE["decode"], label="decode")]
    present = _configs(pd.DataFrame({"config": [*R.prefill(run).config, *R.decode(run).config]}))
    hs += [Line2D([], [], ls="", marker=CFG[c][2], color=INK2, mfc="none", label=CFG[c][0])
           for c in present]
    fig.legend(handles=hs, loc="lower center", ncol=min(len(hs), 4), fontsize=6,
               bbox_to_anchor=(0.5, -0.1))
    _save(fig, out, "e4_roofline", run.simulated)


# ---- E5 ---------------------------------------------------------------------
PAPER_T4 = {"TTFT": (0.51, 0.54), "TBT": (0.70, 0.70), "E2E": (0.58, 0.68)}


def e5_table(run_h, run_a, cfg="llama31_bf16"):
    """Rows: metric, measured H100/A100 latency ratio, roofline-predicted ratio, paper."""
    gh, ga = run_h.gpu, run_a.gpu
    arch, w, kv = R.arch_of(cfg)
    ph, pa = R.prefill(run_h), R.prefill(run_a)
    dh, da = R.decode(run_h), R.decode(run_a)
    rows = []

    def pred(F, B):
        return max(F / gh.peak_flops(), B / (gh.hbm_TBps * 1e12)) / \
            max(F / ga.peak_flops(), B / (ga.hbm_TBps * 1e12))

    for b, P in [(1, 1024), (1, 2048), (8, 2048)]:
        h = ph[(ph.config == cfg) & (ph.b == b) & (ph.P == P)].time_s
        a = pa[(pa.config == cfg) & (pa.b == b) & (pa.P == P)].time_s
        if len(h) and len(a):
            rows.append(dict(metric=f"TTFT b={b} P={P}", measured=h.iloc[0] / a.iloc[0],
                             model=pred(pm.prefill_flops(arch, b, P), pm.prefill_bytes(arch, b, P, w, kv)),
                             paper=PAPER_T4["TTFT"] if b == 1 else None))
    for b in (1, 16, 64):
        h = dh[(dh.config == cfg) & (dh.b == b)]
        a = da[(da.config == cfg) & (da.b == b)]
        if len(h) and len(a):
            ctx = h.ctx_avg.iloc[0]
            rows.append(dict(metric=f"TBT b={b}", measured=h.tbt_s.iloc[0] / a.tbt_s.iloc[0],
                             model=pred(pm.decode_flops(arch, b, ctx), pm.decode_bytes(arch, b, ctx, w, kv)),
                             paper=PAPER_T4["TBT"] if b == 1 else None))
    h = dh[(dh.config == cfg) & (dh.b == 1)]
    a = da[(da.config == cfg) & (da.b == 1)]
    if len(h) and len(a):
        n2 = int(h.N2.iloc[0])
        Fp, Bp = pm.prefill_flops(arch, 1, C.DECODE_CTX), pm.prefill_bytes(arch, 1, C.DECODE_CTX, w, kv)
        ctx = C.DECODE_CTX + n2 / 2
        Fd, Bd = pm.decode_flops(arch, 1, ctx), pm.decode_bytes(arch, 1, ctx, w, kv)

        def roof(g, F, B):
            return max(F / g.peak_flops(), B / (g.hbm_TBps * 1e12))
        th = roof(gh, Fp, Bp) + (n2 - 1) * roof(gh, Fd, Bd)
        ta = roof(ga, Fp, Bp) + (n2 - 1) * roof(ga, Fd, Bd)
        rows.append(dict(metric=f"E2E b=1 P={C.DECODE_CTX} N={n2}",
                         measured=h.T_N2.iloc[0] / a.T_N2.iloc[0], model=th / ta, paper=PAPER_T4["E2E"]))
    return pd.DataFrame(rows)


def fig_e5(run_h, run_a, out):
    t = e5_table(run_h, run_a)
    if t.empty:
        print("E5: no overlapping points")
        return t
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    x = np.arange(len(t))
    w = 0.27
    pv = [np.mean(p) if p else np.nan for p in t.paper]
    perr = [(p[1] - p[0]) / 2 if p else 0 for p in t.paper]
    ax.bar(x - w, pv, w, color=REF, label="Paper (Llama2-70B, 8 GPUs)", yerr=perr,
           error_kw=dict(lw=0.8, capsize=2, ecolor=INK2))
    ax.bar(x, t.measured, w, color=S1, label="Ours, measured")
    ax.bar(x + w, t.model, w, color=S2, label="Ours, roofline model")
    cr = run_a.gpu.bf16_tflops / run_h.gpu.bf16_tflops
    br = run_a.gpu.hbm_TBps / run_h.gpu.hbm_TBps
    ax.axhline(cr, color=INK2, ls=":", lw=0.8)
    ax.axhline(br, color=INK2, ls="--", lw=0.8)
    ax.text(len(t) - 0.4, cr, "1/compute\nratio", fontsize=6, color=INK2, ha="left", va="center")
    ax.text(len(t) - 0.4, br, "1/bandwidth\nratio", fontsize=6, color=INK2, ha="left", va="center")
    def short(m):
        m = m.replace("P=1024", "P=1k").replace("P=2048", "P=2k")
        if m.startswith("E2E"):
            return "E2E\nb=1"
        return m.replace(" ", "\n")
    ax.set_xticks(x, [short(m) for m in t.metric], fontsize=6)
    ax.set_ylabel(f"Latency {run_h.gpu.name.split()[0]} / {run_a.gpu.name.split()[0]}")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left", fontsize=6)
    _save(fig, out, "e5_a100_vs_h100", run_h.simulated or run_a.simulated)
    return t


# ---- E6 ---------------------------------------------------------------------
def fig_e6(run, out):
    pw = R.power(run)
    if pw.empty or pw.power_mean_W.isna().all():
        print("E6: no power samples (dry run or NVML unavailable)")
        return
    capd = pw[pw.phase.str.startswith("powercap_") & pw.cap_W.notna()]
    ncol = 2 if len(capd) else 1
    fig, axes = plt.subplots(1, ncol, figsize=(COL * (1.9 if ncol == 2 else 1), H), squeeze=False)
    a = axes[0][0]
    pre = pw[pw.phase == "power_prefill"].copy()
    pre["tok"] = pre.b * pre.P
    dec = pw[pw.phase == "power_decode"].copy()
    a.plot(pre.sort_values("tok").tok, pre.sort_values("tok").power_mean_W, marker="o",
           color=PHASE["prefill"], label="Prefill (x = b x P)")
    a.plot(dec.sort_values("b").b, dec.sort_values("b").power_mean_W, marker="s",
           color=PHASE["decode"], label="Decode (x = batch)")
    idle = pw[pw.phase == "power_idle"].power_mean_W
    if len(idle):
        a.axhline(idle.iloc[0], color=REF, ls=":", lw=0.8)
        a.text(1.1, idle.iloc[0], "idle", fontsize=6, color=INK2, va="bottom")
    if run.gpu:
        a.axhline(run.gpu.tdp_W, color=INK, lw=0.8)
        a.text(1.1, run.gpu.tdp_W, f"TDP {run.gpu.tdp_W:.0f} W", fontsize=6, color=INK2, va="bottom")
    _log2x(a)
    a.set_xlabel("Tokens processed per step")
    a.set_ylabel("Mean GPU power (W)")
    a.legend(loc="center right")
    if ncol == 2:
        bx = axes[0][1]
        d = capd.groupby(["phase", "b", "P", "N", "cap_W"], as_index=False).time_s.median()
        pre = d[d.phase == "powercap_prefill"]
        for (bb, P), g in pre.groupby(["b", "P"]):
            g = g.sort_values("cap_W")
            bx.plot(g.cap_W, g.time_s / g.time_s.iloc[-1], marker="o", color=PHASE["prefill"],
                    ls="-" if bb == 1 else "--", label=f"TTFT b={bb} P={P}")
        dd = d[d.phase == "powercap_decode"]
        for bb, g in dd.groupby("b"):
            piv = g.pivot_table(index="cap_W", columns="N", values="time_s")
            n1, n2 = sorted(piv.columns)[:2]
            tbt = (piv[n2] - piv[n1]) / (n2 - n1)
            bx.plot(tbt.index, tbt / tbt.iloc[-1], marker="s", color=PHASE["decode"],
                    ls="-" if bb == 1 else "--", label=f"TBT b={bb}")
        bx.set_xlabel("Power cap (W)")
        bx.set_ylabel("Latency / latency at max cap")
        bx.legend(loc="upper right")
    _save(fig, out, "e6_power", run.simulated)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", help="primary results dir (H100)")
    ap.add_argument("--compare", help="second GPU results dir (A100) for E5")
    ap.add_argument("--out", default="figs")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_e0(out)
    if not args.results:
        return
    run = R.load(args.results)
    cmp = R.load(args.compare) if args.compare else None
    fig_e1(run, cmp, out)
    fig_e2(run, out)
    fig_e3(run, out)
    fig_e4(run, cmp, out)
    fig_e6(run, out)
    if cmp is not None:
        t = fig_e5(run, cmp, out)
        t.to_csv(out / "e5_table.csv", index=False)
        print(t.to_string())


if __name__ == "__main__":
    main()
