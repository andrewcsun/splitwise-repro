"""Generate the report appendix tables straight from the raw results.

    python -m analysis.appendix_tables --h100 results/<h100> --a100 results/<a100> --out figs
Writes figs/appendix_configs.tex, figs/appendix_ttft.tex, figs/appendix_tbt.tex and prints
run-to-run variability statistics used in the appendix text.
"""
import argparse
from pathlib import Path

import numpy as np

from analysis import perfmodel as pm
from analysis import results as R
from bench import configs as C

ORDER = ["llama31_bf16", "llama2_bf16", "llama31_fp8kv", "llama31_fp8"]
SHORT = {"llama31_bf16": "GQA", "llama2_bf16": "MHA",
         "llama31_fp8kv": "GQA-K8", "llama31_fp8": "GQA-W8"}


def fmt(v, nd=1):
    return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def configs_table(h, a):
    rows = []
    for cfg in ORDER:
        c = C.CONFIGS[cfg]
        arch, w, kv = R.arch_of(cfg)
        kvt = arch.kv_bytes_per_token(kv)
        cap_h = h.kv_tokens.get(cfg)
        cap_a = a.kv_tokens.get(cfg)
        rows.append(
            f"{SHORT[cfg]} & {arch.n_kv_heads} & {'FP8' if w == 1 else 'BF16'} & "
            f"{'FP8' if kv == 1 else 'BF16'} & {kvt // 1024} & {arch.weight_bytes_read(w) / 1e9:.1f} & "
            f"{c['max_model_len']} & {cap_h / 1e3:.0f}k & "
            f"{(f'{cap_a / 1e3:.0f}k') if cap_a else '--'} \\\\")
    return "\n".join([
        r"\begin{tabular}{lrllrrrrr}", r"\toprule",
        r"Config & $n_{kv}$ & Weights & KV & $k$ (KB) & $W$ (GB) & Max ctx & \multicolumn{2}{c}{KV cap. (tokens)} \\",
        r" & & & & & & & H100 & A100 \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])


def group_header(cols, first):
    nh = sum(1 for g, _, _ in cols if g == "H100")
    na = len(cols) - nh
    return [f" & \\multicolumn{{{nh}}}{{c}}{{H100}} & \\multicolumn{{{na}}}{{c}}{{A100}} \\\\",
            f"\\cmidrule(lr){{2-{nh + 1}}}\\cmidrule(lr){{{nh + 2}-{nh + na + 1}}}",
            first + " & " + " & ".join(SHORT[c] for _, _, c in cols) + " \\\\", r"\midrule"]


def ttft_table(h, a):
    ph, pa = R.prefill(h), R.prefill(a)
    cols = [("H100", ph, c) for c in ("llama31_bf16", "llama2_bf16", "llama31_fp8")] + \
           [("A100", pa, c) for c in ("llama31_bf16", "llama2_bf16")]
    lines = [r"\begin{tabular}{r" + "r" * len(cols) + "}", r"\toprule", *group_header(cols, "$P$")]
    for P in C.PREFILL_LENS:
        vals = []
        for _, df, c in cols:
            s = df[(df.config == c) & (df.b == 1) & (df.P == P)].time_s
            vals.append(fmt(s.iloc[0] * 1e3) if len(s) else "--")
        lines.append(f"{P} & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def tbt_table(h, a):
    dh, da = R.decode(h), R.decode(a)
    cols = [("H100", dh, c) for c in ORDER] + [("A100", da, c) for c in ORDER[:3]]
    bs = [1, 8, 32, 64, 128, 256, 512]
    lines = [r"\begin{tabular}{r" + "r" * len(cols) + "}", r"\toprule", *group_header(cols, "$b$")]
    for b in bs:
        vals = []
        for _, df, c in cols:
            s = df[(df.config == c) & (df.b == b)]
            if not len(s):
                vals.append("--")
                continue
            v = fmt(s.tbt_s.iloc[0] * 1e3, 2)
            vals.append(v + ("$^\\dagger$" if bool(s.over_capacity.iloc[0]) else ""))
        lines.append(f"{b} & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def variability(run):
    out = {}
    for phase, key in (("prefill", ["config", "b", "P"]), ("decode", ["config", "b", "N"])):
        d = run.raw[run.raw.phase == phase]
        g = d.groupby(key).time_s
        spread = (g.max() - g.min()) / g.median()
        cv = g.std() / g.mean()
        out[phase] = dict(points=int(len(spread)), median_spread=float(spread.median()),
                          p90_spread=float(spread.quantile(0.9)), median_cv=float(cv.median()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h100", required=True)
    ap.add_argument("--a100", required=True)
    ap.add_argument("--out", default="figs")
    args = ap.parse_args()
    h, a = R.load(args.h100), R.load(args.a100)
    out = Path(args.out)
    (out / "appendix_configs.tex").write_text(configs_table(h, a) + "\n")
    (out / "appendix_ttft.tex").write_text(ttft_table(h, a) + "\n")
    (out / "appendix_tbt.tex").write_text(tbt_table(h, a) + "\n")
    for name, run in (("H100", h), ("A100", a)):
        print(name, variability(run))
    for k in ("llama31_8b", "llama2_7b"):
        arch = pm.ARCHS[k]
        print(k, "N_lin/layer", arch.linear_params_per_layer, "N_lin", arch.linear_params,
              "lm_head", arch.lm_head_params, "total", arch.total_params)


if __name__ == "__main__":
    main()
