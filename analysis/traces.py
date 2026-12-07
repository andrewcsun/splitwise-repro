"""E0: token-length distributions of the Azure LLM inference traces (Insight I).

    python -m analysis.traces            # reads data/azure/*.csv, writes data/azure_*.{csv,json}

2023 traces = the ones released with Splitwise (one hour, Nov 2023).
2024 traces = week-long traces from May 2024 (released with DynamoLLM), used to
check whether the distributions shifted after the paper.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
TRACES = {
    ("coding", 2023): "AzureLLMInferenceTrace_code.csv",
    ("conversation", 2023): "AzureLLMInferenceTrace_conv.csv",
    ("coding", 2024): "AzureLLMInferenceTrace_code_1week.csv",
    ("conversation", 2024): "AzureLLMInferenceTrace_conv_1week.csv",
}
QS = np.concatenate([np.linspace(0, 0.99, 199), np.linspace(0.99, 1.0, 21)[1:]])


def main():
    stats, cdf_rows = [], []
    for (svc, year), fn in TRACES.items():
        p = DATA / "azure" / fn
        if not p.exists():
            print(f"missing {p}, skipping")
            continue
        df = pd.read_csv(p, usecols=["ContextTokens", "GeneratedTokens"],
                         dtype={"ContextTokens": "int32", "GeneratedTokens": "int32"})
        pr, out = df["ContextTokens"].to_numpy(), df["GeneratedTokens"].to_numpy()
        s = dict(service=svc, year=year, n=int(len(df)),
                 prompt_median=float(np.median(pr)), prompt_p90=float(np.percentile(pr, 90)),
                 prompt_mean=float(pr.mean()),
                 output_median=float(np.median(out)), output_p90=float(np.percentile(out, 90)),
                 output_mean=float(out.mean()),
                 frac_output_le_16=float((out <= 16).mean()),
                 prompt_to_output_ratio_median=float(np.median(pr / np.maximum(out, 1))),
                 # sample of (P, N) pairs for the Insight-III time-split estimate
                 )
        rng = np.random.default_rng(0)
        idx = rng.choice(len(df), size=min(20000, len(df)), replace=False)
        pd.DataFrame({"P": pr[idx], "N": out[idx]}).to_csv(
            DATA / f"azure_sample_{svc}_{year}.csv", index=False)
        for q, a, b in zip(QS, np.quantile(pr, QS), np.quantile(out, QS)):
            cdf_rows.append(dict(service=svc, year=year, q=q, prompt=a, output=b))
        stats.append(s)
        print(json.dumps(s))
    (DATA / "azure_stats.json").write_text(json.dumps(stats, indent=2))
    pd.DataFrame(cdf_rows).to_csv(DATA / "azure_cdf.csv", index=False)


if __name__ == "__main__":
    main()
