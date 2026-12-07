"""Run every phase for one engine config and append rows to results/<tag>/<config>.csv.

    python -m bench.run_config --config llama31_bf16 --out results/h100
    python -m bench.run_config --config smoke --out results/smoke
    python -m bench.run_config --config llama31_bf16 --out results/dry --dry-run   # no GPU

Measurement method (see README "What is measured"):
  prefill  b prompts of P random tokens, max_tokens=1. Wall time of llm.generate
           = one batched prefill step (+ ~ms of scheduler overhead).  TTFT = time at b=1.
  decode   b prompts of DECODE_CTX tokens, run twice with max_tokens N1 and N2.
           The prefill cost is identical in both runs, so
           TBT = (T(N2) - T(N1)) / (N2 - N1)  and decode throughput = b / TBT.
  power    sustained loops of a phase while NVML is sampled every 50 ms.
  powercap repeat a few prefill/decode points at 100/75/50% power limit (needs root).
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from bench import configs as C
from bench.power import PowerSampler

FIELDS = ["config", "phase", "b", "P", "ctx", "N", "rep", "time_s", "out_tokens",
          "iters", "cap_W", "power_mean_W", "power_max_W", "sm_util_mean",
          "mem_used_GB", "sm_clock_mean_MHz", "n_samples", "note"]


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


class Writer:
    def __init__(self, path, config):
        self.path, self.config = Path(path), config
        new = not self.path.exists()
        self.f = open(self.path, "a", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            self.w.writeheader()

    def row(self, **kw):
        kw["config"] = self.config
        self.w.writerow(kw)
        self.f.flush()


# ---------------------------------------------------------------------------
# Engine wrappers
# ---------------------------------------------------------------------------
class RealEngine:
    def __init__(self, cfg):
        from vllm import LLM, SamplingParams
        self.SamplingParams = SamplingParams
        model = cfg["model"]
        mdir = os.environ.get("MODEL_DIR")  # optional local copies: $MODEL_DIR/<repo name>
        if mdir and (Path(mdir) / model.split("/")[-1]).exists():
            model = str(Path(mdir) / model.split("/")[-1])
        kw = dict(C.ENGINE_DEFAULTS, model=model, dtype=cfg["dtype"],
                  kv_cache_dtype=cfg["kv_cache_dtype"], max_model_len=cfg["max_model_len"])
        if cfg.get("quantization"):
            kw["quantization"] = cfg["quantization"]
        if os.environ.get("GPU_MEM_UTIL"):
            kw["gpu_memory_utilization"] = float(os.environ["GPU_MEM_UTIL"])
        log("LLM(", json.dumps(kw), ")")
        self.llm = LLM(**kw)
        self.engine_kwargs = kw

    def capacity(self):
        """Whatever KV-capacity info this vLLM version exposes in-process.
        (The authoritative number is the 'KV cache size: N tokens' log line,
        which analysis/parse_logs.py extracts from the run log.)"""
        out = {}
        try:
            cc = self.llm.llm_engine.vllm_config.cache_config
            for k in ("num_gpu_blocks", "block_size", "kv_cache_size_tokens",
                      "kv_cache_max_concurrency", "cache_dtype"):
                v = getattr(cc, k, None)
                if v is not None:
                    out[k] = v if isinstance(v, (int, float, str)) else str(v)
        except Exception as e:  # noqa: BLE001
            out["error"] = repr(e)
        return out

    def run(self, prompts, max_tokens):
        sp = self.SamplingParams(max_tokens=max_tokens, min_tokens=max_tokens,
                                 ignore_eos=True, temperature=0.0)
        t0 = time.perf_counter()
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        dt = time.perf_counter() - t0
        return dt, sum(len(o.outputs[0].token_ids) for o in outs)

    def preemptions(self):
        try:
            for m in self.llm.get_metrics():
                if "preempt" in m.name:
                    return getattr(m, "value", None)
        except Exception:  # noqa: BLE001
            return None


class FakeEngine:
    """Synthesizes timings from analysis.perfmodel. Tests plumbing only."""

    def __init__(self, cfg, gpu_name):
        from analysis import perfmodel as pm
        self.pm, self.cfg = pm, cfg
        self.arch = pm.ARCHS[cfg["arch"]]
        self.gpu = pm.gpu_from_name(gpu_name)
        self.wb, self.kvb = pm.precision_bytes(cfg.get("quantization"), cfg["kv_cache_dtype"])
        self.cap_tokens = pm.capacity_batch(self.arch, 1, self.gpu.mem_GB, self.wb, self.kvb)
        self.engine_kwargs = {"dry_run": True}

    def capacity(self):
        return {"kv_cache_size_tokens": int(self.cap_tokens), "dry_run": True}

    def run(self, prompts, max_tokens):
        pm, a, g = self.pm, self.arch, self.gpu
        b, P = len(prompts), len(prompts[0]["prompt_token_ids"])
        conc = max(1, min(b, int(self.cap_tokens // (P + max_tokens))))
        waves = -(-b // conc)
        t = 0.0
        for _ in range(waves):
            t += pm.simulate_prefill_s(a, g, conc, P, self.wb, self.kvb)
            for i in range(1, max_tokens):
                t += pm.simulate_decode_step_s(a, g, conc, P + i, self.wb, self.kvb)
        t *= float(np.random.default_rng().normal(1.0, 0.01))
        return t, b * max_tokens

    def preemptions(self):
        return None


class FakeSampler(PowerSampler):
    def __init__(self):
        self.ok, self.samples, self._thread = False, [], None

    def limits(self):
        return None


# ---------------------------------------------------------------------------
def make_prompts(rng, b, P):
    # Random ids from a range that is ordinary text in every tokenizer used here.
    return [{"prompt_token_ids": rng.integers(1000, 30000, size=P).tolist()} for _ in range(b)]


def median_time(eng, rng, b, P, N, reps, warmup):
    for _ in range(warmup):
        eng.run(make_prompts(rng, b, P), N)
    ts = []
    for _ in range(reps):
        ts.append(eng.run(make_prompts(rng, b, P), N)[0])
    return float(np.median(ts)), ts


def phase_prefill(eng, W, S, rng, cfg):
    pts = [(b, P) for P in S.PREFILL_LENS for b in S.PREFILL_BATCHES
           if b * P <= S.PREFILL_MAX_TOKENS_PER_STEP and P + 1 <= cfg["max_model_len"]]
    log(f"prefill: {len(pts)} points")
    for _ in range(S.WARMUP):  # global warm-up (compile, CUDA graphs, allocator)
        eng.run(make_prompts(rng, 1, 1024), 1)
    for b, P in pts:
        eng.run(make_prompts(rng, b, P), 1)  # per-point warm-up
        for rep in range(S.REPS_PREFILL):
            dt, nout = eng.run(make_prompts(rng, b, P), 1)
            W.row(phase="prefill", b=b, P=P, ctx=P, N=1, rep=rep, time_s=dt, out_tokens=nout)
        log(f"  prefill b={b:4d} P={P:5d}  {dt*1e3:8.1f} ms  ({b*P/dt:,.0f} tok/s)")


def phase_decode(eng, W, S, rng, cfg, gpu_mem_GB):
    from analysis import perfmodel as pm
    a = pm.ARCHS[cfg["arch"]]
    wb, kvb = pm.precision_bytes(cfg.get("quantization"), cfg["kv_cache_dtype"])
    ctx_max = S.DECODE_CTX + S.DECODE_N2
    cap = pm.capacity_batch(a, ctx_max, gpu_mem_GB, wb, kvb) if gpu_mem_GB else None
    log(f"decode: ctx={S.DECODE_CTX}, N={S.DECODE_N1}/{S.DECODE_N2}, "
        f"analytic KV-capacity ~{cap and int(cap)} seqs")
    for _ in range(S.WARMUP):
        eng.run(make_prompts(rng, 4, S.DECODE_CTX), 16)
    for b in S.DECODE_BATCHES:
        if cap and b > 2.5 * cap:
            log(f"  skip b={b} (> 2.5x analytic KV capacity)")
            continue
        p0 = eng.preemptions()
        t = {}
        for N in (S.DECODE_N1, S.DECODE_N2):
            if b <= 64:
                eng.run(make_prompts(rng, b, S.DECODE_CTX), N)  # warm-up
            ts = []
            for rep in range(S.REPS_DECODE):
                dt, nout = eng.run(make_prompts(rng, b, S.DECODE_CTX), N)
                ts.append(dt)
                W.row(phase="decode", b=b, P=S.DECODE_CTX, ctx=S.DECODE_CTX, N=N, rep=rep,
                      time_s=dt, out_tokens=nout)
            t[N] = float(np.median(ts))
        p1 = eng.preemptions()
        tbt = (t[S.DECODE_N2] - t[S.DECODE_N1]) / (S.DECODE_N2 - S.DECODE_N1)
        note = f"preemptions={p1 - p0}" if (p0 is not None and p1 is not None) else ""
        if note:
            W.row(phase="decode_meta", b=b, ctx=S.DECODE_CTX, note=note)
        log(f"  decode b={b:5d}  TBT~{tbt*1e3:7.2f} ms  ({b/tbt:,.0f} tok/s) {note}")
        if t[S.DECODE_N2] > 300:
            log("  single run > 5 min; stopping decode sweep")
            break


def sustained(eng, sampler, prompts_fn, N, seconds):
    sampler.start()
    t0, iters = time.perf_counter(), 0
    busy = 0.0
    while time.perf_counter() - t0 < seconds or iters == 0:
        dt, _ = eng.run(prompts_fn(), N)
        busy += dt
        iters += 1
    s = sampler.stop()
    return iters, busy, s


def phase_power(eng, W, S, rng, sampler):
    log("power: idle baseline")
    sampler.start()
    time.sleep(3.0)
    W.row(phase="power_idle", **sampler.stop())
    for b, P in S.POWER_PREFILL_POINTS:
        iters, busy, s = sustained(eng, sampler, lambda: make_prompts(rng, b, P), 1, S.POWER_SECONDS)
        W.row(phase="power_prefill", b=b, P=P, ctx=P, N=1, iters=iters, time_s=busy / iters, **s)
        log(f"  power prefill b={b} P={P}: {s['power_mean_W']} W, util {s['sm_util_mean']}")
    for b in S.POWER_DECODE_BATCHES:
        N = S.POWER_DECODE_TOKENS
        iters, busy, s = sustained(eng, sampler, lambda: make_prompts(rng, b, S.DECODE_CTX), N,
                                   S.POWER_SECONDS)
        W.row(phase="power_decode", b=b, P=S.DECODE_CTX, ctx=S.DECODE_CTX, N=N, iters=iters,
              time_s=busy / iters, **s)
        log(f"  power decode b={b}: {s['power_mean_W']} W, util {s['sm_util_mean']}")


def phase_powercap(eng, W, S, rng, sampler):
    lim = sampler.limits()
    if lim is None:
        log("powercap: NVML limits unavailable; skipping")
        W.row(phase="powercap_skipped", note="NVML limits unavailable")
        return
    cur, dflt, lo, hi = lim
    log(f"powercap: current={cur} default={dflt} range=[{lo},{hi}] W")
    try:
        for frac in C.POWERCAP_FRACTIONS:
            target = max(lo, round(dflt * frac))
            if not sampler.set_power_limit(target):
                log("  cannot set power limit (needs root or passwordless sudo); skipping")
                W.row(phase="powercap_skipped", note="no permission to set power limit")
                return
            time.sleep(2)
            actual = sampler.limits()[0]
            log(f"  cap={actual} W")
            for b, P in C.POWERCAP_PREFILL_POINTS:
                sampler.start()
                med, ts = median_time(eng, rng, b, P, 1, S.REPS_PREFILL, 1)
                s = sampler.stop()
                for i, t in enumerate(ts):
                    W.row(phase="powercap_prefill", b=b, P=P, ctx=P, N=1, rep=i, time_s=t,
                          cap_W=actual, **s)
            for b in C.POWERCAP_DECODE_BATCHES:
                for N in (S.DECODE_N1, S.DECODE_N2):
                    sampler.start()
                    med, ts = median_time(eng, rng, b, S.DECODE_CTX, N, S.REPS_DECODE, 1)
                    s = sampler.stop()
                    for i, t in enumerate(ts):
                        W.row(phase="powercap_decode", b=b, P=S.DECODE_CTX, ctx=S.DECODE_CTX,
                              N=N, rep=i, time_s=t, cap_W=actual, **s)
    finally:
        sampler.set_power_limit(cur)
        log(f"  restored power limit to {cur} W")


# ---------------------------------------------------------------------------
def gpu_info(sampler):
    info = {}
    if not sampler.ok:
        return info
    import pynvml
    h = sampler.handle
    n = pynvml.nvmlDeviceGetName(h)
    info["name"] = n.decode() if isinstance(n, bytes) else n
    info["mem_GB"] = pynvml.nvmlDeviceGetMemoryInfo(h).total / 1e9
    try:
        maj, mnr = pynvml.nvmlDeviceGetCudaComputeCapability(h)
        info["cc"] = maj + mnr / 10
    except Exception:  # noqa: BLE001
        pass
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=list(C.CONFIGS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--phases", help="comma list overriding the config's phases")
    ap.add_argument("--dry-run", action="store_true", help="no GPU: fake timings (plumbing test)")
    ap.add_argument("--dry-gpu", default="NVIDIA H100 80GB HBM3")
    args = ap.parse_args()

    cfg = dict(C.CONFIGS[args.config])
    S = argparse.Namespace(**{k: getattr(C, k) for k in dir(C) if k.isupper()})
    if cfg.get("smoke"):
        vars(S).update(C.SMOKE)
    phases = args.phases.split(",") if args.phases else cfg["phases"]
    if "powercap" in phases and os.environ.get("ENABLE_POWERCAP") != "1":
        phases = [p for p in phases if p != "powercap"]  # opt-in: changes a GPU setting
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sampler = FakeSampler() if args.dry_run else PowerSampler()
    gi = {"name": args.dry_gpu, "mem_GB": 80.0, "cc": 9.0} if args.dry_run else gpu_info(sampler)
    log(f"config={args.config} gpu={gi} phases={phases}")

    if cfg.get("min_cc") and gi.get("cc") is not None and gi["cc"] < cfg["min_cc"]:
        log(f"SKIP {args.config}: needs compute capability >= {cfg['min_cc']}, have {gi['cc']}")
        (out / f"{args.config}.skipped").write_text(f"compute capability {gi['cc']} < {cfg['min_cc']}\n")
        return 0

    t0 = time.time()
    eng = FakeEngine(cfg, gi["name"]) if args.dry_run else RealEngine(cfg)
    meta = dict(config=args.config, cfg=cfg, gpu=gi, engine_kwargs=eng.engine_kwargs,
                capacity_inprocess=eng.capacity(), load_s=time.time() - t0,
                dry_run=args.dry_run, settings={k: v for k, v in vars(S).items()
                                                if isinstance(v, (int, float, list, tuple))})
    (out / f"{args.config}.meta.json").write_text(json.dumps(meta, indent=2, default=str))
    log(f"engine ready in {meta['load_s']:.0f}s; capacity={meta['capacity_inprocess']}")

    W = Writer(out / f"{args.config}.csv", args.config)
    rng = np.random.default_rng(0)
    for ph in phases:
        t1 = time.time()
        if ph == "prefill":
            phase_prefill(eng, W, S, rng, cfg)
        elif ph == "decode":
            phase_decode(eng, W, S, rng, cfg, gi.get("mem_GB"))
        elif ph == "power":
            phase_power(eng, W, S, rng, sampler)
        elif ph == "powercap":
            phase_powercap(eng, W, S, rng, sampler)
        else:
            raise ValueError(ph)
        log(f"phase {ph} done in {time.time() - t1:.0f}s")
    log(f"config {args.config} done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
