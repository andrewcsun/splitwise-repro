"""Analytical FLOP / byte model for prefill and decode, plus GPU specs.

Used for the roofline (E4), the KV-capacity curves (E3), the predicted
A100->H100 ratios (E5), the KV-transfer estimate (E7), and to synthesize fake
timings in --dry-run mode (which tests plumbing only; such results are
stamped SIMULATED everywhere).

Byte counts are *compulsory* HBM traffic: every weight read once per forward
pass, KV cache read once per decode step, new KV written once. Activation
traffic and FlashAttention tile re-reads are ignored, so the real arithmetic
intensity is somewhat lower than computed here; achieved GB/s is a lower bound.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Arch:
    name: str
    layers: int
    hidden: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    intermediate: int
    vocab: int
    tied_embeddings: bool = False

    # ---- parameter counts ----
    @property
    def linear_params_per_layer(self):
        h, hd = self.hidden, self.head_dim
        attn = h * self.n_heads * hd * 2 + h * self.n_kv_heads * hd * 2  # q,o + k,v
        mlp = 3 * h * self.intermediate                                   # gate, up, down
        return attn + mlp

    @property
    def linear_params(self):
        return self.layers * self.linear_params_per_layer

    @property
    def lm_head_params(self):
        return self.hidden * self.vocab

    @property
    def total_params(self):
        emb = 0 if self.tied_embeddings else self.hidden * self.vocab
        return self.linear_params + self.lm_head_params + emb

    def kv_bytes_per_token(self, kv_bytes=2):
        return 2 * self.layers * self.n_kv_heads * self.head_dim * kv_bytes

    def weight_bytes_read(self, w_bytes=2, lm_head_bytes=2):
        """Bytes of weights streamed from HBM per forward pass (embedding table is
        only gathered row-wise, so it is excluded unless tied to lm_head)."""
        return self.linear_params * w_bytes + self.lm_head_params * lm_head_bytes

    def weight_bytes_resident(self, w_bytes=2, lm_head_bytes=2):
        emb = 0 if self.tied_embeddings else self.hidden * self.vocab * 2
        return self.linear_params * w_bytes + self.lm_head_params * lm_head_bytes + emb


ARCHS = {
    "llama31_8b": Arch("Llama-3.1-8B", 32, 4096, 32, 8, 128, 14336, 128256),
    "llama2_7b": Arch("Llama-2-7B", 32, 4096, 32, 32, 128, 11008, 32000),
    "qwen25_05b": Arch("Qwen2.5-0.5B", 24, 896, 14, 2, 64, 4864, 151936, tied_embeddings=True),
}


def precision_bytes(quantization, kv_cache_dtype):
    """(weight bytes/param, kv bytes/elem) for a config."""
    w = 1 if quantization == "fp8" else 2
    kv = 1 if str(kv_cache_dtype).startswith("fp8") else 2
    return w, kv


# ---- per-step work -----------------------------------------------------------
def prefill_flops(a: Arch, b, P):
    lin = 2 * a.linear_params * b * P
    attn = 2 * b * P * P * a.n_heads * a.head_dim * a.layers  # causal QK^T + AV
    head = 2 * a.lm_head_params * b                           # logits for last token only
    return lin + attn + head


def prefill_bytes(a: Arch, b, P, w_bytes=2, kv_bytes=2):
    return a.weight_bytes_read(w_bytes) + b * P * a.kv_bytes_per_token(kv_bytes)


def decode_flops(a: Arch, b, ctx):
    lin = 2 * a.linear_params * b
    attn = 4 * b * ctx * a.n_heads * a.head_dim * a.layers
    head = 2 * a.lm_head_params * b
    return lin + attn + head


def decode_bytes(a: Arch, b, ctx, w_bytes=2, kv_bytes=2):
    kvt = a.kv_bytes_per_token(kv_bytes)
    return a.weight_bytes_read(w_bytes) + b * ctx * kvt + b * kvt


def bandwidth_wall_batch(a: Arch, ctx, w_bytes=2, kv_bytes=2):
    """Batch at which KV reads equal weight reads in a decode step: beyond this,
    TBT grows ~linearly with batch (decode becomes KV-bandwidth bound)."""
    return a.weight_bytes_read(w_bytes) / (ctx * a.kv_bytes_per_token(kv_bytes))


def capacity_batch(a: Arch, ctx, mem_GB, w_bytes=2, kv_bytes=2, util=0.90, overhead_GB=4.0):
    """Analytic max concurrent sequences of length ctx that fit in KV memory."""
    free = mem_GB * 1e9 * util - a.weight_bytes_resident(w_bytes) - overhead_GB * 1e9
    return max(free, 0) / (ctx * a.kv_bytes_per_token(kv_bytes))


# ---- GPU specs (dense, no sparsity) ---------------------------------------------
@dataclass(frozen=True)
class GPU:
    name: str
    bf16_tflops: float
    fp8_tflops: float | None
    hbm_TBps: float
    mem_GB: float
    tdp_W: float

    def peak_flops(self, fp8=False):
        return (self.fp8_tflops if fp8 and self.fp8_tflops else self.bf16_tflops) * 1e12

    @property
    def ridge(self):
        return self.bf16_tflops * 1e12 / (self.hbm_TBps * 1e12)


# Datasheet numbers. Matched against the NVML device name (lower-cased substrings).
GPUS = [
    (("h100", "nvl"), GPU("H100 NVL", 835.0, 1670.0, 3.9, 94, 400)),
    (("h100", "pcie"), GPU("H100 PCIe 80GB", 756.0, 1513.0, 2.0, 80, 350)),
    (("h100",), GPU("H100 SXM5 80GB", 989.4, 1978.9, 3.35, 80, 700)),
    (("h200",), GPU("H200 SXM 141GB", 989.4, 1978.9, 4.8, 141, 700)),
    (("a100", "80gb", "pcie"), GPU("A100 PCIe 80GB", 312.0, None, 1.935, 80, 300)),
    (("a100", "pcie"), GPU("A100 PCIe 40GB", 312.0, None, 1.555, 40, 250)),
    (("a100", "80gb"), GPU("A100 SXM4 80GB", 312.0, None, 2.039, 80, 400)),
    (("a100",), GPU("A100 SXM4 40GB", 312.0, None, 1.555, 40, 400)),
    (("l40s",), GPU("L40S", 362.0, 733.0, 0.864, 48, 350)),
]


def gpu_from_name(nvml_name: str) -> GPU | None:
    n = (nvml_name or "").lower()
    for keys, gpu in GPUS:
        if all(k in n for k in keys):
            return gpu
    return None


# ---- crude timing model, used ONLY to fake data in --dry-run -------------------
def simulate_prefill_s(a, gpu, b, P, w_bytes=2, kv_bytes=2):
    f = prefill_flops(a, b, P) / (0.55 * gpu.peak_flops(w_bytes == 1))
    m = prefill_bytes(a, b, P, w_bytes, kv_bytes) / (0.8 * gpu.hbm_TBps * 1e12)
    return max(f, m) + 0.004


def simulate_decode_step_s(a, gpu, b, ctx, w_bytes=2, kv_bytes=2):
    f = decode_flops(a, b, ctx) / (0.5 * gpu.peak_flops(w_bytes == 1))
    m = decode_bytes(a, b, ctx, w_bytes, kv_bytes) / (0.75 * gpu.hbm_TBps * 1e12)
    return max(f, m) + 0.0015
