"""Experiment configurations.

Each config is one vLLM engine (model + dtype + KV dtype + quantization) and the
list of phases to run with it. run_all.sh launches one Python process per config
so a crash in one (e.g. FP8 KV unsupported on A100) does not kill the others.
"""

# Shared engine settings. Chosen so the phases can be measured in isolation:
#  - prefix caching OFF: repeated/random prompts are never served from cache
#  - chunked prefill OFF: a prompt is prefilled in one forward pass
#  - max_num_batched_tokens = 32768: up to 32k prompt tokens in one step, so
#    the prefill sweep (b * P <= 32768) runs as a single batched GEMM pass
#  - max_num_seqs = 1024: the scheduler never caps decode batch below the KV limit
ENGINE_DEFAULTS = dict(
    gpu_memory_utilization=0.90,
    enable_prefix_caching=False,
    enable_chunked_prefill=False,
    max_num_batched_tokens=32768,
    max_num_seqs=1024,
    seed=0,
    disable_log_stats=False,   # enables llm.get_metrics() (preemption counter) and periodic stat logs
)

# Sweeps --------------------------------------------------------------------
PREFILL_LENS = [128, 256, 512, 1024, 2048, 4096, 8192]
PREFILL_BATCHES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
PREFILL_MAX_TOKENS_PER_STEP = 32768          # only run points with b*P <= this

DECODE_CTX = 1024                              # prompt length for decode sweep
DECODE_N1, DECODE_N2 = 64, 192                 # TBT = (T(N2) - T(N1)) / (N2 - N1); N1 > #prefill steps
DECODE_BATCHES = [1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024]

# Sustained runs for power sampling (each repeated for >= POWER_SECONDS)
POWER_SECONDS = 8.0
POWER_PREFILL_POINTS = [(1, 512), (1, 2048), (1, 8192), (4, 2048), (16, 2048)]  # (b, P)
POWER_DECODE_BATCHES = [1, 8, 32, 128, 256]
POWER_DECODE_TOKENS = 512

# Power-cap sweep (only runs if the process may set caps; see README)
POWERCAP_FRACTIONS = [1.0, 0.75, 0.5]
POWERCAP_PREFILL_POINTS = [(1, 2048), (8, 2048)]
POWERCAP_DECODE_BATCHES = [1, 64]

WARMUP = 2
REPS_PREFILL = 5
REPS_DECODE = 3

LLAMA31 = "meta-llama/Llama-3.1-8B-Instruct"
LLAMA2 = "meta-llama/Llama-2-7b-hf"

CONFIGS = {
    # Main model: GQA (8 KV heads), bf16 weights and KV.  E1, E2, E3, E4, E5, E6
    "llama31_bf16": dict(
        model=LLAMA31, arch="llama31_8b", dtype="bfloat16", kv_cache_dtype="auto",
        quantization=None, max_model_len=8448,
        phases=["prefill", "decode", "power", "powercap"],
    ),
    # Same model, FP8 KV cache (half the KV bytes/token).  E3, E4
    "llama31_fp8kv": dict(
        model=LLAMA31, arch="llama31_8b", dtype="bfloat16", kv_cache_dtype="fp8",
        quantization=None, max_model_len=8448,
        phases=["decode"],
    ),
    # FP8 weights + FP8 KV. Native FP8 tensor cores need compute capability
    # >= 8.9 (H100/L40S); skipped on A100.  E3, E4
    "llama31_fp8": dict(
        model=LLAMA31, arch="llama31_8b", dtype="bfloat16", kv_cache_dtype="fp8",
        quantization="fp8", max_model_len=8448, min_cc=8.9,
        phases=["prefill", "decode"],
    ),
    # MHA contrast (32 KV heads, 4x the KV bytes/token of Llama-3.1-8B).  E1, E3, E4, E5
    "llama2_bf16": dict(
        model=LLAMA2, arch="llama2_7b", dtype="bfloat16", kv_cache_dtype="auto",
        quantization=None, max_model_len=4096,
        phases=["prefill", "decode"],
    ),
    # Tiny, ungated model for a 3-minute end-to-end check of the harness.
    "smoke": dict(
        model="Qwen/Qwen2.5-0.5B-Instruct", arch="qwen25_05b", dtype="bfloat16",
        kv_cache_dtype="auto", quantization=None, max_model_len=4096,
        phases=["prefill", "decode", "power"], smoke=True,
    ),
}

# Reduced sweeps for the smoke config
SMOKE = dict(
    PREFILL_LENS=[128, 1024], PREFILL_BATCHES=[1, 4],
    DECODE_BATCHES=[1, 8], DECODE_N1=8, DECODE_N2=24,
    POWER_SECONDS=2.0, POWER_PREFILL_POINTS=[(1, 1024)], POWER_DECODE_BATCHES=[8],
    POWER_DECODE_TOKENS=64, WARMUP=1, REPS_PREFILL=2, REPS_DECODE=2,
)

# Order in which run_all.sh runs configs (most important first, so a partial
# run still yields the core figures).
FULL_ORDER = ["llama31_bf16", "llama2_bf16", "llama31_fp8kv", "llama31_fp8"]
