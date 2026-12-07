# Splitwise reproduction: GPU benchmark kit

This kit reproduces the phase characterization from Splitwise (ISCA'24, Sec. III) on one GPU with vLLM.
You run it on an H100, and on an A100 if one is available. It produces a small `results_<gpu>.zip` that you email back.
The analysis and plots run on a laptop, not on the GPU.

Recorded runs (Dec 2026, vLLM 0.11.2): `results/h100-20261207T0244/` and `results/a100-20261207T0244/`; figures and the claim-vs-result table are in `figs/`.

## TL;DR (on the GPU machine)

```bash
git clone https://github.com/andrewcsun/splitwise-repro.git   # private: `gh auth login` or a PAT first
cd splitwise-repro                   # later updates: git pull
./setup_env.sh                       # venv + latest vLLM (~5 min)
source .venv/bin/activate
hf auth login                        # token with Llama access (or: export HF_TOKEN=...)
./download_models.sh                 # ~31 GB of safetensors; set HF_HOME to a big disk first if needed
export CUDA_VISIBLE_DEVICES=0        # pick ONE idle GPU
./run_all.sh smoke                   # ~5 min: 0.5B model, checks the harness end to end
./run_all.sh full                    # ~1-1.5 h on H100 once weights are cached
# -> prints the path of results_<gpu>.zip (a few MB). Email that back.
```

On an **A100**, run the same `./run_all.sh full`. The FP8-weights config skips itself, because A100 has no FP8 tensor cores.
If time is short on the A100, the configs that matter for the A100 vs H100 comparison are:
`./run_all.sh llama31_bf16 llama2_bf16`.

Run inside `tmux` or `screen`, or under a batch job, so a dropped SSH session doesn't kill the run.
Example for Slurm: `srun --gres=gpu:1 --time=03:00:00 ./run_all.sh full`.

## Requirements

- One NVIDIA GPU with compute capability ≥ 8.0, ideally 80 GB, and ideally **not shared** with other jobs while the run is going.
  Other jobs on the same GPU distort the timings. If someone else is using memory, set `GPU_MEM_UTIL=0.8` (default 0.9).
- A recent NVIDIA driver. The latest vLLM wheels need a CUDA 12.8+/13-capable driver.
  If `setup_env.sh` reports a CUDA/driver mismatch, pin an older vLLM release built for your CUDA version: `VLLM_VERSION=<x.y.z> ./setup_env.sh`. The vLLM release notes list the CUDA version of each wheel.
- Internet access to PyPI and Hugging Face, or local copies of the models (next section).
- About 35 GB of free disk for weights. Put `HF_HOME` on a large disk if your home directory is small.

### No pip or Hugging Face access from the cluster?

- **Docker:** the official image already contains vLLM:
  ```bash
  docker run --gpus '"device=0"' --rm -it --ipc=host -v $PWD:/work -w /work \
     -v $HOME/.cache/huggingface:/root/.cache/huggingface -e HF_TOKEN \
     --entrypoint bash vllm/vllm-openai:latest
  pip install nvidia-ml-py && ./run_all.sh full
  ```
- **Local weight copies:** put them in folders named after the repo and point `MODEL_DIR` at the parent folder:
  `MODEL_DIR=/data/models ./run_all.sh full` uses `/data/models/Llama-3.1-8B-Instruct`, `/data/models/Llama-2-7b-hf`, and `/data/models/Qwen2.5-0.5B-Instruct`.

### Optional: power capping (paper Insight VI)

This is **off by default**. With `ENABLE_POWERCAP=1 ./run_all.sh full`, the `llama31_bf16` config sets the GPU power limit to 100%, 75%, and 50% of the default, re-measures a few prefill and decode points at each, and then **restores the original limit**.
It needs root or passwordless `sudo nvidia-smi`. Without that it records "skipped" and moves on.
Only enable it on a machine where you are allowed to change GPU power limits.

## What gets run

| config | model | precision | phases | paper insight |
|---|---|---|---|---|
| `llama31_bf16` | Llama-3.1-8B-Instruct (GQA, 8 KV heads) | bf16 weights + KV | prefill, decode, power (+ powercap if enabled) | III, IV, V, VI, VII |
| `llama2_bf16` | Llama-2-7b (MHA, 32 KV heads) | bf16 | prefill, decode | V (KV capacity), VII |
| `llama31_fp8kv` | Llama-3.1-8B | bf16 weights, **FP8 KV** | decode | V |
| `llama31_fp8` | Llama-3.1-8B | **FP8 weights + FP8 KV** (H100 only) | prefill, decode | V |
| `smoke` | Qwen2.5-0.5B | bf16 | all, tiny sweeps | harness check |

Each config runs as its own process, so one failing doesn't stop the rest.
For example, FP8 KV may be unsupported on A100 with some vLLM versions. Failures are listed in `results/<gpu>/logs/FAILURES.txt`.

## What is measured

All configs use these vLLM engine settings:

- prefix caching off
- chunked prefill off
- `max_num_batched_tokens=32768`
- `max_num_seqs=1024`

Prompts are random token IDs of exact length, and `ignore_eos` is set so output lengths are exact.

- **Prefill:** `b` prompts of `P` tokens with `max_tokens=1`, for P ∈ {128, …, 8192} and all `b` with `b·P ≤ 32768`.
  The wall time of `llm.generate` is one batched prefill step. TTFT is the time at `b=1`. Each point gets 1 warm-up and 5 measured repetitions.
- **Decode:** `b` prompts of 1024 tokens, each generated twice: once to `N1=64` and once to `N2=192` output tokens, with b ∈ {1, …, 1024}.
  The prefill work is identical in both runs, so `TBT = (T(N2) − T(N1)) / 128` and decode throughput = `b / TBT`.
  Points well beyond the KV-cache capacity are skipped. Points just beyond it show what happens when vLLM has to queue or preempt requests.
- **Power:** NVML samples power, SM utilization, and clocks every 50 ms. Each prefill or decode point runs in a loop for 8 seconds while sampling.
- **KV capacity:** taken from vLLM's startup log line `GPU KV cache size: N tokens`.

## What comes back (`results_<gpu>.zip`)

- `<config>.csv`: one row per timed run (raw data, not summarized)
- `<config>.meta.json`: engine settings, GPU name, and the KV capacity vLLM reports
- `env.json` and `nvidia_smi_q.txt`: vLLM, torch, CUDA, and driver versions, plus GPU SKU, clocks, and power limits. Serial numbers, UUIDs, and bus IDs are removed, and hostnames are not recorded.
- `logs/<config>.log`: full vLLM output. This contains local file paths (for example your HF cache directory). Check it before sending if that matters.

## Laptop side (analysis)

```bash
uv venv --python 3.12 .venv-local && source .venv-local/bin/activate
uv pip install numpy pandas matplotlib tabulate jinja2
python -m analysis.traces                                   # E0, from the Azure traces in data/azure/
python -m analysis.plots   --results results/<h100> --compare results/<a100> --out figs
python -m analysis.summary --results results/<h100> --compare results/<a100> --out figs
```

`python -m bench.run_config --config llama31_bf16 --out results/dry --dry-run` fakes timings from the roofline model, so the pipeline can be tested without a GPU.
Every figure built from dry-run data is stamped **SIMULATED**.

## Layout

```
bench/      configs.py (sweeps and engine settings), run_config.py (worker), power.py (NVML), env_info.py
analysis/   perfmodel.py (FLOP/byte model + GPU specs), results.py (reduce raw rows),
            traces.py (E0), plots.py (E0-E6 figures), summary.py (claim-vs-result table, E7)
run_all.sh  setup_env.sh  download_models.sh
```
