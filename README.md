# kv4-hopper

**On H200, this vLLM plugin decodes with a 4-bit KV cache 1.12–1.64× faster per step than vLLM's FP8 KV cache at
batch 8 and above, and the cache holds 1.63× as many tokens** (Llama-3.1-8B, vLLM 0.33; FP8 baseline: FlashInfer with
TensorRT-LLM's XQA decode). vLLM's own 4-bit paths on Hopper are slower than FP8; this one is not.

![Kernel speed against the fastest FP8 decode kernel at each shape](paper/fig_kernel_v2.png)

Hopper has no FP4 hardware, so a 4-bit KV cache has to be decoded in software, inside an instruction budget of about
seven instructions per byte read on H200. The kernels behind vLLM's 4-bit paths exceed it 2–6× and wait on serialized
loads; this repo's kernel stays inside it. Report: *Fast 4-bit KV-Cache Decoding on Hopper GPUs Without FP4 Hardware*
(Jian Zhang, 2026; [arXiv:2611.30027](https://arxiv.org/abs/2611.30027), version 2;
[Hugging Face paper page](https://huggingface.co/papers/2611.30027)). The LaTeX source of version 2 is
in `paper/v2/`, that of version 1 in `paper/`. A shorter walk-through for vLLM users:
[blog post](https://thomaszhang2661.github.io/2026/11/30/hopper-4bit-kv-cache/)
([中文](https://thomaszhang2661.github.io/2026/11/30/hopper-4bit-kv-cache-zh/)).

This repo contains:

- a Hopper-native (sm_90a) decode-attention kernel for NVFP4 and INT4 KV caches: a TMA producer warp feeding two
  compute warpgroups, a cache layout written so decoded values go to the tensor cores straight from registers, and
  swapped matrix operands so that small query groups need no padding rows; variants that run the 4-bit K (C1) or K and
  V (C2) on FP8 tensor cores after converting them by bit placement;
- a vLLM 0.33 plugin that runs it behind `--kv-cache-dtype ultraquant_4bit`, with the accuracy recipe used in the
  report (K mean removal, K Hadamard rotation, four BF16 sink tokens, layer 0 in BF16);
- the benchmark, accuracy and analysis scripts behind the report's numbers, and the result files they produced.

## Results at a glance

From the report (version 2); H200, vLLM 0.33.0, Llama-3.1-8B unless noted; baseline vLLM's FP8 KV cache on FlashInfer
with XQA decode, the faster of vLLM's FP8 paths in our runs.

| | Plugin with the recipe, against FP8 KV |
|---|---|
| Tokens the KV cache holds | 1.63× as many |
| Decode step, batch 8 and above | 1.12–1.64× faster |
| Decode step, batch 1 | level |
| Decode step, Qwen3-32B and Qwen2.5-72B | 1.04–1.18× faster (the weight read dominates the step) |
| Time to first token | 1.5–6% longer (prefill about 7% slower) |
| Accuracy against BF16 KV, five models with repeated runs | the 95% intervals exclude losses larger than about 3.5 points |
| Accuracy at 120K tokens (Llama-3.1-8B, multi-key retrieval) | 15 points lower than BF16 KV inside vLLM (vLLM's default FP8 path: 13 lower; offline, FP8 storage alone 3 lower, the recipe 10) |
| Decode kernel alone, 11 shapes | 1.10–1.48× faster than the faster of XQA and FlashAttention-4's native FP8 |
| Serving, 600-s bursts from an empty cache | 1.23–2.20× FP8's request rate (three models, one seed at most rates) |

Best when decoding dominates and KV memory is the limit: batch 8 and above, long outputs, many requests in flight.
At batch 1 it is level with FP8; streams with long inputs and short outputs are level or slightly worse, because
prefill, not the cache, limits them. Very long contexts on models not trained for them lose accuracy (row above); on
Llama-3-8B-ProLong-512k, trained for long context, the recipe stayed within 1.5 points of BF16 at 120K.

**Serving capacity.** Version 1 of the report gave 1.23–1.32× (Llama-3.1-8B), 1.45–1.80× (Qwen3-32B) and 1.67–2.20×
(Qwen2.5-72B) FP8's request rate within the latency targets. Those brackets came from 600 s of arrivals starting from
an empty cache, mostly with one seed: they measure how large a burst one H200 absorbs, not the rate it sustains.
Version 2 measured the sustained rate with longer steady-state runs under rules fixed in advance and did not establish
a gain: the steady-state brackets put it at no less than about 1.31× FP8's on Qwen3-32B and 1.14× on Qwen2.5-72B, on
rates added after the first results, and include no gain on Llama-3.1-8B (Section 8 and Appendix C of the report).

### Notes for vLLM users on Hopper

From the same measurements (vLLM 0.33, H200):

- vLLM's NVFP4 KV cache (`--kv-cache-dtype nvfp4`) saves memory but decodes 1.4–2.3× slower than FP8 at batch 8 and
  above. Its UltraQuant format falls back to Triton decode kernels on NVIDIA and is 1.8–4.4× slower per step.
- With FlashInfer and FP8 KV, vLLM uses the faster XQA decode kernel only if a network check to NVIDIA's artifact
  server succeeds; behind a proxy it falls back to FlashInfer's own kernel without an error. Look for
  `decode_backend=xqa` in the log.
- Qwen2-family models (Qwen2, Qwen2.5 and their R1 distillations) can collapse under FP8 KV without any error, because
  layer 0's keys carry the key-projection bias. `--kv-cache-dtype-skip-layers 0` restored most of the accuracy in our
  runs (fully on three models, partly on Qwen2.5-1.5B-Instruct: 52.8% against 60.0% with a BF16 cache). Not every
  model with a key bias collapses (Qwen2.5-14B and R1-Distill-Qwen-14B did not), so test yours both ways. Skipping
  layers crashes FlashAttention-3 for some models (vllm-project/vllm#65821; fix proposed in vllm-project/vllm#65891).

More in Appendix H of the report.

## Scope

Kernels tested on H200 (SXM and NVL) and H100 SXM; the vLLM plugin on H200, with vLLM 0.33.0, PyTorch's CUDA 13
build and nvcc 13.2. Head dimension 128,
1–8 query heads per KV head. Not supported: MLA models, head dimension 64 or 256, sliding-window layers, speculative
decoding. Tensor parallelism was checked for correctness only, at TP = 2. See Section 10 of the report for the limitations.

### H20 paged MXFP4 decode

This branch selects an H20-specific schedule for paged MXFP4 decode (head dimension 128).
It expands V scales once per tile in shared memory and uses warp-level FP16 MMA for PV.
The four-head kernel also interleaves short QK WGMMA groups while preserving each score's
accumulation order. The schedule uses the existing KV page layout, split boundaries, and
merge. Select the MXFP4 path in the vLLM plugin with `KV4_VLLM=1 KV4_RECIPE=0 KV4_FORMAT=mxfp4`
and `--kv-cache-dtype ultraquant_4bit --block-size 64`.

### H800 paged MXFP4 decode

On NVIDIA H800, the producer starts loading the first KV tile while the consumer warps
initialize Q and P with 16-byte vector accesses. The kernel uses the existing MXFP4 page
layout, FP16 math, and split boundaries. The pre-rotated eight-head query path uses
this schedule when the page table bounds each split to 4096 tokens.

The sink-free vLLM path also rotates BF16 queries in the decode kernel. A single split
writes the final BF16 result directly. The fused query path uses the prefetch schedule
with padded page tables and reads QKV projection views with contiguous head dimensions
without a copy. The split merge can write only the live query heads. The H800 prefetch
kernels reuse expanded V scales and use
warp-level FP16 MMA for PV. Near the L2 capacity crossover, the producer prioritizes
evicting streamed KV pages based on the sequence lengths seen by the kernel.

The H800 MXFP4 cache writer reads K and V projection views directly and quantizes
them in separate CTAs for small updates. Larger strided updates combine the V bits
that share a word before issuing atomics. The split merge uses four CTAs per head
when few query heads share sixteen KV splits. For a single request with up to four KV
heads, the merge can start before the decode finishes and waits for the partials before
reading them. In pure BF16 decode batches, the final kernel can write into the output
buffer supplied by vLLM.

Set `KV4_H800_ADAPTIVE_SPLIT=1` to allow 32 splits for single-request BF16 decode
with four KV heads and four or seven query heads per KV head. The path uses 16 splits
below 32,768 tokens. It applies when the normal split heuristic selects 16 splits
and the page table can hold at least 32,768 tokens. The policy is off by default
because changing the split count can change BF16 rounding on long requests.

For single-split BF16 decode with 32–64 requests, eight KV heads and four query
heads per KV head, the kernel starts longer requests first when sequence lengths
vary. Each request keeps its original split boundary and output position.

Set `KV4_H800_MIXED_SPLIT=1` for sink-free BF16 decode batches of 32–64 requests
with eight KV heads and four query heads per KV head. This applies when the normal
heuristic selects one split and the page table can hold at least 8,192 tokens. The GPU
plans work from current sequence lengths on every CUDA Graph replay. It splits long
stragglers and schedules longer unsplit requests ahead of shorter ones. Layers that
share sequence lengths reuse the schedule inside a captured model forward. The
policy is opt-in because splitting a row can change BF16 rounding. Uniform batches
have little room to benefit from the extra scheduling work.

## Layout

| Path | Contents |
|---|---|
| `kv4_hopper/cuda/` | CUDA kernels and their PyTorch wrappers (JIT-built): `decode_fp4.cu`, `decode_int4.cu`, `store_fp4.cu` (cache write), `merge.cu` (split and sink merge), `kside.cu`, and the FP8-tensor-core variants (C1, C2) |
| `kv4_hopper/formats.py`, `kv4_hopper/reference.py` | storage formats with reference dequantization; float32 reference attention |
| `kv4_hopper/kernels/` | Triton baselines (BF16 and 4-bit) |
| `kv4_hopper/calib/` | calibration files bundled with the pip package (seven models) |
| `integrations/vllm_plugin/` | the vLLM plugin (`kv4_vllm`) |
| `baselines/` | bindings for baselines that are not pip packages (BitDecoding, vLLM PR #53060) |
| `bench/` | kernel benchmarks, vLLM benchmarks, accuracy evaluations, analysis scripts |
| `slurm/` | the batch scripts used to run everything (see below) |
| `results/` | result files (CSV / TXT / small JSON) the report's tables are built from |
| `tests/` | format tests (CPU) and kernel-vs-reference tests (GPU) |
| `paper/v2/` | LaTeX source of the report, version 2 (the arXiv source package plus `refs.bib`) |
| `paper/` | LaTeX source of version 1, bibliography and figure script |

## Quick start

On a Hopper GPU, with vLLM 0.33. The plugin has been tested on H200; H100 has the same architecture (sm_90a) but
has not been tested with the plugin yet.

The plugin itself is a wheel of about 3 MB. In an environment that already has vLLM 0.33.x, `pip install kv4-hopper`
adds only that. With any other vLLM version, pip replaces vLLM and its torch with the 0.33 versions (several GB),
so install it in a new virtual environment then.

```bash
pip install vllm==0.33.0 kv4-hopper
python -m kv4_vllm.check --model meta-llama/Llama-3.1-8B   # needle check against a BF16 KV cache
kv4-compare --model meta-llama/Llama-3.1-8B                # one decode step: vLLM FP8 KV vs the plugin
kv4-bench                                                  # the report's kernel table on your GPU
```

Each of these starts its own engine or kernels on the GPU: run them one at a time, while no `vllm serve` holds the
GPU's memory. Then serve with the 4-bit cache:

```bash
vllm serve meta-llama/Llama-3.1-8B --kv-cache-dtype ultraquant_4bit --block-size 64
```

`meta-llama/Llama-3.1-8B` is gated on Hugging Face: accept its license on the model page and run `hf auth login`
first. `Qwen/Qwen2.5-7B-Instruct` also has a bundled calibration file and needs no access request.

The package ships the report's recipe as the default and calibration files for seven models; other models need
`kv4-calibrate` first (`pip install "kv4-hopper[calib]"`; 0.2.1 or newer, 0.2.0's `kv4-calibrate` also needed
`accelerate`).
Requirements, limits and options: [PyPI page](https://pypi.org/project/kv4-hopper/).

### From the source tree

```bash
python -m pytest -q tests/test_formats.py        # CPU: formats against the reference
python -m pytest -q tests/test_kernels.py        # GPU (sm_90a): kernels against the reference
```

The vLLM plugin, in an environment with vLLM 0.33.0:

```bash
pip install --no-deps -e integrations/vllm_plugin
export PYTHONPATH=$PWD:$PWD/integrations/vllm_plugin TORCH_CUDA_ARCH_LIST=9.0a

# once per model: calibration constants (tensor scales and the static K mean). Files for the ten models of the
# report are in results/calib/ (see its README) and on Hugging Face, ThomasZhangNEU/kv4-hopper-calib;
# this regenerates one or makes one for another model:
python bench/calib_kv.py --model meta-llama/Llama-3.1-8B --out results/calib/Llama-3.1-8B.pt

# the recipe used for every accuracy number in the report
export KV4_VLLM=1 KV4_CALIB=results/calib/Llama-3.1-8B.pt KV4_FORMAT=nvfp4 KV4_KMEAN=1 KV4_SINKS=1 KV4_BOUNDARY=0
vllm serve meta-llama/Llama-3.1-8B --kv-cache-dtype ultraquant_4bit --block-size 64
```

`KV4_VLLM=0` turns the plugin off. `bench/vllm_kv4_check.py` is a quick end-to-end correctness check.

## Reproducing the report

The runs were made on a Slurm cluster. The scripts in `slurm/` load modules and keep environments and model caches
under `/scratch/$USER`; adapt those lines to your machine. Every speed comparison in the report was run with both
configurations in the same job on the same node, and the scripts are written that way. Section numbers refer to
version 2 of the report.

| Report (version 2) | Scripts |
|---|---|
| Instruction counts and SASS, three-GPU check (Section 3) | `slurm/build_nvbit.sbatch`, `slurm/nvbit.sbatch`, `bench/nvbit_summary.py`; `slurm/sass_dump.sbatch`, `bench/sass_count.py` |
| Kernel speed against XQA, FlashAttention-4 FP8 and other 4-bit kernels (Section 6, Appendix E) | `slurm/final_table.sbatch`, `bench/final_table_recipe.py`, `slurm/fa4_kernel.sbatch`, `bench/fa4_fp8_bench.py` (also `--part bitdecoding`), `bench/foscar_compare.py`, `bench/lmdeploy_step.py` |
| 4-bit K and V on FP8 tensor cores, C1 and C2 (Section 7) | `slurm/k8g8_final.sbatch`, `bench/k8g8_bench.py`, `slurm/c2_check.sbatch`, `bench/c2_check.py` |
| Pure decode per step in vLLM (Section 8) | `bench/vllm_forward_matrix.py`; FlashAttention-4 FP8 inside vLLM: `slurm/fa4_vllm_forward.sbatch`, `bench/vllm_forward_fa4.py` |
| End to end and throughput, 64 × 32K (Section 8) | `slurm/vllm_bench.sbatch`, `slurm/vllm_bench_paper.sbatch` |
| Serving: 600-s bursts and steady-state runs (Section 8, Appendix C) | `slurm/vllm_serve.sbatch`, `bench/analyze_serve.py` (bursts), `bench/analyze_steady.py` (steadiness, noise-model check), `bench/make_serve_tables.py` (capacity and steady-state tables) |
| Accuracy offline (Section 9, Appendix G) | `slurm/accuracy.sbatch`, `bench/accuracy_kl.py`, `bench/longbench.py`, `bench/ruler_lite.py`, `bench/reasoning_eval.py` |
| Accuracy in vLLM, including 120K (Section 9, Appendix G) | `bench/vllm_reasoning_check.py`, `bench/vllm_ruler.py`, `bench/vllm_prompt_ppl.py`, `bench/paired.py`, `bench/analyze_reasoning_runs.py` |
| Layer 0 in Qwen2-family models (Appendix B) | `bench/layer0_metric.py`, `bench/real_kv_check.py` |
| Findings reported to vLLM (Appendix D) | `slurm/pr67789_check.sbatch`, `bench/debug/pr67789_check.py`, `bench/debug/uq_prefix_bug.py` |
| Per-kernel profiles, prefill gap (Appendix E) | `bench/debug/vllm_decode_profile.py`, `bench/prefill_profile.py` |

`repro/README.md` lists, for every table and figure of version 1 and for the additions up to 11-24, the result files,
the analysis script and the Slurm jobs behind its numbers, with each job's `sbatch` line as Slurm recorded it;
`repro/reproduce.sh <label>` prints (or, with `--submit`, submits) the jobs for one label, e.g. `tab:xqa`.

For version 2, every table and figure is mapped to its result files, analysis script and jobs in the card of the
Hugging Face dataset [ThomasZhangNEU/kv4-hopper-results](https://huggingface.co/datasets/ThomasZhangNEU/kv4-hopper-results)
(the same files as `results/`, tag `arxiv-v2`, with a table preview in the browser), so each number can be checked
without a GPU.

Comments in the scripts carry the date they were written or changed (e.g. `11-17:`).

## Tests

| Suite | Where | What it checks |
|---|---|---|
| `python -m pytest` | any machine (CI: every push and PR) | storage formats, packing, reference attention; GPU tests skip |
| CI `cuda` job | GitHub runner, no GPU | every CUDA kernel compiles for sm_90a with nvcc 13.2 and torch 2.14 cu130 (`tools/build_kernels.py`) |
| `slurm/gpu_tests.sbatch` | one H100 / H200 | Triton and CUDA kernels against FP32 references (ragged lengths, shuffled pages, sinks, 4 and 8 query heads per KV head, quantize-on-write byte-exact against the offline packing); the vLLM plugin with the full recipe on prefix-cache hits and chunked prefill (the vLLM #46461 / #67789 triggers, 4 needles each) |

```bash
sbatch -J kv4test -p gpu-short --gres=gpu:h200:1 --export=ALL,KV4_COMMIT=$(git rev-parse --short HEAD) slurm/gpu_tests.sbatch
# last line of logs/kv4test-<job>.out: GPU TESTS PASSED / FAILED
```

## License

Apache License 2.0 (see `LICENSE`). `baselines/pr53060/` holds unmodified files from vLLM PR #53060, also
Apache-2.0 (see `NOTICE`).

## Citation

If you use `kv4-hopper`, its kernels or its results, please cite the report (GitHub's "Cite this repository" button,
from `CITATION.cff`, gives the same entry):

> Jian Zhang. *Fast 4-bit KV-Cache Decoding on Hopper GPUs Without FP4 Hardware.* arXiv:2611.30027, 2026.

```bibtex
@misc{zhang2026kv4hopper,
  title         = {Fast 4-bit {KV}-Cache Decoding on Hopper {GPUs} Without {FP4} Hardware},
  author        = {Zhang, Jian},
  year          = {2026},
  eprint        = {2611.30027},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2611.30027},
  url           = {https://arxiv.org/abs/2611.30027}
}
```

If you compare against these numbers, please state the report version (v2 or later) and the GPU, driver, CUDA and
vLLM versions listed in it: kernel times on Hopper change with each of them.
