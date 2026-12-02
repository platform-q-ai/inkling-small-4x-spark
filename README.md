# Inkling 2 Small on Four DGX Sparks

Lossless patches on top of [kindlingai/gr8](https://github.com/kindlingai/gr8) (`v1.8.0`, MIT) that turn four NVIDIA DGX Sparks (GB10, switchless 200G RoCE ring) into a **full 1M-context (`1,048,576`) exact-BF16 reasoning server** for Thinking Machines Lab's [Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small).

![Inkling 2 Small on four DGX Sparks results](docs/inkling-small-4x-spark.png)

Designed as the long-context reasoning orchestrator counterpart to [platform-q-ai/inkling-mini-5090](https://github.com/platform-q-ai/inkling-mini-5090) (~505 tok/s single stream on one RTX 5090): keep entire repositories and long reasoning chains in **1M exact BF16 context** on the Sparks while farming out fast edits and tool execution to Mini.

## Results (1M BF16 context, 1.8 GHz locked, zero precision loss)

Measured with `gr8bench` (`temperature=0`, `reasoning_effort=low`, 4 runs per decode workload, cold salted prompts for prefill) on four DGX Sparks in a switchless 200G RoCE ring (`SHAPE=ring`, `MTP=7`, `CAP=1048576`, `SESS=1`, `--prefill 4096`) with GPU and CPU clocks capped at `1.8 GHz`.

### Single-stream decode

| Workload (4 runs) | Baseline (iter 0) | Patched (1M BF16) | Speedup | Accept / tok per step |
| --- | ---: | ---: | ---: | --- |
| **Code** | `19.2 tok/s` | **`62.2 tok/s`** | **3.24×** | `0.74` · `4.67 tok/step` (`69.7 ms/step`) |
| **Prose** | `11.3 tok/s` | **`38.2 tok/s`** | **3.38×** | `0.39` · `2.33 tok/step` (`60.5 ms/step`) |
| **Structured** | `~26 tok/s` | **`85.0 tok/s`** | **~3.27×** | `0.85` · `5.64 tok/step` (`66.6 ms/step`) |
| **Counting** | `~31 tok/s` | **`96.3 tok/s`** | **~3.11×** | `0.91` · `6.56 tok/step` (`68.5 ms/step`) |

### Cold prefill & post-prefill decode

| Prompt length | Baseline prefill | Patched prefill (TTFT) | Speedup | Decode after prefill | Warm cached TTFT |
| --- | ---: | ---: | ---: | ---: | ---: |
| **8k tokens** | `197 tok/s` (`~41 s`) | **`1,336 tok/s`** (`6.10 s`) | **6.78×** | **`35.7 tok/s`** | `0.37 s` |
| **32k tokens** | `185 tok/s` (`~177 s`) | **`1,398 tok/s`** (`23.41 s`) | **7.56×** | **`33.4 tok/s`** | `0.56 s` |
| **128k tokens** | `~109 tok/s` (`~1,200 s`) | **`1,256 tok/s`** (`104.31 s`) | **11.52×** | **`26.8 tok/s`** | — |

### Why full 1M BF16 context fits on four 128 GB Sparks

Only **9 layers** use global attention (**8** in the 48-layer trunk + **1** in the 5-layer MTP drafter); all other 44 layers use fixed `1,024`-token sliding windows. At `TP=4` (`2` KV heads/rank, `head_dim = 128`), all 9 global layers combined take `9 KiB / token` per Spark = **`9.00 GiB`** for the full `1,048,576`-token BF16 KV cache. After boot + CUDA graph capture + 128k prefill, **`1.3–2.1 GiB`** unified RAM remains free on every Spark with zero OOM warnings (use `CAP=524288` if you prefer `6.5–6.8 GiB` free headroom).

### Thermals & power (`1.8 GHz` cap vs. uncapped GPU)

| Clock policy | Code / Prose | 32k / 128k Prefill | Peak GPU temp | Peak ACPI temp | Peak GPU power |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`1.8 GHz` cap (1M BF16, default)** | **`62.2 / 38.2 tok/s`** | **`1,398 / 1,256 tok/s`** | **`52–57 °C`** | **`59–71 °C`** | **`~25–28 W`** (`16 W` decode) |
| Uncapped GPU (`2.4–3.0 GHz`, iter 9) | `60.9 / 37.1 tok/s` | `1,453 / 1,356 tok/s` | `76 °C` | `80 °C` | `~61 W` |

Because single-stream decode on GB10 is LPDDR5X-bandwidth-bound (~6.9 GB streamed per verify step + 114 RoCE ring collectives → ~65–68 ms/step hardware floor at 1.8 GHz), staying locked at `1.8 GHz` cuts peak power more than 2× and GPU temp by ~20 °C while our software changes beat uncapped iteration 9 on every decode workload.

### Precision verification

- **Official `gr8` 16-sequence top-20 KL check (`kl.compare`, 4,096 positions):** `mean KL = 0.008189377`, `p95 = 0.0378`, `top-1 diff = 2.78%` (unchanged across iterations 9–13c).
- **Greedy head parity (`scripts/verify_greedy_parity.py`):** **5/5 (640/640 tokens)** exact character-for-character match between the `head2` 2-bit-screened exact-BF16-rescored head (`logprobs=false`) and full-vocab BF16 (`logprobs=true`).
- Native trunk weights (`NVFP4` L0–39 / `MXFP8` L40–47 / `BF16` attention, router, norms, embeddings, LM head, vision), `BF16` KV cache, `BF16` prefill attention, and FP32-accumulated BF16 cross-rank reductions are all untouched.

## Patch series (`patches/`)

Applied cleanly on top of [`kindlingai/gr8`](https://github.com/kindlingai/gr8) commit `f23ab483e68a59ec4903685d24b0ce517680a65e` (`v1.8.0+1`):

| Patch | Summary |
| --- | --- |
| `0001` | Forward-port `--ring` / `--ring-devs` switchless RoCE ring support for `ink2` to `gr8 v1.8.0` |
| `0002` | Allow `SHAPE=ring` for `ink2` in `tools/launch/options.py` |
| `0003` | 8× MoE RDMA reduction via local FP32 combine (`k_combine_f32`) + fused rank-order AR sum (`k_ink2_ar_sum_bf16`) + stage profiling |
| `0004` | Extend warp-parallel `k_pick_warp` and single-block `k_plan_fast_512` to `NE <= 512` (`NE = 384`, router `42.9 → 1.27 ms`) |
| `0005` | `NT=8` MoE prefill + dead-column skip + zero-copy direct RDMA send + TP=4 INT8 MTP `wo`/`down` |
| `0006` | `GQA = 6` grouped FlashDecode TC (`16-bit hi+lo` exact BF16 `P@V`), `rel_proj_t` on TP>1, `GQA = 6` grouped MTP attn, TP=4 INT8 MTP body & 16-byte device greedy MTP argmax, pinned host buffers |
| `0007` | Bit-exact flat FP32 Reduce-Scatter + BF16 All-Gather prefill fabric (2.67× less ring RDMA), `GQA = 6` `PF_ATTN_V2`, cuBLAS prefill router |
| `0008` | Balanced 2×/2× bidirectional TP=4 ring relay (1.5× ring BW), 90 KiB `attn_res_fast` (`D = 8..9`), skip redundant Split-K (`tiles >= 192`) |
| `0009` | TP=4 CUDA graphs (device `d_step` + fabric parity cache), TP=4 device greedy trunk argmax, fused router Split-K reduce-pick, opt-in `GR8_INK2_MTP_Q4` |
| `0010` | Chunked (`MAX_M = 4`) 2-bit block-32 proxy screen + exact native BF16 top-128 rescore for greedy trunk `lm_head` (`engine/kernels/ink2_head2.cuh`, 2.5×–4.8× faster, 5/5 greedy parity) |

## Quickstart

### 1. Build the patched engine binary (on one DGX Spark)

Stop any running inference container first so unified RAM is free for `nvcc`, then run:

```bash
git clone https://github.com/platform-q-ai/inkling-small-4x-spark
cd inkling-small-4x-spark
./scripts/build.sh
```

This clones upstream `kindlingai/gr8` at `f23ab48`, applies `patches/0001`–`0010`, builds `MODEL=ink2`, and places `g6m4_ink2` and `options.py` in `./out/`.

### 2. Deploy and run on all four DGX Sparks

Copy `./out/g6m4_ink2` and `./out/options.py` (along with `compose.yaml` and `.env`) to all four Sparks:

```bash
cp .env.example .env
# Edit PEERS (ring order, first IP = head serving :8100) and MODEL_DIR (/path/to/Inkling-2-Small)
docker compose up -d
```

The cluster boots in ~72 s (`~2.6–3.1 GiB` free RAM at idle, `~1.3–2.1 GiB` after full CUDA graph capture + 128k prefill) and serves an OpenAI-compatible API at `http://<head-ip>:8100/v1`, model `inkling-2-small` (`max_model_len: 1,048,562`).

### 3. Verify greedy parity

```bash
python3 scripts/verify_greedy_parity.py --url http://<head-ip>:8100/v1
```

## Credits & License

Licensed under the **MIT License** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

Full attributions are in [CREDITS.md](CREDITS.md) — huge thanks to **[KindlingAI / gr8](https://github.com/kindlingai/gr8)** (`gr8 engine contributors`, MIT), **[Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Small)** (Inkling 2 Small, Apache-2.0), **[Basalt](https://github.com/jesdga95/basalt)** (Jesús Gulfo, MIT), **[TensorFold](https://github.com/ashhart/TensorFold)**, and **[Strata](https://github.com/Niko1221/Strata)**.
