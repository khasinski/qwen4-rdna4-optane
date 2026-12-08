# Ceilings — Qwen4-35B-A3B on RX 9070 XT + 62 GiB DDR5-5600 + Optane P4800X

## Measured hardware (NOT spec sheets)

| quantity | measured | method |
|---|---:|---|
| DRAM read bandwidth | **82.1 GB/s** | 8 GiB buffer, OpenMP sum, best of 5, 20 threads (81.3 at 8 threads) |
| DDR5-5600 dual-channel theoretical | 89.6 GB/s | — (we are at 92% of it) |
| Optane seq read | **2.32 GB/s** | fio, bs=1M, QD32, O_DIRECT, 10 s |
| Optane random 4K QD1 | **30.5k IOPS, 31.8 us avg, 67 us p99** | fio, bs=4k, QD1, psync, O_DIRECT |
| Optane random 4K QD32 x4 | **281k IOPS, 1.15 GB/s** | fio, bs=4k, QD32, numjobs=4 |
| VRAM bandwidth | NOT YET MEASURED | needs a device copy; no clpeak/rocm_bandwidth_test installed |
| GPU peak FLOPS | NOT YET MEASURED | needs a large GEMM |

Ratios that drive every decision: **Optane seq is 35x slower than DRAM**; Optane random 4K at
depth is 71x slower. DRAM is the only viable home for anything read per token in bulk.

## Model architecture (Qwen/Qwen4-35B-A3B config.json)

- 40 layers: **30 linear-attention + 10 full-attention** (`full_attention_interval: 4`) — hybrid,
  so only 10 layers hold real KV. This is why 500K context fits on 24 GB in the sybil recipe.
- hidden 2048, head_dim 256, 16 attention heads.
- **256 experts per layer, top-8** => 10,240 routed expert instances; `moe_intermediate_size` 512.
- Hyper-connections (`hc_count` 4, `hc_lowrank` 256); sparse attention indexer (`indexer_budget` 2048).
- **MTP: 1 full-attention draft layer** — built-in speculative decoding available.
- n-gram: `ngram_size` 3, `ngram_vocab_size_base` 10,000,000, `heads_per_ngram` 8.
  The sybil recipe measures this table at **41 GB** and streams it from SSD per token.
- max_position_embeddings 1,048,576. Multimodal (`Qwen4MoeForConditionalGeneration`).

## First-order decode ceiling (FROM CONFIG MATH, not checkpoint tensors — must be redone
## against real tensor sizes, which is what the skill requires)

Routed expert params: 40 x 256 x 3 x 2048 x 512 = 32.2e9. Per token only top-8/256 = 1/32 is read.

| component | bytes/token @ 4bpw experts | @ 3bpw experts |
|---|---:|---:|
| routed experts (1/32 of 16.1 / 12.1 GB) | 0.50 GB | 0.38 GB |
| dense (linear-attn, full-attn, shared expert, router, hyper-conn) | ~0.76 GB | ~0.60 GB |
| LM head (~248K vocab x 2048) | ~0.38 GB | ~0.38 GB |
| **total per target token** | **~1.64 GB** | **~1.36 GB** |

Sanity check: the skill's Ornith example (same 40-layer 30+10 hybrid, 256 experts top-8, 4 bpw)
totals 1.648 GB/token. Ours lands on 1.64. The analogy holds.

### Ceilings at the measured 82.1 GB/s, experts resident in DRAM

| mode | GB per emitted token | ceiling |
|---|---:|---:|
| 4bpw, no speculation | 1.64 | **50 tok/s** |
| 4bpw + 1 MTP draft, a ~ 1.85 | ~1.38 | **59 tok/s** |
| 3bpw, no speculation | 1.36 | **60 tok/s** |
| 3bpw + 1 MTP draft, a ~ 1.85 | ~1.15 | **71 tok/s** |

### Why NOT to stream experts from Optane
Same bytes at 2.32 GB/s instead of 82.1 GB/s: **1.4 tok/s**. Confirmed by measurement, not opinion.

### Why the n-gram table IS the right Optane tenant
It is 41 GB (will not fit beside anything else) and it is a sparse lookup: a handful of rows per
token, not a bulk stream. That is the one access pattern where Optane's 31.8 us / 281k IOPS beats
NAND by a wide margin and where DRAM residency cannot be afforded anyway.

## Open blockers

1. **ROCm on the host is broken**: `rocm-smi` fails with `Fail to open libdrm_amdgpu.so`;
   `rocminfo` not installed. Vulkan 1.4.363 / Mesa 26.3.1 works.
2. **No sybil recipe covers RDNA4.** Their validated stacks are CUDA (RTX 3090, H200, Strata via
   tinygrad NV) and Intel XPU (Arc B70, B390). gfx1201 would be original work.
3. VRAM bandwidth and GPU peak FLOPS still unmeasured, so prefill ceilings cannot be computed yet.

## Media A/B (measured 2026-12-07, identical fio protocol, through a FILE on each filesystem,
## caches dropped before every job; psync at QD1 for true latency, io_uring where depth > 1)

| job | Optane P4800X (ext4, Gen3 x4) | WD_BLACK SN850P (btrfs, Gen4) | ratio |
|---|---|---|---|
| seq 1M QD32 | 2,360 MB/s | **6,939 MB/s** | WD 2.9x |
| rand 4K QD1 | **33,025 IOPS / 29.7 us** | 12,239 IOPS / 80.6 us | Optane 2.7x |
| rand 4K QD1 p99 | **55.6 us** | 187.4 us | Optane 3.4x |
| rand 4K QD32x4 | 524,497 IOPS / 2,148 MB/s | **803,982 IOPS / 3,293 MB/s** | WD 1.5x |
| rand 64K QD1 | **15,636 IOPS / 1,025 MB/s** | 6,866 IOPS / 450 MB/s | Optane 2.3x |

**The media split by queue depth, not by "Optane is faster".** At depth the NAND drive wins on
both sequential and random throughput: it is a Gen4 drive with far more internal parallelism,
while the P4800X is Gen3 x4 and bandwidth-capped. At QD1 — one outstanding dependent request,
which is what a per-token table lookup looks like — Optane wins on IOPS, mean latency and most
of all on the p99 tail.

So "n-gram table on NVMe" needs a qualifier: if the engine issues a few dependent lookups per
token (latency-bound, shallow queue) Optane should win; if it streams rows in bulk with a deep
queue, the NAND drive should win. Which regime llama.cpp's `--lazy-mode` actually produces is
an empirical question, and it is the one this machine can answer.

Confounds to state when publishing: different filesystems (ext4 vs btrfs) and different PCIe
generations (Gen3 x4 vs Gen4 x4). Both are the drives as the user actually runs them.

## HEADLINE RESULT — Optane vs NAND NVMe for streaming an oversized MoE model

Qwen4 fits in RAM on this machine, so it cannot answer the media question. Qwen3.8-Flash-Next
UD-IQ1_S (66.4 GB) can: it is larger than the whole 62 GiB of RAM. Same model file byte for
byte on both media, same engine, same card, same launch; only the storage path differs. Caches
dropped before every run. Arms interleaved (wd, opt, wd, opt, ...) so any machine drift hits
both equally. Three repetitions each. The RAM cap is a hard cgroup limit on the container.

| RAM cap | medium | decode median | spread | disk read during decode | load |
|---|---|---:|---|---:|---:|
| 48 GB | WD SN850P | 14.28 tok/s | 14.27-14.42 | 4.0 MB/s | 10.5 s |
| 48 GB | Optane P4800X | 14.54 tok/s | 14.27-14.54 | 1.0 MB/s | 16.7 s |
| 24 GB | WD SN850P | 2.70 tok/s | 2.47-2.85 | 95.7 MB/s | 14.5 s |
| 24 GB | Optane P4800X | **10.18 tok/s** | 10.10-10.25 | **437.1 MB/s** | 18.7 s |

**Two regimes, opposite answers.**

1. **While the working set fits, the medium does not matter at all.** At a 48 GB cap the two
   media are within 1.8%, which is inside the Optane arm's own run-to-run spread. The engine
   touches the disk at 1-6 MB/s. Note also that a 66.4 GB model runs at 14.3 tok/s under a
   48 GB cap while resident at only ~35.7 GiB: with top-k routing the *hot* expert set is far
   smaller than the checkpoint, so "the model is bigger than RAM" does not imply disk-bound.

2. **Once it must stream, Optane is 3.8x the NAND drive.** At a 24 GB cap: 10.18 vs 2.70 tok/s.
   The disk rates explain it — Optane sustains 437 MB/s of this access pattern against the
   WD's 96 MB/s, 4.5x, which converts almost one-for-one into decode speed. The WD arm is also
   the noisier of the two (14% spread vs 1.5%), consistent with NAND read-latency variability.

**And the NAND drive wins every deep-queue microbenchmark on this same machine** — 6.9 GB/s
sequential against 2.4, 804K IOPS at QD32 against 524K. It loses by 4x in the real workload
because llama.cpp's on-demand tensor reading is latency-bound at shallow queue depth, which is
exactly the regime the fio QD1 numbers predicted (Optane 2.7x the IOPS, 3.4x better p99). The
microbenchmark that matters is the one that matches the access pattern; peak bandwidth does not.

**So "n-gram table on NVMe" deserves a qualifier.** Whether the medium matters depends on
whether the working set fits; when it does not, Optane-class storage is worth about 4x over
good NAND, and no amount of sequential bandwidth substitutes for the latency.

Caveats to carry into any publication: different filesystems (ext4 on the Optane, btrfs on the
WD) and different PCIe generations (Gen3 x4 vs Gen4 x4) — the WD has the faster link and still
loses. The 24 GB cap is synthetic: it is how we forced the streaming regime on a model we have,
rather than waiting for one that overflows 62 GiB on its own. Loading is the one thing the WD
wins (10.5 s vs 16.7 s), as its sequential advantage predicts.

### Second, independent confirmation: GLM-5.3-Flash (93 GB) at the realistic 48 GB cap

The Qwen3.8 result needed a synthetic 24 GB cap to force the streaming regime. GLM-5.3-Flash
UD-IQ1_S is 93 GB against 62 GiB of RAM, so streaming is mandatory at the 48 GB cap that was
actually agreed. Same protocol: interleaved, 3 reps, caches dropped, hard cgroup cap.

| medium | decode median | spread | disk read while decoding | load |
|---|---:|---|---:|---:|
| WD SN850P | 1.00 tok/s | 0.87-1.10 (**23%**) | 418 MB/s | 29.0 s |
| Optane P4800X | **3.37 tok/s** | 3.31-3.42 (**3%**) | 886 MB/s | 43.5 s |

**3.37x**, against 3.8x on the other model at the other cap. The effect reproduces across
models and pressure levels, which is what makes it worth publishing.

Two details worth carrying: Optane sustains **886 MB/s of this random pattern** (far under its
2.36 GB/s sequential, as expected), and the **WD arm's spread is 23% against Optane's 3%** —
NAND read-latency variability shows up directly as jitter in tokens per second. For an
interactive system that steadiness is a second, separate benefit.

