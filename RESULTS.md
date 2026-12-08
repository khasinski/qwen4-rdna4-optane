# Qwen4-35B-A3B and oversized MoE models on an RX 9070 XT + Intel Optane P4800X

Measured results from one hill-climb run with the
[`inference-optimisation`](https://github.com/sybil-solutions/inference-optimisation-skill)
skill @ `fda968e7`, 2026-12-07/08.

Method, as the skill prescribes: ceilings computed before tuning, one change per experiment,
controls interleaved on both sides of every candidate, medians of >= 6 samples, token counts
from the server's own usage stats, every result logged including the failures.

Raw data in this repository:

| file | what |
|---|---|
| `PLAN.md` | the experiment log: 31 numbered experiments, each with its verdict and the reason |
| `THEORY.md` | ceilings (bytes/token / measured bandwidth) and the media baselines |
| `ledger.jsonl` | one line per run, written by the skill's `bench.py` (32 runs) |
| `configs/` | one file per run |
| `best-config.json` | the winning configuration |

Home paths, the username, the hostname, drive serial numbers and filesystem UUIDs are replaced
by placeholders. `mem_peak_gib` in the ledger is **not** comparable across runs: the memory
probe went through three wrong versions (cgroup `memory.current`, then `RssAnon`, then `Pss`)
and the ledger holds values from all three. The memory figures to trust are the ones measured
directly: VRAM from sysfs, and the cgroup cap.

---
## 1. The machine

| | |
|---|---|
| GPU | Radeon RX 9070 XT, Navi 48, **gfx1201** (RDNA4), 15.92 GiB VRAM, RADV / Mesa 26.3.1 |
| CPU | i7-12700K, 8P+4E, 20 threads |
| RAM | 62 GiB, 2x32 GiB DDR5-5600 dual channel — **measured 82.1 GB/s read** (92% of theoretical) |
| Offload | Intel Optane **P4800X 750 GB**, PCIe 3.0 x4, ext4, 0% wear, 112 TB written |
| Bulk | WD_BLACK SN850P 4 TB, PCIe 4.0, btrfs |
| OS | Bazzite / Fedora Atomic 45, kernel 7.3.6 |
| Engine | `ghcr.io/ggml-org/llama.cpp:server-vulkan` build 13043 (`6606b17dd`), rootless podman |

Two things make this worth reporting to the registry: **no sybil recipe covers RDNA4** (the
validated stacks are CUDA and Intel XPU; the open AMD bounty is for RDNA3), and this host has
**both** an Optane and a NAND NVMe on the same board, which lets the media question be answered
with a controlled A/B rather than an opinion.

Host ROCm is broken here (`rocm-smi` fails on `libdrm_amdgpu.so`, `rocminfo` not installed), so
everything below runs on the Vulkan backend with no host packages and no `rpm-ostree` layering.
`-dev Vulkan0` has to be explicit: the Intel iGPU also enumerates as a Vulkan device and will
silently take layers.

---

## 2. Headline: does Optane beat NAND for LLM offload?

**Only when the model actually has to stream — and then by about 4x.**

Qwen3.8-Flash-Next UD-IQ1_S (66.4 GB) is bigger than all 62 GiB of RAM. The same file, byte for
byte, on both media; same engine, card and launch; caches dropped before every run; arms
interleaved; three repetitions each; RAM capped with a hard cgroup limit.

| RAM cap | medium | decode median | spread | disk read while decoding | load |
|---|---|---:|---|---:|---:|
| 48 GB | WD SN850P | 14.28 tok/s | 14.27-14.42 | 4.0 MB/s | 10.5 s |
| 48 GB | Optane P4800X | 14.54 tok/s | 14.27-14.54 | 1.0 MB/s | 16.7 s |
| 24 GB | WD SN850P | 2.70 tok/s | 2.47-2.85 | 95.7 MB/s | 14.5 s |
| 24 GB | Optane P4800X | **10.18 tok/s** | 10.10-10.25 | **437.1 MB/s** | 18.7 s |

- **Working set fits -> the medium is irrelevant.** 1.8% apart at a 48 GB cap, inside the
  Optane arm's own spread. Worth noting on its own: a 66.4 GB checkpoint runs at 14.3 tok/s
  resident in only ~35.7 GiB, because top-k routing keeps the hot expert set far smaller than
  the file. "Bigger than RAM" does not mean "disk-bound".
- **Working set does not fit -> Optane is 3.8x.** 10.18 against 2.70 tok/s. The disk rates
  explain it: 437 vs 96 MB/s of this access pattern, 4.5x, converting nearly one-for-one.

**Confirmed independently on a second model, at the cap that was actually agreed.** The run
above needed a synthetic 24 GB cap to force streaming. GLM-5.3-Flash UD-IQ1_S is 93 GB against
62 GiB of RAM, so streaming is mandatory at 48 GB:

| medium | decode median | spread | disk read while decoding | load |
|---|---:|---|---:|---:|
| WD SN850P | 1.00 tok/s | 0.87-1.10 (**23%**) | 418 MB/s | 29.0 s |
| Optane P4800X | **3.37 tok/s** | 3.31-3.42 (**3%**) | 886 MB/s | 43.5 s |

**3.37x here, 3.8x there** — two models, two pressure levels, same conclusion. And Optane is far
*steadier*: 3% run-to-run spread against the WD's 23%. NAND read-latency variability shows up
directly as jitter in tokens per second, which for an interactive system is a second and
separate benefit.

**The counterintuitive part:** the NAND drive wins every deep-queue microbenchmark on this same
machine — 6.9 GB/s sequential vs 2.4, and 804K IOPS at QD32 vs 524K — and still loses the real
workload by 4x. llama.cpp's on-demand tensor reading is **latency-bound at shallow queue
depth**, which is the one regime where Optane leads: at QD1 it does 2.7x the IOPS and has 3.4x
better p99 latency (55.6 us vs 187.4 us). The microbenchmark that predicts the outcome is the
one that matches the access pattern; peak bandwidth does not.

So the registry's "experts in system RAM, n-gram table on NVMe" guidance is right in shape but
under-specified: **which** NVMe is worth a factor of four once streaming starts.

Media microbenchmarks, identical fio protocol through a file on each filesystem:

| job | Optane P4800X (ext4, Gen3 x4) | WD SN850P (btrfs, Gen4) |
|---|---|---|
| seq 1M QD32 | 2,360 MB/s | **6,939 MB/s** |
| rand 4K QD1 | **33,025 IOPS / 29.7 us** | 12,239 IOPS / 80.6 us |
| rand 4K QD1 p99 | **55.6 us** | 187.4 us |
| rand 4K QD32x4 | 524,497 IOPS / 2,148 MB/s | **803,982 IOPS / 3,293 MB/s** |
| rand 64K QD1 | **15,636 IOPS / 1,025 MB/s** | 6,866 IOPS / 450 MB/s |

---

## 3. Qwen4-35B-A3B: baseline to best

Constraints agreed up front: 128K context stable, ~48 GB RAM cap, labelled-lossy quantisation
allowed, single-user (c1) decode as the metric.

| metric | baseline | best | ceiling | % of ceiling |
|---|---:|---:|---:|---:|
| c1 decode | 31.69 tok/s | **47.40** | 59 (1 MTP draft) | **80%** |
| prefill 4K | 308.2 | 414 / **1040.6** with `-lm none` | not computed | — |
| prefill 32K | 380.7 | 513 / **1470.6** with `-lm none` | not computed | — |
| TTFT (short) | 267.8 ms | 251.6 ms | — | — |
| startup | 5.2 s cold | 5.1 s | — | — |

**+49.6% on decode**, measured against `ctl-a` (31.69), the single cleanest baseline run.
Against the median of all 13 clean-host controls (30.31, spread 6.2%) the same best config is
**+56%**, or 1.56x. I quote the more conservative figure. For scale, the hill-climb this skill
was distilled from finished at 55% of its own ceiling; this one reached 80%.

All report numbers were checked back against `ledger.jsonl` programmatically: 0 discrepancies.

What produced the gains, in order of size:

1. **MTP speculative decoding: +48 to +52%.** The separate `mtp-*.gguf` draft layer via `-md`.
   Far and away the largest lever.
2. **Draft length 2, not the default 3: +4% over the default.** Clean unimodal sweep —
   43.34 (d1), **47.40 (d2)**, 45.41 (d3), 40.77 (d4), 34.86 (d6). Longer drafts cost more to
   generate and verify than acceptance repays.
3. **Expert layers on the GPU: +11 to +17%.** `-ncmoe 24` beat `-cmoe` and `-ncmoe 27`, until
   VRAM ran out.
4. **`-lm none` (eager load): prefill x3.4, decode -7%.** A genuine trade, not a free win.

Two configs are defensible and the choice is the workload's:

```
decode-first (47.40 tok/s, prefill 414 / 513):
  -dev Vulkan0 -ngl 99 -ncmoe 27 -fa on -ctk q8_0 -ctv q8_0 \
  -c 131072 --parallel 1 -lzm auto \
  -md mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 2

agentic / long-prompt (43.92 tok/s, prefill 1041 / 1471):
  ...the same, plus -lm none
```

**Stability gate passed** on the decode-first config: needle retrieval **3/3** at a prompt of
86,111 tokens, no loop or failure flags.

**Concurrency, measured the way their `PROTOCOL.md` does it** (`--parallel 4`, KV pool split
four ways): c1 45.81, **c4 aggregate 56.96 tok/s — only 1.24x from one stream to four.** The
skill's own ceiling note predicts this: dense weights are read once per step for all streams,
but the *union* of routed experts grows with N, and at top-8 of 256 four streams can touch up
to 32 experts per step. This is a strong single-user server on this card and a weak multi-user
one, which is worth stating plainly in any recipe.

What limits further gains:

1. **VRAM.** 15.91 of 15.92 GiB in use at the best config. Every further expert layer would
   have to displace the KV cache or the draft model.
2. **GEMV kernel efficiency.** The best config moves ~1.38 GB per emitted token at 47.40 tok/s
   = 65 GB/s effective, against 82.1 GB/s of measured DRAM bandwidth. The last 20% is kernel
   work on RADV, which the skill puts outside config-lever scope.

---

## 4. Negative results and hardware notes

The skill treats these as the most reusable output, and two of them are the kind of thing that
costs someone else an evening.

1. **`nvme format --lbaf=3` on a P4800X (firmware E2010650) does not change the LBA format,
   and takes the drive offline.** The firmware advertises 4096 B as "Relative Performance:
   Best" and 512 B as "Good", so switching looks worthwhile. First attempt: EIO after the
   kernel's 60 s admin timeout. With `nvme_core.admin_timeout=1200`: ran 10m42s, exited 0 — and
   then the namespace reported 0 B, the controller stopped answering admin commands, and the
   kernel logged `Disabling device after reset failure: -4`. Recovered with a PCIe hot-remove
   plus bus rescan (`/sys/bus/pci/devices/.../remove` then `/sys/bus/pci/rescan`). **The sector
   format was unchanged.** Drive healthy afterwards: 0 critical warnings, 0 media errors, 0%
   wear. All measurements here are therefore at 512 B.
2. **`UD-IQ3_S` is 8.6% SLOWER than `UD-IQ4_XS`** (43.34 vs 47.40 tok/s) despite being 2.2 GB
   smaller and having a *higher* bandwidth ceiling (71 vs 59 tok/s). i-quant dequantisation in
   the RADV GEMV kernels costs more than the saved bytes. A decode ceiling that assumes pure
   bandwidth-bound behaviour will mislead on this card.
3. **`q4_0` KV is not a win** (-3.1%). It frees VRAM, but spending that VRAM on three more
   expert layers only gets back to parity (1.585x vs 1.595x of control). Equal speed, so the
   higher-quality `q8_0` KV config stays.
4. **A background disk writer costs ~18% of decode when weights are mmapped.** Interleaved
   controls drifted 31.69 -> 25.96 -> 25.80 the moment a 160 GB download started; the later two
   agree within 0.6%. The download's page-cache pressure evicts mmapped weight pages. `-lm none`
   should be immune. This is a real-world warning, not just a lab artefact.
5. **n=1 is not a result.** The first single-shot media pair read 5.72 (WD) vs 9.36 (Optane) and
   would have been published as +64%. Three interleaved repetitions put both arms at 14.3-14.5
   — the gap was entirely cold-start noise. The real effect only appears under memory pressure,
   and is 3.8x.
6. **The MTP lever does not transfer between models.** It is worth +48% on Qwen4-35B-A3B and
   **-16.6%** on Qwen3.8-Flash-Next (13.89 -> 11.59 tok/s, 3 interleaved reps each). The probe
   shows why it is not thrashing: resident memory rises 35.73 -> 39.55 GiB, exactly the draft's
   own weight, while disk traffic stays flat at ~1 MB/s. The draft is pure overhead that this
   model's acceptance rate does not repay. "Enable MTP" is not portable advice.

---

## 5. Oversized models

| model | UD-IQ1_S | vs 62 GiB RAM | result |
|---|---:|---|---|
| Qwen4-35B-A3B (IQ4_XS) | 32.0 GB | fits | 47.40 tok/s, tuned |
| Qwen3.8-Flash-Next | 66.4 GB | exceeds | **14.3 tok/s** at a 48 GB cap; 10.2 (Optane) / 2.7 (WD) at 24 GB |
| GLM-5.3-Flash | 93.1 GB | exceeds by 50% | **3.37 (Optane) / 1.00 (WD)** tok/s at a 48 GB cap |
| DeepSeek-V4.1-Flash | 233 GB | exceeds 3.7x | not attempted — see below |

Every one of them **runs**. Whether it is *usable* is a different question: Qwen4 at 47 tok/s is
a working daily driver; Qwen3.8-Flash-Next at 14 tok/s is usable for batch work; GLM at 3.4
tok/s on Optane is a curiosity, and at 1.0 tok/s on NAND it is not worth the electricity.

DeepSeek-V4.1-Flash UD-IQ1_S is 233 GB, 3.7x all of RAM. I started the download anyway and
**got 88 GB in before HuggingFace throttled this host to 5.7 kB/s** — control measurements the
same minute put the Cloudflare CDN at 7.0 MB/s, so the link was fine and the limit was HF's,
after roughly 450 GB of anonymous pulls in one night. The remaining 145 GB would have taken
months at that rate. The partial file is resumable and left in place.

Extrapolating the GLM result it would have landed near 0.3-0.5 tok/s on Optane, which is a
number whose only content is "technically yes". **Practical note worth passing on to them:**
anonymous HuggingFace downloads get rate-limited after a few hundred gigabytes, which matters
for anyone reproducing a recipe that needs several large quantisations. An HF token raises the
ceiling.

---


---

## 6. Reproducibility notes

- The Optane was blank and unpartitioned at the start; it is GPT + ext4 for these runs. The WD
  is btrfs. **This is a confound** — different filesystems and different PCIe generations
  (Gen3 x4 vs Gen4 x4) — stated here rather than hidden. Both are the drives as they are
  actually used on this machine.
- `nvme_core.admin_timeout` was raised to 1200 s for the `nvme format` attempt in section 4 and
  restored to 60 s afterwards.
- Engine pinned: `ghcr.io/ggml-org/llama.cpp:server-vulkan` build 13043 (`6606b17dd`),
  rootless podman, `--device /dev/dri`, host RAM capped by a cgroup limit.
- No power or clock changes were made, on either the GPU or the CPU, at any point.

### One measurement bug worth repeating

The config files had `EXTRA_ARGS=-dev Vulkan0 ...` **unquoted**. Sourced with `set -a`, bash
parses that as the assignment `EXTRA_ARGS=-dev` followed by an attempt to run `Vulkan0`, so the
systemd unit died with exit 127 in 10 ms. It stayed latent all evening because every benchmark
ran through `bench.py`'s own launch command and never through the unit. A server that was never
actually started is not a server that works.
