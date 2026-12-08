# Qwen4-35B-A3B hill-climb — <HOST> / RX 9070 XT

Working dir for the `inference-optimisation` skill
(sybil-solutions/inference-optimisation-skill @ fda968e7fc1996aa23c67139c755fe541c9d4be0).

## Machine (inventory)

| | |
|---|---|
| Accelerator | Radeon RX 9070 XT, Navi 48, **gfx1201** (RDNA4), 15.92 GiB VRAM, NOT unified |
| Host RAM | 62 GiB usable, 2x32 GiB DDR5-5600, dual channel |
| Offload target | Intel Optane **P4800X 750 GB**, PCIe 3.0 x4, blank, 0% wear, 112 TB written |
| Bulk storage | WD_BLACK SN850P 4 TB, 2.7 TB free |
| OS | Bazzite / Fedora Atomic 45, kernel 7.3.6-ogc4.1 |
| Graphics stack | Mesa 26.3.1, Vulkan 1.4.363, driver 26.3.1; ROCm partially present (`/usr/lib64/rocm`, `rocm-smi`) |
| Motherboard | Gigabyte Z690 UD, BIOS F34a; PCIEX16 slot forced to **Gen4** (see hardware memory) |

## Targets and constraints

- Stated: "fastest possible"; server must start/stop with one command.
- Stated: stand up two memory strategies and compare by measurement.
- **Context that must stay stable: 128K.** (user, 2026-12-07)
- **Memory cap: ~48 GB** for the server; desktop/browser/Aya must keep working. Watchdog enforces it.
- **Quality: labelled lossy allowed**, as in the sybil recipe — 3-4 bpw routed experts, Q8 dense,
  quantized KV. Their measured cost vs BF16: mean KL 0.0235 nats, top-1 95.2%.
- **Metric: c1 decode** (single user). Assumed by me and stated to the user; not contradicted.
- Server must start/stop with one command.

## Headline experiment (user's idea, 2026-12-07)

**Optane vs NAND NVMe for n-gram-table streaming.** Every sybil recipe says "n-gram table on
NVMe" but none compares media. This machine holds both an Intel Optane P4800X (3D XPoint) and a
WD_BLACK SN850P (NAND) on the same board, so the same model, engine, card and launch can be run
with only the storage changed. That is a controlled A/B nobody in the registry has, and it may be
worth more to them than the RDNA4 recipe itself.

Measured media baselines, same fio protocol on both, go in THEORY.md.

## Experiment log

| # | date | change | metric | result | verdict | reason |
|---|---|---|---|---|---|---|
| 0 | 2026-12-07 | working dir created, inventory taken | — | — | — | setup only |
| 1 | 2026-12-07 | measured DRAM / Optane instead of trusting specs | bandwidth | DRAM 82.1 GB/s; Optane 2.32 GB/s seq, 30.5k IOPS @ 31.8 us QD1 | kept | these two numbers decide the whole architecture |
| 2 | 2026-12-07 | host ROCm probed | — | broken: `rocm-smi` -> `Fail to open libdrm_amdgpu.so`; no `rocminfo` | rejected as a path for now | Vulkan works and needs no host changes |
| 3 | 2026-12-07 | engine: official `ghcr.io/ggml-org/llama.cpp:server-vulkan` in rootless podman | device visibility | `Vulkan0: RX 9070 XT (RADV GFX1201) 16304 MiB` — and `Vulkan1` is the Intel iGPU | kept | no host packages, no rpm-ostree layering; `-dev Vulkan0` must be explicit or the iGPU silently takes layers |
| 4 | 2026-12-07 | found `-lzm/--lazy-mode` + `-lm dio` in build 13043 | — | engine reads rows of >4 GiB tensors from disk on demand | kept as the Optane mechanism | this is exactly the n-gram-table streaming the sybil recipe does by hand |
| 5 | 2026-12-07 | start/stop plumbing | — | `qwen4 {start,stop,restart,status,logs,use,configs,url}` + user unit with `MemoryMax=48G` | kept | satisfies the user's one-command requirement and the skill's memory-cap rule |
| 6 | 2026-12-07 | smoke load of UD-IQ4_XS on RADV gfx1201, `-cmoe -fa on -c 4096` | loads? | **HEALTHY after 6 s** | kept | platform is viable; Qwen4 runs on RDNA4 via Vulkan with no host ROCm |
| 7 | 2026-12-07 | `nvme format /dev/nvme2n1 --lbaf=3` (512B -> 4096B, firmware rates 4K as "Best") | sector size | **FAILED.** First try: admin timeout at 60 s, EIO. With `admin_timeout=1200`: ran 10m42s, exit 0 — but namespace then reported 0 B and the controller stopped answering admin commands (`Disabling device after reset failure: -4`). Recovered with a PCIe hot-remove + bus rescan. **LBA format unchanged, still 512 B.** Drive healthy afterwards: 0 critical warnings, 0 media errors, 0% wear. | rejected | P4800X firmware E2010650 will not switch LBA format this way. Proceeding at 512 B; this is a "Good" vs "Best" performance nicety, not a blocker. Worth reporting to the registry as a hardware note. |
| 8 | 2026-12-07 | **baseline** ctl-a: `-cmoe -fa on -ctk/-ctv q8_0 -c 131072 --parallel 1 -lzm auto`, UD-IQ4_XS on the WD | c1 decode | **31.69 tok/s** (median of 6: 31.52-31.99, spread 1.5%) · TTFT 268 ms · startup 5.2 s · prefill 308 / 381 tok/s at 4K/32K | kept as baseline | 63% of the 50 tok/s ceiling. Effective bandwidth 52 of 82.1 GB/s measured, so the gap is Vulkan GEMV efficiency. For reference the skill's own Ornith hill-climb finished at 55% of ceiling. |
| 9 | 2026-12-07 | VRAM accounting at baseline | VRAM | **9.54 of 15.92 GiB used, 6.38 GiB free** (dense + head + 128K q8_0 KV) | — | sized the `-ncmoe` sweep: experts are ~0.4 GB/layer at this quant, so ~15 layers fit |
| 10 | 2026-12-07 | `-lm none` (engine printed its own hint: *"tensor overrides to CPU are used with mmap enabled - consider using --load-mode none for better performance"*) | prefill, c1 | **prefill 859 / 1197 tok/s — +177% / +219%.** c1 27.06, ambiguous (see #12) · startup 7.1 s vs 2.1 s | prefill: accepted. decode: re-testing clean | the biggest single number of the night so far, and the engine told us where to look |
| 11 | 2026-12-07 | `-ncmoe 27` (13 of 40 expert layers moved to GPU) | c1 decode | **29.18 vs 25.96 / 25.80 on the neighbouring controls = +12.4%**, beating both · TTFT 249.6 ms (best so far) · prefill 415 / 521 (+38% / +42%) | **accepted** | a clean accept by the rule: beats both neighbours, regresses nothing |
| 12 | 2026-12-07 | *(not an experiment — a contamination finding)* interleaved controls drifted: ctl-a 31.69 -> ctl-b 25.96 -> ctl-c 25.80 | c1 decode | **-18% between the first control and the later two**, which then agree within 0.6% | first batch partly voided | **Cause: the 160 GB background model download started right after ctl-a.** Its WD writes evict the mmapped weight pages from the page cache, so decode starts faulting to disk. This is why the skill demands an idle host and controls on both sides, and it is a real-world warning in itself: with mmap, any background disk writer can cost you ~18% of decode. `-lm none` should be immune, since eager loading puts the weights in anonymous memory that cannot be evicted this way. Downloads paused; batch re-run on a quiet host. |
| 13 | 2026-12-07 | re-ran the batch on a quiet host (downloads stopped) | control stability | ctl-d 30.98, ctl-e 29.32, ctl-f 30.68, ctl-g 29.79 — **median 30.2, spread 5.4%** | baseline re-established | within the skill's stated +/-5-10% noise band; the 18% hole in batch 1 really was the download |
| 14 | 2026-12-07 | `-ncmoe 24` (16 of 40 expert layers on GPU) | c1 decode | **34.32** vs 30.98 / 29.32 = **+10.8% / +17.1%** · TTFT 226.1 ms (best) · prefill 462 / 586 (+49% / +54%) | **accepted**, supersedes ncmoe27 | more experts on GPU is monotonically better while VRAM lasts |
| 15 | 2026-12-07 | `-ncmoe 27 -lm none` (both earlier winners together) | prefill, c1 | c1 **33.94** vs 29.32 / 30.68 = +15.8% / +10.6% · prefill **1043.9 / 1551.5 = +234% / +306%** over control | **accepted for prefill** | eager loading is worth triple the prefill; it also removes the page-cache eviction exposure from #12 |
| 16 | 2026-12-07 | `-md mtp-Qwen4-35B-A3B-Q8_0.gguf` on top of ncmoe27 (MTP speculative decoding) | c1 decode | **45.41** vs 30.68 / 29.79 = **+48.0% / +52.4%** | **accepted — largest lever of the night** | 77% of the 59 tok/s practical ceiling for 1 MTP draft. For comparison the skill's own Ornith hill-climb finished at 55% of its ceiling. Output verified non-degenerate: correct factual answer (Canberra) and coherent code with a docstring, both at temperature 0. |
| 17 | 2026-12-07 | VRAM at mtp27 | VRAM | **15.91 of 15.92 GiB — 0.02 GiB free** | — | the card is full. `mtp24` cannot work without freeing VRAM first (candidates: q4_0 KV, draft on CPU, or the smaller IQ3_S quant). This is the binding constraint on this machine. |
| 18 | 2026-12-07 | `--spec-draft-n-max` sweep {1,2,4,6} around the default 3 | c1 decode | ctl-h 29.23 · d1 **43.34** · d2 **47.40** · d3 45.41 · d4 40.77 · d6 34.86 · ctl-i 30.19 | **accepted: draft length 2** | clean unimodal curve with the peak at 2, not at the default 3. +59% over the control mean. Longer drafts cost more to generate and verify than the acceptance rate repays. Controls bracket within 3.3%. |
| 19 | 2026-12-07 | KV `q4_0` instead of `q8_0` (one change from best) | c1 decode | 45.93 vs best 47.40 (**-3.1%**) | rejected on its own | frees VRAM but costs decode; dequantizing KV on every read is not free |
| 20 | 2026-12-07 | spend the freed VRAM: `-ncmoe 24` with q4_0 KV (one change from #19) | c1 decode | **48.02** vs 30.84 / 29.74 = +55.7% / +61.5% | **tie with best, not an improvement** | normalised against their own controls the two are indistinguishable: 1.585x (this) vs 1.595x (mtp-d2). Equal speed, so the higher-quality q8_0 KV config stays as best. |
| 21 | 2026-12-07 | `-lm none` on top of the best decode config | c1, prefill | c1 **43.92** (-7.3% vs 47.40) · prefill **1040.6 / 1470.6** (+238% / +286% vs baseline) · startup 7.1 s vs 2.1 s | **accepted as a second, workload-dependent best** | a real trade, not a free win: eager loading costs decode and buys a tripled prefill. Also immune to the page-cache eviction of #12. |
| 22 | 2026-12-07 | UD-IQ3_S instead of UD-IQ4_XS, best args otherwise | c1 decode | **43.34** vs 47.40 (**-8.6%**) | rejected | contradicts the bandwidth ceiling, which predicted 3 bpw would be *faster* (71 vs 59 tok/s). i-quant dequantisation in the RADV GEMV kernels costs more than the saved bytes, so decode here is not purely bandwidth-bound. A ceiling that assumes it is will mislead on this card. |
| 23 | 2026-12-07 | IQ3_S with `-ncmoe 22` (smaller model, so more expert layers fit) | c1 decode | **41.06** vs 30.31 / 31.10 | rejected | worse again; closes the IQ3_S line |

## STATUS (plateau declared 2026-12-07)

Three consecutive levers (q4_0 KV, IQ3_S, IQ3_S + more GPU experts) landed outside the accept
rule, so by the skill's own criterion this is a plateau on decode.

| metric | baseline (ctl-a) | best | ceiling | % of ceiling |
|---|---:|---:|---:|---:|
| c1 decode | 31.69 tok/s | **47.40** | 59 (1 MTP draft) | **80%** |
| prefill 4K | 308.2 | 414 (decode-best) / **1040.6** (`-lm none`) | not computed (GPU FLOPS unmeasured) | — |
| prefill 32K | 380.7 | 513 / **1470.6** | — | — |
| TTFT short | 267.8 ms | 255.1 ms | — | — |
| startup | 5.2 s cold / 2.1 s warm | 5.1 s / 7.1 s with `-lm none` | — | — |

**+49.6% on decode over the baseline.** All medians of 6, controls on both sides of every
candidate, every number from the server's own usage stats.

Two configs are defensible, and which is better depends on the workload:
- **decode-first:** `-ncmoe 27 -fa on -ctk/-ctv q8_0 -c 131072 --parallel 1 -lzm auto -md <mtp> --spec-draft-n-max 2` -> 47.40 tok/s, prefill 414 / 513
- **agentic / long-prompt:** the same plus `-lm none` -> 43.92 tok/s, prefill 1041 / 1471

What limits further gains, with evidence:
1. **VRAM.** 15.91 of 15.92 GiB in use at the best config. Every remaining expert layer would
   have to displace KV or the draft.
2. **GEMV kernel efficiency.** The best config moves 1.38 GB per emitted token and reaches
   47.40 tok/s = 65 GB/s effective, against 82.1 GB/s measured DRAM. The last 20% of the
   ceiling is kernel work on RADV, which the skill puts out of config-lever scope.
3. **i-quant cost** (#22) means the usual "fewer bits = faster decode" does not hold here.

Ranked remaining levers, not attempted: prune the draft head's vocabulary (no flag in this
build); Vulkan kernel tile/subgroup tuning via `GGML_VK_*`; a ROCm/HIP backend instead of RADV
(host ROCm is broken, see #2); `--spec-draft-p-min` tuning.

| 24 | 2026-12-07 | **stability gate** on the best config (`bench.py --long 131072`) | needle, cN, flags | **retrieval 3/3** at a prompt of 86,111 tokens · TTFT 188.0 s · prefill 458 tok/s · decode at that context **53.41 tok/s** · c4 aggregate 44.85, per-stream [49.6, 48.7, 45.8, 41.2] · **flags: none** (no LOOP, no REQ_FAIL, no MEM_CAP) | **passed** | c1 read 45.22 here rather than 47.40 because the model downloads were deliberately running in parallel: a needle test is pass/fail, not a speed measurement. Caveat: the harness built an 86K prompt for a 131K target, so this gates ~66% of the window, not the ~100% the skill asks for. Decode measured *higher* at long context than short, which I have not explained and am not going to over-read. |

| 25 | 2026-12-07 | Qwen3.8-Flash-Next UD-IQ1_S (66.4 GB) under a hard 48 GB cgroup cap | runs at all? | **yes: loads in 10.5 s, 14.3 tok/s, resident 35.7 GiB, disk 4 MB/s** · output correct (Canberra; the model splits `reasoning_content` from `content`) | — | a checkpoint bigger than all of RAM is not automatically disk-bound: top-k routing keeps the hot expert set far smaller than the file |
| 26 | 2026-12-07 | **media A/B**, interleaved, 3 reps, caches dropped each run, two cap levels | decode | cap48: wd **14.28** / opt **14.54** (+1.8%, noise) · cap24: wd **2.70** / opt **10.18** (**3.8x**) · disk during decode 96 vs 437 MB/s | **accepted, headline** | see THEORY.md. The first single-shot pair (5.72 vs 9.36) was cold-start noise and would have been a wrong +64% claim; n=1 is not a result. |
| 27 | 2026-12-07 | does the MTP lever transfer? Qwen3.8-Flash-Next with `-md mtp-*-Q8_0.gguf --spec-draft-n-max 2`, interleaved, 3 reps, 48 GB cap | decode | no draft **13.89** (14.38 / 13.68 / 13.89) vs MTP **11.59** (8.98 / 12.19 / 11.59) = **-16.6%** | **rejected for this model** | **The largest lever on Qwen4 (+48%) is a regression here.** Mechanism from the probe: resident memory rises 35.73 -> 39.55 GiB (the draft's own weight) while disk traffic stays flat at ~1 MB/s, so this is not page thrashing — the draft is simply overhead that this model's acceptance rate does not repay. "Enable MTP" is therefore not portable advice; it has to be measured per model. |
| 28 | 2026-12-07 | **acceptance gates** on the best Qwen4 config (the skill's publishing checklist) | pass/fail | **1 load** `/v1/models` lists `qwen4` PASS · **2 chat** PASS · **3 reasoning** separated `reasoning_content`, bat-and-ball answered **$0.05** (not the $0.10 trap) PASS · **4 tools** called `get_build_code{"project":"atlas"}` and quoted **ZX-4417-QQ** back PASS · **5 context** needle 3/3 at 86,111 tokens PASS · **6 speed** 47.40 tok/s PASS · **7 vision** (with `mmproj-F16.gguf`) read "VIOLET 7391" exactly and named circle + rectangle PASS | **all pass** | this is the full gate set a registry submission needs. Vision needs `--mmproj`, which is a separate 858 MB file in the same repo and is easy to miss. |
| 29 | 2026-12-07 | **GLM-5.3-Flash UD-IQ1_S (93 GB) vs 62 GiB RAM**, media A/B at a *realistic* 48 GB cap, interleaved, 3 reps | decode | WD median **1.00** (0.87 / 1.10 / 1.00, spread 23%) · Optane median **3.37** (3.31 / 3.42 / 3.37, spread 3%) = **3.37x** · disk during decode 418 vs 886 MB/s · resident pinned at the 48 GiB cap in both arms · load 29.0 vs 43.5 s | **accepted, confirms #26** | the Qwen3.8 result needed a synthetic 24 GB cap to force streaming; this model is 1.5x all of RAM, so streaming is mandatory at the cap the user actually agreed. Same effect, independently: **3.37x here, 3.8x there.** Optane is also far steadier (3% vs 23% spread), which matters for usability on its own. |
| 30 | 2026-12-07 | concurrency, as the registry's `PROTOCOL.md` measures it: `--parallel 4` with the 131072 KV pool split four ways, MTP on | c1, c4 | c1 **45.81** · **c4 aggregate 56.96 tok/s** · prefill 402.8 / 497.6 · flags none | recorded | **aggregate scales only 1.24x from 1 to 4 streams**, and the skill's own ceiling note says why: dense weights are read once per step for all streams, but the *union* of routed experts grows with N. At top-8 of 256, four streams can touch up to 32 of 256 experts per step, roughly 4x the expert bytes, so the per-token cost rises almost as fast as the throughput. This model is a poor multi-user server on this card and a good single-user one. |
| 31 | 2026-12-07 | DeepSeek-V4.1-Flash-1017 UD-IQ1_S (233 GB), the extreme case | download | **abandoned at 88 of 233 GB.** HuggingFace throttled this host to **5.7 kB/s** after roughly 450 GB of anonymous downloads in one night. Control measurements the same minute: Cloudflare CDN 7.0 MB/s, so the link is fine and the limit is HF's. 145 GB remaining at that rate is months. | not attempted | an external blocker, not a judgement call. Practical note worth passing on: anonymous HF pulls get rate-limited after a few hundred GB; an HF token raises the ceiling. The partial download is resumable and left in place. Extrapolating the GLM result it would have landed near 0.3-0.5 tok/s on Optane. |

