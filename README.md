# qwen4-rdna4-optane

Raw data for a hill-climb of Qwen4-35B-A3B on a **Radeon RX 9070 XT (gfx1201, RDNA4)** with
62 GiB of DDR5 and an **Intel Optane P4800X** as the offload tier, plus a controlled
Optane-vs-NAND comparison on two models that do not fit in RAM.

Run with the [`inference-optimisation`](https://github.com/sybil-solutions/inference-optimisation-skill)
skill @ `fda968e7`. **[RESULTS.md](RESULTS.md) is the write-up**; everything else is the evidence.

## Headline numbers

| | baseline | best | ceiling |
|---|---:|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS, c1 decode, 128K ctx | 31.69 tok/s | **47.40** | 59 (80%) |
| prefill 32K | 380.7 | 513, or **1470.6** with `-lm none` | — |

Engine: `ghcr.io/ggml-org/llama.cpp:server-vulkan` build 13043 (`6606b17dd`), Vulkan/RADV,
Mesa 26.3.1, rootless podman, no host ROCm.

## The storage finding

The same 66.4 GB checkpoint, byte for byte, on both drives; same card, engine and launch;
caches dropped before every run; arms interleaved; three repetitions each.

| RAM cap | medium | decode median | disk read while decoding |
|---|---|---:|---:|
| 48 GB | WD SN850P (Gen4 NAND) | 14.28 tok/s | 4.0 MB/s |
| 48 GB | Optane P4800X | 14.54 tok/s | 1.0 MB/s |
| 24 GB | WD SN850P | 2.70 tok/s | 95.7 MB/s |
| 24 GB | Optane P4800X | **10.18 tok/s** | **437.1 MB/s** |

Reproduced on GLM-5.3-Flash UD-IQ1_S (93 GB, streaming is mandatory at a 48 GB cap):
**3.37 tok/s on Optane vs 1.00 on the WD**, with a 3% run-to-run spread against the WD's 23%.

**The medium is irrelevant while the working set fits, and worth 3.4-3.8x once it does not.**
The NAND drive wins every deep-queue fio job on this machine (6.9 GB/s sequential vs 2.4,
804K IOPS at QD32 vs 524K) and still loses the real workload by 4x, because on-demand tensor
reading is latency-bound at **shallow** queue depth — the one regime where Optane leads
(2.7x the QD1 IOPS, 3.4x better p99: 55.6 us vs 187.4 us).

See [RESULTS.md section 2](RESULTS.md) for the full tables and the fio protocol.

## Caveats

- Different filesystems (ext4 on the Optane, btrfs on the WD) and different PCIe generations
  (Gen3 x4 vs Gen4 x4). Both are the drives as they are actually used here.
- These numbers come from the skill's `bench.py`, **not** from the
  [local-ai-recipe-kit](https://github.com/sybil-solutions/local-ai-recipe-kit) `PROTOCOL.md`
  harness, so they are not comparable to the registry's.
- `mem_peak_gib` in `ledger.jsonl` is not comparable across runs; see RESULTS.md.
- No power or clock changes were made at any point.

## License

MIT for the text and configs. The measurements are facts about this machine.
