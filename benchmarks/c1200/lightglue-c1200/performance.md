# lightglue · `lightglue-c1200`

NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `lightglue`

## Test environment

| Item | Value |
|---|---|
| Board | Aura · NX-5 (C1200) |
| System | BST OS `V2.1.1_20261210-224245_391612`, kernel `6.1.64-rt17` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.2.3`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **98.359 ms** (rounds: 98.240, 98.359, 98.365 ms, 8 inferences per round) |
| Equivalent rate | **10.17 FPS** |
| Probe latency | 98.692 ms |
| NPU memory | 39.0 MiB (weights 8.7 MiB, internal 26.0 MiB, I/O 4.3 MiB) |
| Stability | 51 inferences in 5.03 s, 0 failures |
| Model UID | `0x3670d191` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape in metadata order | Type | Layout |
|---|---|---|---|
| in 0 | 2 × 512 × 1 × 1 | INT16 | WHD |
| in 1 | 2 × 512 × 1 × 1 | INT16 | WHD |
| in 2 | 256 × 512 × 1 × 1 | INT8 | WHD |
| in 3 | 256 × 512 × 1 × 1 | INT8 | WHD |
| in 4 | 1 × 1 × 512 × 1 | INT8 | DWH |
| in 5 | 1 × 1 × 512 × 1 | INT8 | DWH |
| in 6 | 2 × 1 × 1 × 1 | UINT8 | DWH |
| in 7 | 2 × 1 × 1 × 1 | UINT8 | DWH |
| out 0 | 1 × 512 × 512 × 1 | INT8 | DWH |
| out 1 | 512 × 1 × 1 × 1 | INT16 | DWH |
| out 2 | 512 × 1 × 1 × 1 | INT16 | DWH |

## Package

Directory `model/c1200/lightglue-c1200/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `lightglue_scores_opt_kpts_512_0_3_c1200.ModelGraph.bin` | 1,892 | `98383095bc431c89c6cdde4b5c7acd8919df99d9526d1912d68d39a9bda6f1b2` |
| `lightglue_scores_opt_kpts_512_0_3_c1200.ModelGraph.bin.txt` | 32,076 | `834ed2b60bceddb6178d8c1d576bba22a4dc380a11b78eeb1459e352d2e06631` |
| `lightglue_scores_opt_kpts_512_0_3_c1200.meta` | 6,565 | `ae61d0a47bf9f492231d3b1eb8b162bebbf33bd8f11191b0e3f10eed69922899` |
| `lightglue_scores_opt_kpts_512_0_3_c1200.sdag.bin` | 396,288 | `175d188bc3675cc8de052425bd46cacc6ff46065a83575503f41e027b95592c5` |
| `weights.bin` | 9,141,376 | `5bdd9fe3d2c725c14d339d2f2eab80031f2696bf032e9c1f051b96ac07cbe8cc` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/c1200/lightglue-c1200
```
