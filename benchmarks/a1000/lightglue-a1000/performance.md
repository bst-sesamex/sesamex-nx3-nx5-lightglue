# lightglue · `lightglue-a1000`

NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `lightglue`

## Test environment

| Item | Value |
|---|---|
| Board | Kalos · NX-3 (A1000) |
| System | BST OS `2.1.0_20261117-001338_371859`, kernel `5.10.59+2.0.0-rt52` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.1.5`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **166.075 ms** (rounds: 166.072, 166.075, 166.345 ms, 8 inferences per round) |
| Equivalent rate | **6.02 FPS** |
| Probe latency | 166.093 ms |
| NPU memory | 27.0 MiB (weights 8.7 MiB, internal 14.0 MiB, I/O 4.3 MiB) |
| Stability | 31 inferences in 5.16 s, 0 failures |
| Model UID | `0x6bafdc09` |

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

Directory `model/a1000/lightglue-a1000/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `lightglue_scores_opt_kpts_512_0_3_a1000.ModelGraph.bin` | 1,892 | `98383095bc431c89c6cdde4b5c7acd8919df99d9526d1912d68d39a9bda6f1b2` |
| `lightglue_scores_opt_kpts_512_0_3_a1000.ModelGraph.bin.txt` | 32,076 | `834ed2b60bceddb6178d8c1d576bba22a4dc380a11b78eeb1459e352d2e06631` |
| `lightglue_scores_opt_kpts_512_0_3_a1000.meta` | 6,568 | `0e664dd7d66fc46ae3b7da7a54bd66378e2725c70c126cef9c7b4a4ad1978c21` |
| `lightglue_scores_opt_kpts_512_0_3_a1000.sdag.bin` | 396,288 | `d470ea9f19373ea596195ca430ea04f19c86a3c9a77f9b83f15d5a4b44821d47` |
| `weights.bin` | 9,089,920 | `928d5a063a5732bbf4dbebc5bcd85a9738fb601de8b027eec13f0514a85c5102` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/a1000/lightglue-a1000
```
