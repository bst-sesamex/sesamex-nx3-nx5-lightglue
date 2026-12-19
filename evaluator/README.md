English | [简体中文](./README_cn.md)

# LightGlue Model Evaluation

This directory documents the performance and accuracy protocols for LightGlue on NX-3000-D08-M / NX-5000-D16-M platforms.

## 1. Prerequisites

Use libbsnnrt 0.13.0 on NX-3000-D08-M or NX-5000-D16-M. The Python example requires Python 3, PyBSNN, NumPy and OpenCV.

## 2. Dataset

Obtain HPatches from the dataset publisher. Keep the original layout (`hpatches-sequences-release/<sequence>/`). Full datasets and batch accuracy pipelines are not included.

## 3. Board example

Run from the repository root. The example uses `image0_prepared.png` + `image1_prepared.png`, `feat0.bin` + `feat1.bin` under `test_data/` and produces a match visualization in `runtime/python/pybsnn_result.jpg`. This command checks the example only.

```bash
(cd runtime/python && python3 pybsnn_demo.py)
```

## 4. NPU inference benchmark

2026-12-18 · libbsnnrt 0.13.0 · firmware master-v8.0.0 · automatic engine selection.

| Board | System | Kernel | bstnpu driver |
|---|---|---|---|
| NX-3000-D08-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D16-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds.

An independent two-call probe sets N to 50 below 15 ms, 20 from 15 to under 80 ms, 8 from 80 to under 300 ms, or 3 at 300 ms and above. Single-package rates use unrounded latency. Split estimates add the reported millisecond values. A separate stability test runs for at least five seconds and counts calls by completion status. Numbered links lead to the reports. Timing does not verify accuracy.

| Model | Packages | NX-3000-D08-M (ms / FPS) | NX-5000-D16-M (ms / FPS) |
|---|---:|---:|---:|
| `lightglue` | 1 | 166.075 / 6.02 ([1](../benchmarks/a1000/lightglue-a1000/performance.md)) | 98.359 / 10.17 ([1](../benchmarks/c1200/lightglue-c1200/performance.md)) |

### Reproduce on the board

Install g++ with C++17 support and the libbsnnrt and libbsrpc development files on the board. Start Bash at the repository root and select the target platform.

```bash
CHIP=c1200  # NX-5000-D16-M: c1200, NX-3000-D08-M: a1000
sh tools/bench/build.sh
for pkg in model/"$CHIP"/*/; do
    [ -f "$pkg/weights.bin" ] || continue
    printf "%s\n" "$pkg"
    sh tools/benchmark.sh "$pkg" || break
done
```

## 5. Accuracy Benchmark
| Metrics | NX-3000-D08-M PTQ | NX-5000-D16-M PTQ |
| :--- | :--- | :--- |
| DLT AUC @1/3/5 px | 17.34 / 49.30 / 62.63% | 18.67 / 51.70 / 64.55% |
| RANSAC AUC @1/3/5 px | 32.39 / 53.28 / 64.80% | 31.37 / 51.56 / 63.75% |
| ransac_mAA | 50.16% | 48.89% |
| Mean / Median matches | 266.5 / 282.0 | 285.2 / 300.0 |
| Median prec@1px / prec@3px | 36.42% / 80.31% | 35.68% / 80.38% |
| Median RANSAC inliers | 53.0 (20.91%) | 57.0 (20.13%) |

## 6. Performance notes

Use the standalone package benchmark on this page for comparable results. The task demos, pipelined throughput and earlier measurements use separate protocols.

## 7. Accuracy notes

HPatches evaluation uses image pairs and reference homographies to assess matching and geometric estimation.

## 8. Previous validation results
The model has passed on-device inference verification on both NX-3000-D08-M and NX-5000-D16-M.
