English | [简体中文](./README_cn.md)

# LightGlue Model Guide

Supported platforms: **NX-3000-D08-M** and **NX-5000-D16-M**.

This directory provides deployment instructions for the LightGlue sample, including model conversion, model packages, runtime inference, and evaluation references.

## Overview
- Task: Image Feature Matching
- Paper: LightGlue: Local Feature Matching at Light Speed
- Official Implementation: LightGlue — https://github.com/cvg/lightglue

See [LICENSE](./LICENSE) for this repository’s code license. [LightGlue](https://github.com/cvg/LightGlue#license) identifies its code and pretrained weights as Apache-2.0 licensed. The feature extractor checkpoint `superpoint_v1.pth` has separate [Magic Leap SuperPoint terms](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE) that restrict use to eligible noncommercial research and limit redistribution.


## NPU inference benchmark

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds.

| Model | Packages | NX-3000-D08-M (ms / FPS) | NX-5000-D16-M (ms / FPS) |
|---|---:|---:|---:|
| `lightglue` | 1 | 166.075 / 6.02 ([1](benchmarks/a1000/lightglue-a1000/performance.md)) | 98.359 / 10.17 ([1](benchmarks/c1200/lightglue-c1200/performance.md)) |

Numbered links lead to individual reports. See [test conditions and reproduction commands](./evaluator/README.md).

The following demo measurements are separate references. Accuracy results are from earlier evaluations. This benchmark measured performance only.

## Supported Models
| Model | Input Size | Task |
| :--- | :--- | :--- |
| lightglue | kpts0/kpts1  2x512<br>desc0/desc1  256x512<br>mask0/mask1  512<br>size0/size1  2<br> | Image Feature Matching |

## Directory Structure
```text
.
├── conversion/                   # Model conversion instructions (reference)
├── evaluator/                    # Accuracy / performance evaluation notes
├── model/                        # Model packages and file list
├── runtime/python/               # PyBSNN Python inference
├── runtime/cpp/                  # C++ inference (source + build.sh)
└── test_data/                    # Test images, feature files, and on-device output image
```

## Quick start

Copy the repository to the target board with its directory structure and executable permissions intact. Use `a1000` for NX-3000-D08-M and `c1200` for NX-5000-D16-M. The board needs libbsnnrt 0.13.0. The Python examples also require PyBSNN for the installed image, NumPy and OpenCV. Run each example separately from the repository root on the board.

### Python

```bash
(cd runtime/python && python3 pybsnn_demo.py)
```

### C++

Skip compilation when using the supplied binaries. The launcher selects the package for the detected board.

```bash
(cd runtime/cpp && bash run_demo.sh)
```

### Optional host cross-compilation

From the repository root in the SDK container supplied for the target board, choose one command for that platform.

```bash
# NX-5000-D16-M
(cd runtime/cpp && source /opt/bstos/c1200-jammy-arm64-sdk/environment-setup-sdk && bash build.sh c1200)
# NX-3000-D08-M
(cd runtime/cpp && source /opt/bstos/a1000b-jammy-arm64-sdk/environment-setup-sdk && bash build.sh a1000)
```

Deploy the resulting binary from `runtime/prebuild/` with the repository, including `model/`, `test_data/` and runtime dependencies. Run the C++ example above on the board.

See test_data/ for test inputs and reference output.

## Result Image Path
test_data/result.jpg is the on-device C++ pipeline output for the bundled image pair (generated using the bundled test_data/feat0.bin and test_data/feat1.bin).

## Evaluation Notes
See evaluator/README.md for performance and accuracy protocols.
