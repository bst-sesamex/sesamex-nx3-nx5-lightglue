English | [简体中文](./README_cn.md)

# LightGlue Model Conversion

This document describes the conversion workflow for LightGlue on Black Sesame platforms. Model conversion consists of three steps: Export ONNX → Prepare Calibration Data → Quantized Compilation with bstnnx_run.

## Published Models
| Model | Input | Runtime Format |
| :--- | :--- | :--- |
| lightglue | kpts0, kpts1, desc0, desc1, mask0, mask1, size0, size1 | .bin model package |

## Three-Step Conversion Workflow
### Step 1: Export ONNX
Upstream implementation: LightGlue — https://github.com/cvg/lightglue.

See [LICENSE](../LICENSE) for this repository’s code license. [LightGlue](https://github.com/cvg/LightGlue#license) identifies its code and pretrained weights as Apache-2.0 licensed. The feature extractor checkpoint `superpoint_v1.pth` has separate [Magic Leap SuperPoint terms](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE) that restrict use to eligible noncommercial research and limit redistribution.

See the [asset list](./ASSETS.md) for local file names and SHA-256 digests.
After exporting, verify the ONNX input shapes, tensor names, color order, and preprocessing against the training code.
Check `model_path` in the target YAML against the files under [assets/](./assets/).
### Step 2: Prepare Calibration Data
Prepare calibration data separately in the 8 directories specified in the YAML configuration. `inputs` defines the npy preprocessing parameters used during calibration.
### Step 3: Quantized Compilation with bstnnx_run
Use the BSTNNX 8.3.1 example configuration. The ONNX model is located in assets/lightglue/; create `calibration_npys/lightglue_scores_opt_kpts_512_0_3/` and populate it with the corresponding `.npy` files, then run from the repository root:
```shell
cd conversion
# NX-3000-D08-M
bstnnx_run --config configs/a1000/lightglue_scores_opt_kpts_512_0_3_a1000.yaml
# NX-5000-D16-M
bstnnx_run --config configs/c1200/lightglue_scores_opt_kpts_512_0_3_c1200.yaml
```

## Output Protocol
Refer to the actual parsing implementation in runtime/python/pybsnn_demo.py and runtime/cpp/src/.

## Conversion Environment
The bstnnx_run compilation toolchain runs inside an x86 Docker container and is not distributed with this repository. Please obtain the corresponding toolchain package through official channels.
