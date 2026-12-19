English | [简体中文](./README_cn.md)

# LightGlue Cross-Compilation and On-Device Deployment

Use the SDK container supplied for the target platform. Run platform examples separately, starting in a fresh shell at the repository root and loading only the target SDK environment.

## Optional feature export

The demo uses the supplied image pair and features in `test_data/`. You can skip export for these inputs. Custom export requires compatible `eval_hpatches.py` and `board_input_utils.py` modules (not included), PyTorch, NumPy, OpenCV and authorized SuperPoint weights. Enter the absolute path of the directory containing both modules.

```bash
read -r -p "Feature helper directory: " FEATURE_DIR
PYTHONPATH="$FEATURE_DIR${PYTHONPATH:+:$PYTHONPATH}" python3 runtime/cpp/tools/dump_features.py \
  --device cpu --out-dir exported_features
```

For a custom C++ demo, deploy all four files together under `runtime/cpp/features/`. The launcher checks that directory first.

| File | Description |
|------|-------------|
| `feat0.bin` / `feat1.bin` | Features in LGF1 format (up to 512 keypoints, 256-D descriptors) |
| `image0_prepared.png` / `image1_prepared.png` | Prepared images matching the feature coordinates; `--img0/--img1` on board must use these instead of the raw images |

## SDK Cross-Compilation
Cross-compile inside the SDK Docker container for the target platform.
- NX-3000-D08-M
Use the `A1000 SDK` container:
```bash
cd runtime/cpp
source /opt/bstos/a1000b-jammy-arm64-sdk/environment-setup-sdk
./build.sh a1000
```
- NX-5000-D16-M
Use the `C1200 SDK` container:
```bash
cd runtime/cpp
source /opt/bstos/c1200-jammy-arm64-sdk/environment-setup-sdk
./build.sh c1200
```

`build.sh` takes a single argument (`a1000` or `c1200`), performs a clean Release CMake configure & build producing `build/lightglue-<platform>`, and automatically copies it to `../prebuild/` for deployment.

Build artifacts include:

| File | Description |
|------|-------------|
| `../prebuild/lightglue-a1000` | AArch64 ELF executable for running on NX-3000-D08-M boards |
| `../prebuild/lightglue-c1200` | AArch64 ELF executable for running on NX-5000-D16-M boards |

> Always rebuild after switching runtime versions; headers must match the on-board runtime version.

## On-Device Execution

Option 1: Run directly from the repository layout (automatically locates `../prebuild/lightglue-<platform>`, `../../model/<platform>/lightglue-<platform>/`, and `../../test_data/`):
```bash
cd runtime/cpp
./run_demo.sh c1200 --save 1
```

For repeated runs on the board, start at the repository root. The `--loop` option measures the demo pipeline. Use the [benchmark instructions](../../evaluator/README.md) for standalone timing.

```bash
(cd runtime/cpp && bash run_demo.sh c1200 --loop 1000)
```

`run_demo.sh` accepts the target platform as its first argument (`c1200`/`a1000` or `-C1200`/`-A1000`), or auto-detects the platform when omitted.

Command-line arguments include:

| Option | Default | Description |
|--------|---------|-------------|
| `--model <path>` | Platform meta file | Path to LightGlue `.meta` file |
| `--feat0/--feat1 <path>` | `features/feat*.bin` (falls back to `../../test_data/` in-repo) | Feature binary files |
| `--img0/--img1 <path>` | `features/image*_prepared.png` (falls back to `../../test_data/` in-repo) | Prepared image files |
| `--threshold <float>` | `0.1` | Match confidence threshold |
| `--loop <N>` | `1` | Number of repeated inference iterations on fixed input |
| `--save [0\|1]` | `0` | Save match visualization image; omitting value equals `1` |
| `--output <path>` | `result.jpg` | Output image path for `--save` (bare filename is placed inside `--result-dir`) |
| `--result-dir <path>` | `result` | Directory for saving output images |
| `--log-rounds` | off | Print per-round timing logs |
| `--core-mask` / `--die-sel` | `0` / `-1` | `bsnn_init` core_mask / die selection on dual-die boards |
