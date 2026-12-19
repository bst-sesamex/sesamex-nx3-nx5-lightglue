[English](./README.md) | 简体中文

# LightGlue 交叉编译和板端部署

主机编译请使用目标平台配套的 SDK 容器。以下各平台示例独立执行。在新终端中从仓库根目录开始，按目标平台加载一个 SDK 环境。

## 可选的特征导出

仓库已在 `test_data/` 提供配对的特征和图像。运行随附示例无需重新导出。自定义导出需另备兼容的 `eval_hpatches.py` 和 `board_input_utils.py`（未随附）、PyTorch、NumPy、OpenCV 以及获授权的 SuperPoint 权重。输入两个模块所在目录的绝对路径。

```bash
read -r -p "Feature helper directory: " FEATURE_DIR
PYTHONPATH="$FEATURE_DIR${PYTHONPATH:+:$PYTHONPATH}" python3 runtime/cpp/tools/dump_features.py \
  --device cpu --out-dir exported_features
```

自定义 C++ 示例可将四个文件一起部署到 `runtime/cpp/features/`。启动脚本优先使用此目录。

| 文件 | 说明 |
|------|------|
| `feat0.bin` / `feat1.bin` | LGF1 格式特征（最多 512 点、256 维描述子） |
| `image0_prepared.png` / `image1_prepared.png` | 与特征坐标一致的 prepared 图，板端 `--img0/--img1` 必须用它们而不是原图 |

## SDK 交叉编译
在对应平台的 SDK docker 内交叉编译。
- NX-3000-D08-M
使用 `A1000 SDK` 容器
```bash
cd runtime/cpp
source /opt/bstos/a1000b-jammy-arm64-sdk/environment-setup-sdk
./build.sh a1000
```
- NX-5000-D16-M
使用 `C1200 SDK` 容器
```bash
cd runtime/cpp
source /opt/bstos/c1200-jammy-arm64-sdk/environment-setup-sdk
./build.sh c1200
```

`build.sh` 只接受 `a1000` 或 `c1200` 一个参数，从头重新配置 Release 构建，产物为 `build/lightglue-<平台>`，并自动复制到 `../prebuild/` 供部署。

编译产物包括：

| 文件 | 说明 |
|------|------|
| `../prebuild/lightglue-a1000` | AArch64 ELF 可执行文件，供 NX-3000-D08-M 板端运行 |
| `../prebuild/lightglue-c1200` | AArch64 ELF 可执行文件，供 NX-5000-D16-M 板端运行 |

> 切换 runtime 版本后必须重新编译，头文件与板端 runtime 版本必须一致。

## 板端运行

方式一：直接在仓库目录中运行（自动定位 `../prebuild/lightglue-<平台>`、`../../model/<平台>/lightglue-<平台>/` 与 `../../test_data/`）：
```bash
cd runtime/cpp
./run_demo.sh c1200 --save 1
```

在目标板测试连续推理时，从仓库根目录运行下列命令。`--loop` 统计示例流水线，统一测速请使用 [评测页](../../evaluator/README_cn.md) 的独立命令。

```bash
(cd runtime/cpp && bash run_demo.sh c1200 --loop 1000)
```

`run_demo.sh` 支持通过第一个参数选择平台（`c1200`/`a1000` 或 `-C1200`/`-A1000`），省略时自动检测板端平台。

命令行参数包括：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model <path>` | 平台对应 meta | LightGlue meta 路径 |
| `--feat0/--feat1 <path>` | `features/feat*.bin`（仓库模式下自动回退至 `../../test_data/`） | 特征文件 |
| `--img0/--img1 <path>` | `features/image*_prepared.png`（仓库模式下自动回退至 `../../test_data/`） | prepared 图片 |
| `--threshold <float>` | `0.1` | 匹配置信度阈值 |
| `--loop <N>` | `1` | 固定输入重复推理次数 |
| `--save [0\|1]` | `0` | 保存匹配图；省略值等价于 1 |
| `--output <path>` | `result.jpg` | `--save` 的图片路径（裸文件名放入 result 目录） |
| `--result-dir <path>` | `result` | 图片保存目录 |
| `--log-rounds` | 关 | 额外输出每轮耗时 |
| `--core-mask` / `--die-sel` | `0` / `-1` | `bsnn_init` core_mask / 双 die 选 die |
