[English](./README.md) | 简体中文

# LightGlue 模型转换

本文件记录 LightGlue 在 Black Sesame 平台上的转换说明。模型转换分三步: 导出 ONNX → 生成校准数据 → bstnnx_run 量化编译。

## 已发布模型
| 模型 | 输入 | 运行格式 |
| :--- | :--- | :--- |
| lightglue | kpts0, kpts1, desc0, desc1, mask0, mask1, size0, size1 | .bin 模型包 |

## 三步转换流程
### 第 1 步: 导出 ONNX
上游实现: LightGlue —— https://github.com/cvg/lightglue。

本仓库的代码许可见 [LICENSE](../LICENSE)。[LightGlue 上游说明](https://github.com/cvg/LightGlue#license)将其代码和预训练权重列为 Apache-2.0。特征提取使用的 `superpoint_v1.pth` 另受 [Magic Leap SuperPoint 许可](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE)限制，公开许可仅适用于指定的非商业研究场景，并限制再分发。

本目录的转换资产及 SHA-256 见 [文件清单](./ASSETS.md)。
导出后请依据训练代码核对 ONNX 的输入形状、名称、颜色顺序和预处理。
使用 [assets/](./assets/) 中的文件时，请按目标 YAML 核对 `model_path`。
### 第 2 步: 准备校准数据
按 YAML 中的8个目录分别准备数据。inputs 定义校准时的 npy 预处理参数。
### 第 3 步: bstnnx_run 量化编译
使用 BSTNNX 8.3.1 示例配置。ONNX 已放在 assets/lightglue/；请自行创建 calibration_npys/lightglue_scores_opt_kpts_512_0_3/ 并放入相关 npy 文件, 从仓库根目录执行:
```shell
cd conversion
# NX-3000-D08-M
bstnnx_run --config configs/a1000/lightglue_scores_opt_kpts_512_0_3_a1000.yaml
# NX-5000-D16-M
bstnnx_run --config configs/c1200/lightglue_scores_opt_kpts_512_0_3_c1200.yaml
```

## 输出协议
以 runtime/python/pybsnn_demo.py 与 runtime/cpp/src/ 实际解析为准。

## 转换环境
bstnnx_run 编译工具链在 x86 Docker 中运行, 不随本仓库发布, 请从官方渠道获取对应版本工具链包。
