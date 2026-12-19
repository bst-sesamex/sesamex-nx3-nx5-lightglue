[English](./README.md) | 简体中文

# LightGlue 模型说明

适用平台为 **NX-3000-D08-M** 和 **NX-5000-D16-M**。

本目录给出 LightGlue 示例的部署说明，包括模型转换、模型包使用、运行时推理与评测说明。

## 算法概述
- 任务: 图像特征匹配
- 论文: LightGlue: Local Feature Matching at Light Speed
- 官方实现: LightGlue —— https://github.com/cvg/lightglue

本仓库的代码许可见 [LICENSE](./LICENSE)。[LightGlue 上游说明](https://github.com/cvg/LightGlue#license)将其代码和预训练权重列为 Apache-2.0。特征提取使用的 `superpoint_v1.pth` 另受 [Magic Leap SuperPoint 许可](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE)限制，公开许可仅适用于指定的非商业研究场景，并限制再分发。


## NPU 推理基准

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。折算 FPS 为 1000 除以时延（毫秒）。

| 模型 | 包数 | NX-3000-D08-M (ms / FPS) | NX-5000-D16-M (ms / FPS) |
|---|---:|---:|---:|
| `lightglue` | 1 | 166.075 / 6.02 ([1](benchmarks/a1000/lightglue-a1000/performance.md)) | 98.359 / 10.17 ([1](benchmarks/c1200/lightglue-c1200/performance.md)) |

数字链接为逐包报告。详见 [测试环境和复测命令](./evaluator/README_cn.md)。

以下运行示例和历史测量仅作单独参考。精度数据沿用此前的评测结果，本轮仅测试性能。

## 支持的模型
| 模型 | 输入尺寸 | 任务 |
| :--- | :--- | :--- |
| lightglue | kpts0/kpts1  2x512<br>desc0/desc1  256x512<br>mask0/mask1  512<br>size0/size1  2<br> | 图像特征匹配 |

## 目录结构
```text
.
├── conversion/                   # 模型转换说明 (引用型)
├── evaluator/                    # 精度 / 性能评测说明
├── model/                        # 模型包与文件清单
├── runtime/python/               # PyBSNN Python 推理
├── runtime/cpp/                  # C++ 推理 (源码 + build.sh)
└── test_data/                    # 测试图、特征文件与板端输出结果图
```

## 快速开始

将完整仓库复制到目标板并保留目录结构和执行权限。NX-3000-D08-M 使用 `a1000`，NX-5000-D16-M 使用 `c1200`。板端需安装 libbsnnrt 0.13.0。Python 示例还需要与系统镜像匹配的 PyBSNN、NumPy 和 OpenCV。以下命令在板端仓库根目录分别执行，任选所需示例。

### Python

```bash
(cd runtime/python && python3 pybsnn_demo.py)
```

### C++

使用随附的预编译程序即可跳过编译。启动脚本根据板卡选择模型。

```bash
(cd runtime/cpp && bash run_demo.sh)
```

### 可选的主机交叉编译

在目标板配套的 SDK 容器内，从仓库根目录选择对应平台的一条命令。

```bash
# NX-5000-D16-M
(cd runtime/cpp && source /opt/bstos/c1200-jammy-arm64-sdk/environment-setup-sdk && bash build.sh c1200)
# NX-3000-D08-M
(cd runtime/cpp && source /opt/bstos/a1000b-jammy-arm64-sdk/environment-setup-sdk && bash build.sh a1000)
```

将生成的 `runtime/prebuild/` 中对应平台的程序随仓库部署到板端，保留 `model/`、`test_data/` 和运行时依赖，再执行上面的 C++ 示例。

测试图与结果对照见 test_data/。

## 结果图路径
test_data/result.jpg 为随仓图对在板端 C++ 链路的输出 (生成时应用了随仓的 test_data/feat0.bin 和 test_data/feat1.bin)。

## 评测说明
性能与精度口径见 evaluator/README_cn.md。
