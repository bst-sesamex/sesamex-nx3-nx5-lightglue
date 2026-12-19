[English](./README.md) | 简体中文

# LightGlue 模型文件

本版 [统一测速结果](../README_cn.md) 与 [分包计时方法](../evaluator/README_cn.md) 使用同一测试流程。以下运行示例和历史测量仅作单独参考。精度数据沿用此前的评测结果，本轮仅测试性能。

两平台的模型包均以本仓库自带的浮点 ONNX (conversion/assets/lightglue/lightglue_scores_opt_kpts_512_0_3.onnx) 经 BSTNNX 8.3.1 重新编译, 因此 NX-3000-D08-M 和 NX-5000-D16-M 两包共享同一图拓扑与输出定义。
- lightglue-a1000：lightglue_scores_opt_kpts_512_0_3_a1000.ModelGraph.bin, lightglue_scores_opt_kpts_512_0_3_a1000.ModelGraph.bin.txt, lightglue_scores_opt_kpts_512_0_3_a1000.meta, lightglue_scores_opt_kpts_512_0_3_a1000.sdag.bin, weights.bin
- lightglue-c1200：与 a1000 相同的五文件布局
