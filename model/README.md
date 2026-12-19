English | [简体中文](./README_cn.md)

# LightGlue Model Files

See [current performance](../README.md) and [the per-package protocol](../evaluator/README.md). The following demo measurements are separate references. Accuracy results are from earlier evaluations. This benchmark measured performance only.

Both platform packages are recompiled with BSTNNX 8.3.1 from the repository's bundled float ONNX model (conversion/assets/lightglue/lightglue_scores_opt_kpts_512_0_3.onnx), so the NX-3000-D08-M and NX-5000-D16-M packages share the same graph topology and output definitions.
- lightglue-a1000: lightglue_scores_opt_kpts_512_0_3_a1000.ModelGraph.bin, lightglue_scores_opt_kpts_512_0_3_a1000.ModelGraph.bin.txt, lightglue_scores_opt_kpts_512_0_3_a1000.meta, lightglue_scores_opt_kpts_512_0_3_a1000.sdag.bin, weights.bin
- lightglue-c1200: same five-file layout as a1000
