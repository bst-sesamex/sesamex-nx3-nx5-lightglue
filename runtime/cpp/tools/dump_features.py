"""PC 端: 提取 SuperPoint 特征并 dump 成板端 lightglue 需要的格式.

在跑 visualize.py 的同一套 PC 环境下执行 (需要 eval_hpatches / lightglue / torch),
默认路径与 visualize.py 一致, 直接在 LightGlue 工程根目录运行:

    python tools/dump_features.py

输出 (board_data/):
    feat0.bin / feat1.bin           特征文件, 板端 --feat0/--feat1 用
    image0_prepared.png / ...       预处理后的图, 板端 --img0/--img1 用 (特征坐标基于它)
"""

import argparse
import struct
from pathlib import Path

import cv2
import numpy as np
import torch

import eval_hpatches as evaluator
from board_input_utils import quant_size


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return image[..., ::-1].copy()


def extract(extractor, image: np.ndarray, device: torch.device, resize, fixed_size):
    """与 visualize.py 的 extract() 完全一致"""
    prepared, _transform, _sx, _sy, _h, _w, extract_resize = evaluator.prepare_evaluation_image(
        image, resize, fixed_size, device
    )
    image_tensor = evaluator.numpy_image_to_torch(prepared).unsqueeze(0).to(device)
    with torch.inference_mode():
        features = extractor.extract(image_tensor, resize=extract_resize, side="short")
    return {key: value.cpu() for key, value in features.items()}, prepared


def save_feat(path: Path, kpts: np.ndarray, desc: np.ndarray) -> None:
    """板端 LGF1 格式: magic + n + dim + reserved + kpts[n,2] + desc[n,dim] (小端 float32)"""
    kpts = np.ascontiguousarray(kpts, dtype="<f4")
    n = kpts.shape[0]
    if n > 512:
        raise ValueError(f"keypoints {n} > 512, 请调小 --max-num-keypoints")
    desc = np.asarray(desc)
    if desc.shape == (n, 256):
        pass                          # 已经是 [N,256] 每点一行
    elif desc.shape == (256, n):
        desc = desc.T                 # [256,N] -> [N,256]
    else:
        raise ValueError(f"desc shape {desc.shape} 与 kpts 数量 {n} 不匹配")
    desc = np.ascontiguousarray(desc, dtype="<f4")
    norm = np.linalg.norm(desc, axis=1, keepdims=True)
    desc = desc / np.maximum(norm, 1e-12)   # 板端量化假设 L2 归一化, 重复归一化无副作用
    with open(path, "wb") as f:
        f.write(b"LGF1")
        f.write(struct.pack("<iii", n, 256, 0))
        f.write(kpts.tobytes())
        f.write(desc.tobytes())
    print(f"  {path.name}: {n} keypoints, desc[{n},256]")


def save_prepared(path: Path, prepared: np.ndarray) -> tuple[int, int]:
    rgb8 = np.ascontiguousarray(np.clip(prepared, 0, 255).astype(np.uint8))
    if not cv2.imwrite(str(path), rgb8[..., ::-1]):  # RGB -> BGR
        raise OSError(f"cannot write prepared image: {path}")
    width, height = rgb8.shape[1], rgb8.shape[0]
    size_scale = 8
    encoded = [quant_size(width, size_scale), quant_size(height, size_scale)]
    dequantized = [value * size_scale for value in encoded]
    print(f"  {path.name}: {width}x{height}")
    print(
        f"    board size(scale={size_scale}): encoded={encoded} "
        f"dequant={dequantized} (raw PNG coordinate system remains {width}x{height})"
    )
    return width, height


def main():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image0", type=str, default=str(script_dir / "../assets/DSC_0411.JPG"))
    parser.add_argument("--image1", type=str, default=str(script_dir / "../assets/DSC_0410.JPG"))
    parser.add_argument(
        "--superpoint",
        default=str(script_dir / "../../../conversion/assets/lightglue/superpoint_v1.pth"),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resize", type=int, default=480)
    parser.add_argument("--fixed-size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--max-num-keypoints", type=int, default=512)
    parser.add_argument("--detection-threshold", type=float, default=0.0)
    parser.add_argument("--nms-radius", type=int, default=3)
    parser.add_argument("--out-dir", type=str, default="board_data")
    args = parser.parse_args()
    device = torch.device(args.device)
    extractor = evaluator.build_extractor(
        device, args.max_num_keypoints, args.superpoint,
        detection_threshold=args.detection_threshold, nms_radius=args.nms_radius,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, image_path in enumerate([args.image0, args.image1]):
        print(f"extract image{idx}: {image_path}")
        fixed_size = tuple(args.fixed_size) if args.fixed_size else None
        feats, prepared = extract(extractor, read_rgb(Path(image_path)), device,
                                  args.resize, fixed_size)
        kpts = feats["keypoints"][0].numpy()      # [N,2] prepared 图像素坐标
        desc = feats["descriptors"][0].numpy()    # [N,256] 或 [256,N], save_feat 自动识别
        save_feat(out_dir / f"feat{idx}.bin", kpts, desc)
        width, height = save_prepared(out_dir / f"image{idx}_prepared.png", prepared)
        if not (np.all(kpts[:, 0] >= 0) and np.all(kpts[:, 0] < width) and
                np.all(kpts[:, 1] >= 0) and np.all(kpts[:, 1] < height)):
            raise ValueError(
                f"image{idx} keypoints are outside the saved prepared PNG {width}x{height}; "
                "do not deploy this feature/image pair"
            )

    print(f"\ndone. 把 {out_dir}/ 整个目录拷到板端后运行:")
    print(f"  ./run_demo.sh c1200 --feat0 {out_dir}/feat0.bin --feat1 {out_dir}/feat1.bin \\")
    print(f"      --img0 {out_dir}/image0_prepared.png --img1 {out_dir}/image1_prepared.png")


if __name__ == "__main__":
    main()
