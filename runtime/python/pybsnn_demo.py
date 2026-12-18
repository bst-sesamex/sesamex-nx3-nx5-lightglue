import argparse
import glob
import json
import os
import struct
import sys
import time

import cv2
import numpy as np
from pybsnn import BSNNLite

LG_MAX_KPTS = 512
LG_DESC_DIM = 256
LG_FEAT_MAGIC = b"LGF1"

DEFAULT_SCALES = {
    "kpts0": 0.0625,
    "kpts1": 0.0625,
    "desc0": 0.00390625,
    "desc1": 0.00390625,
    "mask0": 1.0,
    "mask1": 1.0,
    "size0": 8.0,
    "size1": 8.0,
}


def load_feat(path):
    """Load an LGF1 feature binary produced by tools/dump_features.py."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != LG_FEAT_MAGIC:
            raise ValueError(f"Invalid feature file magic in {path}: {magic!r}")
        header = f.read(12)
        if len(header) != 12:
            raise ValueError(f"Truncated header in {path}")
        n, dim, _reserved = struct.unpack("<iii", header)
        if n <= 0 or n > LG_MAX_KPTS or dim != LG_DESC_DIM:
            raise ValueError(
                f"Unsupported feature shape n={n}, dim={dim} in {path} "
                f"(expected n<={LG_MAX_KPTS}, dim={LG_DESC_DIM})"
            )
        kpts = np.frombuffer(f.read(n * 2 * 4), dtype="<f4").reshape(n, 2).copy()
        desc = np.frombuffer(f.read(n * dim * 4), dtype="<f4").reshape(n, dim).copy()
        if kpts.size != n * 2 or desc.size != n * dim:
            raise ValueError(f"Truncated feature payload in {path}")
    return kpts, desc


def _quant_floor(arr, scale, low, high, dtype):
    q = np.floor(arr.astype(np.float32) / np.float32(scale))
    return np.clip(q, low, high).astype(dtype)


def _find_meta_file(model_dir):
    metas = sorted(glob.glob(os.path.join(model_dir, "*.meta")))
    if not metas:
        raise FileNotFoundError(f"No .meta file found in {model_dir}")
    return metas[0]


def _load_meta_inputs(model_dir):
    """Read input tensor order, pitches, and dequant_scale from the model .meta."""
    meta_path = _find_meta_file(model_dir)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    in_tensors = meta.get("in_tensors", {})
    num = int(in_tensors.get("num", 0))
    specs = []
    for i in range(num):
        t = in_tensors[f"tensor_{i}"]
        tname = t.get("tensor_name") or t.get("name")
        scales = t.get("dequant_scale") or []
        scale = float(scales[0]) if scales else DEFAULT_SCALES.get(tname, 1.0)
        pitch = [int(x) for x in t["Dim"]["pitch"]]
        size = [int(x) for x in t["Dim"]["size"]]
        specs.append(
            {
                "name": tname,
                "dtype": t.get("dtype", "INT8"),
                "dorder": t.get("dorder", "WHD"),
                "pitch": pitch,
                "size": size,
                "scale": scale,
            }
        )
    return specs


class LightGlueDemo:
    def __init__(self, model_dir, threshold=0.1, max_draw=LG_MAX_KPTS):
        self.model_dir = model_dir
        self.threshold = float(threshold)
        self.max_draw = int(max_draw)
        self.input_specs = _load_meta_inputs(model_dir)
        self.model = BSNNLite(model_dir)

    def _pack_input(self, spec, feat_map):
        name = spec["name"]
        scale = spec["scale"]
        pitch = spec["pitch"]

        if name in ("kpts0", "kpts1"):
            kpts, _desc, _w, _h = feat_map[int(name[-1])]
            n = kpts.shape[0]
            buf = np.zeros((pitch[1], pitch[0]), dtype=np.int16)
            buf[:n, :2] = _quant_floor(kpts, scale, -32768, 32767, np.int16)
            return np.ascontiguousarray(buf).view(np.uint8).ravel()

        if name in ("desc0", "desc1"):
            _kpts, desc, _w, _h = feat_map[int(name[-1])]
            n = desc.shape[0]
            buf = np.zeros((pitch[1], pitch[0]), dtype=np.int8)
            buf[:n, :LG_DESC_DIM] = _quant_floor(desc, scale, -128, 127, np.int8)
            return np.ascontiguousarray(buf).view(np.uint8).ravel()

        if name in ("mask0", "mask1"):
            kpts, _desc, _w, _h = feat_map[int(name[-1])]
            n = kpts.shape[0]
            # DWH with size=[1, 1, 512, 1], pitch=[16, 1, 512, 1] -> [512, 1, 16]
            buf = np.zeros((pitch[2], pitch[1], pitch[0]), dtype=np.int8)
            buf[:n, 0, 0] = 1
            return np.ascontiguousarray(buf).view(np.uint8).ravel()

        if name in ("size0", "size1"):
            _kpts, _desc, w, h = feat_map[int(name[-1])]
            buf = np.zeros((pitch[0],), dtype=np.uint8)
            buf[0] = _quant_floor(np.array(w), scale, 0, 255, np.uint8)
            buf[1] = _quant_floor(np.array(h), scale, 0, 255, np.uint8)
            return np.ascontiguousarray(buf, dtype=np.uint8)

        raise ValueError(f"Unexpected LightGlue input tensor: {name}")

    def preprocess(self, kpts0, desc0, w0, h0, kpts1, desc1, w1, h1):
        feat_map = {
            0: (kpts0, desc0, w0, h0),
            1: (kpts1, desc1, w1, h1),
        }
        return [self._pack_input(spec, feat_map) for spec in self.input_specs]

    def postprocess(self, raw_outputs, kpts0, kpts1):
        # BSNNLite automatically dequantizes output tensors to float32.
        scores = np.asarray(raw_outputs[0], dtype=np.float32)
        if scores.ndim == 3 and scores.shape[-1] == 1:
            scores = scores[:, :, 0]
        elif scores.ndim == 3 and scores.shape[0] == 1:
            scores = scores[0]
        scores = scores.reshape(LG_MAX_KPTS, LG_MAX_KPTS)

        n0 = min(kpts0.shape[0], LG_MAX_KPTS)
        n1 = min(kpts1.shape[0], LG_MAX_KPTS)

        max0 = np.argmax(scores, axis=1)
        max1 = np.argmax(scores, axis=0)

        idx0_list = []
        idx1_list = []
        conf_list = []
        for i in range(n0):
            j = int(max0[i])
            if j < 0 or j >= n1:
                continue
            if int(max1[j]) != i:
                continue
            conf = float(np.exp(scores[i, j]))
            if conf <= self.threshold:
                continue
            idx0_list.append(i)
            idx1_list.append(j)
            conf_list.append(conf)

        idx0 = np.array(idx0_list, dtype=np.int32)
        idx1 = np.array(idx1_list, dtype=np.int32)
        confs = np.array(conf_list, dtype=np.float32)
        pts0 = kpts0[idx0] if len(idx0) > 0 else np.zeros((0, 2), dtype=np.float32)
        pts1 = kpts1[idx1] if len(idx1) > 0 else np.zeros((0, 2), dtype=np.float32)
        return {
            "count": len(idx0),
            "idx0": idx0,
            "idx1": idx1,
            "scores": confs,
            "pts0": pts0,
            "pts1": pts1,
        }

    def draw_matches(self, img0, img1, n_kpts0, n_kpts1, matches):
        canvas_h = 450
        title_h = 24
        image_h = canvas_h - title_h
        panel_gap = 24

        scale0 = float(image_h) / float(img0.shape[0])
        scale1 = float(image_h) / float(img1.shape[0])
        draw_w0 = int(round(img0.shape[1] * scale0))
        draw_w1 = int(round(img1.shape[1] * scale1))
        image_y = title_h
        image_x1 = draw_w0 + panel_gap

        interp0 = cv2.INTER_AREA if scale0 < 1.0 else cv2.INTER_LINEAR
        interp1 = cv2.INTER_AREA if scale1 < 1.0 else cv2.INTER_LINEAR
        draw0 = cv2.resize(img0, (draw_w0, image_h), interpolation=interp0)
        draw1 = cv2.resize(img1, (draw_w1, image_h), interpolation=interp1)

        canvas = np.full((canvas_h, draw_w0 + panel_gap + draw_w1, 3), 255, dtype=np.uint8)
        canvas[image_y : image_y + image_h, 0:draw_w0] = draw0
        canvas[image_y : image_y + image_h, image_x1 : image_x1 + draw_w1] = draw1

        lime = (0, 255, 0)
        black = (0, 0, 0)
        white = (255, 255, 255)
        line_alpha = 0.35
        point_radius = 2

        count = matches["count"]
        if 0 <= self.max_draw < count:
            order = np.argsort(-matches["scores"], kind="stable")[: self.max_draw]
        else:
            order = np.arange(count)

        line_overlay = canvas.copy()
        for k in order:
            p0 = (
                int(round(matches["pts0"][k, 0] * scale0)),
                int(round(image_y + matches["pts0"][k, 1] * scale0)),
            )
            p1 = (
                int(round(image_x1 + matches["pts1"][k, 0] * scale1)),
                int(round(image_y + matches["pts1"][k, 1] * scale1)),
            )
            cv2.line(line_overlay, p0, p1, lime, 1, cv2.LINE_AA)
        cv2.addWeighted(line_overlay, line_alpha, canvas, 1.0 - line_alpha, 0.0, canvas)

        for k in order:
            p0 = (
                int(round(matches["pts0"][k, 0] * scale0)),
                int(round(image_y + matches["pts0"][k, 1] * scale0)),
            )
            p1 = (
                int(round(image_x1 + matches["pts1"][k, 0] * scale1)),
                int(round(image_y + matches["pts1"][k, 1] * scale1)),
            )
            cv2.circle(canvas, p0, point_radius, lime, cv2.FILLED, cv2.LINE_AA)
            cv2.circle(canvas, p1, point_radius, lime, cv2.FILLED, cv2.LINE_AA)

        cv2.putText(
            canvas,
            f"image0 ({n_kpts0} keypoints)",
            (8, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            black,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"image1 ({n_kpts1} keypoints)",
            (image_x1 + 8, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            black,
            1,
            cv2.LINE_AA,
        )
        match_text = f"{count} matches"
        cv2.putText(
            canvas,
            match_text,
            (8, image_y + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            black,
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            match_text,
            (8, image_y + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            white,
            1,
            cv2.LINE_AA,
        )
        return canvas

    def run(self, feat0_path, feat1_path, img0_path, img1_path):
        img0 = cv2.imread(img0_path, cv2.IMREAD_COLOR)
        img1 = cv2.imread(img1_path, cv2.IMREAD_COLOR)
        if img0 is None or img1 is None:
            print(f"Error: Could not read images {img0_path} or {img1_path}")
            return None, None

        kpts0, desc0 = load_feat(feat0_path)
        kpts1, desc1 = load_feat(feat1_path)
        h0, w0 = img0.shape[:2]
        h1, w1 = img1.shape[:2]

        inputs = self.preprocess(kpts0, desc0, w0, h0, kpts1, desc1, w1, h1)

        # Warmup once, then measure inference latency.
        _ = self.model.inference(inputs)
        t0 = time.perf_counter()
        raw_outputs = self.model.inference(inputs)
        infer_time = (time.perf_counter() - t0) * 1000.0
        print(f"-> bsnn model inference time : {infer_time:.3f} ms")

        matches = self.postprocess(raw_outputs, kpts0, kpts1)
        vis = self.draw_matches(img0, img1, kpts0.shape[0], kpts1.shape[0], matches)
        return matches, vis


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(
        0, os.path.normpath(os.path.join(base_dir, "../../../../../utils/py_utils/deploy"))
    )
    from pybsnn_paths import resolve_model_dir, resolve_prebuild_asset

    default_model = resolve_model_dir(base_dir, "lightglue")
    default_feat0 = resolve_prebuild_asset(base_dir, "feat0.bin")
    default_feat1 = resolve_prebuild_asset(base_dir, "feat1.bin")
    default_img0 = resolve_prebuild_asset(base_dir, "image0_prepared.png")
    default_img1 = resolve_prebuild_asset(base_dir, "image1_prepared.png")

    parser = argparse.ArgumentParser(description="LightGlue PyBSNN demo")
    parser.add_argument("--model", default=default_model, help="Path to BSNN model directory")
    parser.add_argument("--feat0", default=default_feat0, help="Path to image0 LGF1 feature file")
    parser.add_argument("--feat1", default=default_feat1, help="Path to image1 LGF1 feature file")
    parser.add_argument("--img0", default=default_img0, help="Path to image0 prepared image")
    parser.add_argument("--img1", default=default_img1, help="Path to image1 prepared image")
    parser.add_argument("--threshold", type=float, default=0.1, help="Match confidence threshold")
    parser.add_argument("--max-draw", type=int, default=LG_MAX_KPTS, help="Max matches to draw")
    parser.add_argument("--output", default="pybsnn_result.jpg", help="Output visualization path")
    args = parser.parse_args()

    print("Running LightGlue Demo...")
    print(f"Model : {args.model}")
    print(f"Feat0 : {args.feat0}")
    print(f"Feat1 : {args.feat1}")
    print(f"Img0  : {args.img0}")
    print(f"Img1  : {args.img1}")

    demo = LightGlueDemo(args.model, threshold=args.threshold, max_draw=args.max_draw)
    matches, vis = demo.run(args.feat0, args.feat1, args.img0, args.img1)
    if matches is None or vis is None:
        sys.exit(1)

    print(f"Matched {matches['count']} keypoint pairs (threshold={args.threshold}).")
    cv2.imwrite(args.output, vis)
    print(f"Saved result to {args.output}")
    if matches["count"] == 0:
        print("Note: No keypoint matches found.")
    else:
        print("Test Passed: Keypoints matched successfully.")
    sys.exit(0)


if __name__ == "__main__":
    main()
