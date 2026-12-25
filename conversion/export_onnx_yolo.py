#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""export_onnx_yolo.py — 将 YOLOv10 目标检测官方 .pt 权重导出为 ONNX（yolov10{n,s,m,b,l,x}）

YOLOv10 官方权重按 ultralytics 默认导出语义（端到端，NMS 在图内）：

  `[1,300,6]`: x1,y1,x2,y2,score,class

用法:
    python3 export_onnx_yolo.py                    # 全部 6 个规模
    python3 export_onnx_yolo.py --sizes n s m b l x  # 指定规模
    python3 export_onnx_yolo.py --pt-dir assets/pt --out-dir assets/onnx

环境: pip install ultralytics==8.3.241 onnx onnxsim
"""
import argparse
import os
import shutil
import sys

PREFIX = "yolov10"
SUFFIX = ""
SIZES = ['n', 's', 'm', 'b', 'l', 'x']


def export_one(pt_path, out_path):
    from ultralytics import YOLO
    try:
        model = YOLO(pt_path)
        if model.task in ("detect", "segment", "pose"):
            # 官方导出语义（含 decode，不做 NMS），保证 ONNX 与 .pt 输出一致
            model.model.model[-1].with_postprocess = True
        exported = model.export(format="onnx", imgsz=640, opset=12, device="cpu")
        if os.path.abspath(exported) != os.path.abspath(out_path):
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            try:
                os.replace(exported, out_path)
            except OSError:  # cross-device
                shutil.copy2(exported, out_path)
                os.remove(exported)
        return True, out_path
    except Exception as e:  # noqa: BLE001
        return False, "%s: %s" % (type(e).__name__, e)


def main():
    ap = argparse.ArgumentParser(description="YOLOv10 pt -> onnx exporter")
    ap.add_argument("--pt-dir", default="assets/pt",
                    help="目录，内含 yolov10{n,s,m,b,l,x}.pt（仓库自带 conversion/assets/pt）")
    ap.add_argument("--out-dir", default="assets/onnx", help="onnx 输出目录")
    ap.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
    args = ap.parse_args()

    pt_dir = os.path.abspath(args.pt_dir)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    ok_list, fail_list = [], []
    for size in args.sizes:
        name = PREFIX + size + SUFFIX
        pt_path = os.path.join(pt_dir, name + ".pt")
        out_path = os.path.join(out_dir, name + ".onnx")
        if not os.path.exists(pt_path):
            print("[SKIP] %s: pt not found (%s)" % (name, pt_path))
            continue
        if os.path.exists(out_path):
            print("[SKIP] %s: onnx already exists (%s)" % (name, out_path))
            ok_list.append(name)
            continue
        print("[EXPORT] %s ..." % name, flush=True)
        ok, msg = export_one(pt_path, out_path)
        print("  -> %s: %s" % ("OK" if ok else "FAIL", msg), flush=True)
        (ok_list if ok else fail_list).append(name)

    print("\n========== summary ==========")
    print("ok  : %d" % len(ok_list))
    print("fail: %d %s" % (len(fail_list), fail_list))
    sys.exit(1 if fail_list else 0)


if __name__ == "__main__":
    main()
