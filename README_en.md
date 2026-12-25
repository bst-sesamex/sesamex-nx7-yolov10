[简体中文](./README_cn.md) | English

# sesamex-nx7-yolov10

YOLOv10 object detection on BST **NX-7100-D032-L** — yolov10n / yolov10s / yolov10m / yolov10b / yolov10l / yolov10x, 6 BSTNNX FP16 packages. Compile-time full-simulation bit-match passed; board-verified (C++ and Python demos).

- **Purpose**: end-to-end COCO-80 boxes (NMS inside the graph)
- **Upstream**: Ultralytics YOLOv10 (AGPL-3.0)
- **Toolchain**: `bst_ai_tools:2.2.0-a2000l` (bst_run 2.2.0, target `A2000L`)
- **Board runtime**: libbsnnrt v1.5.7 (BSNN 0.13 API), OpenCV 4.6, Ubuntu 24.04 aarch64

## 1. Model and parameters

| parameter | value |
|---|---|
| input | 640x640 RGB (letterbox, pad 114) |
| output | `[1,300,6]` (x1,y1,x2,y2,score,class; **NMS inside the graph**) |
| postprocess | CPU: threshold + letterbox undo (no extra NMS) |
| classes | 80 (COCO) |
| precision | FP16 |
| batch | 1 |

## 2. Packages and board FPS (NX-7100-D032-L, sampbench, batch 1, -l 100 -p 4)

| model | FPS |
|---|---:|
| `yolov10n` | 823.72 |
| `yolov10s` | 576.37 |
| `yolov10m` | 345.78 |
| `yolov10b` | 267.95 |
| `yolov10l` | 217.25 |
| `yolov10x` | 162.63 |

## 3. Layout

```
├── README_cn.md / README_en.md   this file (Chinese / English)
├── use.md                       directory overview
├── runtime_envs.md              board / toolchain versions
├── LICENSE                      Apache-2.0 (code); weights AGPL-3.0, see §9
├── manifest.yaml                BSTNNX version + per-package SHA256
├── conversion/                  pt→onnx export, compile scripts, upstream assets
├── model/a2000l/                6 compiled packages (5 files each)
├── runtime/cpp/                 C++ board demo (CMake)
├── runtime/python/              Python board demo (ctypes over libbsnnrt)
├── evaluator/                   validation scripts (pybsnn / onnx)
├── test_data/                   test images (functional / letterbox edge)
├── benchmarks/a2000l/           sampbench records
└── tools/                       verify / assets / deploy / benchmark scripts
```

Each package has 5 files: `metadata.bin` / `weight_0.bin` / `weight_1.bin` / `low_level_dag_0.bin` / `rvv_lib.bin`.

## 4. Model conversion (pt → onnx, x86 host)

```bash
pip3 install ultralytics==8.3.241 onnx onnxsim
cd conversion
python3 export_onnx_yolo.py --pt-dir assets/pt --out-dir assets/onnx
# out: conversion/assets/onnx/yolov10{n,s,m,b,l,x}.onnx (opset 12, 640x640)
```

## 5. Compilation (onnx → BSTNNX FP16, x86 host docker)

```bash
cd conversion
bash compile.sh                      # all 6 variants -> conversion/output/a2000l/
bash compile.sh yolov10n             # single variant
# copy output/a2000l/<variant> into model/a2000l/, then:
python3 ../tools/verify_models.py
```

## 6. Board test (NX-7100-D032-L, Ubuntu 24.04 aarch64)

### 6.1 C++ demo

```bash
# deploy from the host
bash tools/deploy_to_board.sh <board-ip> <root-password> a2000l

# build on the board
cd runtime/cpp && bash build.sh

# run (task auto-detected; default yolov10n + test_data/bus.jpg)
bash run_demo.sh
./build/yolov10_demo -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov10n -o ./output/result.jpg
```

### 6.2 Python demo (ctypes over libbsnnrt, self-contained)

```bash
cd runtime/python
python3 pybsnn_demo.py -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov10n
python3 pybsnn_demo.py -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov10n --loop 100   # FPS
```

### 6.3 Pure-inference FPS (sampbench)

```bash
/userdata/bsnn/app/bsnn-sampbench -m model/a2000l/yolov10n/metadata.bin -l 100 -p 4
# all 6 variants:
bash tools/benchmark_all.sh a2000l 100
```

## 7. Visual examples

| model | file |
|---|---|
| `yolov10n` | [test_data/yolov10n_cpp_a2000l.jpg](./test_data/yolov10n_cpp_a2000l.jpg) |
| `yolov10s` | [test_data/yolov10s_cpp_a2000l.jpg](./test_data/yolov10s_cpp_a2000l.jpg) |
| `yolov10m` | [test_data/yolov10m_cpp_a2000l.jpg](./test_data/yolov10m_cpp_a2000l.jpg) |
| `yolov10b` | [test_data/yolov10b_cpp_a2000l.jpg](./test_data/yolov10b_cpp_a2000l.jpg) |
| `yolov10l` | [test_data/yolov10l_cpp_a2000l.jpg](./test_data/yolov10l_cpp_a2000l.jpg) |
| `yolov10x` | [test_data/yolov10x_cpp_a2000l.jpg](./test_data/yolov10x_cpp_a2000l.jpg) |

```bash
./build/yolov10_demo -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov10x -o ./output/result.jpg
```

## 8. Validation standard

The yolov10 ONNX graph contains NMS and outputs `[1,300,6]` (each row is
`x1,y1,x2,y2,score,class`). Rows with score ~0 are empty NMS slots whose
coordinates are undefined, so element-wise cosine comparison produces false
alarms (`--compare` shows FAIL, which does not mean the board is wrong). This
page uses detection-level agreement instead:

- keep boxes with score >= 0.25, greedy-match by same class + IoU >= 0.5;
- report match rate, min IoU, max coordinate error (px), max score error;
- PASS when match rate >= 98% and min IoU >= 0.85.

NX-7100-D032-L measured (100 random test images, seed 0):

| model | ref/board boxes | match rate | min IoU | max dxy | max dscore | result |
|---|---|---|---|---|---|---|
| `yolov10n` | 422/421 | 99.53% | 0.9459 | 1.908 px | 0.2143 | PASS |
| `yolov10s` | 580/577 | 99.14% | 0.9480 | 0.579 px | 0.2957 | PASS |
| `yolov10m` | 579/578 | 99.48% | 0.9415 | 2.740 px | 0.0420 | PASS |
| `yolov10b` | 597/591 | 98.99% | 0.9382 | 0.591 px | 0.1368 | PASS |
| `yolov10l` | 591/584 | 98.82% | 0.9477 | 0.857 px | 0.1562 | PASS |
| `yolov10x` | 617/616 | 99.68% | 0.8910 | 0.724 px | 0.2800 | PASS |

See [evaluator/README.md](./evaluator/README.md) for the reproduction script.

## 9. License

- **code/config/docs** (runtime, conversion, evaluator, tools): Apache-2.0, see [LICENSE](./LICENSE).
- **model weights** (packages under model/ and upstream .pt/.onnx): released by Ultralytics YOLOv10 under
  **AGPL-3.0**; commercial use needs an Ultralytics license.
