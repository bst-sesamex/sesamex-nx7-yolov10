[English](./README_en.md) | 简体中文

# sesamex-nx7-yolov10

YOLOv10 目标检测 在 BST **NX-7100-D032-L** 上的部署包 —— yolov10n / yolov10s / yolov10m / yolov10b / yolov10l / yolov10x 共 6 个 BSTNNX FP16 编译包，编译期全量仿真 bit-match 通过，板端验证通过（C++ 与 Python demo）。

- **用途**：输出 COCO 80 类检测框（端到端，NMS 在图内），用于通用目标检测
- **上游**：Ultralytics YOLOv10（AGPL-3.0）
- **工具链**：`bst_ai_tools:2.2.0-a2000l`（bst_run 2.2.0，目标 `A2000L`）
- **板端 runtime**：libbsnnrt v1.5.7（BSNN 0.13 API），OpenCV 4.6，Ubuntu 24.04 aarch64

## 1. 模型与参数

| 参数 | 值 |
|---|---|
| 输入 | 640×640 RGB（letterbox，pad 114） |
| 输出 | `[1,300,6]`（x1,y1,x2,y2,score,class，**NMS 在图内**） |
| 后处理 | CPU：阈值过滤 + letterbox 反变换（无额外 NMS） |
| 类别数 | 80（COCO） |
| 精度 | FP16 |
| batch | 1 |

## 2. 支持的模型与板端 FPS（NX-7100-D032-L，sampbench 纯推理，batch 1，-l 100 -p 4）

| 模型 | FPS |
|---|---:|
| `yolov10n` | 823.72 |
| `yolov10s` | 576.37 |
| `yolov10m` | 345.78 |
| `yolov10b` | 267.95 |
| `yolov10l` | 217.25 |
| `yolov10x` | 162.63 |

## 3. 目录结构

```
├── README_cn.md / README_en.md   本文件（中文 / English）
├── use.md                       目录用途速览
├── runtime_envs.md              板端/工具链版本记录
├── LICENSE                      Apache-2.0（代码）；权重 AGPL-3.0 见 §9
├── manifest.yaml                BSTNNX 版本 + 各包 SHA256 索引
├── conversion/                  模型编译：pt→onnx 导出、编译脚本、上游资产
├── model/a2000l/                6 个编译产物包（每包 5 文件）
├── runtime/cpp/                 C++ 板端 demo（CMake）
├── runtime/python/              Python 板端 demo（ctypes 直调 libbsnnrt）
├── evaluator/                   验证脚本（pybsnn / onnx 双后端）
├── test_data/                   测试图（功能图 / letterbox 边界图）
├── benchmarks/a2000l/           sampbench 测速记录
└── tools/                       校验 / 资产校验 / 上板 / benchmark 脚本
```

每包固定 5 文件：`metadata.bin` / `weight_0.bin` / `weight_1.bin` / `low_level_dag_0.bin` / `rvv_lib.bin`。

## 4. 模型转换（pt → onnx，x86 主机）

```bash
pip3 install ultralytics==8.3.241 onnx onnxsim
cd conversion
python3 export_onnx_yolo.py --pt-dir assets/pt --out-dir assets/onnx
# 产物: conversion/assets/onnx/yolov10{n,s,m,b,l,x}.onnx（opset 12, 640×640）
```

## 5. 模型编译（onnx → BSTNNX FP16，x86 主机 docker）

```bash
cd conversion
bash compile.sh                      # 全部 6 个规格 → conversion/output/a2000l/
bash compile.sh yolov10n             # 只编译一个规格
# 编译完成后把 output/a2000l/<variant> 拷入 model/a2000l/，然后校验:
python3 ../tools/verify_models.py
```

## 6. 板端测试（NX-7100-D032-L，Ubuntu 24.04 aarch64）

### 6.1 C++ demo

```bash
# 上板（主机侧，板 IP/密码作参数）
bash tools/deploy_to_board.sh <board-ip> <root-password> a2000l

# 板上编译（cmake + g++，OpenCV 4.x，libbsnnrt 0.13 API）
cd runtime/cpp && bash build.sh

# 运行（任务由输出 shape 自动识别；默认 yolov10n + test_data/bus.jpg）
bash run_demo.sh
./build/yolov10_demo -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov10n -o ./output/result.jpg
```

### 6.2 Python demo（ctypes 直调 libbsnnrt，自包含，无需 pybsnn wheel）

```bash
cd runtime/python
python3 pybsnn_demo.py -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov10n
python3 pybsnn_demo.py -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov10n --loop 100   # 附 FPS
```

### 6.3 纯推理 FPS（sampbench）

```bash
/userdata/bsnn/app/bsnn-sampbench -m model/a2000l/yolov10n/metadata.bin -l 100 -p 4
# 或一键全部 6 个规格:
bash tools/benchmark_all.sh a2000l 100
```

## 7. 可视化示例

| 模型 | 文件 |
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

## 8. 验证标准

yolov10 的 ONNX 图内含 NMS，输出 `[1,300,6]`（每行 `x1,y1,x2,y2,score,class`）。score≈0 的行是
NMS 空槽位，坐标无定义，逐元素余弦比对会产生误报（`--compare` 会显示 FAIL，不代表板端出错）。
本节采用检测级一致性：

- 取 score ≥ 0.25 的框，按“类别相同 + IoU ≥ 0.5”贪心匹配；
- 统计匹配率、匹配对最低 IoU、坐标最大偏差（像素）、置信度最大偏差；
- 匹配率 ≥ 98% 且最低 IoU ≥ 0.85 判 PASS。

NX-7100-D032-L 实测（100 张随机测试图，seed 0）：

| 模型 | 参考框/板端框 | 匹配率 | 最低 IoU | 最大坐标偏差 | 最大置信度偏差 | 结果 |
|---|---|---|---|---|---|---|
| `yolov10n` | 422/421 | 99.53% | 0.9459 | 1.908 px | 0.2143 | PASS |
| `yolov10s` | 580/577 | 99.14% | 0.9480 | 0.579 px | 0.2957 | PASS |
| `yolov10m` | 579/578 | 99.48% | 0.9415 | 2.740 px | 0.0420 | PASS |
| `yolov10b` | 597/591 | 98.99% | 0.9382 | 0.591 px | 0.1368 | PASS |
| `yolov10l` | 591/584 | 98.82% | 0.9477 | 0.857 px | 0.1562 | PASS |
| `yolov10x` | 617/616 | 99.68% | 0.8910 | 0.724 px | 0.2800 | PASS |

复现脚本见 [evaluator/README.md](./evaluator/README.md)。

## 9. 许可

- **代码/配置/文档**（runtime、conversion、evaluator、tools）：Apache-2.0，见 [LICENSE](./LICENSE)。
- **模型权重**（model/ 编译包及上游 .pt/.onnx）：Ultralytics YOLOv10 以 **AGPL-3.0** 发布，
  编译产物沿用该许可；商用需 Ultralytics 商业授权。
