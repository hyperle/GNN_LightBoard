# GNN_LightBoard

面向无人机纯视觉光伏巡检的**免标定、无监督**缺陷检测与行列定位系统。

无需缺陷标注训练集、无需人工挑选干净参考图、无需相机标定板或 RTK 坐标先验：从航拍照片中提取单块组件，为每块板分配物理坐标 `(row, col)`，并在无标签条件下定位表面异常。

> Python 3.12 · 90 项单元测试 · 纯 CPU 可运行 · 无需 GPU 即可复现全部结果

---

## 目录

- [项目简介](#项目简介)
- [环境准备](#环境准备)
- [快速开始](#快速开始)
- [代码结构](#代码结构)
- [主要脚本](#主要脚本)
- [数据与输出约定](#数据与输出约定)
- [测试](#测试)
- [文档](#文档)
- [已知限制](#已知限制)
- [仓库约定](#仓库约定)
- [贡献](#贡献)
- [许可](#许可)

## 项目简介

传统光伏巡检依赖有监督目标检测，面临三个瓶颈：缺陷样本稀缺、标注成本高；GPS 漂移导致检出缺陷后无法对应到阵列中的具体位置；镜面反光与视角倾斜造成大量误报。

本项目把**多视角建图**与**图结构无监督检测**耦合，形成四段式流水线：

| 阶段 | 作用 | 核心模块 |
| :--- | :--- | :--- |
| **1. 几何感知** | 定位单帧内的全部完整板与边缘残缺板块，求解局部单应性恢复阵列相对网格 | `panel_grid.py`、`extract_panels.py` |
| **2. 拓扑建图** | 为每块板分配物理 ID `(row, col)`，追踪 `已检 / 未检 / 需复检` 三态并引导下一步飞行 | `local_topo_map.py` |
| **3. 无监督检测** | 冻结特征跨图共识 → 细胞上下文自监督重建 → 晶格图注意力掩码自编码器，逐级演进 | `defect_neural_v5.py` → `defect_unsupervised_v6.py` → `defect_gnn_v7.py` |
| **4. 高光解耦** | 利用连续多视角在成像模型 `I = R·s + G` 下剥离瞬时高光，保留本征缺陷层 | `intrinsic_glare_v7.py` |

建图产出的物理 ID 会反过来排除"同一块板的不同视角帧互为参照"造成的漏检（Identity Leakage），两个方向构成闭环。

## 环境准备

**系统依赖**：Python 3.12（当前唯一验证过的版本）、可读取 HEIC 的 ImageMagick 与系统 `libheif`。

```bash
python3 -m venv .venv
source .venv/bin/activate
```

按需安装依赖，四档逐层叠加：

| 依赖文件 | 内容 | 适用场景 |
| :--- | :--- | :--- |
| `requirements.txt` | numpy、opencv-python、Pillow、pillow-heif | 单板提取、几何处理（**必备基础**） |
| `requirements-inspection.txt` | + scipy | 表面异常检测、跨图特征 |
| `requirements-dinov2.txt` | + torch、torchvision | V5/V6/V7 神经特征推理 |
| `requirements-sam3.txt` | + SAM 3（从 GitHub 安装） | 可选神经分割后端 |

```bash
pip install -r requirements.txt            # 最小可用环境
pip install -r requirements-inspection.txt # 含表面检测
```

**DINOv2 资产**（仅 V5/V6/V7 需要）不入库，用脚本按需获取——它只依赖标准库，可在无 torch 的机器上单独运行：

```bash
python3 scripts/prepare_dinov2_assets.py --fetch   # 下载源码与权重到 dinov2_assets/
python3 scripts/prepare_dinov2_assets.py           # 仅校验现有资产并写入 assets_status.json
```

下载官方 DINOv2 源码与 `dinov2_vits14_pretrain.pth` 权重，带 SHA-256 完整性基线；资产一旦建立，后续校验会拒绝被篡改的快照。**文件存在不等于模型可用**，推理自检见 `scripts/smoke_dinov2.py`。

## 快速开始

### 1. 从源照片提取单块组件

```bash
python3 scripts/extract_panels.py \
  --input database/Guangfu \
  --output outputs/my_panels \
  --backend geometry \
  --target separator-region \
  --aspect-ratio auto \
  --orientation landscape \
  --boundary glass
```

详细参数见 `--help`；输出目录必须为空（`--resume` 可断点续跑）。

### 2. 对序列做行列拓扑建图

先用真实板纹理合成带透视与瞬时高光的连续序列（Path A 基准，含 100% 精确 `(row, col)` 真值）：

```bash
python3 scripts/build_real_sequence_benchmark.py \
  --panels outputs/panels_3x2/panels \
  --output outputs/real_seq_benchmark \
  --rows 3 --cols 4
```

再对该序列建图：

```bash
python3 scripts/run_topo_inspection.py \
  --input outputs/real_seq_benchmark/frames \
  --output outputs/my_topo_run \
  --mode open_traversal
```

`--mode known_grid --rows 3 --cols 4` 切换为先验总行列模式。无先验时仅需 `--input` 一个有序序列目录。

### 3. 全量测试

```bash
python3 -m unittest discover -s tests -q
```

### 4. V6/V7 统一评测

```bash
python3 scripts/run_v7_unified.py --output outputs/my_v7
```

⚠️ V6/V7 脚本依赖先行产出的中间件：V5 特征缓存（`outputs/defect_validation_v5_known_mark/actual_features.npz`）、Path A 基准序列（`outputs/real_seq_benchmark/`）与已提取面板（`outputs/panels_3x2/panels/`）。这些路径当前是脚本内固定常量，从零构建时需按 `docs/` 中各版本文档的顺序先跑完上游步骤。

## 代码结构

```
GNN_LightBoard/
├── scripts/                     核心实现与可执行入口
│   └── gnn_lightboard/          统一包：拓扑 SLAM、分层 GNN、本征分解
│       ├── topo_slam.py
│       ├── hierarchical_gnn.py
│       ├── intrinsic_albedo.py
│       └── pipeline.py          全数据集一体化流水线
├── tests/                       90 项单元测试
├── docs/                        方法与实现说明
├── database/Guangfu/            204 张源照片（HEIC，只读，未入库）
├── dinov2_assets/               DINOv2 源码与权重（未入库，脚本获取）
├── outputs/                     运行产物（未入库）
├── requirements*.txt
├── .githooks/pre-commit         大文件拦截钩子
└── .gitattributes / .gitignore
```

`scripts/` 为扁平布局，模块之间直接 `import`。从仓库根目录用 `python3 scripts/<name>.py` 调用即可（Python 会自动把脚本所在目录加入 `sys.path`）。

## 主要脚本

按职责分组，**标粗为当前主线**：

| 职责 | 脚本 |
| :--- | :--- |
| 单板提取与重导出 | **`extract_panels.py`**、`reexport_panels.py`、`prepare_accuracy_review.py` |
| 单帧多板感知 | **`panel_grid.py`** |
| 拓扑建图 | **`local_topo_map.py`**、**`run_topo_inspection.py`** |
| 缺陷检测（演进） | `detect_defects.py` → `detect_defects_v3/v4/v5.py`、`defect_core.py`、`defect_consensus.py`、`defect_adaptive.py`、**`defect_neural_v5.py`** |
| 自监督与图模型 | **`defect_unsupervised_v6.py`**、**`defect_gnn_v7.py`**、**`intrinsic_glare_v7.py`**、`run_v7_unified.py` |
| 表面异常检测 | `inspect_surfaces.py`、`surface_core.py`、`validate_surface_inspection.py` |
| 基准与评测 | `build_real_sequence_benchmark.py`、`validate_defects*.py`、`validate_known_mark_v5.py`、`report_*.py` |
| 特征与资产 | `cross_image_features.py`、`prepare_dinov2_assets.py`、`smoke_dinov2.py` |
| 可视化导出 | `render_*.py`、`preserve_prior_reviews.py` |

带版本号的脚本（`v3`/`v4`/`v5`）是历史迭代，**保留用于复现与对比**，改动主线时不必同步修改；各版本差异见 `docs/defect_detection_v*.md`。

## 数据与输出约定

- **输入**：`database/Guangfu/` 下 204 张 HEIC，程序对源文件**只读**，运行后可用 SHA-256 复核未被修改。
- **输出**：每个运行目录自包含 `summary.json`、`manifest.csv` 与 `metadata/`，记录来源映射、变换矩阵与参数，不需要打开 HTML 即可追溯。
- **输出目录默认必须为空**，防止覆盖既有结果；重跑请换新目录。
- **统一展示尺寸**：`outputs/panels_3x2/panels/` 为 1500×1000（3:2）横向面板图。
- **执行顺序**：面板提取 → 基准构建 / 表面检测 → V5 特征缓存 → V6/V7 评测。`outputs/` 中的中间件不在仓库内，新环境需按序重建。

## 测试

```bash
python3 -m unittest discover -s tests -q     # 安静模式
python3 -m unittest discover -s tests -v     # 逐项输出
```

覆盖内部白色分隔带误检防护、触边残缺板排除、强透视下比例恢复、源图不变性、输出溯源与断点复用等。**合成测试不能替代真实照片的识别精度评测。**

## 文档

| 文档 | 内容 |
| :--- | :--- |
| `docs/defect_detection_v5.md` | 神经评分、可靠度分级与报警复核 |
| `docs/defect_detection_v4.md` / `v3` / `v2` | 历史版本方法与验证 |
| `docs/dinov2_offline_setup.md` | DINOv2 离线环境配置 |
| `docs/surface_inspection_implementation.md` | 表面异常检测实现 |
| `docs/reference_free_surface_inspection.md` | 无参照表面检测的论文路线 |
| `docs/visible_surface_defect_plan.md` | 可见表面缺陷研究计划 |

## 已知限制

本项目是**候选定位系统，不是已验证的缺陷分类器**。使用时请注意：

1. 未在真实人工像素标注上做全量精度评测——现有 ROI 指标来自已知白斑诊断区域，不代表全场召回率。
2. 视觉参照排除组不等于已确认的物理组件编号；跨图污染仍可能存在。
3. 近似显著性筛选依赖背景模型，不保证真实误报率；同质积灰、阴影、细裂纹仍有局限。
4. 几何规则通过不代表识别正确；未导出也不能断言照片中没有完整组件。
5. 照片含同一组件的重复视角，导出图片数**不等于**独立物理组件数。
6. 仅在纯 CPU 环境验证；未在机载边缘端实测实时性。
7. SAM 3 后端仅有接口代码，**未完成真实推理验证**。

## 仓库约定

仓库只跟踪源码与文档（约 4 MB）。wheel 包、模型权重、数据集和运行产物均不入库。

- 大文件规则见 `.gitignore`，二进制标记见 `.gitattributes`
- 克隆后启用大文件拦截钩子（`core.hooksPath` 不随仓库分发，每台机器执行一次）：

```bash
git config core.hooksPath .githooks
```

钩子拒绝任何超过 50 MB 的暂存文件及 `.whl`、`.pth`、`.safetensors` 等权重的误提交。GitHub 单文件上限 100 MB、单次推送上限 2 GiB，超限会被服务器拒绝。

## 贡献

改动主线脚本时请先跑全量测试，并为新行为补充单元测试。带版本号的历史脚本不建议改动。

## 许可

当前仓库未声明许可证。若计划公开发布，建议补充 `LICENSE`（如 MIT 或 Apache-2.0）。
