# GNN_LightBoard

面向无人机纯视觉光伏巡检的**免标定、无监督**缺陷检测与行列定位系统。

无需缺陷标注训练集、无需人工挑选干净参考图、无需相机标定板或 RTK 坐标先验：从航拍照片中提取单块组件，为每块板分配物理坐标 `(row, col)`，并在无标签条件下定位表面异常。

> Python 3.12 · 90 项单元测试 · 纯 CPU 可运行 · 无需 GPU 即可复现全部结果

---

## 目录

- [项目简介](#项目简介)
- [创新点](#创新点)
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

## 创新点

### 一、无监督检测：把光伏的物理先验编进网络拓扑

通用无监督异常检测（PatchCore / PaDiM / MuSc）的思路是"正常样本够多 + 好特征 + 距离度量"。本项目不这么走——它把**电池片晶格结构**直接编码进图的边和推理过程，因此既不需要海量正常样本，也不需要挑选干净参考图。

**1. 晶格图注意力取代全自注意力（V6 → V7 的核心差异）**

每块电池片被切成 `4×8 = 32` 个子区域，每个子区域取一个 768 维 DINOv2 token。构图时不使用全连接注意力，而是显式建立三类物理边：

- **4 邻域物理邻接**：上下左右相邻的电池子块
- **同行/同列 2-hop「组串跳边」**：对应真实组件中 busbar/组串的周期性连通
- **自环**

```python
# scripts/defect_gnn_v7.py:24
adj = build_subcell_lattice_adjacency(4, 8)   # 32×32，4 邻域 + 2-hop 跳边 + 自环
...
attn = attn.masked_fill(~adj.unsqueeze(0).unsqueeze(1), float("-inf"))
```

注意力被邻接矩阵**硬约束**——每个子块只能从它的物理邻居聚合信息，不可能跨板"抄答案"。异常判定因此天然是一次局部一致性检验，符合"板内纹理本应均匀"的物理事实，而且可解释：能直接指出它与哪个邻居不一致。

对比 V6 的 `CellContextFeatureAE` 用的是标准 `nn.TransformerEncoder`（全连接注意力），V7 的差异正在于把这层全自注意力替换成受物理约束的图注意力。

**2. 4 相位棋盘格遮挡：互斥、全覆盖、确定性推理**

```python
# scripts/defect_gnn_v7.py:166
for phase in range(4):
    dr, dc = phase // 2, phase % 2
    mask_2d[dr::2, dc::2] = True   # 4 个相位两两不交，并集恰好是全部 32 个位置
```

四个相位分别遮住（偶行偶列 / 偶行奇列 / 奇行偶列 / 奇行奇列）。关键性质：**每个子块被评分的时刻，它必定处于完全遮挡状态**，得分就是"仅凭晶格邻居重建它"的误差。

相比随机遮挡多次采样再平均，这个设计没有重复计数、没有采样方差，单次确定性推理即可覆盖全部 32 个位置。

**3. 在特征空间重建，而非像素空间**

重建目标是 L2 归一化的 DINOv2 token，损失为余弦距离加 `0.25 × MSE`。这是有意的选择：像素空间重建会被镜面高光和高频栅线主导，自编码器会优先学会"怎么画出高光"而不是"结构是否正常"；特征空间重建直接对应语义结构。

**4. 噪声尺度是实测的，不是假设的**

阈值不靠人工调参。对真实电池片施加**曝光 ±2%、缩放 2%、亚像素往返位移**三类扰动（`VARIANTS`），用这些扰动的响应分布来确定"多大才算异常"。这使得"无标注"不等于"无标定"——标定对象是噪声地板，而非缺陷标签。

**5. TTA：只解冻不到 10 万参数**

面对域偏移，冻结 GAT encoder/decoder，**仅解冻 `in_adapter`**（`768→128` 线性层 + LayerNorm，共 98,688 个参数），在新到达的未标注单板上做 12 步 AdamW 优化，CPU 耗时 **0.836 s**。

> 诚实口径：实测 AUROC `0.9706 → 0.9696`（基本持平，-0.001），对比度 `2.561× → 2.576×`。TTA 的价值是**以极低成本维持域偏移下的稳定性**，不是提升精度。

### 二、无人机局部地图：解决周期性晶格导致的整数歧义

这不是通用视觉 SLAM。光伏阵列是**高度周期性**的重复结构，任何基于视觉里程计的相对位移在取整时都可能锁错一个周期——这是通用 SLAM 里不存在的失效模式。本项目的建图模块专门为它设计。

**1. 触边残板参与定位，但不参与检测**

一帧图像里完整的板才可被判定状态，而**被画面边缘截断的残板只用于推算邻接步长与阵列边界**，状态保持 `unvisited`。这样单帧的有效信息量从"1 块板"提升到"整个可见邻域"。

**2. 抗混叠：几何估计 + 外观指纹双重校验**

纯几何路径先做 SIFT（无则 ORB）匹配、ratio test `0.78`、RANSAC（重投影 `12.0`）求单应，并用行列式 `0.25 < |det| < 4.0` 拒绝退化变换；再把当前 anchor 中心经单应投到上一帧、再经上一帧的 `img→grid` 单应投到网格坐标，得到**连续**位移后取整。

但取整就是歧义的来源。所以加了一层外观指纹：把 anchor 矫正成 `64×64` 零均值灰度缩略图，在**已有地图中 L1 距离 ≤ 2 的邻域**内做 NCC 匹配，命中则**直接覆盖**几何估计：

```python
# scripts/local_topo_map.py:166
if best_ncc >= 0.92 or (inliers < 10 and best_ncc >= 0.86):
    best_dr = best_reloc_rc[0] - pr    # 用"长得像不像见过的那块板"消解整数歧义
```

两档阈值是有意设计：几何置信时用严格阈值 `0.92`，几何弱（内点 < 10）时才放宽容忍到 `0.86`。

**3. 滑动窗口关键帧共识，抗跳拍**

保留最近 5 帧关键帧，对最近 3 帧各算一次位移，按 `inliers + 100×NCC`（指纹重定位额外 +50）打分取最优。这解决了无人机跳拍或大跨度位移导致单帧匹配直接失效的问题。

**4. 阵列物理边界自动识别**

把邻板槽位经单应映射到 `100 px/单位` 的标准画布，同时 warp 一个全 1 的 FOV 掩膜。若某槽位**视野覆盖率 ≥ 12% 但蓝色电池占比 < 8%**，即判定为阵列物理边缘，写入 `boundary_flags`。无需任何先验就知道"哪边已经到头了"。

**5. 双模式 + 三态状态机 + 下一步引导**

| 模式 | 适用工况 | 处理 |
| :--- | :--- | :--- |
| `known_grid` | 已知阵列总行列 `(R, C)` | 预建网格，坐标逐格 `clamp` 到边界，防止累计漂移越界 |
| `open_traversal` | 完全无先验 | 以首帧为 `(0,0)` 向四邻域扩展，结束时用 `min_row/min_col` 归一化为 0 索引完整表格 |

三态为 `inspected / unvisited / needs_recheck`。`recommend_next_target()` 按「复查优先 → 未访次之」选择目标，排序键为 `(是否同行, 曼哈顿距离, |Δ行|)`，输出形如 `RIGHT(1)` 的飞行动作。

### 三、双向闭环：建图如何反哺检测

两个方向不是并列的两个功能，而是互相供给的关系：

- **建图 → 检测**：多视角本征分解需要"同一块物理板的多个视角"，这个对应关系正是建图给出的 `(row, col)`。据此可在成像模型 `I = R·s + G`（高光为加性非负项）下，先按中位亮度归一化曝光，再取逐像素的**25 分位下包络**作为视角无关的本征反照率 `R(x)`，高光层 `G_k = max(0, I_k − R·s_k)`。纯 numpy 十余行，无需训练且物理可解释。
- **建图 → 检测（去污染）**：物理 ID 用于把同一块板的其他视角帧从供体池中剔除，避免"自己参照自己"造成漏检。
- **检测 → 建图**：检测结果（是否需要复查）回写为板的状态，驱动下一步飞行规划。

多视角一致性聚合是这条闭环的量化体现：跨视角取中位数，并按 `exp(-0.75·std/median)` 惩罚高方差像素——瞬时高光只在单帧尖峰，被压掉；持续缺陷在所有视角一致，被保留。实测高光抑制率 **96.86%**，缺陷保留率 **99.58%**。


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
