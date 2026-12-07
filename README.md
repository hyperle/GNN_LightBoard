# GNN_LightBoard

**零人工标定、纯视觉无人机光伏板无监督缺陷检测与局部拓扑建图系统**

本项目面向空旷空域下的无人机（UAV）纯视觉光伏电站巡检场景，在**无需缺陷标注训练集、无需人工挑选干净参考图、无需相机标定与高精度 RTK/GPS 先验**的前提下，构建“**空间拓扑建图 ↔ 无监督缺陷感知**”双向闭环系统。

---

## 核心能力

1. **纯视觉双模式局部拓扑建图（`TopologicalSLAM`）**
   - **单帧多板感知**：同时检出画面内所有完整光伏板与边缘残缺邻板，恢复规范网格相对坐标 $(\Delta r, \Delta c)$ 与物理阵列边界（`boundary_flags`）。
   - **连续链式跟踪与 2D 位姿图优化**：通过无完整板过渡帧的连续单应性链式传递、网格一致性闭环边与加权最小二乘位姿图松弛，消除周期纹理错格漂移。
   - **双模式行列定位**：支持**先验总行列模式（`known_grid`）**与**无先验开放遍历模式（`open_traversal`）**，维护 `unvisited / inspected / needs_recheck` 巡检状态机并实时引导下一目标。
2. **两级分层晶格图注意力掩码自编码器（`HierarchicalLatticeGNN`）**
   - **Level-1（细胞内部子格 GAT）**：在 DINOv2 ViT-S/14 提取的 `(4×8, 768)` 电池片子格图上做 4 邻域 + 2-hop 跳跃边掩码重建，捕获局部白斑、污渍与裂纹。
   - **Level-2（整板电池片组串 GAT）**：在整块光伏板的电池片行列拓扑图上建模跨细胞消息传递，捕获整片电池片暗化或组串级异常。
3. **多视角本征高光分解闭环（`intrinsic_albedo`）**
   - 利用连续航拍的多视角单应性对齐，基于物理成像模型 $I_t(x) = R(x)\cdot s_t + G_t(x)$ 分离**视角不变本征反射率层 $R(x)$** 与**瞬时镜面高光层 $G_t(x)$**，并将恢复出的 $R(x)$ 送回 DINOv2 + 分层 GNN 降低强反光误报。
4. **物理板 ID 供体去污染**
   - 将建图产出的唯一物理 ID（如 `R00_C02`）接入跨图供体池互斥逻辑（`NeuralCrossBank`），从根本上避免同一块光伏板的不同视角互为参照导致的漏检。

---

## 代码结构

```text
GNN_LightBoard/
├── scripts/
│   ├── gnn_lightboard/              # 统一核心包
│   │   ├── topo_slam.py             # 连续链式跟踪 + 2D 位姿图优化拓扑建图
│   │   ├── hierarchical_gnn.py      # 两级分层晶格图注意力掩码自编码器
│   │   ├── intrinsic_albedo.py      # 多视角单应性本征反射率/高光分解
│   │   ├── env_benchmark.py         # 5 维户外环境干扰基准与 Low-FPR/PRO/保序指标
│   │   ├── gated_symmetry.py        # 正常尾部抑制 (NTS) + 隔离蒸馏 Anytime 架构与保序适配
│   │   └── pipeline.py              # 批处理 DINOv2 提取 + 分层 GNN + 本征闭环流水线
│   ├── run_env_ablation.py          # 5 维环境干扰与 Anytime 算力消融实验 CLI 入口
│   ├── extract_panels.py            # 单板几何定位与透视校正（源照片只读）
│   ├── reexport_panels.py           # 统一 3:2 比例重采样导出
│   ├── panel_grid.py                # 单帧多板检测与正射网格恢复
│   ├── local_topo_map.py            # 双方案拓扑建图与状态机可视化
│   ├── run_topo_inspection.py       # 序列建图 CLI 入口
│   ├── build_real_sequence_benchmark.py  # Path A 真实纹理连续航拍序列基准
│   ├── defect_neural_v5.py          # V5 扰动标定与物理 ID 供体互斥
│   ├── defect_unsupervised_v6.py    # V6 特征空间自监督重建 + 多视角聚合
│   ├── defect_gnn_v7.py             # V7 图掩码自编码器与 TTA 接口
│   ├── run_v7_unified.py            # V7 统一评测脚本
│   ├── prepare_dinov2_assets.py     # DINOv2 源码与权重校验/获取
│   └── smoke_dinov2.py              # DINOv2 离线 CPU 推理自检
├── tests/                           # 96 项单元测试
├── reports/                         # 学术技术报告与配套实测图表（technical_report.md + figures/）
├── docs/                            # V2~V5 方法设计、离线环境与实现说明
├── database/Guangfu/                # 204 张原始 HEIC 照片（只读，未入库）
├── dinov2_assets/                   # DINOv2 本地源码与 ViT-S/14 权重（未入库）
├── outputs/                         # 实验输出与特征缓存（未入库）
├── requirements.txt                 # 基础依赖
├── requirements-inspection.txt      # 表面异常检测依赖
└── requirements-dinov2.txt          # DINOv2 与图网络依赖
```

---

## 环境配置与离线资产

### 1. 安装依赖

```bash
# 基础与几何/表面检测依赖
pip install -r requirements.txt
pip install -r requirements-inspection.txt

# 深度学习与 DINOv2 环境（建议使用独立虚拟环境 .venv-dinov2）
python3 -m venv .venv-dinov2
.venv-dinov2/bin/pip install -r requirements-dinov2.txt
```

### 2. 准备与校验 DINOv2 离线资产

```bash
python3 scripts/prepare_dinov2_assets.py --fetch   # 下载官方源码与 ViT-S/14 权重到 dinov2_assets/
python3 scripts/prepare_dinov2_assets.py           # 校验 SHA-256 完整性基线
.venv-dinov2/bin/python scripts/smoke_dinov2.py    # 真实 DINOv2 CPU 推理自检
```

---

## 快速开始

### 1. 从原始航拍图提取校正单板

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

### 2. 构建真实纹理连续序列基准并运行双模式建图

```bash
# 生成 3x4 真实纹理连续重叠航拍序列（含视角倾角与瞬时高光）
python3 scripts/build_real_sequence_benchmark.py \
  --panels outputs/panels_3x2/panels \
  --output outputs/real_seq_benchmark \
  --rows 3 --cols 4

# 对任意有序序列执行纯视觉行列建图（支持 open_traversal / known_grid）
python3 scripts/run_topo_inspection.py \
  --input outputs/real_seq_benchmark/frames \
  --output outputs/my_topo_run \
  --mode open_traversal
```

### 3. 运行统一无监督流水线（批处理 DINOv2 + 分层 GNN + 本征高光闭环）

```bash
# 抽样 15 张快速验证（支持断点缓存；去掉 --limit 15 可增量跑完全量 204 张）
PYTHONPATH=scripts OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
  .venv-dinov2/bin/python -m gnn_lightboard.pipeline --limit 15
```

### 4. 运行 5 维环境干扰与 Anytime 算力消融实验

```bash
PYTHONPATH=scripts OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 \
  .venv-dinov2/bin/python scripts/run_env_ablation.py --limit 50
```

### 5. 运行全量单元测试

```bash
python3 -m unittest discover -s tests -q
```

---

## 核心实测指标

| 模块 / 实验 | 设定与规模 | 实测结果 |
| :--- | :--- | :--- |
| **`TopologicalSLAM`（3×4 序列）** | 23 帧连续重叠，`open_traversal` & `known_grid` | 行列定位准确率 **100%（12/12）**，23 条闭环边，12/12 完成巡检 |
| **`TopologicalSLAM`（4×5 序列）** | 39 帧连续重叠，`open_traversal` & `known_grid` | 行列定位准确率 **100%（20/20）**，50 条闭环边，20/20 完成巡检 |
| **`HierarchicalLatticeGNN`** | 15 张无标注实拍板（1,080 电池片）无监督训练 | 已知白斑 ROI `AUROC`：Level-1 **0.9609** → 融合 Level-2 **`0.9915`**（对比度 **2.67×**） |
| **整细胞级异常响应（Level-2）** | 整片电池片特征异常注入测试 | Level-2 组串图响应 `0.13001 → 0.36513`（**2.81× 增益**） |
| **多视角本征分解闭环** | 强高光帧 vs 本征层 $R(x)$ 送入真实 DINOv2 + GNN | `P99` 高光误报异常分数 `0.17048 → 0.14905`（**下降 12.57%**） |
| **5 维环境干扰消融（50 板规模）** | `47` 无标注训练 / `3` 留出测试，`b=0.50`（`64-D` 蒸馏） | `clean` `FPR@95TPR` `0.2025 → 0.0058`（**34.9×**）；`glare` `0.1308 → 0.0061`（**21.4×**）；`shadow_hard` `pAUROC@0.05` `0.7169 → 0.8341`（**+11.72%**） |
| **Anytime 保序一致性** | `b ∈ {0.25, 0.50}` vs 满算力 `b=1.00` | `Spearman-rho` **`0.8632 ~ 0.8706`**，`Kendall-tau` **`0.6748 ~ 0.6911`** |
| **全量自动化测试** | `tests/` 全套测试 | **96 项测试全部通过（OK）** |

---

## 评测边界与版本文档

- **评测边界说明**：上述 `AUROC` 指标测自已知白斑诊断 ROI（`IMG_4936_0f51586f_panel_01`）与 Path A 真实纹理连续序列基准，不代表全量 204 张原图的人工像素真值综合召回率。`database/Guangfu/` 原始图库多为单板近距特写且包含跳拍与横竖屏切换，不直接满足全程连续视觉里程计的重叠要求。
- **历史版本与技术细节文档**：
  - [reports/technical_report.md](file:///home/hyperlee/ws/GNN_LightBoard/reports/technical_report.md)（最新阶段性学术技术报告，含配套实测图表）
  - [docs/dinov2_offline_setup.md](file:///home/hyperlee/ws/GNN_LightBoard/docs/dinov2_offline_setup.md)
  - [docs/defect_detection_v5.md](file:///home/hyperlee/ws/GNN_LightBoard/docs/defect_detection_v5.md)
  - [docs/defect_detection_v4.md](file:///home/hyperlee/ws/GNN_LightBoard/docs/defect_detection_v4.md)
  - [docs/defect_detection_v3.md](file:///home/hyperlee/ws/GNN_LightBoard/docs/defect_detection_v3.md)
  - [docs/defect_detection_v2.md](file:///home/hyperlee/ws/GNN_LightBoard/docs/defect_detection_v2.md)
  - [docs/surface_inspection_implementation.md](file:///home/hyperlee/ws/GNN_LightBoard/docs/surface_inspection_implementation.md)
