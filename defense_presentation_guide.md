# 科研训练答辩汇报指导手册（GNN_LightBoard 项目组）

> [!IMPORTANT]
> 本手册面向项目组全体成员，用于统一**答辩叙事主线、技术术语、实验数据口径、PPT 页面结构**与**评委问答（Q&A）策略**。手册中所有指标、文件链接与代码模块均与当前仓库实测结果严格一致，严禁在汇报中虚构或夸大未测指标。

---

## 一、 核心叙事主线：如何把项目讲成一个"闭环故事"？

答辩评审最忌讳把工作讲成"东拼西凑的两个功能"。你们的汇报必须围绕**"双零无监督闭环"**展开：

1. **工程痛点（Why）**：
   - 无人机纯视觉光伏巡检面临三大核心难题：**① 缺陷样本稀缺且人工标注成本极高**；**② 传统航拍缺少精确室内外定位或受 GPS 漂移影响，检出缺陷后不知道对应阵列第几行第几列**；**③ 强光镜面反光、视角倾斜和跨电站域偏移导致误报率高**。
2. **核心创新（What）**：
   - **完全免人工标定（Zero-Annotation & Zero-Calibration）**：既不需要缺陷标注训练集，也不需要人工挑选干净参考图，更不需要相机标定板或 RTK 坐标先验。
   - **感知与建图双向赋能闭环**：
     - **纯视觉局部拓扑建图**（[local_topo_map.py](file:///home/hyperlee/ws/GNN_LightBoard/scripts/local_topo_map.py)）为每块板分配唯一物理坐标 `(row, col)`，追踪 `已检 / 未检 / 需复检` 状态并引导下一步飞行；
     - **物理 ID 反哺缺陷检测**（[defect_neural_v5.py](file:///home/hyperlee/ws/GNN_LightBoard/scripts/defect_neural_v5.py#L137-L170)），彻底杜绝同一物理板的不同视角帧在跨图供体池中"互为参照导致漏检（Identity Leakage）"；
     - **多视角本征高光分解 + 图自编码器 + 测试时自适应**（[defect_gnn_v7.py](file:///home/hyperlee/ws/GNN_LightBoard/scripts/defect_gnn_v7.py)、[intrinsic_glare_v7.py](file:///home/hyperlee/ws/GNN_LightBoard/scripts/intrinsic_glare_v7.py)），在无监督下实现高光剥离、结构异常定位与跨场景在线自适应。

> [!WARNING]
> **术语对齐提醒**：仓库当前主线采用的是**冻结 DINOv2 特征 + 跨图多参照共识（V5）→ 特征空间自监督掩码重建（V6）→ 分层晶格图注意力掩码自编码器 `LatticeGraphMAE`（V7）**，**并非像素级 GAN**。如果开题报告写过"对抗/神经网络"，汇报时应统一表述为**"免标定无监督生成/重建表征学习（以掩码自编码与图注意力重建为核心，替代易受反光模糊影响的像素级对抗重建）"**，这样既承接开题，又体现了技术路线升级的合理性。

---

## 二、 PPT 推荐架构与逐页讲稿（12 页标准答辩版）

```mermaid
flowchart LR
    P1["1-2. 背景痛点与前沿对比"] --> P2["3. 双零闭环总体架构"]
    P2 --> P3["4-6. 纯视觉行列定位与双模式建图"]
    P3 --> P4["7-9. V5→V6→V7 无监督缺陷检测演进"]
    P4 --> P5["10-11. 实验指标与可视化展示"]
    P5 --> P6["12. 边界声明与后续规划"]
```

### 第 1 页：封面
- **建议标题**：面向无人机纯视觉光伏巡检的**零标定无监督缺陷检测与局部拓扑建图系统**
- **汇报人**：简要说明项目定位（科研训练成果汇报），强调关键词：**纯视觉、零人工标定、无监督图重建、行列拓扑定位**。

### 第 2 页：研究背景与四大痛点
- 展示真实航拍样本（如 [IMG_4931_8d6561ef.jpg](file:///home/hyperlee/ws/GNN_LightBoard/outputs/panels_all_photos/overlays/IMG_4931_8d6561ef.jpg) 与 [IMG_4935_1b9202a7.jpg](file:///home/hyperlee/ws/GNN_LightBoard/outputs/panels_all_photos/overlays/IMG_4935_1b9202a7.jpg)），指出：
  1. 缺陷类型多、罕见，有监督 YOLO 标注代价大；
  2. 光伏板外观高度相似（周期性晶格），传统特征匹配极易错格；
  3. 镜面反光与真实表面污渍/白斑在单帧图像上难以区分；
  4. 无人机跨场站/跨时段光照变化大（域偏移）。

### 第 3 页：国内外前沿对比与本文差异化突破
- 引用 2024–2026 年最新文献作为对标基线：
  - *Gate-Conv SVDD*（*IEEE IoT Journal*, 2025）：单帧门控卷积特征压缩 + 超球面异常检测，但**无法从物理层面分离视角相关的镜面反光**。
  - *Structure-Aware PV Anomaly Detection with Frozen DINOv2*（*Sustainability*, 2026）：使用冻结 DINOv2 ViT-S/14 做全局+局部异常定位，但**未利用电池片晶格图结构，也未做无监督领域适配**。
  - *Visual Localization via Semantic Structures*（*arXiv:2501.14587*, 2025）& *Thermal-RGB UAV Mapping*（*arXiv:2512.06504*, 2025）：利用重复语义结构定位与空间聚类去重，但**与缺陷检测模型相互独立**。
- **本项目的突破**：把**多视角建图**与**图结构无监督检测**耦合，形成 `物理ID去污染 + 多视角高光分解 + LatticeGraphMAE + TTA` 四位一体方案。

### 第 4 页：系统总体架构（重点页）
- 讲解流程：
  1. **前端多板几何感知**（[panel_grid.py](file:///home/hyperlee/ws/GNN_LightBoard/scripts/panel_grid.py)）：单帧提取全部完整板与边缘残缺邻板，求解局部单应性矩阵恢复相对网格 `(Δr, Δc)` 与阵列物理边界 `boundary_flags`。
  2. **中端双模式局部拓扑建图**（[local_topo_map.py](file:///home/hyperlee/ws/GNN_LightBoard/scripts/local_topo_map.py)）：输出物理 ID `(row, col)`、巡检状态机与下一步引导。
  3. **后端 V5→V6→V7 无监督检测引擎**：利用物理 ID 排除同板供体污染，通过多视角本征分解剥离高光，并在特征空间执行 `LatticeGraphMAE` 与 `TTA` 异常定位。

### 第 5 页：模块 A1 — 单帧多板感知与相对网格恢复
- 说明如何从早期的"单图仅提 1 块主体"（[extract_panels.py](file:///home/hyperlee/ws/GNN_LightBoard/scripts/extract_panels.py)）升级为**单帧多板感知**（[panel_grid.py](file:///home/hyperlee/ws/GNN_LightBoard/scripts/panel_grid.py)）：
  - **完整板**：四边未触边、通过长宽比筛选 → 送入缺陷检测，状态可更新为 `inspected`。
  - **边缘残缺板**：触及图像边缘 → 仅用于邻接拓扑步长推算，保持 `unvisited`。
  - **阵列边缘自动识别**：当邻板槽位视野充足但蓝色电池占比 `< 8%` 时，自动触发 `boundary_flags`（如识别出阵列最右侧边界）。

### 第 6 页：模块 A2 — 纯视觉"第几行第几列"双方案与巡检状态机
- 重点讲清**双方案设计**（覆盖有先验与无先验两种工况）：
  - **方案 1（先验总行列模式 `known_grid`）**：输入已知 `(R_total, C_total)`，预建阵列网格并约束边界，防止累计漂移越界。
  - **方案 2（开放遍历模式 `open_traversal`）**：无需任何阵列尺寸先验，以首帧起始板为 `(0, 0)` 动态向四邻域扩展稀疏拓扑图，遍历完成后自动通过 `normalized_table()` 归一化为 0 索引的完整行列表。
- **防混叠帧间对齐**：结合 `SIFT/ORB + RANSAC 单应性`、最近 3 帧滑动窗口共识、以及高置信微纹理指纹重定位（`NCC >= 0.92` 或弱几何匹配下 `NCC >= 0.86`）。
- **状态机与下一步引导**：维护 `unvisited / inspected / needs_recheck` 三态，实时输出下一目标坐标与相对运动方向（可放图 [IMG_4935_topo.jpg](file:///home/hyperlee/ws/GNN_LightBoard/outputs/topo_map_pilot/overlays/IMG_4935_topo.jpg)）。

### 第 7 页：模块 B1 — 从 V5 到 V6/V7 的无监督检测演进
- 用一张清晰演进表讲透技术深度：
  - **V5（非参数基线）**：[defect_neural_v5.py](file:///home/hyperlee/ws/GNN_LightBoard/scripts/defect_neural_v5.py) — 冻结 DINOv2 ViT-S/14 + 真实扰动（曝光/缩放/亚像素重采样）实测噪声尺度 + 分层可靠度 + 物理 ID 供体互斥 + 三级互斥输出（支持充分 / 待复核 / 证据不足）。
  - **V6（特征空间自监督）**：[defect_unsupervised_v6.py](file:///home/hyperlee/ws/GNN_LightBoard/scripts/defect_unsupervised_v6.py) — `CellContextFeatureAE`（在 `(4×8, 768)` 电池片 token 空间做 25% 随机掩码上下文重建 + 4 相位棋盘格推理）。
  - **V7（图结构 + 物理分解 + 在线自适应）**：[defect_gnn_v7.py](file:///home/hyperlee/ws/GNN_LightBoard/scripts/defect_gnn_v7.py) — `LatticeGraphMAE`（显式 4 邻域 + 2-hop 组串跳跃边图注意力自编码器）+ `TTA` 测试时在线自适应。

### 第 8 页：模块 B2 — 多视角本征图像分解（强视觉亮点页）
- 展示 [intrinsic_decomposition_R00_C02.jpg](file:///home/hyperlee/ws/GNN_LightBoard/outputs/defect_detection_v7/intrinsic_decomposition_R00_C02.jpg) 的三联对比图：
  - **1. Raw View**：带有强镜面高光的原始对齐画面；
  - **2. Intrinsic Albedo $R(x)$**：利用多视角亮度归一化与下包络分解恢复出的视角不变本征表面（真实纹理与缺陷完整保留，高光消失）；
  - **3. Separated Glare $G(x)$**：被精确剥离出的瞬时高光能量层。
- **核心话术**："我们不是简单地靠阈值滤除高光，而是利用连续航拍的多视角几何对齐，在物理成像模型 $I_t(x) = R(x)\cdot s_t + G_t(x)$ 下把高光层和本征缺陷层解耦。"

### 第 9 页：模块 B3 — 测试时在线自适应（TTA）应对域偏移
- 解释为什么需要 TTA：换电站、换天气时，离线模型性能会波动。
- 展示 V7 的轻量自适应策略：冻结 `LatticeGraphMAE` 骨干网络，仅对输入适配层 `in_adapter` 在新到达的无标注单板晶格上做 **12 步无监督梯度更新**（CPU 仅耗时 **0.836 秒**）。

### 第 10 页：实验设计与 Path A 真实纹理连续序列基准
- 坦诚说明为什么构造 Path A 基准（[build_real_sequence_benchmark.py](file:///home/hyperlee/ws/GNN_LightBoard/scripts/build_real_sequence_benchmark.py)）：
  - `database/Guangfu` 原始 204 张照片多为贴近单板特写（邻板仅露出 10%~30%）且含横竖屏混杂与跳拍，不具备全程连续重叠性；
  - 因此我们用仓库真实提取出的 12 张高清真板纹理（含真实污渍、栅线和已知白斑板）拼接成 `3×4` 真实纹理阵列（[stitched_array_gt.jpg](file:///home/hyperlee/ws/GNN_LightBoard/outputs/real_seq_benchmark/stitched_array_gt.jpg)），生成带透视倾角和单帧瞬时高光的 23 帧连续蛇形航拍序列，获得 100% 精确 `(row, col)` 真值。

### 第 11 页：核心定量结果总览（数据必须一字不差）
整理自 [benchmark_metrics.json](file:///home/hyperlee/ws/GNN_LightBoard/outputs/real_seq_benchmark/benchmark_metrics.json)、[v6_report.json](file:///home/hyperlee/ws/GNN_LightBoard/outputs/defect_detection_v6/v6_report.json) 与 [v7_unified_report.json](file:///home/hyperlee/ws/GNN_LightBoard/outputs/defect_detection_v7/v7_unified_report.json)：

| 评测维度 | 模型 / 模式 | 实测指标 | 产物参照 |
| :--- | :--- | :--- | :--- |
| **行列定位（Path A）** | `known_grid`（先验 3×4） | 中心帧准确率 **83.33%**（10/12），巡检完成度 **12/12** | [overlays_known/](file:///home/hyperlee/ws/GNN_LightBoard/outputs/real_seq_benchmark/overlays_known) |
| **行列定位（Path A）** | `open_traversal`（无先验） | 中心帧准确率 **75.00%**（9/12） | [overlays_open/](file:///home/hyperlee/ws/GNN_LightBoard/outputs/real_seq_benchmark/overlays_open) |
| **无监督白斑定位（V6）** | `CellContextFeatureAE` | 训练 **20.62s**（852 细胞），ROI `AUROC` **0.9545**，对比度 **2.746×**，峰值 Z **11.421**，扰动相关性 **0.8581** | [v6_known_mark_heatmap.jpg](file:///home/hyperlee/ws/GNN_LightBoard/outputs/defect_detection_v6/v6_known_mark_heatmap.jpg) |
| **多视角反光抑制（V6）** | `multiview_consistency`（3 视角） | 瞬时高光抑制率 **96.86%**（`0.372→0.0117`），真缺陷保留率 **99.58%** | [v6_report.json](file:///home/hyperlee/ws/GNN_LightBoard/outputs/defect_detection_v6/v6_report.json) |
| **图自编码器定位（V7）** | `LatticeGraphMAE` | 训练 **24.86s**（Loss `0.38578→0.03944`），ROI `AUROC` **0.9488**，对比度 **2.495×**，峰值 Z **10.333** | [v7_graphmae_known_mark.jpg](file:///home/hyperlee/ws/GNN_LightBoard/outputs/defect_detection_v7/v7_graphmae_known_mark.jpg) |
| **多视角本征分解（V7）** | `decompose_intrinsic_glare`（6 视角） | `R00_C02` 成功剥离高光层（最大高光能量 **17.11**），恢复干净本征层 $R(x)$ | [intrinsic_decomposition_R00_C02.jpg](file:///home/hyperlee/ws/GNN_LightBoard/outputs/defect_detection_v7/intrinsic_decomposition_R00_C02.jpg) |
| **测试时自适应（V7）** | `adapt_at_test_time`（12 步） | CPU 耗时 **0.836s**，扰动域 `AUROC` **0.9696**，对比度由 `2.561×` 升至 **2.576×** | [v7_unified_report.json](file:///home/hyperlee/ws/GNN_LightBoard/outputs/defect_detection_v7/v7_unified_report.json) |
| **工程可靠性** | 全量自动化测试 | **88 项单元测试全部通过**（`python3 -m unittest discover -s tests -q`） | [tests/](file:///home/hyperlee/ws/GNN_LightBoard/tests) |

### 第 12 页：客观边界与下一步工作（体现科研严谨性）
- 主动向评委说明当前研究的边界：
  1. 当前定量 `AUROC` 指标是在已知白斑案例 ROI `[141, 167, 42, 77]` 与真实纹理合成连续序列上测得的，尚未在全量 204 张实拍图上做大规模人工像素真值标注评测（该 ROI 仅为诊断区域，不代表全场综合召回率）。
  2. V5/V6/V7 目前在纯 CPU 环境验证；后续将录制真实高重叠无人机航拍视频（≥60% 重叠率）并部署到机载边缘端验证实时性。

---

## 三、 评委高频问题 Q&A 应对库

> [!TIP]
> 回答评委问题时，遵循**"先正面给出机制解释 → 再用仓库实测数据或边界说明兜底"**的节奏，切忌回避或硬拗。

1. **Q1：你们不用任何缺陷标注，怎么保证模型学到的不是"把缺陷也重建出来"，从而导致漏检？**
   - **答**：这是非常核心的问题。我们在 V6/V7 中没有使用整图无约束重建，而是采用**局部掩码上下文重建（Masked Cell-Context Reconstruction）**并结合**光伏晶格图邻域约束（`LatticeGraphMAE`）**。模型被掩码后，只能依赖周围正常电池片的周期性结构信息去预测被遮挡区域；由于真实表面缺陷（白斑、鸟粪、破损）破坏了局部周期性，周围正常邻居无法预测出异常纹理，因此会产生显著的余弦重建残差（在已知白斑案例上实现了 `0.9488~0.9545` 的像素级 AUROC 和 `10.3~11.4` 的峰值 Z-score）。

2. **Q2：无人机在光伏阵列上空飞行，光伏板长得几乎一模一样，纯视觉怎么确定第几行第几列而不发生错格？**
   - **答**：我们采用了**三层防混叠机制**：① 单帧先通过白带分割和单应性投影恢复规范网格及阵列边缘 `boundary_flags`；② 帧间不仅做 `SIFT/ORB + RANSAC` 单应性估计，还引入了最近 3 帧的**滑动窗口共识**，避免单帧跨板中点模糊导致的跳跃；③ 对每块完整板提取校正后的 64×64 归一化微纹理指纹，在高置信相似度下触发**指纹重定位**。同时提供 `known_grid`（先验阵列约束，准确率 83.33%）与 `open_traversal`（无先验开放遍历，准确率 75.00%）双方案。

3. **Q3：为什么 `open_traversal` 在 Path A 上准确率是 75% 而不是 100%？差在哪里？**
   - **答**：我们在实验分析中定位得很清楚：Path A 序列为了测试严苛工况，每隔一帧设置了一个"恰好骑跨在两块板中间"的过渡帧（`is_center=False`），当过渡帧画面内没有完整面板时，系统会跳过该帧并在下一帧以更大跨度重连，个别转弯帧发生了 1 格位移偏移。这说明提高实际航拍帧率或保持 ≥60% 连续重叠率（确保每帧至少有 1~2 块完整板）即可直接消除该误差。

4. **Q4：你们怎么区分强太阳反光和真实白色污渍/鸟粪？**
   - **答**：单帧图像确实极难区分，这也是很多单帧检测论文的痛点。我们利用连续航拍的多视角特性，设计了两重机制：① 在特征分数层做跨视角中位数与方差聚合（`multiview_consistency_aggregate`），3 视角下将单帧瞬时高光抑制了 **96.86%**；② 在图像物理层做多视角本征分解（[intrinsic_glare_v7.py](file:///home/hyperlee/ws/GNN_LightBoard/scripts/intrinsic_glare_v7.py)），利用反光的加性非负特征通过下包络恢复视角不变的本征反射率层 $R(x)$，将高光分离到 $G_t(x)$。

5. **Q5：为什么仓库里没有直接跑通 204 张原图的完整局部地图？**
   - **答**：经实测检查，现有的 `database/Guangfu` 204 张照片多为贴近单板特写（四周邻板仅露出 10%～30%），且包含横竖屏切换和跳拍，物理上不满足连续视觉里程计所需的 30%～40% 以上重叠度。因此我们在保留真实板面纹理的前提下，用提取出的真实单板拼接构建了 Path A 连续航拍基准（`3×4` 阵列、23 帧）来严格验证建图与多视角算法；未来外场补采连续视频后可直接无缝接入 `run_topo_inspection.py`。

6. **Q6：这个系统能直接放到无人机上实时跑吗？**
   - **答**：目前 V5/V6/V7 均在纯 CPU 环境下完成验证，离线训练 `LatticeGraphMAE` 约 24.86 秒、测试时在线微调 `TTA` 约 0.836 秒；由于模型参数量轻量且已解耦为独立推理脚本，后续迁移到机载 GPU（如 Jetson 系列）或做 ONNX/TensorRT 量化后具备实时运行基础。

---

## 四、 队员分工与答辩前检查清单（Checklist）

| 角色 | 核心负责内容 | 需熟读的关键文件 |
| :--- | :--- | :--- |
| **主讲人（架构与算法）** | 汇报第 1~4、7~9、12 页；讲清"双零闭环"与 V5→V6→V7 演进逻辑 | [defect_gnn_v7.py](file:///home/hyperlee/ws/GNN_LightBoard/scripts/defect_gnn_v7.py)、[intrinsic_glare_v7.py](file:///home/hyperlee/ws/GNN_LightBoard/scripts/intrinsic_glare_v7.py) |
| **建图模块负责人** | 负责第 5~6 页与建图 Demo 演示；讲清双模式行列定位与状态机 | [panel_grid.py](file:///home/hyperlee/ws/GNN_LightBoard/scripts/panel_grid.py)、[local_topo_map.py](file:///home/hyperlee/ws/GNN_LightBoard/scripts/local_topo_map.py) |
| **实验与测试负责人** | 负责第 10~11 页数据核对、图表制作与现场复现环境检查 | [v7_unified_report.json](file:///home/hyperlee/ws/GNN_LightBoard/outputs/defect_detection_v7/v7_unified_report.json)、[benchmark_metrics.json](file:///home/hyperlee/ws/GNN_LightBoard/outputs/real_seq_benchmark/benchmark_metrics.json) |

### 答辩前 30 分钟必查清单
- [ ] PPT 中引用的三张核心效果图已放入演示文稿：[IMG_4935_topo.jpg](file:///home/hyperlee/ws/GNN_LightBoard/outputs/topo_map_pilot/overlays/IMG_4935_topo.jpg)、[intrinsic_decomposition_R00_C02.jpg](file:///home/hyperlee/ws/GNN_LightBoard/outputs/defect_detection_v7/intrinsic_decomposition_R00_C02.jpg)、[v7_graphmae_known_mark.jpg](file:///home/hyperlee/ws/GNN_LightBoard/outputs/defect_detection_v7/v7_graphmae_known_mark.jpg)。
- [ ] 全员统一口径：不将诊断 ROI 称为"全场像素真值"，不将未经标注验证的候选称为"已确诊物理缺陷"。
- [ ] 如需现场跑 Demo，提前确认 `.venv-dinov2/bin/python` 可正常调用：
  ```bash
  .venv-dinov2/bin/python scripts/run_v7_unified.py
  python3 -m unittest discover -s tests -q
  ```
