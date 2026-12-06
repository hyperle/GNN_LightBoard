# 光伏组件免手工标注提取

输入为 `database/Guangfu` 中的照片。程序自动定位完整组件，对四边形做透视变换，从原始分辨率图像导出单板。源照片只读。

## 仓库约定：只存源码，不存二进制

仓库只跟踪源码与文档，当前约 4 MB。wheel 包、模型权重、数据集和 `outputs/` 产物均不入库，通过脚本获取。

- **获取 DINOv2 源码与权重**：`python3 scripts/prepare_dinov2_assets.py`（仅用标准库，无需 torch）
- **大文件规则**：见 `.gitignore`；二进制标记见 `.gitattributes`
- **克隆后启用大文件拦截钩子**（`core.hooksPath` 不随仓库分发，需每台机器执行一次）：

```bash
git config core.hooksPath .githooks
```

钩子会拒绝任何超过 50 MB 的暂存文件，以及 `.whl`、`.pth`、`.safetensors` 等权重的误提交。GitHub 的单文件上限是 100 MB、单次推送上限 2 GiB，超限的推送会被服务器拒绝（不是速度问题）。

## V5：神经评分尺度、可靠度与报警复核

前三项优化已实现，原 12 张消融、真实扰动推理及已知白斑复查完成，85 项测试和输出审计通过。外围神经种子响应从 31,954 像素降为 0，但这不证明误报率降低；12 张旧候选 372 处转待复核、23 处转证据不足，没有静默丢弃。独立白斑案例仍有通过多证据检查的候选主体。查看 `outputs/defect_detection_v5/known_mark_comparison.jpg`、`comparison_overview.jpg` 和 `RESULTS.md`；实现见 `docs/defect_detection_v5.md`。当前是证据分级实验，尚未测量真实缺陷准确率。

## DINOv2 环境准备状态

核心推理环境已从本机缓存离线安装到 `.venv-dinov2`，63 项测试通过。官方源码和 ViT-S/14 预训练权重已经取得，**真实 DINOv2 CPU 推理自检通过**：严格加载权重、冻结参数，真实单元 patch-token 为 `(1, 256, 384)`，重复推理完全一致。自检不等于缺陷准确率验证。报告见 `outputs/dinov2_readiness/readiness.json`；12 张抽样实验已完成，候选 395 处；原神经评分未新增报警，已通过缓存距离单位对照定位评分尺度问题。JPG 和完整解释见 `outputs/dinov2_pilot/RESULTS.md`。步骤见 `docs/dinov2_offline_setup.md`。

## 第四轮：补选有效参照与独立候选复核

直接查看 `outputs/defect_detection_v4/improvement_examples.jpg` 和 `comparisons/` 中的 JPG：原图、V3、仅补选参照、最终报警、复核／未评估。本轮不生成 HTML。

失败的参照会继续补选，局部候选不再因参照不足被清零。历史 V4 全量结果的实际跨图后端是传统 Lab/梯度描述子，仅增加复核线索和排序；新取得的 DINOv2 权重已通过真实推理自检，神经特征实验单独输出到 `outputs/dinov2_pilot`。未实现可靠的物理组件身份识别，跨图污染仍可能存在。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/detect_defects_v4.py \
  --output outputs/my_defect_detection_v4 --workers 3
```

本次完成 204 张，平均参照充分面积 **71.15% → 85.67%**，56 项测试及文件审计通过。真实正确率尚未测量；传统跨图分支未带来额外主报警。

逐步对照在 `ablation.csv`；精确的参照资格与未知区域分别保存为布尔掩膜。方法、实际后端及验证限制见 `docs/defect_detection_v4.md`。不能把复核线索覆盖当成确诊召回率，也不能把无报警当成正常。

## 第三轮：减少误识别的多参照复核

直接查看 **`outputs/defect_detection_v3/comparisons/` 中的 JPG**：左为原图、中为第二版、右为第三版。单张结果在 `overlays/`，均匀抽样总览为 `comparison_overview.jpg`，局部保留／降级证据图为 `evidence_examples.jpg`；本轮不生成 HTML。

新增同结构模式多参照共识、配准协方差传播、区域截尾平均排序和候选位置的实际扰动检查。补全间隙不参与评分；有效参照不足的灰色区域是未充分评估，不能当作正常。蓝色待复核视图在 `review_overlays/`。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/detect_defects_v3.py \
  --output outputs/my_defect_detection_v3 --workers 4
```

完整配置、方法和限制见 `docs/defect_detection_v3.md`。旧候选降级原因在逐图 JSON 的 `previous_attribution`，并非确认误报。冻结深度特征尚未接入，本轮仍无需标注训练集或指定干净图。

## 第二轮：局部表面缺陷检测

在第一轮基础上新增受限仿射供体配准、列方向背景一致性、结构响应解释和连续候选区域。输出**局部污渍／异物疑似**、**线状表面异常疑似**，以及独立的结构／照明待复核视图。外观假设尚未验证为真实物理缺陷。

第二轮历史结果的 JPG 在 `outputs/defect_detection_v2/overlays/`，清单为 `detections.csv`。本项目当前结果为上方第四轮。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/detect_defects.py \
  --output outputs/my_defect_detection --workers 4
```

新目录运行；输入照片只读，无需人工标注或指定干净训练图。细线间隙推断单独保存在 `inferred_masks/`，分数不是概率。验证与限制见 `docs/defect_detection_v2.md`，合成实验见 `outputs/defect_validation_v2/validation.json`。

## 无标注表面异常检测

新增脚本直接使用已有校正图，无需人工正常/异常标签、指定干净参考图或训练网络。当前 CPU 实现包含自动晶格恢复、半周方向消歧、亚像素单元采样、栅线小位移对齐、按电池片相对位置计算的 FCA 风格排序对应误差、多尺度稳健残差、近似显著性筛选、传统特征跨图互评分，以及保守多视角位置核查。

**实际结果：`outputs/surface_inspection/review.html`**。直接打开可查看全部照片；`overlays/` 内是完整分辨率叠加 JPG，`masks/` 是候选 PNG，`maps/` 保存原始数值，`metadata/` 保存候选坐标、原始照片逆映射、参照来源及不确定原因。最终统计见同目录 `summary.json`，限制见 `RESULTS.md`。

```bash
python3 -m pip install -r requirements-inspection.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/inspect_surfaces.py \
  --input outputs/panels_3x2/panels \
  --output outputs/my_surface_run \
  --workers 2 --references 24
```

输出目录必须为空；可用 `--sample 8` 均匀抽样试跑。新环境建议在虚拟环境中安装依赖。既有原图和校正图只读，运行后复查输入 SHA-256。

**这是实验性候选定位，不是已验证的缺陷分类器。** 当前使用 Lab 和传统统计特征的结构改造；没有运行论文原版深度特征 MuSc，没有估计真实缺陷准确率。近似 NFA 依赖背景模型，不能保证真实误报率；同质积灰、阴影、反光及细裂纹仍有局限。跨图分数独立保存，不任意融合成缺陷概率。视觉参照排除组不是已确认的物理组件编号。

无需真实标签的合成注入、旋转和曝光敏感性检查：

```bash
python3 scripts/validate_surface_inspection.py \
  --output outputs/my_surface_validation
python3 -m unittest discover -s tests -v
```

现有实验报告：`outputs/surface_validation/validation.json`。合成注入响应不代表真实污渍或玻璃破损检测准确率。实现说明见 `docs/surface_inspection_implementation.md`；论文路线见 `docs/reference_free_surface_inspection.md`。

## 当前 3:2 照片

按最新要求，全部 **204 张**统一导出为横向 **1500×1000 像素，宽:高 = 3:2**。

照片目录：**`outputs/panels_3x2/panels/`**。

本次沿用已确认的白色分隔带主体区域及其四角，从原始 HEIC 直接重新采样，提取范围和上一批图片方向一致。3:2 是用户指定的展示比例，不表示组件实测尺寸。原图与上一批结果均保留。

重现此次导出：

```bash
python3 scripts/reexport_panels.py \
  --input-run outputs/panels_all_photos \
  --output outputs/my_3x2_photos \
  --width 1500 \
  --height 1000
```

新目录同时保存来源清单、四角坐标和变换矩阵；不需要打开 HTML 即可直接使用 JPG。

## 上一批自动比例照片（保留）

**上一批结果：`outputs/panels_all_photos/panels/`，共 204 张 JPG，对应全部 204 张源照片，每张提取一个主体目标，缺失 0 张。**

用户已进一步确认：`IMG_4931` 中从较宽白色横向分隔带到下方边框的区域就是目标“一块板”。因此新版使用 **白色分隔带围成的主体区域**，不要求四边全部是金属外框。每张源照片选择一个主体目标，逐块校正并横向展示，保留原始拍摄纹理。

之前的 `outputs/geometry_landscape/panels/` 只有 27 张，是因为程序要求完整金属框，并在大尺度形态学处理中把目标与触边区域粘连，导致大量漏检。这个旧结果不能表示图库只有 27 个有效目标。旧目录保留用于对比。

新版不固定输出比例：使用 EXIF 相机参数和四角估算，长边 1600 像素，短边随目标变化。以用户确认样例的近方形结构作为**候选排序参考**（默认 `--region-shape-reference 1.0`），结合面积、填充度与多尺度白色分隔带保留情况选择主体；排序参考不用于设置透视变换的目标宽高。每张照片导出一个主体目标，本模式尚不保证检出同一照片中的所有次要目标。当前默认目标为 `separator-region`，边界为 `glass`；整块金属框模式需显式指定 `--target module --boundary frame`。

重跑最新版本：

```bash
python3 scripts/extract_panels.py \
  --input database/Guangfu \
  --output outputs/my_all_photos \
  --backend geometry \
  --target separator-region \
  --aspect-ratio auto \
  --orientation landscape \
  --boundary glass
```

`separator-region` 使用多个方向、尺度与颜色阈值寻找闭合区域，不再用“四边金属框”判定目标。没有找到有效四边形时仍会记录失败，不会用整张原图或补造角点凑数。`summary.json` 中的 `missing_sources` 列出没有输出的源照片，`manifest.csv` 和 `metadata/` 保留来源映射。

原始 HEIC 位于 **`database/Guangfu/`**；输出文件夹内均为派生图。源图只读，校正直接从原分辨率图像采样。当前使用传统视觉，不是 SAM 3 推理；神经模型依赖和权重仍未具备。

## 之前的整块金属框导出方式（保留）

以下内容记录先前的 `--target module` 模式，**不是最新白色分隔带区域的提取定义**。

根据最新要求，默认行为是：

- **整块组件，横向展示**，不沿内部较宽的白色分隔线拆成两张。
- **包含估计的金属外框**，不再只截取玻璃内沿。
- **逐块估算长宽比**，不再固定为 1:2。输出长边为 1600 像素，短边随比例变化。

这些照片的 EXIF 含有相机型号和 25 mm 等效焦距。程序通过 `libheif` 的元数据 API 读取焦距，近似相机内参，再根据矩形四角估计长宽比。它假设主点在图像中心、像素为正方形，并以 35 mm 等效焦距的对角线换算焦距像素值，未做镜头畸变标定。**自动估计的比例仍有误差，不等于实测组件尺寸**。缺少相机参数或正交性检查不通过时，退回到对边投影长度的近似比例，并在每块组件的 JSON 中标明使用的方法。

横向展示通过调整四角到目标矩形的映射顺序完成；每块图片只做一次透视采样。不会先拉伸到 1:2 再旋转，也不会生成或补造纹理。

## 查看结果

新版实际处理 204 张照片，导出 27 张整板候选；177 张没有通过筛选，处理失败 0 张。全部导出使用 EXIF 相机信息估算比例，长边为 1600 像素。

**新版：`outputs/geometry_landscape/review.html`**。浏览器直接打开即可，支持搜索文件名、有导出/未导出过滤。每张照片显示提取范围以及对应的横向校正图。

- `outputs/geometry_landscape/panels/`：新版横向单板图，包含估计的金属框。
- `outputs/geometry_landscape/overlays/`：原图缩略预览和绿色提取边界。
- `outputs/geometry_landscape/metadata/`：原图 SHA-256、尺寸、玻璃内沿四角、输出范围四角、比例估算方法、相机焦距信息、校正矩阵和输出尺寸。
- `outputs/geometry_landscape/summary.json`、`manifest.csv`：运行统计与照片清单。
- `outputs/geometry_landscape/contact_sheets/`：照片叠加框总览。

**旧版保留于 `outputs/geometry_rectified/`**，其图片是玻璃内沿、固定宽:高 1:2 的竖图，便于对比。`outputs/landscape_pilot/` 是新版 20 张样例试运行。

原始 HEIC 在 **`database/Guangfu/`**。`outputs/` 里的图片均为预览或处理派生图。

几何规则通过不代表识别完全正确；没有导出也不能断言照片没有完整组件。所有导出仍标记为自动候选。照片含有同一组件的重复视图，导出图片数不等于独立物理组件数量。

## 实际使用的方法与限制

本机已实际运行的是 `--backend geometry`：针对蓝色玻璃和银色边框，通过颜色、形态学、边框亮度剖面和直线拟合提取组件。它会排除触及图像边缘、内部白色间隔和反光导致的可疑区域，并在外框无法可靠拟合或被画面截断时跳过候选。该模式依赖当前照片外观，不保证适用于其他材质、灰度、红外或严重遮挡照片。

**SAM 3 尚未完成真实推理验证**：本环境缺少 PyTorch、SAM 3 包和权重，外网域名解析失败，无法下载安装。本机为 Intel 集成显卡，未检测到 NVIDIA CUDA 设备。

`--backend sam3` 提供文字提示模型接入代码，缺少依赖时明确退出，不会静默切换为几何方法。该模式使用模型掩膜近似四边形，外框语义依赖模型输出；几何模式的玻璃到外框扩展仅应用于 `geometry` 后端。

## 重跑新版提取

当前系统已有 NumPy、OpenCV、Pillow、支持 HEIC 的 ImageMagick 和 libheif，可直接执行：

```bash
python3 scripts/extract_panels.py \
  --input database/Guangfu \
  --output outputs/my_landscape_run \
  --backend geometry \
  --target module \
  --aspect-ratio auto \
  --orientation landscape \
  --boundary frame
```

这些参数用于保留的整块金属框模式。均匀抽取 20 张试运行时追加 `--sample 20`。

- `--orientation source`：保持图像方向，不强制横向或竖向。
- `--orientation portrait`：竖向展示。
- `--boundary glass`：只截取玻璃/电池区域内沿。
- `--output-long-edge 2000`：输出长边为 2000 像素。
- `--aspect-ratio 数值`：手动指定图像原方向的宽/高；横向或竖向展示会相应互换宽高。

如果以后确认实际尺寸，可输入真实宽/高并追加 `--ratio-confirmed`；它不能用于 `--aspect-ratio auto`。

重现旧版固定比例、竖向玻璃内沿的参数：

```bash
python3 scripts/extract_panels.py \
  --input database/Guangfu \
  --output outputs/my_legacy_run \
  --backend geometry \
  --target module \
  --aspect-ratio 0.5 \
  --orientation source \
  --boundary glass
```

输出目录默认必须为空，防止覆盖已有结果。完全相同参数断点续跑时可追加 `--resume`；只复用源图哈希相同且文件完整的记录，代码版本或参数变化会拒绝混用。输入或参数变化时建议换新目录。

其他环境请先创建虚拟环境再安装 `requirements.txt`。HEIC 解码优先使用 `pillow-heif`，缺失时调用 ImageMagick。读取 HEIC 相机元数据需要系统 libheif；缺失时自动标记为相机信息不可用，并使用边长近似模式。不会导出 GPS 等无关 EXIF 信息。

## 自动比例的计算

对单位正方形到检测四角的单应矩阵 `H`，令近似相机内参为 `K`，则 `K^-1 H` 的前两列分别与矩形两条边的空间向量成比例。两列的范数之比给出矩形的宽/高估计，同时检查两列是否接近正交。结果会记录为 `exif_camera_rectangle_estimate`。

缺少有效 `K` 时使用 `projected_edge_length_approximation`：上下两边长度的均值除以左右两边长度的均值。它只是显示用近似比例，无法严格消除透视缩短。

## 接入 SAM 3

以下代码按公开接口编写，已通过 Python 语法检查，**尚未验证模型兼容性或真实推理效果**。它调用官方 `build_sam3_image_model` 和 `Sam3Processor`，以 `solar panel` 为提示词获取实例掩膜。

需要可联网安装依赖的环境，以及可访问的 SAM 3 权重。PyTorch 与计算设备应按实际机器选择匹配配置，凭据不要写入项目。

```bash
python3 -m venv .venv-sam3
.venv-sam3/bin/python -m pip install -r requirements-sam3.txt

.venv-sam3/bin/python scripts/extract_panels.py \
  --input database/Guangfu \
  --output outputs/sam3_pilot \
  --backend sam3 \
  --target module \
  --checkpoint models/sam3.pt \
  --device auto \
  --prompt 'solar panel' \
  --sample 20 \
  --aspect-ratio auto \
  --orientation landscape
```

先查看样例，确认组件没有被合并或拆成电池片，再去掉 `--sample 20`、换新目录处理全量。

## 验证

```bash
python3 -m unittest discover -s tests -v
```

测试覆盖用户确认的白色分隔带区域在邻板触边时仍被保留、无有效边界时不补造输出、整板跨内部网格保持整体、截断组件排除、白色内部间隔误检防护、已知相机与强透视矩形的比例恢复、无相机时的近似模式、横向映射、金属外框范围、原图保持不变、输出溯源及断点复用。合成测试无法估计实际照片的识别精度或检出率。
