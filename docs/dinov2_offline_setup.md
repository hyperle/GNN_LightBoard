# DINOv2 离线环境与真实推理自检

本次已创建项目内 `.venv-dinov2`，从本机 pip HTTP 缓存恢复兼容 Python 3.12 的 wheel，并完成离线安装。没有修改系统 Python 或 V4 的检测实现及历史结果。

## 当前实际状态

- Torch 运行时为 `2.14.1+cu130`；本机没有可用 CUDA 设备，已验证 CPU 张量计算和 NumPy 互转。
- 独立环境安装 NumPy 1.26.4、SciPy 1.15.3、Pillow 12.2.0。OpenCV 4.6.0 使用系统提供的同 Python ABI 扩展，在虚拟环境内只链接该扩展，不开放整套系统 site-packages。
- `pip check` 通过。缓存中的另一个 CPU Torch wheel 只适配 Python 3.11，未强行安装到 Python 3.12。
- 当前没有 torchvision 和 xFormers；已验证的本地 backbone 加载和 CPU 推理路径不需要它们。xFormers 缺失提示不影响此次真实推理自检。其他官方训练或评测路径未验证。
- 源码仓库与 `dinov2_vits14_pretrain.pth` 已由用户在本机终端下载，完整性检查通过。权重 SHA-256：`b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`。
- **真实预训练 DINOv2 CPU 推理自检已通过。** 严格加载权重、参数冻结、真实图片 patch-token `(1, 256, 384)`、单元描述子 `(2, 4, 8, 768)`，重复推理最大差为 0。自检耗时约 1.34 秒，包含模型加载和数次推理，不能当作单图速度。
- 12 张均匀抽样缺陷实验已完成，输出到 `outputs/dinov2_pilot`；CPU 检测耗时约 8 分钟，主候选 395 处均来自既有多参照通道。神经评分尺度问题已通过缓存距离单位对照定位；诊断热图尚未转为报警，也未证明准确率提升。JPG 和完整解释见 `outputs/dinov2_pilot/RESULTS.md`。未启动 GAN 训练。

完整机器可读状态：`outputs/dinov2_readiness/readiness.json`。资源下载状态：`dinov2_assets/assets_status.json`。

## 重现资源下载

本机资源已经齐备。需要重现时，在可访问 GitHub 和官方权重站点的终端运行项目脚本；也可以复制该脚本到其他电脑运行。脚本仅使用 Python 标准库，不需要先安装 Torch。

```bash
python3 scripts/prepare_dinov2_assets.py --fetch --output dinov2_assets --timeout 120
```

脚本从 Meta 官方仓库下载源码归档，取出本地 `dinov2/`，并下载普通 ViT-S/14 的 backbone 权重 `dinov2_vits14_pretrain.pth`。它不下载其他架构或分类头，不把随机权重当作预训练模型。

下载后完整复制这个 `dinov2_assets` 文件夹回项目目录：

```text
dinov2_assets/
  assets_status.json
  dinov2/
    hubconf.py
    dinov2/models/vision_transformer.py
    ...
  dinov2_vits14_pretrain.pth
```

记录源码文件及权重 SHA-256；再次检查发现内容变化会明确失败，不会自动把被修改的文件更新为可信基线。下载来源采用官方 HTTPS 地址，下载后的哈希只用于后续一致性检查，不等于从独立渠道核验发布者签名。

## 回到本机执行

先只读核对资源：

```bash
python3 scripts/prepare_dinov2_assets.py --output dinov2_assets
```

再使用已准备好的虚拟环境做真实模型自检：

```bash
.venv-dinov2/bin/python scripts/smoke_dinov2.py \
  --assets dinov2_assets --output outputs/dinov2_readiness
```

缺少依赖、源码或权重时退出码为 3，`neural_features_executed` 保持 false。资源齐备时，才会调用现有官方本地源码加载器，严格加载检查点、确认冻结及推理模式，并在真实光伏图片的两个单元上检查：

- patch-token 形状 `(1, 256, 384)`、数值有限、重复推理一致；
- 重叠裁块提取后的描述子形状 `(2, 4, 8, 768)`；
- 不同真实单元的描述子不是同一常量。

只有真实模型加载与这些推理步骤全部通过，才会输出 `real_pretrained_inference_passed_not_accuracy_evaluation`、`verified_features.npz` 和单元 JPG。自检成功也不能当成真实缺陷准确率提升。

## 真实特征实验

自检通过后，先做小规模对照：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
.venv-dinov2/bin/python scripts/detect_defects_v4.py \
  --feature-backend dinov2 \
  --dino-repo dinov2_assets/dinov2 \
  --dino-weights dinov2_assets/dinov2_vits14_pretrain.pth \
  --sample 12 --workers 2 --output outputs/dinov2_pilot
```

样本数量和结构兼容性不足时，跨图分支仍可能无法凑足五个供体；这是弃权，不能当成正常或算法有效。先核查特征、参照覆盖和局部 JPG，再决定是否对全部 204 张运行。Torch 环境在 CPU 上执行；样本实验的实际耗时见输出报告，真实缺陷准确率仍需独立真值核验。

本项目原有 V4 结果仍是传统描述子实验。新的预训练结果必须写入新目录，不能覆盖或改名冒充历史实验。

## 检查证据

当前 63 项测试在新虚拟环境内通过，包含 56 项原检测回归和 7 项资源获取／真实状态保护测试。新增检查覆盖：路径越界归档拒绝、源码结构核对、错误权重文件、完整性基线不被覆盖、DNS 失败分别记录两项资源，以及缺少运行时绝不报告模型推理成功。

日志及运行包快照保存在 `outputs/dinov2_readiness/`；可恢复的 wheel 在 `dinov2_bundle/wheels/`。其中包括兼容性筛选后从本地缓存恢复的包，不代表每个包都已用于模型推理。
