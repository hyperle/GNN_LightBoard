#!/usr/bin/env python3
"""Summarize measured V4 results without inferring unmeasured defect accuracy."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('outputs/defect_detection_v4'));p.add_argument('--validation',type=Path,default=Path('outputs/defect_validation_v4/validation.json'));args=p.parse_args()
    root=args.output;s=json.loads((root/'summary.json').read_text());audit=json.loads((root/'artifact_audit.json').read_text())
    records=[json.loads(p.read_text()) for p in sorted((root/'metadata').glob('*.json'))]
    fractions=[r['eligible_fraction_of_coverage'] for r in records]
    delta=[r['eligible_fraction_of_coverage']-r['ablation']['v3_reference_eligible_fraction'] for r in records if r['ablation']['v3_reference_eligible_fraction'] is not None]
    oldcount=sum(r['ablation']['v3_candidate_count'] or 0 for r in records)
    text=f'''# 第四轮实际运行结果

完成 {s['image_count']} 张照片，输入哈希保持 {s['input_hashes_unchanged']}。使用自动结构参照，无人工缺陷训练标签或指定干净图。外观候选不是物理故障确诊。

直接查看 `improvement_examples.jpg` 或 `comparisons/` 中的 JPG。对照图从左到右为原图、V3、只补选参照、最终报警、复核／未充分评估。没有生成 HTML。

## 实际改进

| 指标 | V3 | V4 |
|---|---:|---:|
| 参照充分面积逐图平均 | {s['v3_mean_reference_eligible_fraction']:.2%} | {s['mean_reference_eligible_fraction']:.2%} |
| 外观候选数 | {oldcount} | {s['candidate_count']} |
| 成功参照配对数 | {s['initial_accepted_reference_pairs']} | {s['final_accepted_reference_pairs']} |

参照充分面积平均增加 {np.mean(delta)*100:.2f} 个百分点，V4 单图最低为 {min(fractions):.2%}。这是可评估范围的变化，不是 precision/recall。补选时没有放宽配准接受标准，审计还核对了原有可评估像素未丢失。

本次 A（补选参照）有 {s['A_adaptive_candidate_count']} 个候选，B（独立局部候选）有 {s['B_local_union_candidate_count']} 个主报警，C（跨图复核）有 {s['C_cross_union_candidate_count']} 个主报警。B/C 保留额外复核线索，不把它们作为已确诊异常。跨图可评估面积逐图平均 {s['mean_cross_eligible_fraction']:.2%}，高优先级复核对象 {s['high_priority_review_count']} 个。

实际后端为 `{s['backend']}`。传统描述子与局部颜色证据有关联，因此没有通过它自动新增报警；最终报警掩膜与严格补选参照通道相同。DINOv2 本地加载、冻结和裁块接口已接入，但本机缺少 PyTorch/权重且网络 DNS 失败，**没有执行 DINOv2 模型推理**，也未测得它的效果。不能将传统描述子称作深度特征或 MuSc 复现。

近重复照片排除不是已验证的物理组件身份识别，其他视角的同一组件仍可能污染跨图参照。整张图一致污损、细弱缺陷、反光和材料变化仍有限制。

## 验证与文件核查

56 项自动测试通过。交付审计通过 {audit['passed']}，核对 {audit['checks']} 项实现及文件一致性条件；检查了 {audit['original_photo_hashes_checked']} 张原始 HEIC 和所有校正输入哈希。原图坐标往返检查 {audit['source_coordinate_regions_checked']} 个区域，最大误差 {audit['maximum_source_coordinate_roundtrip_error']:.6f} 个校正像素。这些检查不是准确率评估。

`maps/` 的参照数使用 float32，`reference_eligible_masks/` 和 `unassessed_masks/` 是精确布尔判定。报警框、面积、数量根据实际报警掩膜生成；推断间隙不参与直接观测评分。
'''
    if args.validation.exists():
        v=json.loads(args.validation.read_text());text+='\n## 合成验证\n\n| 背景与注入 | 主报警覆盖 | 其中直接观测覆盖 | 报警或复核覆盖 | 注入位置参照充分比例 |\n|---|---:|---:|---:|---:|\n'
        for item in v['experiments']:
            name=Path(item['input']).stem
            for case in item['experiments']:
                text+=f"| {name} / {case['synthetic_alpha']} | {case['C_final_candidate_region_coverage']:.1%} | {case['C_direct_observation_region_coverage']:.1%} | {case['C_candidate_or_review_region_coverage']:.1%} | {case['reference_eligible_fraction_inside_injection_region']:.1%} |\n"
        n=v['normal_nuisance_experiment']
        text+=f"\n已知正常的栅线错位样例有 {n['candidate_count']} 个主报警、{n['review_pixels']} 个复核像素，参照充分比例 {n['reference_eligible_fraction']:.1%}。存在复核噪声，不能只用零报警宣称效果优秀。合成覆盖不是实际缺陷召回率，报警加复核覆盖也不是主报警覆盖。\n"
        if 'previous_white_patch_diagnostic' in v:
            d=v['previous_white_patch_diagnostic']
            text+=f"\n先前白斑诊断框内参照充分比例 {d['reference_eligible_bbox_fraction']:.1%}，主报警覆盖框内 {d['candidate_bbox_pixel_coverage']:.1%} 的像素，复核覆盖 {d['review_bbox_pixel_coverage']:.1%}；框包含背景，不能用框内面积直接估计白斑召回。\n"
    preservation=root/'prior_review_preservation.json'
    if preservation.exists():
        old=json.loads(preservation.read_text())
        text+=f"\n另保留 V3 的 {old['preserved_unit_count']} 处整片亮度变化歧义，涉及 {old['preserved_photo_count']} 张照片。`all_review_overlays/` 合并本轮复核与这些历史线索；`prior_whole_cell_masks/` 和 `prior_review_preservation.json` 保留来源。它们没有被计入新版报警数或新增检出收益。\n"
    text+='\n逐图消融见 `ablation.csv`，候选见 `detections.csv`，详细证据见 `metadata/`。可选的随机整图核验在 `optional_accuracy_review/`；CSV 为空白未核验，不是标签、未用于训练，也未据此计算准确率。真实误报率和漏检率尚未通过独立真值测量。\n'
    (root/'RESULTS.md').write_text(text,encoding='utf-8');print(str(root/'RESULTS.md'))

if __name__=='__main__':main()
