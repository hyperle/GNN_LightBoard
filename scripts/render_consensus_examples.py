#!/usr/bin/env python3
"""Render direct JPG evidence examples from a completed V3 run; no inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

REASONS = {
    'insufficient_same_mode_valid_references': '同模式有效参照不足',
    'registration_uncertainty_explains_score': '配准误差传播后分数不足',
    'references_do_not_agree_on_anomaly': '多个参照未形成异常共识',
    'fixed_reference_stability_is_weak_or_untested': '固定参照下的稳定性偏弱或尚未测试',
    'region_body_shape_or_observed_support_requires_review': '区域形状、主体分数或直接观测支持不足',
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('outputs/defect_detection_v3'))
    p.add_argument('--font', type=Path, default=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'))
    args = p.parse_args()
    root = args.output
    if not (root / 'summary.json').exists():
        raise ValueError('A completed V3 run is required')
    settings = json.loads((root / 'settings.json').read_text())
    records = [json.loads(path.read_text()) for path in sorted((root / 'metadata').glob('*.json'))]
    prior = [(r, d) for r in records for d in r.get('previous_attribution', [])]
    accepted = [(r, d) for r in records for d in r.get('detections', [])]
    selected = []
    seen = set()

    def add(title, choices, key, source):
        for record, item in sorted(choices, key=key, reverse=True):
            token = (record['id'], tuple(item['box_rectified_xywh']), source)
            if token not in seen:
                seen.add(token)
                selected.append((title, record, item, source))
                return

    area = lambda pair: pair[1]['box_rectified_xywh'][2] * pair[1]['box_rectified_xywh'][3]
    add('旧版最大候选的去向：检查大目标有没有被保留', prior, area, 'previous')
    for reason, title in REASONS.items():
        choices = [(r, d) for r, d in prior if reason in d['downgrade_reasons']]
        if reason != 'insufficient_same_mode_valid_references':
            choices = [(r, d) for r, d in choices if d['median_valid_reference_count'] >= 5]
        if reason == 'fixed_reference_stability_is_weak_or_untested':
            choices = [(r, d) for r, d in choices if d['mean_conditional_stability'] > 0]
        add(title, choices, lambda pair: (-len(pair[1]['downgrade_reasons']), area(pair)), 'previous')
    for kind, title in [('localized_deposit_or_occluder', '保留示例：局部污渍／异物外观候选'),
                        ('linear_surface_mark', '保留示例：线状表面异常外观候选')]:
        add(title, [(r, d) for r, d in accepted if d['appearance_hypothesis'] == kind],
            lambda pair: pair[1]['ranking_score'], 'current')

    font_path = args.font
    if not font_path.exists():
        font_path = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
    font = ImageFont.truetype(str(font_path), 20)
    small = ImageFont.truetype(str(font_path), 17)
    width, row_height, top = 1800, 370, 150
    sheet = Image.new('RGB', (width, top + row_height * len(selected)), '#15202b')
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 10), '第三轮局部证据对照：按原因挑选解释性样例，不代表抽样准确率', font=font, fill='white')
    draw.text((16, 42), '灰色：参照不足、未充分评估；蓝色：待复核。候选和降级均未被真实缺陷标签验证。', font=small, fill='#e2d493')
    titles = ['原图', 'V2 候选', 'V3 保留候选', '待复核／未充分评估']
    for col, title in enumerate(titles):
        draw.text((16 + col * 450, 88), title, font=font, fill='white')
    manifest = []
    for index, (title, record, item, source) in enumerate(selected):
        y = top + index * row_height
        x, cy, w, h = item['box_rectified_xywh']
        draw.text((16, y), f'{index + 1}. {title}', font=font, fill='white')
        if source == 'previous':
            status = '保留或合并' if item['status'] == 'retained_or_merged' else '降级待复核'
            details = f"{status}；旧区重叠 {item['current_overlap_fraction']:.0%}；参照数中位 {item['median_valid_reference_count']:.0f}；异常共识 {item['mean_anomaly_agreement']:.0%}；条件稳定性 {item['mean_conditional_stability']:.0%}"
            reasons = ' / '.join(REASONS[r] for r in item['downgrade_reasons']) or '空间上保留或合并，不能视为目标一一匹配'
        else:
            details = f"直接观测面积 {item['observed_area_pixels']} px；截尾均分 {item['score_trimmed_mean']:.2f}；参照至少 {item['minimum_valid_reference_count']}；生长共识 {item['mean_growth_reference_agreement']:.0%}；条件稳定性 {item['mean_conditional_stability']:.0%}"
            reasons = '外观假设；尚未确诊污渍、玻璃破损或其他物理类别'
        draw.text((16, y + 33), details, font=small, fill='#d3dce5')
        draw.text((16, y + 59), reasons, font=small, fill='#b5c8db')
        draw.text((16, y + 86), f"{record['id']}  /  xywh={x},{cy},{w},{h}", font=small, fill='#a8bacb')
        paths = [Path(record['input_path']), Path(settings['baseline']) / 'overlays' / f"{record['id']}.jpg",
                 root / 'overlays' / f"{record['id']}.jpg", root / 'review_overlays' / f"{record['id']}.jpg"]
        with Image.open(paths[0]) as image:
            iw, ih = image.size
        margin = max(18, min(80, int(max(w, h) * .4)))
        box = (max(0, x - margin), max(0, cy - margin), min(iw, x + w + margin), min(ih, cy + h + margin))
        for col, path in enumerate(paths):
            with Image.open(path) as image:
                crop = ImageOps.contain(image.crop(box).convert('RGB'), (438, 238), method=Image.Resampling.NEAREST)
            sheet.paste(crop, (col * 450 + (450 - crop.width) // 2, y + 116 + (238 - crop.height) // 2))
        manifest.append({'title': title, 'image': record['id'], 'source': source, 'item': item,
                         'display_crop_xyxy': list(box)})
    sheet.save(root / 'evidence_examples.jpg', quality=94)
    (root / 'evidence_examples.json').write_text(json.dumps({
        'selection': 'largest_previous_bbox_then_largest_fewest_reason_example_per_reason_and_top_rank_per_current_kind',
        'representative_accuracy_sample': False, 'ground_truth_labels_used': False,
        'examples': manifest}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'jpg': str(root / 'evidence_examples.jpg'), 'examples': len(selected)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
