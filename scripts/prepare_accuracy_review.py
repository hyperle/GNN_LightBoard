#!/usr/bin/env python3
"""Prepare an optional random full-photo audit; blank entries are never labels."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageOps


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=Path('outputs/defect_detection_v4'))
    p.add_argument('--count',type=int,default=24);p.add_argument('--seed',type=int,default=20261101)
    args=p.parse_args();records=[json.loads(p.read_text()) for p in sorted((args.run/'metadata').glob('*.json'))]
    if not (args.run/'summary.json').exists():raise ValueError('Completed run required')
    rng=np.random.default_rng(args.seed);chosen=sorted(rng.choice(len(records),min(args.count,len(records)),replace=False))
    output=args.run/'optional_accuracy_review';output.mkdir(exist_ok=True)
    # Use whole images so unreported and unassessed areas are also reviewable.
    sheet=Image.new('RGB',(2000,len(chosen)*175+45),'#15202b');draw=ImageDraw.Draw(sheet)
    draw.text((12,12),'Random whole-photo audit, no labels yet. ORIGINAL / V3 / ADAPTIVE / FUSED / REVIEW',fill='white')
    fields=['image','comparison_jpg','source_jpg','completed','visible_defect_locations_xywh_json',
        'candidate_ids_judged_false_json','ambiguous_locations_xywh_json','notes']
    csvpath=output/'review.csv'
    if csvpath.exists():raise ValueError('Existing review CSV would be overwritten')
    with csvpath.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row,index in enumerate(chosen):
            r=records[index];path=args.run/'comparisons'/f'{r["id"]}.jpg'
            writer.writerow({'image':r['id'],'comparison_jpg':str(path.resolve()),'source_jpg':r['input_path']})
            with Image.open(path) as image:thumbnail=ImageOps.contain(image,(1988,145))
            sheet.paste(thumbnail,(6,45+row*175));draw.text((12,45+row*175+148),r['id'],fill='white')
    sheet.save(output/'random_whole_photo_overview.jpg',quality=94)
    manifest={'seed':args.seed,'selection':'simple_random_sample_without_replacement_of_whole_photos',
        'sample_ids':[records[i]['id'] for i in chosen],'labels_available':False,'used_for_training':False,
        'physical_component_identities_unknown':True,'photos_may_not_be_independent_components':True,
        'precision_recall_computable_before_review':False}
    (output/'selection.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'README.md').write_text('''# 可选的独立整图核验

本文件夹只做固定随机抽样，CSV 当前全部未核验、不是标签。没有要求制作训练数据集，也没有把核验数据用于训练。使用完整照片，包括未报警和未充分评估区域，避免只看候选而低估漏检。

如后续需要真实 precision/recall，可在 review.csv 中记录可见目标位置、错误候选编号和不确定位置。空白不表示正常；未完成核验时不计算准确率。组件身份未知，照片之间可能相关，不能把 24 张照片当成 24 个独立组件。

本表尚未进入任何调参或训练流程；若以后据此调参，需另留独立核验照片。此处不是要求用户现在标注数据。
''',encoding='utf-8')
    print(json.dumps({'sample_count':len(chosen),'csv':str(csvpath),'labels_available':False}))

if __name__=='__main__':main()
