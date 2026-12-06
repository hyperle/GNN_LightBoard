#!/usr/bin/env python3
"""Direct JPG examples selected for explanation, never for estimating accuracy."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('outputs/defect_detection_v4'));args=p.parse_args()
    root=args.output;settings=json.loads((root/'settings.json').read_text());summary=json.loads((root/'summary.json').read_text())
    records=[json.loads(p.read_text()) for p in sorted((root/'metadata').glob('*.json'))]
    byname={r['id']:r for r in records};baseline=Path(settings['baseline']);selected=[]
    name='IMG_4936_0f51586f_panel_01'
    if name in byname:
        selected.append(('白斑诊断位置：补选参照后，部分报警恢复，其余保留复核',byname[name],[141,167,42,77],False))
    olditems=[]
    for r in records:
        path=baseline/'metadata'/f'{r["id"]}.json'
        if path.exists():
            old=json.loads(path.read_text());olditems.extend((r,d) for d in old['detections'])
    if olditems:
        r,d=max(olditems,key=lambda pair:pair[1]['box_rectified_xywh'][2]*pair[1]['box_rectified_xywh'][3])
        selected.append(('旧版最大候选的位置：同时检查大目标的保留情况',r,d['box_rectified_xywh'],False))
    recovered=[];prioritized=[]
    for r in records:
        unknown=cv2.imread(str(baseline/'unassessed_masks'/f'{r["id"]}.png'),0)
        mask=cv2.imread(str(root/'masks'/f'{r["id"]}.png'),0)
        if unknown is not None:
            for d in r['detections']:
                x,y,w,h=d['box_rectified_xywh'];sel=mask[y:y+h,x:x+w]>0
                overlap=int((sel&(unknown[y:y+h,x:x+w]>0)).sum())
                if overlap>=16:recovered.append((overlap,r,d))
        for d in r['review_regions']:
            if d['review_priority']=='high':prioritized.append((d['ranking_score'],r,d))
    for _,r,d in sorted(recovered,key=lambda item:item[0],reverse=True)[:2]:
        selected.append(('在旧版未充分评估区域中恢复的候选：仍未确认物理缺陷',r,d['box_rectified_xywh'],False))
    for _,r,d in sorted(prioritized,key=lambda item:item[0],reverse=True)[:2]:
        selected.append(('局部与传统跨图证据共同支持：提高复核优先级，未升为报警',r,d['box_rectified_xywh'],True))
    if not prioritized:
        candidates=[(d['ranking_score'],r,d) for r in records for d in r['review_regions'] if d['cross_eligible_fraction']>=.8]
        if candidates:
            _,r,d=max(candidates,key=lambda item:item[0]);selected.append(('跨图证据未达到共同支持：保留复核，不强行升级',r,d['box_rectified_xywh'],True))
    font_path=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if not font_path.exists():font_path=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
    font=ImageFont.truetype(str(font_path),21);small=ImageFont.truetype(str(font_path),17)
    width,top,rowh=2000,160,390
    sheet=Image.new('RGB',(width,top+rowh*len(selected)),'#15202b');draw=ImageDraw.Draw(sheet)
    draw.text((16,12),'第四轮局部对照：补选参照 + 独立候选 + 跨图复核',font=font,fill='white')
    draw.text((16,47),f"全量 {summary['image_count']} 张；参照充分面积 {summary['mean_reference_eligible_fraction']:.1%}；实际跨图后端：传统 Lab/梯度描述子。DINOv2 未运行。",font=small,fill='#e7d89d')
    draw.text((16,77),'样例按诊断目的挑选，不能估计准确率。橙色为候选，蓝色为复核，灰色为参照不足；复核列包含历史整片线索，均未确诊。',font=small,fill='#d3dce5')
    for col,title in enumerate(('原图','V3 候选','V4 候选','本轮与历史复核／未评估')):
        draw.text((16+col*500,119),title,font=font,fill='white')
    manifest=[]
    for index,(title,r,bbox,review_example) in enumerate(selected):
        x,y,w,h=bbox;rowy=top+index*rowh
        draw.text((16,rowy),f'{index+1}. {title}',font=font,fill='white')
        draw.text((16,rowy+34),f"{r['id']}；参照充分面积 {r['ablation']['v3_reference_eligible_fraction']:.1%} → {r['eligible_fraction_of_coverage']:.1%}；xywh={x},{y},{w},{h}",font=small,fill='#d3dce5')
        paths=[Path(r['input_path']),baseline/'overlays'/f'{r["id"]}.jpg',root/'overlays'/f'{r["id"]}.jpg',root/('all_review_overlays' if (root/'all_review_overlays').is_dir() else 'review_overlays')/f'{r["id"]}.jpg']
        with Image.open(paths[0]) as image:iw,ih=image.size
        margin=max(20,min(90,int(max(w,h)*.4)))
        box=(max(0,x-margin),max(0,y-margin),min(iw,x+w+margin),min(ih,y+h+margin))
        for col,path in enumerate(paths):
            with Image.open(path) as image:crop=ImageOps.contain(image.crop(box).convert('RGB'),(488,295),method=Image.Resampling.NEAREST)
            sheet.paste(crop,(col*500+(500-crop.width)//2,rowy+80+(295-crop.height)//2))
        manifest.append({'title':title,'image':r['id'],'bbox_xywh':bbox,'display_crop_xyxy':box,'review_example':review_example})
    sheet.save(root/'improvement_examples.jpg',quality=94)
    (root/'improvement_examples.json').write_text(json.dumps({'accuracy_sample':False,'examples':manifest},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'jpg':str(root/'improvement_examples.jpg'),'examples':len(selected)},ensure_ascii=False))

if __name__=='__main__':main()
