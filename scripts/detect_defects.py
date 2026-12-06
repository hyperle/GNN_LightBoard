#!/usr/bin/env python3
"""Training-free local visible-surface defect proposals and reviewable evidence."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import csv
from datetime import datetime,timezone
import hashlib
import html
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np

from defect_core import VERSION,detect_defects,describe_defects
from inspect_surfaces import imwrite,source_polygon,write_json
from surface_core import unpack_cells

APPEARANCE_NAMES={'localized_deposit_or_occluder':'局部污渍／异物疑似',
                  'linear_surface_mark':'线状表面异常疑似',
                  'diffuse_appearance_change':'大范围外观变化，需复核'}


def annotated(image,mask,detections):
    out=image.copy()
    selected=mask>0
    out[selected]=np.uint8(.3*out[selected]+.7*np.array([0,100,255]))
    for detection in detections[:20]:
        x,y,w,h=detection['box_rectified_xywh']
        color=(220,90,255) if detection['appearance_hypothesis']=='linear_surface_mark' else (0,160,255)
        cv2.rectangle(out,(max(0,x-2),max(0,y-2)),(x+w+2,y+h+2),color,1)
        if w*h>100:
            cv2.putText(out,str(detection['id']),(x,max(12,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.36,color,1,cv2.LINE_AA)
    return out


def run_one(path,output,baseline,source):
    started=time.monotonic()
    source_hash=hashlib.sha256(path.read_bytes()).hexdigest()
    image=cv2.imread(str(path))
    if image is None:
        raise ValueError(f'Cannot read {path}')
    result=detect_defects(image)
    record={'id':path.stem,'input_path':str(path.resolve()),'input_sha256':source_hash,
        'source_photo':source.get('source_path') if source else None,
        'status':result['status'],'lattice':result['lattice'],'labels_used':False,
        'specified_clean_reference':False,'target_network_training':False,
        'semantic_classes_verified':False,'physical_component_id':'unknown',
        'implementation':'bounded_affine_donors_plus_observed_column_consensus',
        'uncertainties':['no_ground_truth_accuracy_or_calibrated_probability',
            'uniform_soiling_is_not_identifiable_without_reference',
            'thin_marks_are_not_a_verified_glass_fracture_diagnosis']}
    if result['status']!='analyzed':
        record.update({'defect_count':None,'detections':[],
            'uncertainties':record['uncertainties']+['geometry_uncertain']})
        imwrite(output/'overlays'/f'{path.stem}.jpg',image)
        imwrite(output/'thumbnails'/f'{path.stem}.jpg',cv2.resize(image,(600,400)))
        write_json(output/'metadata'/f'{path.stem}.json',record)
        return record
    mask,review_mask,detections,reviews=describe_defects(result)
    for d in detections+reviews:
        d['appearance_name_zh']=APPEARANCE_NAMES[d['appearance_hypothesis']]
        d['polygon_oriented_source']=source_polygon(d,source,path.name)
    # Preserve full-cell appearance changes even when per-cell offset removal
    # absorbs them on the local branch. A review area is not a defect mask.
    whole_cells=np.zeros(result['pack']['valid'].shape,np.float32)
    for item in result['whole_cell_reviews']:
        whole_cells[item['cell_index']]=1
    whole_raster,_=unpack_cells(whole_cells,result['pack'])
    review_mask[whole_raster>.5]=255
    overlay=annotated(image,mask,detections)
    review_overlay=image.copy()
    review_overlay[review_mask>0]=np.uint8(.45*review_overlay[review_mask>0]+.55*np.array([255,150,35]))
    imwrite(output/'overlays'/f'{path.stem}.jpg',overlay)
    imwrite(output/'thumbnails'/f'{path.stem}.jpg',cv2.resize(overlay,(600,400),interpolation=cv2.INTER_AREA))
    imwrite(output/'masks'/f'{path.stem}.png',mask)
    imwrite(output/'review_masks'/f'{path.stem}.png',review_mask)
    imwrite(output/'review_overlays'/f'{path.stem}.jpg',review_overlay)
    imwrite(output/'references'/f'{path.stem}.jpg',result['reference_image'])
    inferred=result['inferred_gap_mask']&(mask>0)
    imwrite(output/'inferred_masks'/f'{path.stem}.png',np.uint8(inferred)*255)
    heat=cv2.applyColorMap(np.uint8(np.clip(result['evidence']['pixel']/10,0,1)*255),cv2.COLORMAP_INFERNO)
    imwrite(output/'evidence'/f'{path.stem}.jpg',heat)
    np.savez_compressed(output/'maps'/f'{path.stem}.npz',
        joint_score=result['evidence']['pixel'].astype(np.float16),
        donor_score=result['evidence']['donor_pixel'].astype(np.float16),
        local_score=result['evidence']['local_pixel'].astype(np.float16),
        coherent_score=result['evidence']['coherent'].astype(np.float16),
        structure_explained=result['evidence']['structure_explained'].astype(np.float16),
        observed_evidence=(mask>0)&~inferred,coverage=result['coverage'])
    for d in detections[:8]:
        x,y,w,h=d['box_rectified_xywh']
        margin=max(12,min(50,max(w,h)//2))
        x0,x1=max(0,x-margin),min(image.shape[1],x+w+margin)
        y0,y1=max(0,y-margin),min(image.shape[0],y+h+margin)
        before=cv2.resize(image[y0:y1,x0:x1],(240,180),interpolation=cv2.INTER_NEAREST)
        after=cv2.resize(overlay[y0:y1,x0:x1],(240,180),interpolation=cv2.INTER_NEAREST)
        crop_path=f'crops/{path.stem}_{d["id"]:04d}.jpg'
        imwrite(output/crop_path,np.concatenate([before,after],axis=1))
        d['comparison_crop']=crop_path
    previous_mask_path=baseline/'masks'/f'{path.stem}.png'
    comparison=None
    if previous_mask_path.exists():
        old=cv2.imread(str(previous_mask_path),cv2.IMREAD_GRAYSCALE)>0
        if old.shape!=mask.shape:
            raise ValueError('Baseline mask dimensions differ from the input')
        normal_lines=(result['evidence']['structure_explained']>=.5)&result['coverage']
        comparison={'baseline_mask_path':str(previous_mask_path.resolve()),
            'previous_candidate_pixels':int(old.sum()),'current_local_candidate_pixels':int((mask>0).sum()),
            'previous_response_on_supported_line_neighborhoods':int((old&normal_lines).sum()),
            'current_response_on_supported_line_neighborhoods':int(((mask>0)&normal_lines).sum()),
            'current_observed_response_on_supported_line_neighborhoods':int(((mask>0)&~inferred&normal_lines).sum()),
            'is_real_defect_accuracy_comparison':False}
    registered=sum(r['accepted'] for r in result['registration'])
    if registered<.3*len(result['registration']):
        record['uncertainties'].append('few_cells_have_accepted_affine_registration')
    record.update({'defect_count':len(detections),'detections':detections,
        'appearance_hypothesis_counts':dict(Counter(d['appearance_hypothesis'] for d in detections)),
        'local_candidate_pixels':int((mask>0).sum()),'inferred_gap_pixels':int(inferred.sum()),
        'review_pixels':int((review_mask>0).sum()),'ambiguous_region_count':len(reviews),
        'ambiguous_regions':reviews,'whole_cell_reviews':result['whole_cell_reviews'],
        'coverage_fraction':float(result['coverage'].mean()),
        'candidate_area_fraction_of_covered_pixels':float((mask>0).sum()/max(1,result['coverage'].sum())),
        'canonical_cell_size':result['pack']['canonical_size'],
        'registration':result['registration'],'accepted_affine_cells':registered,
        'statistics':result['statistics'],'previous_run_comparison':comparison,
        'elapsed_seconds':round(time.monotonic()-started,3)})
    if result['whole_cell_reviews']:
        record['uncertainties'].append('some_whole_cell_changes_are_soiling_shadow_or_reflection_ambiguous')
    write_json(output/'metadata'/f'{path.stem}.json',record)
    return record


def build_review(records,output,baseline,summary):
    cards=[]
    for r in sorted(records,key=lambda r:r.get('local_candidate_pixels',0),reverse=True):
        ident=html.escape(r['id'])
        input_href=html.escape(os.path.relpath(r['input_path'],output.resolve()),quote=True)
        previous=baseline/'overlays'/f'{r["id"]}.jpg'
        previous_href=html.escape(os.path.relpath(previous.resolve(),output.resolve()),quote=True)
        previous_attr=f'data-previous="{previous_href}"' if previous.exists() else ''
        kind='none' if not r.get('detections') else ' '.join(sorted(r['appearance_hypothesis_counts']))
        counts=' · '.join(f'{APPEARANCE_NAMES[key]} {value}' for key,value in r.get('appearance_hypothesis_counts',{}).items())
        count_text='几何不可靠，未作判断' if r['defect_count'] is None else f'{r["defect_count"]} 个局部候选'
        crops=''.join(f'<a href="{d["comparison_crop"]}"><img loading="lazy" src="{d["comparison_crop"]}" alt="候选 {d["id"]} 原图／结果"><span>#{d["id"]} {d["appearance_name_zh"]}</span></a>'
            for d in r.get('detections',[])[:4] if d.get('comparison_crop'))
        detail_links=(f'<a href="review_overlays/{ident}.jpg">结构／照明待复核</a> · <a href="references/{ident}.jpg">实际单元参照</a> · <a href="evidence/{ident}.jpg">两路一致分数</a>'
            if r['status']=='analyzed' else '')
        cards.append(f'''<article data-name="{ident}" data-kind="{kind}"><h2>{ident}</h2><p>{count_text} {html.escape(counts)}</p>
<a class="main" href="overlays/{ident}.jpg"><img loading="lazy" src="thumbnails/{ident}.jpg" data-result="overlays/{ident}.jpg" data-input="{input_href}" data-review="review_overlays/{ident}.jpg" {previous_attr} alt="表面候选结果"></a>
<div class="links"><a href="{input_href}">原图</a> · {detail_links} · <a href="metadata/{ident}.json">坐标与证据</a></div><div class="crops">{crops}</div></article>''')
    text=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>光伏表面缺陷候选</title>
<style>body{{margin:0;background:#101820;color:#e9eff4;font:15px system-ui}}header{{padding:24px;max-width:1100px}}p{{line-height:1.7}}a{{color:#88cfff}}main{{padding:20px;display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:20px}}article{{background:#1c2935;padding:15px;border-radius:10px}}h2{{font-size:15px;overflow-wrap:anywhere}}.main img{{width:100%}}.links{{margin:10px 0;line-height:1.8}}button,input,select{{font:inherit;padding:9px;margin:4px;border-radius:5px}}button{{cursor:pointer}}.crops{{display:grid;grid-template-columns:1fr 1fr;gap:8px}}.crops img{{width:100%}}.crops span{{display:block;font-size:12px}}@media(max-width:500px){{main{{grid-template-columns:1fr}}}}</style>
<header><h1>光伏板表面缺陷候选 · 第二轮</h1><p>处理 {summary['image_count']} 张；局部候选 {summary['local_candidate_count']} 个。橙色为局部污渍／异物疑似，紫色框为线状表面异常疑似。编号对应证据 JSON；下方小图为原图／结果放大对照。</p>
<p>候选按外观提出，尚未验证为真实物理缺陷。蓝色待复核视图包括单路响应、结构对齐和整片明暗变化，不表示已确诊损伤。细线间的推断连接单独保存，面积不代表功率损失。</p>
<div id="modes"><button data-mode="result">本轮候选</button><button data-mode="input">原始照片</button><button data-mode="previous">上一轮</button><button data-mode="review">待复核响应</button></div>
<input id="search" placeholder="按文件名查找"><select id="kind"><option value="">全部照片</option><option value="localized_deposit_or_occluder">局部污渍／异物疑似</option><option value="linear_surface_mark">线状表面异常疑似</option><option value="none">未检出局部候选</option></select>
<p><a href="detections.csv">候选清单 CSV</a> · <a href="summary.json">运行统计</a> · <a href="RESULTS.md">实验报告与限制</a> · <a href="overview.jpg">图片总览</a></p></header><main>{''.join(cards)}</main>
<script>function filter(){{const q=document.querySelector('#search').value.toLowerCase(),k=document.querySelector('#kind').value;document.querySelectorAll('article').forEach(a=>a.hidden=!a.dataset.name.toLowerCase().includes(q)||(k&&!a.dataset.kind.includes(k)));}}document.querySelector('#search').oninput=filter;document.querySelector('#kind').onchange=filter;document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{{document.querySelectorAll('.main img').forEach(i=>{{const p=i.dataset[b.dataset.mode];if(p){{i.src=p;i.parentElement.href=p;}}}});}});</script></html>'''
    (output/'review.html').write_text(text,encoding='utf-8')


def overview(records,output):
    from PIL import Image,ImageDraw,ImageOps
    chosen=sorted((r for r in records if r['status']=='analyzed'),key=lambda r:r['local_candidate_pixels'],reverse=True)[:12]
    sheet=Image.new('RGB',(1600,950),'#15202b')
    draw=ImageDraw.Draw(sheet)
    draw.text((12,12),'Local surface-defect hypotheses; orange = deposit / foreign material, purple = linear mark',fill='white')
    for i,r in enumerate(chosen):
        with Image.open(output/'overlays'/f'{r["id"]}.jpg') as image:
            x=(i%4)*400+5;y=(i//4)*300+45
            sheet.paste(ImageOps.contain(image,(390,260)),(x,y))
            draw.text((x,y+266),r['id'],fill='white')
            draw.text((x,y+281),f'{r["defect_count"]} hypotheses; area includes inferred gaps',fill='#adbdca')
    sheet.save(output/'overview.jpg',quality=93)


def run(args):
    cv2.setNumThreads(1)
    paths=sorted(args.input.glob('*.jpg'))
    if not paths:
        raise ValueError('No input JPG photos')
    if args.sample:
        paths=[paths[i] for i in np.linspace(0,len(paths)-1,min(args.sample,len(paths))).round().astype(int)]
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Output must be empty; select a new directory')
    if args.output.resolve().is_relative_to(args.input.resolve()):
        raise ValueError('Output must be outside the input directory')
    for directory in ('overlays','thumbnails','masks','review_masks','review_overlays','references','evidence','maps','crops','inferred_masks','metadata'):
        (args.output/directory).mkdir(parents=True,exist_ok=True)
    code_hashes={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                 for name in ('defect_core.py','detect_defects.py','surface_core.py','inspect_surfaces.py')}
    write_json(args.output/'settings.json',{'version':VERSION,'source_code_sha256':code_hashes,
        'input':str(args.input.resolve()),'baseline':str(args.baseline.resolve()),
        'cell_size':[192,72],'donor_count':3,'maximum_affine_corner_shift':4,
        'minimum_local_region_area':36,'seed_score':3.5,'growth_score':2.2,
        'training_data_labels':False,'neural_network_training':False,
        'thresholds_calibrated_on_real_defects':False,
        'types_are_appearance_hypotheses':True})
    sources={}
    for p in (args.input.parent/'metadata').glob('*.json'):
        r=json.loads(p.read_text())
        for panel in r.get('panels',[]):
            sources[Path(panel['file']).name]=r
    started=time.monotonic();completed={}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(run_one,p,args.output,args.baseline,sources.get(p.name)):i for i,p in enumerate(paths)}
        for f in as_completed(pending):
            i=pending[f]
            try:
                completed[i]=f.result()
            except Exception as exc:
                raise RuntimeError(f'Defect detection failed for {paths[i].name}') from exc
            if len(completed)%10==0 or len(completed)==len(paths):
                print(f'[defects {len(completed)}/{len(paths)}] elapsed={time.monotonic()-started:.1f}s',flush=True)
    records=[completed[i] for i in range(len(paths))]
    analyzed=[r for r in records if r['status']=='analyzed']
    comparison=[r['previous_run_comparison'] for r in analyzed if r['previous_run_comparison']]
    counts=Counter(d['appearance_hypothesis'] for r in analyzed for d in r['detections'])
    summary={'version':VERSION,'created_utc':datetime.now(timezone.utc).isoformat(),'image_count':len(paths),
        'analyzed_count':len(analyzed),'geometry_uncertain_count':len(paths)-len(analyzed),
        'local_candidate_count':sum(r['defect_count'] for r in analyzed),
        'appearance_hypothesis_counts':dict(counts),
        'images_with_local_candidates':sum(r['defect_count']>0 for r in analyzed),
        'ambiguous_region_count':sum(r['ambiguous_region_count'] for r in analyzed),
        'whole_cell_appearance_reviews':sum(len(r['whole_cell_reviews']) for r in analyzed),
        'candidate_pixels':sum(r['local_candidate_pixels'] for r in analyzed),
        'inferred_gap_pixels':sum(r['inferred_gap_pixels'] for r in analyzed),
        'previous_supported_line_response_pixels':sum(c['previous_response_on_supported_line_neighborhoods'] for c in comparison),
        'current_supported_line_response_pixels':sum(c['current_response_on_supported_line_neighborhoods'] for c in comparison),
        'current_observed_supported_line_response_pixels':sum(c['current_observed_response_on_supported_line_neighborhoods'] for c in comparison),
        'real_defect_accuracy_measured':False,'labels_used':False,'specified_clean_reference':False,
        'target_network_training':False,'physical_defect_classes_verified':False,
        'inputs_unchanged':all(hashlib.sha256(p.read_bytes()).hexdigest()==r['input_sha256'] for p,r in zip(paths,records)),
        'elapsed_seconds':round(time.monotonic()-started,2)}
    with (args.output/'detections.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        fields=['image','id','appearance_hypothesis','x','y','width','height','area_pixels','inferred_gap_pixels','joint_score_peak','physical_defect_class']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for r in analyzed:
            for d in r['detections']:
                x,y,w,h=d['box_rectified_xywh']
                writer.writerow({'image':r['id'],'id':d['id'],'appearance_hypothesis':d['appearance_hypothesis'],
                    'x':x,'y':y,'width':w,'height':h,'area_pixels':d['area_pixels'],
                    'inferred_gap_pixels':d['inferred_gap_pixels'],'joint_score_peak':d['joint_score_peak'],
                    'physical_defect_class':d['physical_defect_class']})
    write_json(args.output/'summary.json',summary)
    overview(records,args.output)
    build_review(records,args.output,args.baseline,summary)
    report=f'''# 第二轮局部表面缺陷检测\n\n实际处理 {len(paths)} 张，完成 {len(analyzed)} 张，几何不确定 {len(paths)-len(analyzed)} 张。提出 {summary['local_candidate_count']} 个局部外观候选；这些不是已确诊的真实缺陷数量。\n\n新增受限仿射参考配准、真实结构供体选择、同列稳健背景与供体证据一致性、连续区域生长、正常亮线解释、局部间隙推断及形态外观假设。未使用人工标注、指定干净训练集、训练网络或缺陷语义模型。\n\n## 查看结果\n\n- `review.html` 可在本轮、原图、上一轮和待复核响应之间切换，附原图／结果放大对照。\n- `overlays/` 和 `masks/` 保存本轮候选。`inferred_masks/` 单独保存根据两侧证据推断的细线间隙，不把这些像素当成直接观测。\n- `review_overlays/` 和 `review_masks/` 保存单路、结构错位、边缘及大范围明暗等待复核响应。没有检出局部候选不等于组件无缺陷。\n- `detections.csv` 是逐区域外观假设与坐标。`metadata/` 包含原始照片逆映射、供体索引和配准变换。\n\n## 统计解释\n\n同一受支持亮线邻域内，上一轮响应 {summary['previous_supported_line_response_pixels']} 像素，本轮直接观测响应 {summary['current_observed_supported_line_response_pixels']} 像素，含间隙推断为 {summary['current_supported_line_response_pixels']} 像素。该统计反映结构解释机制，不是以真实缺陷标签测得的误报率；不能仅以响应变少断言准确率提高。\n\n本轮 {summary['whole_cell_appearance_reviews']} 个整片外观变化被保留待复核。亮度、阴影、反光和大范围积灰仍可能混淆，物理缺陷类别尚未验证。分数为固定规则下的相对证据，不是概率。细裂纹、全高平行线和均匀积灰可能漏检。\n\n输入哈希保持：{summary['inputs_unchanged']}。耗时 {summary['elapsed_seconds']} 秒。\n'''
    (args.output/'RESULTS.md').write_text(report,encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return summary


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('outputs/panels_3x2/panels'))
    p.add_argument('--output',type=Path,default=Path('outputs/defect_detection_v2'))
    p.add_argument('--baseline',type=Path,default=Path('outputs/surface_inspection'))
    p.add_argument('--sample',type=int,default=0)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args(argv)
    if args.workers<1 or args.sample<0:
        p.error('workers must be positive and sample nonnegative')
    return args


if __name__=='__main__':
    run(parse_args())
