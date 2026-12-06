#!/usr/bin/env python3
"""Run V3 consensus inspection and export direct JPG comparisons. No HTML output."""
from __future__ import annotations
import argparse,csv,hashlib,json,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from dataclasses import asdict
from datetime import datetime,timezone
from pathlib import Path
import cv2
import numpy as np

from defect_consensus import VERSION,ConsensusConfig,detect_consensus,describe_consensus
from detect_defects import annotated,APPEARANCE_NAMES
from inspect_surfaces import imwrite,write_json,source_polygon
from surface_core import unpack_cells


def comparison_jpg(image,previous,current,count,coverage):
    header=54
    canvas=np.full((image.shape[0]+header,image.shape[1]*3,3),30,np.uint8)
    titles=['ORIGINAL','V2: previous proposals',f'V3: {count} candidates; eligible coverage {100*coverage:.1f}%']
    for i,pixels in enumerate((image,previous,current)):
        x=i*image.shape[1];canvas[header:,x:x+image.shape[1]]=pixels
        cv2.putText(canvas,titles[i],(x+14,33),cv2.FONT_HERSHEY_SIMPLEX,.7,(240,240,240),1,cv2.LINE_AA)
    return canvas


def attribute_previous(previous_record,oldmask,newmask,result):
    records=[];e=result['evidence']
    for prior in previous_record.get('detections',[]):
        x,y,w,h=prior['box_rectified_xywh'];region=oldmask[y:y+h,x:x+w]
        if not region.any():
            continue
        retained=float((newmask[y:y+h,x:x+w][region]>0).mean())
        reasons=[]
        count=float(np.median(e['reference_count'][y:y+h,x:x+w][region]))
        consensus=float(e['consensus'][y:y+h,x:x+w][region].mean())
        stability=float(e['conditional_stability'][y:y+h,x:x+w][region].mean())
        if retained<.3:
            if count<5:
                reasons.append('insufficient_same_mode_valid_references')
            raw=float(np.median(e['unadjusted_reference_score'][y:y+h,x:x+w][region]))
            adjusted=float(np.median(e['donor_score'][y:y+h,x:x+w][region]))
            if count>=5 and raw>=3.5 and adjusted<3.5:
                reasons.append('registration_uncertainty_explains_score')
            if consensus<.7:
                reasons.append('references_do_not_agree_on_anomaly')
            if stability<.65:
                reasons.append('fixed_reference_stability_is_weak_or_untested')
            if not reasons:
                reasons.append('region_body_shape_or_observed_support_requires_review')
        records.append({'previous_id':prior['id'],'box_rectified_xywh':prior['box_rectified_xywh'],
            'spatial_matching':'previous_mask_inside_previous_bounding_box',
            'current_overlap_fraction':retained,'status':'retained_or_merged' if retained>=.3 else 'downgraded_for_review',
            'downgrade_reasons':reasons,'median_valid_reference_count':count,
            'mean_anomaly_agreement':consensus,'mean_conditional_stability':stability,
            'ground_truth_false_positive_verified':False})
    return records


def run_one(path,output,baseline,source,config):
    t=time.monotonic();digest=hashlib.sha256(path.read_bytes()).hexdigest()
    image=cv2.imread(str(path))
    if image is None:
        raise ValueError(f'Cannot decode {path}')
    previous_path=baseline/'overlays'/path.name
    previous=cv2.imread(str(previous_path)) if previous_path.exists() else image.copy()
    if previous is None or previous.shape!=image.shape:
        raise ValueError('Previous overlay is invalid or differently sized')
    result=detect_consensus(image,config)
    record={'id':path.stem,'input_path':str(path.resolve()),'input_sha256':digest,'status':result['status'],
        'labels_used':False,'specified_clean_reference':False,'target_network_training':False,
        'physical_defect_classes_verified':False,'probability_calibrated':False,
        'source_photo':source.get('source_path') if source else None,'lattice':result['lattice'],
        'uncertainties':['uniform_soiling_may_be_unidentifiable','real_defect_precision_and_recall_not_measured',
                        'mode_and_covariance_estimates_are_conditional_not_verified_material_or_pose_truth']}
    if result['status']!='analyzed':
        record.update({'defect_count':None,'detections':[],'eligible_fraction_of_coverage':0.,'previous_attribution':[]})
        imwrite(output/'overlays'/path.name,image)
        imwrite(output/'comparisons'/path.name,comparison_jpg(image,previous,image,0,0))
        write_json(output/'metadata'/f'{path.stem}.json',record)
        return record
    accepted,review_mask,detections,reviews=describe_consensus(result)
    for d in detections+reviews:
        d['appearance_name_zh']=APPEARANCE_NAMES[d['appearance_hypothesis']]
        d['polygon_oriented_source']=source_polygon(d,source,path.name)
    raw_eligible=(result['evidence']['reference_count']>=config.minimum_donors)&result['coverage']
    eligible_fraction=float(raw_eligible.sum()/max(1,result['coverage'].sum()))
    unassessed=result['coverage']&~raw_eligible
    oldmask_path=baseline/'masks'/f'{path.stem}.png'
    oldmask=cv2.imread(str(oldmask_path),cv2.IMREAD_GRAYSCALE)>0 if oldmask_path.exists() else np.zeros(image.shape[:2],bool)
    if oldmask.shape!=accepted.shape:
        raise ValueError('Previous mask size mismatch')
    previous_record_path=baseline/'metadata'/f'{path.stem}.json'
    prior=json.loads(previous_record_path.read_text()) if previous_record_path.exists() else {}
    attribution=attribute_previous(prior,oldmask,accepted,result)
    review_mask[(oldmask)&~(accepted>0)]=255
    # Preserve whole-cell brightness changes as a separate review reason.
    whole=np.zeros(result['pack']['valid'].shape,np.float32)
    for item in result['whole_cell_reviews']:
        whole[item['cell_index']]=1
    whole_map,_=unpack_cells(whole,result['pack'])
    review_mask[whole_map>.5]=255
    overlay=annotated(image,accepted,detections)
    review_overlay=image.copy()
    review_overlay[unassessed]=np.uint8(.65*review_overlay[unassessed]+.35*np.array([135,135,135]))
    review_overlay[review_mask>0]=np.uint8(.5*review_overlay[review_mask>0]+.5*np.array([255,150,35]))
    inferred=(accepted>0)&result['inferred_gap_mask']
    imwrite(output/'overlays'/path.name,overlay)
    imwrite(output/'comparisons'/path.name,comparison_jpg(image,previous,overlay,len(detections),eligible_fraction))
    imwrite(output/'review_overlays'/path.name,review_overlay)
    imwrite(output/'masks'/f'{path.stem}.png',accepted)
    imwrite(output/'review_masks'/f'{path.stem}.png',review_mask)
    imwrite(output/'unassessed_masks'/f'{path.stem}.png',np.uint8(unassessed)*255)
    imwrite(output/'inferred_masks'/f'{path.stem}.png',np.uint8(inferred)*255)
    imwrite(output/'references'/path.name,result['reference_image'])
    fields=('pixel','coherent','consensus','growth_consensus','reference_count','reference_disagreement',
        'registration_sigma_lab','unadjusted_reference_score','conditional_stability','stability_evaluated','perturbed_score_1','perturbed_score_2')
    np.savez_compressed(output/'maps'/f'{path.stem}.npz',
        **{key:result['evidence'][key].astype(np.float16) for key in fields},
        observed_evidence=(accepted>0)&~inferred,coverage=result['coverage'])
    for d in detections[:8]:
        x,y,w,h=d['box_rectified_xywh'];margin=max(12,min(50,max(w,h)//2))
        x0,x1=max(0,x-margin),min(image.shape[1],x+w+margin)
        y0,y1=max(0,y-margin),min(image.shape[0],y+h+margin)
        panels=[cv2.resize(p[y0:y1,x0:x1],(240,180),interpolation=cv2.INTER_NEAREST) for p in (image,previous,overlay)]
        crop_path=f'crops/{path.stem}_{d["id"]:04d}.jpg'
        imwrite(output/crop_path,np.concatenate(panels,axis=1));d['comparison_crop']=crop_path
    record.update({'defect_count':len(detections),'detections':detections,'review_regions':reviews,
        'review_region_count':len(reviews),'whole_cell_reviews':result['whole_cell_reviews'],
        'eligible_fraction_of_coverage':eligible_fraction,'coverage_fraction':float(result['coverage'].mean()),
        'observed_candidate_pixels':int(((accepted>0)&~inferred).sum()),'inferred_gap_pixels':int(inferred.sum()),
        'local_candidate_pixels':int((accepted>0).sum()),'previous_attribution':attribution,
        'mode_info':result['mode_info'],'registration':result['registration'],
        'cell_geometry':{key:result['pack'][key] for key in ('records','canonical_size','rotation_quarters','source_shape')},
        'stability_scope':'baseline_weak_candidate_positions_fixed_bank_modes_and_noise_scales',
        'stability_variants':[{'gain':.97,'dx':0.,'dy':0.},{'gain':1.02,'dx':.35,'dy':-.25}],
        'stability_offset_probe_stride':4,'unprobed_positions_have_no_stability_claim':True,
        'elapsed_seconds':round(time.monotonic()-t,3)})
    if eligible_fraction<.8:
        record['uncertainties'].append('substantial_area_has_insufficient_reliable_same_mode_references')
    write_json(output/'metadata'/f'{path.stem}.json',record)
    return record


def overview(records,output):
    from PIL import Image,ImageDraw,ImageOps
    available=[r for r in records if r['status']=='analyzed']
    if not available:
        available=records
    indices=np.linspace(0,len(available)-1,min(6,len(available))).round().astype(int)
    sheet=Image.new('RGB',(1800,len(indices)*440+40),'#15202b');draw=ImageDraw.Draw(sheet)
    draw.text((12,12),'ORIGINAL / V2 / V3; candidate count reductions are not measured real accuracy',fill='white')
    for row,index in enumerate(indices):
        r=available[index]
        with Image.open(output/'comparisons'/f'{r["id"]}.jpg') as image:
            image=ImageOps.contain(image,(1788,405));y=40+row*440
            sheet.paste(image,(6,y))
            draw.text((12,y+410),f'{r["id"]}; V3 candidates {r["defect_count"]}; eligible coverage {100*r["eligible_fraction_of_coverage"]:.1f}%',fill='white')
    sheet.save(output/'comparison_overview.jpg',quality=93)


def run(args):
    cv2.setNumThreads(1);config=ConsensusConfig()
    paths=sorted(args.input.glob('*.jpg'))
    if not paths:
        raise ValueError('No JPG input photos')
    if args.sample:
        paths=[paths[i] for i in np.linspace(0,len(paths)-1,min(args.sample,len(paths))).round().astype(int)]
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Output must be empty; use a new directory')
    if args.output.resolve().is_relative_to(args.input.resolve()):
        raise ValueError('Output must be outside the input photo directory')
    for folder in ('overlays','comparisons','review_overlays','masks','review_masks','unassessed_masks',
                   'inferred_masks','references','maps','crops','metadata'):
        (args.output/folder).mkdir(parents=True,exist_ok=True)
    hashes={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in
        ('defect_consensus.py','detect_defects_v3.py','defect_core.py','detect_defects.py','surface_core.py','inspect_surfaces.py')}
    write_json(args.output/'settings.json',{'version':VERSION,'config':asdict(config),'source_code_sha256':hashes,
        'input':str(args.input.resolve()),'baseline':str(args.baseline.resolve()),
        'image_count':len(paths),'html_generated':False,'target_network_training':False,
        'real_defect_labels_used':False,'specified_clean_references':False})
    sources={}
    for path in (args.input.parent/'metadata').glob('*.json'):
        r=json.loads(path.read_text())
        for p in r.get('panels',[]):
            sources[Path(p['file']).name]=r
    completed={};start=time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run_one,p,args.output,args.baseline,sources.get(p.name),config):i for i,p in enumerate(paths)}
        for future in as_completed(futures):
            index=futures[future]
            try:
                completed[index]=future.result()
            except Exception as exc:
                raise RuntimeError(f'V3 failed for {paths[index].name}') from exc
            if len(completed)%5==0 or len(completed)==len(paths):
                print(f'[consensus {len(completed)}/{len(paths)}] elapsed={time.monotonic()-start:.1f}s',flush=True)
    records=[completed[i] for i in range(len(paths))];valid=[r for r in records if r['status']=='analyzed']
    counts=Counter(d['appearance_hypothesis'] for r in valid for d in r['detections'])
    prior=[d for r in valid for d in r['previous_attribution']]
    reasons=Counter(reason for d in prior if d['status']=='downgraded_for_review' for reason in d['downgrade_reasons'])
    summary={'version':VERSION,'created_utc':datetime.now(timezone.utc).isoformat(),
        'image_count':len(paths),'analyzed_count':len(valid),'geometry_uncertain_count':len(paths)-len(valid),
        'local_candidate_count':sum(r['defect_count'] for r in valid),'appearance_hypothesis_counts':dict(counts),
        'review_region_count':sum(r['review_region_count'] for r in valid),
        'mean_eligible_fraction_of_coverage':float(np.mean([r['eligible_fraction_of_coverage'] for r in valid])) if valid else 0.,
        'minimum_eligible_fraction_of_coverage':min((r['eligible_fraction_of_coverage'] for r in valid),default=0.),
        'observed_candidate_pixels':sum(r['observed_candidate_pixels'] for r in valid),
        'inferred_gap_pixels':sum(r['inferred_gap_pixels'] for r in valid),
        'previous_candidates_spatially_compared':len(prior),
        'previous_candidates_downgraded_for_review':sum(d['status']=='downgraded_for_review' for d in prior),
        'downgrade_reason_counts_nonexclusive':dict(reasons),'real_defect_accuracy_measured':False,
        'labels_used':False,'specified_clean_reference':False,'network_training':False,
        'html_generated':False,'input_hashes_unchanged':all(hashlib.sha256(p.read_bytes()).hexdigest()==r['input_sha256'] for p,r in zip(paths,records)),
        'elapsed_seconds':round(time.monotonic()-start,2)}
    fields=['image','id','appearance_hypothesis','x','y','width','height','observed_area_pixels','inferred_gap_pixels',
            'ranking_score','score_trimmed_mean','mean_growth_reference_agreement','mean_conditional_stability']
    with (args.output/'detections.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for r in valid:
            for d in r['detections']:
                x,y,w,h=d['box_rectified_xywh']
                row={'image':r['id'],'id':d['id'],'appearance_hypothesis':d['appearance_hypothesis'],'x':x,'y':y,'width':w,'height':h}
                row.update({key:d[key] for key in fields if key in d});writer.writerow(row)
    write_json(args.output/'summary.json',summary);overview(records,args.output)
    (args.output/'RESULTS.md').write_text(f'''# 第三轮：多参照和区域证据\n\n实际处理 {len(paths)} 张，完成 {len(valid)} 张，几何失败 {len(paths)-len(valid)} 张。输出 {summary['local_candidate_count']} 个可复核局部外观候选，非已确诊物理缺陷数。\n\n直接打开 `comparisons/` 中的 JPG：左为原图，中为 V2，右为 V3。`overlays/` 为单张结果，`comparison_overview.jpg` 为均匀抽样总览。本轮没有生成 HTML。\n\n采用同类结构模式内的七参照、至少五有效参照、受限配准及一阶协方差、区域截尾平均评分和固定参照下的小幅曝光/采样扰动。补全间隙不参与置信评分、观测面积或稳定性。小型线状异常有独立的尺寸与稳定性条件。\n\n参照充分的平均面积比例为 {summary['mean_eligible_fraction_of_coverage']:.1%}，最低为 {summary['minimum_eligible_fraction_of_coverage']:.1%}。不足区域标为未充分评估，不等于正常。`review_overlays/` 中蓝色为待复核，灰色为参照不足；`unassessed_masks/` 单独保留后者。\n\n对 {len(prior)} 个旧候选作了基于旧掩膜和旧框的空间比较，其中 {summary['previous_candidates_downgraded_for_review']} 个降级待复核。原因见逐图 JSON 的 `previous_attribution`。这不是已确认的误报减少数，匹配也可能涉及区域合并或分裂。\n\n协方差是鲁棒一阶近似，模式不是已验证材料类别。稳定性在基线弱候选位置上固定参照、模式和噪声尺度计算，偏移用四像素网格估计；它不保证全流程不变性。未测试的位置不具有稳定性结论。仍可能漏检细弱或大范围缺陷，反光和材料纹理仍可能误报；尚未测得真实 precision/recall。\n\n输入哈希保持：{summary['input_hashes_unchanged']}。耗时 {summary['elapsed_seconds']} 秒。\n''',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return summary


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('outputs/panels_3x2/panels'))
    p.add_argument('--baseline',type=Path,default=Path('outputs/defect_detection_v2'))
    p.add_argument('--output',type=Path,default=Path('outputs/defect_detection_v3'))
    p.add_argument('--sample',type=int,default=0);p.add_argument('--workers',type=int,default=3)
    args=p.parse_args(argv)
    if args.sample<0 or args.workers<1:
        p.error('sample >= 0 and workers >= 1 are required')
    return args

if __name__=='__main__':
    run(parse_args())
