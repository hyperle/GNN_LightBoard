#!/usr/bin/env python3
"""Run three isolated neural improvements on a verified real-DINO pilot.

A: original pilot; B: L2 + measured nuisance scale; C: quality-aware scoring;
D: explicit corroboration/review/insufficient-evidence decisions.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,time
from dataclasses import asdict
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageOps
from cross_image_features import FrozenDino
from defect_adaptive import detect_adaptive,fuse_regions
from defect_neural_v5 import NeuralConfig,NeuralCrossBank,quality_assessment,review_decisions
from prepare_neural_perturbations_v5 import VARIANTS
from inspect_surfaces import source_polygon
from surface_core import pack_cells


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path):return json.loads(path.read_text())
def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2))
def imwrite(path,image):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(path),image):raise OSError(str(path))
def read(path,flags=cv2.IMREAD_COLOR):
    image=cv2.imread(str(path),flags)
    if image is None:raise ValueError(f'Cannot read {path}')
    return image


def color_tiers(image,outputs):
    image=image.copy()
    for tier,color in [('review',(255,165,30)),('insufficient',(155,155,155)),('supported',(30,165,255))]:
        mask=outputs[tier]>0
        image[mask]=np.uint8(.35*image[mask]+.65*np.asarray(color))
    return image


def table_image(path,panels,footer):
    tw,th,header,bottom=600,400,44,34
    canvas=np.full((th+header+bottom,len(panels)*tw,3),28,np.uint8)
    for i,(label,image) in enumerate(panels):
        canvas[header:header+th,i*tw:(i+1)*tw]=cv2.resize(image,(tw,th))
        cv2.putText(canvas,label,(i*tw+9,27),cv2.FONT_HERSHEY_SIMPLEX,.46,(245,245,245),1,cv2.LINE_AA)
    cv2.putText(canvas,footer,(9,header+th+22),cv2.FONT_HERSHEY_SIMPLEX,.43,(245,245,245),1,cv2.LINE_AA)
    imwrite(path,canvas)


def mask_records(mask,result,cross,quality,source,name,tier):
    from defect_neural_v5 import region_metrics
    count,labels,stats,_=cv2.connectedComponentsWithStats(np.uint8(mask>0),8)
    items=[]
    for label in range(1,count):
        x,y,w,h,area=map(int,stats[label]);sl=np.s_[y:y+h,x:x+w]
        metrics=region_metrics(labels[sl]==label,sl,result,cross,quality)
        item={'id':label,'tier':tier,'box_rectified_xywh':[x,y,w,h],'area_pixels':area,
              **metrics,'physical_defect_class':'unverified','probability_calibrated':False}
        item['polygon_oriented_source']=source_polygon(item,source,name) if source else None
        items.append(item)
    return items


def run(args):
    cv2.setNumThreads(1);config=NeuralConfig();started=time.monotonic()
    settings=load(args.pilot/'settings.json');groups=load(args.pilot/'reference_groups.json')
    manifest=load(args.perturbations/'manifest.json')
    if not manifest.get('complete'):raise ValueError('Real perturbation inference must be complete')
    if not settings['neural_features_executed'] or not settings['backend'].startswith('frozen_dinov2'):
        raise ValueError('A real pretrained neural pilot is required')
    if manifest['weights_sha256']!=settings['dino_weights_sha256']:
        raise ValueError('Perturbations and pilot used different checkpoints')
    if digest(args.pilot/'feature_cache.npz')!=manifest['pilot_feature_cache_sha256']:
        raise ValueError('Base feature cache changed')
    if any(digest(Path(__file__).with_name(name))!=value for name,value in settings['code_sha256'].items()):
        raise ValueError('Historical detector or feature extractor source changed')
    if digest(Path(__file__).with_name('cross_image_features.py'))!=manifest['extractor_source_sha256']:
        raise ValueError('Perturbation extractor source changed')
    if digest(Path(__file__).with_name('prepare_neural_perturbations_v5.py'))!=manifest['perturbation_source_sha256']:
        raise ValueError('Perturbation procedure changed')
    if args.output.exists() and any(args.output.iterdir()):raise ValueError('Use an empty output directory')
    if args.output.resolve().is_relative_to(Path(settings['input']).resolve()):
        raise ValueError('Output cannot be inside input directory')
    for folder in ['metadata','maps','supported_masks','review_masks','insufficient_masks','proposal_masks',
                   'step1_masks','step2_masks','overlays','comparisons','score_comparisons','quality_maps']:
        (args.output/folder).mkdir(parents=True,exist_ok=True)
    entries=[];perturbations=[];records=[]
    with np.load(args.pilot/'feature_cache.npz') as base:
        for i,name in enumerate(groups['ids']):
            r=load(args.pilot/'metadata'/f'{name}.json');records.append(r)
            if digest(Path(r['input_path']))!=r['input_sha256']:raise ValueError(f'Input changed: {name}')
            entries.append({'id':name,**{key:base[f'{i}_{key}'].copy() for key in ('descriptors','profile','signature')}})
            meta=load(args.perturbations/f'{name}.json')
            if meta['input_sha256']!=r['input_sha256'] or meta['cache_sha256']!=digest(args.perturbations/f'{name}.npz'):
                raise ValueError(f'Perturbation integrity error: {name}')
            with np.load(args.perturbations/f'{name}.npz') as probes:
                perturbations.append([probes[v].copy() for v in VARIANTS])
    bank=NeuralCrossBank(entries,perturbations,config)
    if not np.array_equal(bank.groups,groups['groups']):raise ValueError('Reference exclusion groups changed')
    sources={}
    for p in (Path(settings['input']).parent/'metadata').glob('*.json'):
        source=load(p)
        for panel in source.get('panels',[]):sources[Path(panel['file']).name]=source
    runsettings={'version':'0.5.0','config':asdict(config),'image_count':len(records),'backend':'frozen_dinov2_vits14_v5_measured_l2',
                 'labels_used':False,'network_training':False,'clean_reference_required':False,
                 'neural_features_executed':True,'weights_sha256':settings['dino_weights_sha256'],
                 'original_pilot':str(args.pilot.resolve()),'perturbations':str(args.perturbations.resolve()),
                 'historical_code_sha256':settings['code_sha256'],
                 'new_code_sha256':{name:digest(Path(__file__).with_name(name)) for name in
                    ['defect_neural_v5.py','detect_defects_v5.py','prepare_neural_perturbations_v5.py']},
                 'normalization_assumption':'majority background per unlabeled context stratum; no calibrated false-positive guarantee',
                 'quality_model':'heuristic geometric frame / repeated bright-line template / clipping / alignment flags, not physical reflection labels',
                 'photometric_robustness_scope':'two actual feature perturbations with fixed clean-label-free donor bank; not arbitrary illumination invariance',
                 'html_generated':False,'real_defect_accuracy_measured':False}
    save(args.output/'settings.json',runsettings)
    allrows=[];stats=[]
    for i,prior in enumerate(records):
        name=prior['id'];path=Path(prior['input_path']);image=read(path)
        result=detect_adaptive(image)
        if result['status']!='analyzed':raise ValueError('Geometry became uncertain')
        if result['lattice']!=prior['lattice']:raise ValueError('Lattice differs from baseline')
        oldstrict=read(args.pilot/'adaptive_masks'/f'{name}.png',cv2.IMREAD_GRAYSCALE)
        if not np.array_equal(result['strict_mask'],oldstrict):raise ValueError('Strict baseline changed')
        quality=quality_assessment(image,result['pack'])
        cross=bank.score(i,result['pack'],quality)
        if cross['reference_image_ids']!=prior['cross_image']['reference_image_ids']:
            raise ValueError('Donors differ from neural baseline')
        with np.load(args.pilot/'maps'/f'{name}.npz') as baseline_maps:
            original_eligibility=baseline_maps['cross_eligible'].copy()
        if not np.array_equal(cross['eligible'],original_eligibility):
            raise ValueError('Cross eligibility differs from baseline')
        cross1={**cross,'score':cross['global_score']}
        step1,_,items1,_,_=fuse_regions(result,cross1)
        step2,_,items2,_,_=fuse_regions(result,cross)
        prior_review=read(args.pilot/'review_masks'/f'{name}.png',cv2.IMREAD_GRAYSCALE)
        outputs,decisions,proposal=review_decisions(result,cross,quality,prior_review,config)
        detections={tier:mask_records(mask,result,cross,quality,sources.get(path.name),path.name,tier)
                    for tier,mask in outputs.items()}
        for tier,items in detections.items():
            for item in items:allrows.append({'image':name,'tier':tier,'id':item['id'],
                'box_rectified_xywh':json.dumps(item['box_rectified_xywh']),
                **{key:item[key] for key in ('area_pixels','local_score','neural_score','neural_stability','quality')}})
        strict=oldstrict>0
        preserved=(outputs['supported']>0)|(outputs['review']>0)|(outputs['insufficient']>0)
        row={'id':name,'prior_candidate_count':prior['defect_count'],'step1_candidate_count':len(items1),
             'step2_candidate_count':len(items2),'supported_candidate_count':len(detections['supported']),
             'review_component_count':len(detections['review']),'insufficient_component_count':len(detections['insufficient']),
             'prior_alarm_pixels':int(strict.sum()),
             'prior_alarm_pixels_supported':int((strict&(outputs['supported']>0)).sum()),
             'prior_alarm_pixels_review':int((strict&(outputs['review']>0)).sum()),
             'prior_alarm_pixels_insufficient':int((strict&(outputs['insufficient']>0)).sum()),
             'prior_alarm_pixels_lost':int((strict&~preserved).sum()),
             'prior_review_pixels_lost':int(((prior_review>0)&~preserved).sum()),
             'supported_pixels':int((outputs['supported']>0).sum()),
             'step1_seed_pixels':int(((cross['global_score']>=config.seed)&cross['eligible']).sum()),
             'step2_seed_pixels':int(((cross['score']>=config.seed)&cross['eligible']).sum()),
             'input_hash_unchanged':digest(path)==prior['input_sha256']}
        yy,xx=np.ogrid[:image.shape[0],:image.shape[1]]
        frame=(xx<.03*image.shape[1])|(xx>=.97*image.shape[1])|(yy<.03*image.shape[0])|(yy>=.97*image.shape[0])
        for stage,score in [('step1',cross['global_score']),('step2',cross['score'])]:
            seed=(score>=config.seed)&cross['eligible']
            for region,selector in [('outer',frame),('interior',~frame)]:
                row[f'{stage}_{region}_seed_pixels']=int((seed&selector).sum())
                row[f'{stage}_{region}_eligible_pixels']=int((cross['eligible']&selector).sum())
        stats.append(row)
        record={**row,'input_path':str(path),'input_sha256':prior['input_sha256'],
                'neural_features_executed':True,'real_defect_accuracy_measured':False,'labels_used':False,
                'normalization':cross['normalization'],'reference_image_ids':cross['reference_image_ids'],
                'physical_component_identity_verified':False,'remaining_same_component_leakage_possible':True,
                'detections':detections,'component_decisions':decisions}
        save(args.output/'metadata'/f'{name}.json',record)
        for tier,mask in outputs.items():imwrite(args.output/f'{tier}_masks'/f'{name}.png',mask)
        imwrite(args.output/'step1_masks'/f'{name}.png',step1)
        imwrite(args.output/'step2_masks'/f'{name}.png',step2)
        imwrite(args.output/'proposal_masks'/f'{name}.png',np.uint8(proposal)*255)
        overlay=color_tiers(image,outputs);imwrite(args.output/'overlays'/f'{name}.jpg',overlay)
        qmap=cv2.applyColorMap(np.uint8(np.clip(quality['maps']['reliability'],0,1)*255),cv2.COLORMAP_VIRIDIS)
        imwrite(args.output/'quality_maps'/f'{name}.jpg',qmap)
        def highlight(mask):return color_tiers(image,{'supported':mask,'review':np.zeros_like(mask),'insufficient':np.zeros_like(mask)})
        table_image(args.output/'comparisons'/f'{name}.jpg',[
            ('ORIGINAL',image),('PRIOR V4',read(args.pilot/'overlays'/path.name)),
            (f'STEP 1: MEASURED L2 ({len(items1)})',highlight(step1)),
            ('QUALITY: DARK=LOW RELIABILITY',qmap),
            (f'STEP 2: QUALITY SCORE ({len(items2)})',highlight(step2)),
            (f'STEP 3: {len(detections["supported"])} SUPPORTED',overlay)],
            f'{name}; orange=supported candidate; blue=review; gray=insufficient; tiers are not verified defects')
        heat1=cv2.applyColorMap(np.uint8(np.clip(cross['global_score']/8,0,1)*255),cv2.COLORMAP_TURBO)
        heat2=cv2.applyColorMap(np.uint8(np.clip(cross['score']/8,0,1)*255),cv2.COLORMAP_TURBO)
        table_image(args.output/'score_comparisons'/f'{name}.jpg',[
            ('ORIGINAL',image),('MEASURED L2 SCORE',cv2.addWeighted(image,.4,heat1,.6,0)),
            ('QUALITY-CONDITIONED SCORE',cv2.addWeighted(image,.4,heat2,.6,0)),
            ('QUALITY',qmap)],'score range 0..8; brighter quality means more reliable; not calibrated probability')
        np.savez_compressed(args.output/'maps'/f'{name}.npz',
            global_score=cross['global_score'].astype(np.float32),score=cross['score'].astype(np.float32),
            eligible=cross['eligible'],raw_distance_l2=cross['raw_distance'].astype(np.float32),
            nuisance_l2=cross['nuisance_l2'].astype(np.float32),descriptor_displacement_l2=cross['descriptor_displacement_l2'].astype(np.float32),neural_stability=cross['stability'].astype(np.float32),
            probe_scores=cross['probe_scores'].astype(np.float32),
            **{f'quality_{key}':value for key,value in quality['maps'].items()})
        print(f'[v5 {i+1}/{len(records)}] {name} supported={row["supported_candidate_count"]}; prior pixels lost={row["prior_alarm_pixels_lost"]}; elapsed={time.monotonic()-started:.1f}s',flush=True)
    summary={'version':'0.5.0','image_count':len(stats),'neural_features_executed':True,
             'actual_perturbation_features_confirmed':True,'original_pilot':str(args.pilot),
             'all_historical_strict_masks_equal':True,'all_reference_pools_and_eligibility_equal':True,
             'all_inputs_unchanged':all(r['input_hash_unchanged'] for r in stats),
             'real_defect_accuracy_measured':False,'labels_used':False,'network_training':False,
             'html_generated':False,'elapsed_seconds':round(time.monotonic()-started,3)}
    keys=[k for k in stats[0] if k!='id' and k!='input_hash_unchanged']
    summary.update({key:sum(row[key] for row in stats) for key in keys})
    for stage in ['step1','step2']:
        outer=summary[f'{stage}_outer_seed_pixels']/max(1,summary[f'{stage}_outer_eligible_pixels'])
        interior=summary[f'{stage}_interior_seed_pixels']/max(1,summary[f'{stage}_interior_eligible_pixels'])
        summary[f'{stage}_outer_to_interior_seed_density_ratio']=outer/interior if interior else None
    save(args.output/'summary.json',summary)
    with (args.output/'ablation.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(stats[0]));writer.writeheader();writer.writerows(stats)
    with (args.output/'candidates.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['image','tier','id','box_rectified_xywh','area_pixels','local_score','neural_score','neural_stability','quality']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(allrows)
    positions=np.linspace(0,len(stats)-1,min(6,len(stats))).round().astype(int)
    sheet=Image.new('RGB',(2400,len(positions)*350+48),'#15202b');draw=ImageDraw.Draw(sheet)
    draw.text((12,12),'ORIGINAL / PRIOR / STEP 1 / QUALITY / STEP 2 / STEP 3; orange=candidate, blue=review, gray=insufficient',fill='white')
    for row,index in enumerate(positions):
        with Image.open(args.output/'comparisons'/f'{stats[index]["id"]}.jpg') as image:
            preview=ImageOps.contain(image,(2388,315));sheet.paste(preview,(6,45+row*350))
        draw.text((12,45+row*350+320),stats[index]['id'],fill='white')
    sheet.save(args.output/'comparison_overview.jpg',quality=94)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',type=Path,default=Path('outputs/dinov2_pilot'))
    p.add_argument('--perturbations',type=Path,default=Path('outputs/dinov2_perturbations_v5'))
    p.add_argument('--output',type=Path,default=Path('outputs/defect_detection_v5'))
    run(p.parse_args())
