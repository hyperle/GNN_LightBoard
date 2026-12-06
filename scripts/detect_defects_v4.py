#!/usr/bin/env python3
"""V4 ablations with adaptive donors, proposal fusion and leave-group-out rarity."""
from __future__ import annotations
import argparse,csv,hashlib,json,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from dataclasses import asdict
from pathlib import Path
import cv2
import numpy as np
from defect_consensus import ConsensusConfig
from defect_adaptive import VERSION,AdaptiveConfig,detect_adaptive,fuse_regions
from cross_image_features import CrossImageBank,FrozenDino,build_entry
from detect_defects import annotated
from inspect_surfaces import imwrite,write_json,source_polygon
from surface_core import pack_cells,recover_lattice


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def comparison(image,old,strict,final,review,counts,eligibility):
    header=56;h,w=image.shape[:2]
    canvas=np.full((h+header,5*w,3),28,np.uint8)
    titles=['ORIGINAL',f'V3: {counts[0]} candidates',f'A: adaptive refs; {counts[1]} candidates',
            f'C: fused; {counts[2]} candidates',f'REVIEW / UNKNOWN; reference eligible {eligibility:.1%}']
    for col,pixels in enumerate((image,old,strict,final,review)):
        canvas[header:,col*w:(col+1)*w]=pixels
        cv2.putText(canvas,titles[col],(col*w+14,34),cv2.FONT_HERSHEY_SIMPLEX,.62,(240,240,240),1,cv2.LINE_AA)
    return canvas


def process(index,path,entry,bank,output,baseline,source,config,adaptive):
    started=time.monotonic();image=cv2.imread(str(path));input_hash=digest(path)
    r=detect_adaptive(image,config,adaptive)
    if r['status']!='analyzed':raise ValueError(f'Geometry uncertain: {path.name}')
    cross=bank.score(index,r['pack'])
    local_mask,local_review,local_items,local_reviews,local_proposal=fuse_regions(r,None,adaptive)
    mask,review,items,reviews,proposal=fuse_regions(r,cross,adaptive)
    for d in items+reviews:
        d['polygon_oriented_source']=source_polygon(d,source,path.name)
    oldrecord_path=baseline/'metadata'/f'{path.stem}.json'
    oldrecord=json.loads(oldrecord_path.read_text()) if oldrecord_path.exists() else {}
    old=cv2.imread(str(baseline/'overlays'/path.name))
    if old is None:old=image.copy()
    ref_eligible=(r['evidence']['reference_count']>=config.minimum_donors)&r['coverage']
    unknown=r['coverage']&~ref_eligible
    overlay=annotated(image,mask,items)
    strict_overlay=annotated(image,r['strict_mask'],r['strict_detections'])
    review_overlay=image.copy()
    review_overlay[unknown]=np.uint8(.65*review_overlay[unknown]+.35*np.array([135,135,135]))
    review_overlay[review>0]=np.uint8(.5*review_overlay[review>0]+.5*np.array([255,150,35]))
    fraction=float(ref_eligible.sum()/max(1,r['coverage'].sum()))
    imwrite(output/'overlays'/path.name,overlay)
    imwrite(output/'adaptive_overlays'/path.name,strict_overlay)
    imwrite(output/'review_overlays'/path.name,review_overlay)
    imwrite(output/'comparisons'/path.name,comparison(image,old,strict_overlay,overlay,review_overlay,
        (oldrecord.get('defect_count',0),len(r['strict_detections']),len(items)),fraction))
    for folder,pixels in [('masks',mask),('adaptive_masks',r['strict_mask']),('review_masks',review),
        ('proposal_masks',np.uint8(proposal)*255),('unassessed_masks',np.uint8(unknown)*255),
        ('reference_eligible_masks',np.uint8(ref_eligible)*255),('inferred_masks',np.uint8((mask>0)&r['inferred_gap_mask'])*255)]:
        imwrite(output/folder/f'{path.stem}.png',pixels)
    cv2.imwrite(str(output/'cross_heatmaps'/path.name),cv2.applyColorMap(np.uint8(np.clip(cross['score']/8,0,1)*255),cv2.COLORMAP_TURBO))
    # Reference count and threshold masks are preserved exactly, not float16.
    np.savez_compressed(output/'maps'/f'{path.stem}.npz',reference_count=r['evidence']['reference_count'].astype(np.float32),
        coverage=r['coverage'],reference_eligible=ref_eligible,cross_eligible=cross['eligible'],
        cross_score=cross['score'].astype(np.float16),local_score=r['local_evidence']['pixel'].astype(np.float16),
        local_stability=r['local_evidence']['stability'].astype(np.float16),
        observed_evidence=(mask>0)&~r['inferred_gap_mask'],
        local_proposal=r['local_evidence']['proposal'],cross_raw_distance=cross['raw_distance'].astype(np.float16))
    ablation={'v3_candidate_count':oldrecord.get('defect_count'),
        'v3_reference_eligible_fraction':oldrecord.get('eligible_fraction_of_coverage'),
        'A_adaptive_candidate_count':len(r['strict_detections']),
        'A_adaptive_reference_eligible_fraction':fraction,
        'B_local_union_candidate_count':len(local_items),'B_local_union_review_count':len(local_reviews),
        'B_local_proposal_pixels':int(local_proposal.sum()),
        'C_cross_union_candidate_count':len(items),'C_cross_union_review_count':len(reviews),
        'C_union_proposal_pixels':int(proposal.sum()),
        'C_high_priority_review_count':sum(d['review_priority']=='high' for d in reviews),
        'C_cross_eligible_fraction':float(cross['eligible'][r['coverage']].mean()),
        'A_strict_candidate_pixels':int((r['strict_mask']>0).sum()),
        'B_candidate_pixels':int((local_mask>0).sum()),
        'C_candidate_pixels':int((mask>0).sum()),
        'independent_comparison':'A changes reference search only; B adds local proposal/review; C adds cross-image rarity'}
    rsmall={'id':path.stem,'status':r['status'],'input_path':str(path.resolve()),'input_sha256':input_hash,
        'lattice':r['lattice'],'mode_info':r['mode_info'],'registration':r['registration'],
        'defect_count':len(items),'detections':items,'review_count':len(reviews),'review_regions':reviews,
        'ablation':ablation,'eligible_fraction_of_coverage':fraction,'coverage_pixels':int(r['coverage'].sum()),
        'unassessed_pixels':int(unknown.sum()),'candidate_pixels':int((mask>0).sum()),
        'observed_candidate_pixels':int(((mask>0)&~r['inferred_gap_mask']).sum()),
        'high_priority_review_count':sum(d['review_priority']=='high' for d in reviews),
        'raw_proposal_pixels':int(proposal.sum()),
        'raw_proposals_below_region_threshold_remain_in_proposal_masks':True,
        'inferred_gap_pixels':int(((mask>0)&r['inferred_gap_mask']).sum()),
        'cross_image':{key:value for key,value in cross.items() if key not in ('score','eligible','raw_distance')},
        'neural_features_executed':bank.backend.startswith('frozen_dinov2'),
        'labels_used':False,'physical_classes_verified':False,'real_defect_accuracy_measured':False,
        'local_and_handcrafted_cross_evidence_are_correlated':bank.backend.startswith('handcrafted'),
        'source_photo':source.get('source_path') if source else None,
        'elapsed_seconds':round(time.monotonic()-started,3)}
    write_json(output/'metadata'/f'{path.stem}.json',rsmall)
    return rsmall


def overview(records,output):
    from PIL import Image,ImageDraw,ImageOps
    positions=np.linspace(0,len(records)-1,min(6,len(records))).round().astype(int)
    sheet=Image.new('RGB',(2000,len(positions)*350+50),'#15202b');draw=ImageDraw.Draw(sheet)
    draw.text((12,12),'ORIGINAL / V3 / ADAPTIVE / FUSED / REVIEW; changes are not measured accuracy',fill='white')
    for row,index in enumerate(positions):
        r=records[index]
        with Image.open(output/'comparisons'/f'{r["id"]}.jpg') as image:
            im=ImageOps.contain(image,(1988,310));sheet.paste(im,(6,50+row*350))
        draw.text((12,50+row*350+315),f'{r["id"]}; candidates {r["defect_count"]}; eligible {r["eligible_fraction_of_coverage"]:.1%}',fill='white')
    sheet.save(output/'comparison_overview.jpg',quality=94)


def run(args):
    cv2.setNumThreads(1);config=ConsensusConfig();adaptive=AdaptiveConfig(attempt_budget=args.attempt_budget)
    paths=sorted(args.input.glob('*.jpg'))
    if args.sample:paths=[paths[i] for i in np.linspace(0,len(paths)-1,min(args.sample,len(paths))).round().astype(int)]
    if not paths:raise ValueError('No input JPGs')
    if args.output.exists() and any(args.output.iterdir()):raise ValueError('Use an empty output directory')
    if args.output.resolve().is_relative_to(args.input.resolve()):raise ValueError('Output must be outside input directory')
    extractor=None
    if args.feature_backend=='dinov2':
        if not args.dino_repo or not args.dino_weights:raise ValueError('DINOv2 requires --dino-repo and --dino-weights')
        extractor=FrozenDino(args.dino_repo,args.dino_weights)
    backend=extractor.backend if extractor else 'handcrafted_lab_gradient_two_scale'
    for folder in ('overlays','adaptive_overlays','review_overlays','comparisons','masks','adaptive_masks',
                   'review_masks','proposal_masks','unassessed_masks','reference_eligible_masks','inferred_masks','maps','metadata','cross_heatmaps'):
        (args.output/folder).mkdir(parents=True,exist_ok=True)
    code_names=('defect_adaptive.py','cross_image_features.py','detect_defects_v4.py','defect_consensus.py','defect_core.py','surface_core.py','detect_defects.py','inspect_surfaces.py')
    settings={'version':VERSION,'config':asdict(config),'adaptive_config':asdict(adaptive),'backend':backend,
        'neural_features_executed':extractor is not None,'dino_weights_sha256':extractor.weight_sha256 if extractor else None,
        'input':str(args.input.resolve()),'baseline':str(args.baseline.resolve()),'image_count':len(paths),
        'code_sha256':{name:digest(Path(__file__).parent/name) for name in code_names},
        'network_training':False,'clean_reference_required':False,'labels_used':False,'html_generated':False,
        'dino_unavailable_reason':None if extractor else 'No installed torch or local checkpoint; network DNS resolution failed in execution environment',
        'cross_image_method':'project_specific_image_group_exclusion_structure_retrieval_and_30pct_patch_rarity_not_MuSc_reproduction'}
    write_json(args.output/'settings.json',settings)
    start=time.monotonic();entries=[]
    for i,path in enumerate(paths):
        oldpath=args.baseline/'metadata'/f'{path.stem}.json'
        lattice=json.loads(oldpath.read_text())['lattice'] if oldpath.exists() else recover_lattice(cv2.imread(str(path)))
        if not lattice['reliable']:raise ValueError(f'Geometry uncertain: {path.name}')
        entries.append(build_entry(path,lattice,extractor))
        if (i+1)%25==0 or i+1==len(paths):print(f'[features {i+1}/{len(paths)}] backend={backend}',flush=True)
    bank=CrossImageBank(entries,backend)
    np.savez_compressed(args.output/'feature_cache.npz',**{f'{i}_{key}':e[key].astype(np.float32) for i,e in enumerate(entries) for key in ('descriptors','profile','signature')})
    write_json(args.output/'reference_groups.json',{'groups':bank.groups.tolist(),'ids':[p.stem for p in paths],
        'group_sizes':bank.group_sizes,'physical_component_identity_verified':False,
        'description':'appearance-near-duplicate exclusions only; other views of same component may remain'})
    sources={}
    for path in (args.input.parent/'metadata').glob('*.json'):
        source=json.loads(path.read_text())
        for panel in source.get('panels',[]):sources[Path(panel['file']).name]=source
    completed={}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(process,i,p,entries[i],bank,args.output,args.baseline,sources.get(p.name),config,adaptive):i for i,p in enumerate(paths)}
        for future in as_completed(futures):
            i=futures[future];completed[i]=future.result()
            if len(completed)%5==0 or len(completed)==len(paths):print(f'[adaptive {len(completed)}/{len(paths)}] elapsed={time.monotonic()-start:.1f}s',flush=True)
    records=[completed[i] for i in range(len(paths))]
    summary={'version':VERSION,'image_count':len(records),'candidate_count':sum(r['defect_count'] for r in records),
        'review_count':sum(r['review_count'] for r in records),'backend':backend,'neural_features_executed':extractor is not None,
        'mean_reference_eligible_fraction':float(np.mean([r['eligible_fraction_of_coverage'] for r in records])),
        'v3_mean_reference_eligible_fraction':float(np.mean([r['ablation']['v3_reference_eligible_fraction'] for r in records if r['ablation']['v3_reference_eligible_fraction'] is not None])),
        'A_adaptive_candidate_count':sum(r['ablation']['A_adaptive_candidate_count'] for r in records),
        'B_local_union_candidate_count':sum(r['ablation']['B_local_union_candidate_count'] for r in records),
        'C_cross_union_candidate_count':sum(r['ablation']['C_cross_union_candidate_count'] for r in records),
        'high_priority_review_count':sum(r['high_priority_review_count'] for r in records),
        'mean_cross_eligible_fraction':float(np.mean([r['ablation']['C_cross_eligible_fraction'] for r in records])),
        'initial_accepted_reference_pairs':sum(d['initial_accepted_reference_count'] for r in records for d in r['registration']),
        'final_accepted_reference_pairs':sum(d['accepted_reference_count'] for r in records for d in r['registration']),
        'input_hashes_unchanged':all(digest(p)==r['input_sha256'] for p,r in zip(paths,records)),
        'labels_used':False,'real_defect_accuracy_measured':False,'html_generated':False,
        'elapsed_seconds':round(time.monotonic()-start,2)}
    write_json(args.output/'summary.json',summary)
    with (args.output/'ablation.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['image']+list(records[0]['ablation']);w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in records:w.writerow({'image':r['id'],**r['ablation']})
    overview(records,args.output)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return summary


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('outputs/panels_3x2/panels'))
    p.add_argument('--baseline',type=Path,default=Path('outputs/defect_detection_v3'))
    p.add_argument('--output',type=Path,default=Path('outputs/defect_detection_v4'))
    p.add_argument('--sample',type=int,default=0);p.add_argument('--workers',type=int,default=3)
    p.add_argument('--attempt-budget',type=int,default=21)
    p.add_argument('--feature-backend',choices=('handcrafted','dinov2'),default='handcrafted')
    p.add_argument('--dino-repo',type=Path);p.add_argument('--dino-weights',type=Path)
    args=p.parse_args(argv)
    if args.sample<0 or args.workers<1 or args.attempt_budget<7:p.error('sample >= 0, workers >= 1 and attempt-budget >= 7 required')
    return args

if __name__=='__main__':run(parse_args())
