#!/usr/bin/env python3
"""Controlled V4 coverage checks; no claim of real defect precision/recall."""
from __future__ import annotations
import argparse,copy,hashlib,json,time
from pathlib import Path
import cv2
import numpy as np
from defect_adaptive import detect_adaptive,fuse_regions
from cross_image_features import CrossImageBank,build_entry
from detect_defects import annotated
from inspect_surfaces import imwrite,write_json
from validate_defects import nuisance_panel


def load_bank(root):
    settings=json.loads((root/'settings.json').read_text())
    groups=json.loads((root/'reference_groups.json').read_text())
    entries=[]
    with np.load(root/'feature_cache.npz') as cache:
        for i,name in enumerate(groups['ids']):
            entries.append({'id':name,**{key:cache[f'{i}_{key}'] for key in ('descriptors','profile','signature')}})
    if settings['neural_features_executed']:
        raise ValueError('This validation command requires the explicitly handcrafted run; frozen features require loading their extractor')
    return CrossImageBank(entries,settings['backend']),groups['ids']


def experiment(image,bank,index,input_id,output,label,spot):
    r=detect_adaptive(image)
    # Recompute the modified target features while keeping the reference bank,
    # feature scales, and original group exclusion fixed.
    from cross_image_features import handcrafted_descriptors,structure_profiles
    updated=dict(bank.entries[index])
    updated.update(descriptors=handcrafted_descriptors(r['pack']['cells']),profile=structure_profiles(r['pack']['cells']))
    target_bank=copy.copy(bank);target_bank.entries=list(bank.entries);target_bank.entries[index]=updated
    cross=target_bank.score(index,r['pack'])
    m,review,items,reviews,proposals=fuse_regions(r,cross)
    strict=r['strict_mask']>0
    eligible=(r['evidence']['reference_count']>=5)&r['coverage']
    n=max(1,int(spot.sum()))
    report={'case':label,'is_real_defect_recall':False,
        'A_strict_candidate_region_coverage':float((strict&spot).sum()/n),
        'C_final_candidate_region_coverage':float(((m>0)&spot).sum()/n),
        'C_direct_observation_region_coverage':float(((m>0)&~r['inferred_gap_mask']&spot).sum()/n),
        'C_review_region_coverage':float(((review>0)&spot).sum()/n),
        'C_candidate_or_review_region_coverage':float((((m>0)|(review>0))&spot).sum()/n),
        'union_proposal_region_coverage':float((proposals&spot).sum()/n),
        'reference_eligible_fraction_inside_injection_region':float(eligible[spot].mean()),
        'reference_eligible_fraction_whole_image':float(eligible.sum()/max(1,r['coverage'].sum())),
        'cross_eligible_fraction_inside_region':float(cross['eligible'][spot].mean()),
        'cross_median_score_inside_region':float(np.median(cross['score'][spot])),
        'strict_candidate_count':len(r['strict_detections']),'final_candidate_count':len(items),
        'high_priority_review_count':sum(d['review_priority']=='high' for d in reviews)}
    imwrite(output/f'{input_id}_{label}_input.jpg',image)
    imwrite(output/f'{input_id}_{label}_overlay.jpg',annotated(image,m,items))
    review_image=image.copy();selected=review>0
    review_image[selected]=np.uint8(.5*review_image[selected]+.5*np.array([255,150,35]))
    imwrite(output/f'{input_id}_{label}_review.jpg',review_image)
    return report


def run(args):
    cv2.setNumThreads(1)
    if args.output.exists() and any(args.output.iterdir()):raise ValueError('Use empty output directory')
    args.output.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    bank,ids=load_bank(args.run)
    paths=sorted(args.input.glob('*.jpg'));results=[]
    for i in [0,min(96,len(paths)-1)]:
        path=paths[i];image=cv2.imread(str(path));yy,xx=np.indices(image.shape[:2])
        spot=((xx-round(.46*image.shape[1]))/25)**2+((yy-round(.44*image.shape[0]))/15)**2<=1
        cases=[]
        for alpha in [.25,.65]:
            modified=image.copy();modified[spot]=np.uint8((1-alpha)*modified[spot]+alpha*np.array([205,220,235]))
            item=experiment(modified,bank,ids.index(path.stem),path.stem,args.output,f'alpha_{alpha}',spot)
            item['synthetic_alpha']=alpha;cases.append(item)
            print(f'[validation] {path.name} alpha={alpha}',flush=True)
        results.append({'input':str(path.resolve()),'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'experiments':cases})
    nuisance=nuisance_panel();r=detect_adaptive(nuisance);m,review,items,reviews,_=fuse_regions(r)
    eligible=(r['evidence']['reference_count']>=5)&r['coverage']
    normal={'description':'known_normal_affine_finger_jitter','candidate_pixels':int((m>0).sum()),
        'candidate_count':len(items),'review_pixels':int((review>0).sum()),
        'reference_eligible_fraction':float(eligible.sum()/max(1,r['coverage'].sum())),
        'cross_image_evidence_executed':False,'real_false_positive_rate_measured':False}
    imwrite(args.output/'normal_jitter_input.jpg',nuisance);imwrite(args.output/'normal_jitter_current.jpg',annotated(nuisance,m,items))
    # The known V3 white-patch failure is a diagnostic location, not a label.
    target='IMG_4936_0f51586f_panel_01';x,y,w,h=141,167,42,77
    p=args.run/'metadata'/f'{target}.json'
    report={'labels_used':False,'real_defect_accuracy_measured':False,
        'cross_validation_scope':'modified target descriptors; fixed original reference bank/scales/appearance exclusion groups; full local/reference detector recomputed',
        'experiments':results,'normal_nuisance_experiment':normal,'elapsed_seconds':round(time.monotonic()-start,2)}
    if p.exists():
        r=json.loads(p.read_text())
        def read_mask(folder):return cv2.imread(str(args.run/folder/f'{target}.png'),0)>0
        record={'diagnostic_bbox_xywh':[x,y,w,h],'verified_defect_ground_truth':False,
            'candidate_bbox_pixel_coverage':float(read_mask('masks')[y:y+h,x:x+w].mean()),
            'review_bbox_pixel_coverage':float(read_mask('review_masks')[y:y+h,x:x+w].mean()),
            'reference_eligible_bbox_fraction':float(read_mask('reference_eligible_masks')[y:y+h,x:x+w].mean()),
            'cell_59_accepted_donors':r['registration'][59]['accepted_reference_count']}
        report['previous_white_patch_diagnostic']=record
    write_json(args.output/'validation.json',report);print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('outputs/panels_3x2/panels'))
    p.add_argument('--run',type=Path,default=Path('outputs/defect_detection_v4'))
    p.add_argument('--output',type=Path,default=Path('outputs/defect_validation_v4'))
    run(p.parse_args())
