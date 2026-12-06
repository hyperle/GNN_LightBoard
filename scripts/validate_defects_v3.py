#!/usr/bin/env python3
"""Controlled V3 validation, including eligibility; no true defect accuracy claim."""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
import cv2
import numpy as np
from defect_consensus import detect_consensus,describe_consensus
from detect_defects import annotated
from inspect_surfaces import imwrite,write_json
from validate_defects import nuisance_panel


def run(args):
    cv2.setNumThreads(1)
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Output must be empty')
    args.output.mkdir(parents=True,exist_ok=True)
    paths=sorted(args.input.glob('*.jpg'))
    if not paths:
        raise ValueError('No photos')
    results=[];start=time.monotonic()
    for index in [0,min(96,len(paths)-1)]:
        path=paths[index];image=cv2.imread(str(path));digest=hashlib.sha256(path.read_bytes()).hexdigest()
        yy,xx=np.indices(image.shape[:2]);spot=(((xx-round(.46*image.shape[1]))/25)**2+((yy-round(.44*image.shape[0]))/15)**2<=1)
        cases=[]
        for alpha in [0.,.25,.65]:
            modified=image.copy();modified[spot]=np.uint8((1-alpha)*modified[spot]+alpha*np.array([205,220,235]))
            r=detect_consensus(modified);mask,review,detections,reviews=describe_consensus(r)
            eligible=(r['evidence']['reference_count']>=5)&r['coverage']
            covered=(mask>0)&spot
            review_spot=(review>0)&spot
            cases.append({'synthetic_alpha':alpha,'synthetic_region_mask_coverage':float(covered.sum()/spot.sum()),
                'direct_observed_region_coverage':float((covered&~r['inferred_gap_mask']).sum()/spot.sum()),
                'review_region_coverage':float(review_spot.sum()/spot.sum()),
                'eligible_fraction_inside_injection_region':float(eligible[spot].mean()),
                'mean_eligible_fraction_whole_image':float(eligible.sum()/max(1,r['coverage'].sum())),
                'local_candidate_count':len(detections),'is_real_defect_recall':False,
                'median_joint_score_in_injected_region':float(np.median(r['evidence']['pixel'][spot]))})
            imwrite(args.output/f'{path.stem}_alpha_{alpha}_input.jpg',modified)
            imwrite(args.output/f'{path.stem}_alpha_{alpha}_overlay.jpg',annotated(modified,mask,detections))
            print(f'[validation] {path.name} alpha={alpha}',flush=True)
        results.append({'input':str(path.resolve()),'input_sha256':digest,
            'unchanged':hashlib.sha256(path.read_bytes()).hexdigest()==digest,'experiments':cases})
    synthetic=nuisance_panel();r=detect_consensus(synthetic);mask,review,detections,_=describe_consensus(r)
    eligible=(r['evidence']['reference_count']>=5)&r['coverage']
    nuisance={'description':'known_normal_affine_finger_jitter','reported_false_candidate_pixels':int((mask>0).sum()),
        'candidate_count':len(detections),'eligible_fraction':float(eligible.sum()/max(1,r['coverage'].sum())),
        'zero_candidates_are_not_success_if_eligibility_collapses':True,'real_false_positive_rate_measured':False}
    imwrite(args.output/'normal_jitter_input.jpg',synthetic)
    imwrite(args.output/'normal_jitter_current.jpg',annotated(synthetic,mask,detections))
    report={'real_defect_labels_used':False,'real_defect_accuracy_measured':False,
        'experiments':results,'normal_nuisance_experiment':nuisance,'elapsed_seconds':round(time.monotonic()-start,2)}
    previous=Path('outputs/defect_validation_v2/validation.json')
    if previous.exists():
        report['previous_v2_report']=str(previous.resolve())
    write_json(args.output/'validation.json',report)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('outputs/panels_3x2/panels'))
    p.add_argument('--output',type=Path,default=Path('outputs/defect_validation_v3'))
    run(p.parse_args())
