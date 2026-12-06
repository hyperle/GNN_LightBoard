#!/usr/bin/env python3
"""Synthetic injection and nuisance checks without real defect labels."""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
import cv2
import numpy as np
from defect_core import detect_defects,describe_defects
from detect_defects import annotated
from surface_core import analyze_image,candidate_regions
from inspect_surfaces import write_json,imwrite


def nuisance_panel():
    rng=np.random.default_rng(31)
    tile=np.full((64,128,3),(140,98,60),np.uint8)
    noise=rng.normal(0,1,tile.shape[:2])
    tile=np.uint8(np.clip(tile.astype(float)+noise[...,None],0,255))
    for x in range(12,128,16):
        cv2.line(tile,(x,0),(x,63),(205,200,195),1)
    tiles=[]
    for row in range(10):
        columns=[]
        for col in range(6):
            transform=np.float32([[1,float(rng.uniform(-.018,.018)),float(rng.uniform(-.9,.9))],
                                  [0,1,0]])
            cell=cv2.warpAffine(tile,transform,(128,64),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
            cell[:2]=(245,245,245);cell[:,:2]=(245,245,245)
            columns.append(cell)
        tiles.append(np.concatenate(columns,axis=1))
    return np.concatenate(tiles,axis=0)


def run(args):
    cv2.setNumThreads(1)
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Output must be empty')
    args.output.mkdir(parents=True,exist_ok=True)
    paths=sorted(args.input.glob('*.jpg'))
    if not paths:
        raise ValueError('No photos')
    results=[];started=time.monotonic()
    old_report_path=Path('outputs/surface_validation/validation.json')
    old_report=json.loads(old_report_path.read_text()) if old_report_path.exists() else None
    for index in [0,min(96,len(paths)-1)]:
        path=paths[index];image=cv2.imread(str(path))
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        yy,xx=np.indices(image.shape[:2]);cx,cy=round(image.shape[1]*.46),round(image.shape[0]*.44)
        spot=(((xx-cx)/25)**2+((yy-cy)/15)**2<=1)
        cases=[]
        for alpha in [0.,.25,.65]:
            modified=image.copy()
            modified[spot]=np.uint8((1-alpha)*modified[spot]+alpha*np.array([205,220,235]))
            r=detect_defects(modified)
            mask,_,detections,_=describe_defects(r)
            cases.append({'synthetic_alpha':alpha,
                'synthetic_region_mask_coverage':float((mask[spot]>0).mean()),
                'direct_observed_region_coverage':float(((mask>0)&~r['inferred_gap_mask'])[spot].mean()),
                'median_joint_score_in_region':float(np.median(r['evidence']['pixel'][spot])),
                'local_hypothesis_count':len(detections),
                'is_real_defect_recall':False})
            imwrite(args.output/f'{path.stem}_alpha_{alpha}_input.jpg',modified)
            imwrite(args.output/f'{path.stem}_alpha_{alpha}_overlay.jpg',annotated(modified,mask,detections))
            if alpha==0:
                baseline=r;baseline_mask=mask
        rotated=detect_defects(np.ascontiguousarray(np.rot90(image)))
        rot_mask,_,_,_=describe_defects(rotated)
        cases.append({'experiment':'quarter_turn_equivariance',
            'mean_absolute_joint_score_difference':float(np.abs(baseline['evidence']['pixel']-np.rot90(rotated['evidence']['pixel'],-1)).mean()),
            'mask_pixels_disagree':int(np.count_nonzero((baseline_mask>0)!=(np.rot90(rot_mask,-1)>0)))})
        results.append({'input':str(path.resolve()),'input_sha256':sha,
            'unchanged':hashlib.sha256(path.read_bytes()).hexdigest()==sha,'experiments':cases})
        print(f'[validation] {path.name}',flush=True)
    synthetic=nuisance_panel()
    previous=analyze_image(synthetic,batch_size=204)
    oldmask,_=candidate_regions(previous['log10_nfa']<=0,previous['z'],previous['fca'],previous['lattice'])
    current=detect_defects(synthetic)
    newmask,_,det,_=describe_defects(current)
    nuisance={'description':'known_synthetic_normal_repetition_with_small_affine_finger_jitter',
        'previous_false_candidate_pixels':int((oldmask>0).sum()),
        'current_false_candidate_pixels':int((newmask>0).sum()),
        'current_false_hypotheses':len(det),
        'is_real_world_false_positive_measurement':False}
    imwrite(args.output/'known_normal_jitter_input.jpg',synthetic)
    imwrite(args.output/'known_normal_jitter_current.jpg',annotated(synthetic,newmask,det))
    previous_overlay=synthetic.copy();previous_overlay[oldmask>0]=np.uint8(.3*previous_overlay[oldmask>0]+.7*np.array([0,100,255]))
    imwrite(args.output/'known_normal_jitter_previous.jpg',previous_overlay)
    report={'real_defect_labels_used':False,'real_defect_accuracy_measured':False,
        'experiments':results,'normal_nuisance_experiment':nuisance,
        'previous_synthetic_report_available':old_report is not None,
        'previous_synthetic_report_path':str(old_report_path.resolve()) if old_report else None,
        'elapsed_seconds':round(time.monotonic()-started,2)}
    write_json(args.output/'validation.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path('outputs/panels_3x2/panels'))
    parser.add_argument('--output',type=Path,default=Path('outputs/defect_validation_v2'))
    run(parser.parse_args())
