#!/usr/bin/env python3
"""Unlabeled sanity experiments on real photos; never estimates real defect accuracy."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from surface_core import analyze_image, candidate_regions


def render_overlay(image, result, destination):
    mask,_=candidate_regions((result['log10_nfa']<=0)&result['coverage'],result['z'],result['fca'],result['lattice'])
    out=image.copy()
    out[mask>0]=np.uint8(.3*out[mask>0]+.7*np.array([0,100,255]))
    cv2.imwrite(str(destination),out)
    return mask


def run(input_dir: Path, output: Path):
    cv2.setNumThreads(1)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use an empty validation output directory')
    output.mkdir(parents=True,exist_ok=True)
    paths=sorted(input_dir.glob('*.jpg'))
    if not paths:
        raise ValueError('No input JPG files')
    paths=[paths[0],paths[min(96,len(paths)-1)]]
    results=[]
    started=time.monotonic()
    for index,path in enumerate(paths):
        base=cv2.imread(str(path))
        original_hash=hashlib.sha256(path.read_bytes()).hexdigest()
        baseline=analyze_image(base,batch_size=204)
        ys,xs=np.indices(base.shape[:2])
        cx,cy=round(base.shape[1]*.46),round(base.shape[0]*.44)
        ellipse=(((xs-cx)/25)**2+((ys-cy)/15)**2<=1)
        cases=[]
        for alpha in (.25,.65):
            injected=base.copy()
            injected[ellipse]=np.uint8((1-alpha)*injected[ellipse]+alpha*np.array([205,220,235]))
            a=analyze_image(injected,batch_size=204)
            label=f'injection_alpha_{alpha}'
            mask=render_overlay(injected,a,output/f'{index}_{label}_overlay.jpg')
            cv2.imwrite(str(output/f'{index}_{label}_input.jpg'),injected)
            cases.append({'case':label,'synthetic_pixels':int(ellipse.sum()),
                          'median_injected_residual_z':float(np.median(a['z'][ellipse])),
                          'baseline_median_z_same_location':float(np.median(baseline['z'][ellipse])),
                          'median_fca_increase':float(np.median(a['fca'][ellipse]-baseline['fca'][ellipse])),
                          'synthetic_mask_covered_fraction':float((mask[ellipse]>0).mean()),
                          'interpretation':'known_synthetic_injection_response_not_real_defect_recall'})
        # This should map evidence back to the same physical pixel grid.
        turned=analyze_image(np.ascontiguousarray(np.rot90(base)),batch_size=204)
        restored=np.rot90(turned['fca'],-1)
        correlation=float(np.corrcoef(baseline['fca'].ravel(),restored.ravel())[0,1])
        cases.append({'case':'quarter_turn_equivariance',
                      'rank_correspondence_map_correlation':correlation,
                      'mean_absolute_fca_difference':float(np.abs(baseline['fca']-restored).mean()),
                      'interpretation':'rotation_and_phase_ambiguity_are_measured_not_assumed_away'})
        exposed=np.uint8(np.clip(base.astype(np.float32)*.85,0,255))
        changed=analyze_image(exposed,batch_size=204)
        cases.append({'case':'global_exposure_0.85',
                      'baseline_candidate_fraction':float((baseline['log10_nfa']<=0).mean()),
                      'changed_candidate_fraction':float((changed['log10_nfa']<=0).mean()),
                      'geometry_reliable':changed['lattice']['reliable'],
                      'interpretation':'sensitivity_check_does_not_imply_all_lighting_should_be_ignored'})
        render_overlay(base,baseline,output/f'{index}_baseline_overlay.jpg')
        results.append({'input':str(path.resolve()),'original_hash':original_hash,
                        'input_unchanged':hashlib.sha256(path.read_bytes()).hexdigest()==original_hash,
                        'experiments':cases})
        print(f'[validation {index+1}/{len(paths)}] {path.name}',flush=True)
    report={'actual_defect_labels_used':False,'actual_defect_accuracy_measured':False,
            'experiments':results,'elapsed_seconds':round(time.monotonic()-started,2)}
    (output/'validation.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path('outputs/panels_3x2/panels'))
    parser.add_argument('--output',type=Path,default=Path('outputs/surface_validation'))
    args=parser.parse_args()
    run(args.input,args.output)
