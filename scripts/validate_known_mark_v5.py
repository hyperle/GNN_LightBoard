#!/usr/bin/env python3
"""Recheck the previously documented white-mark example without training on it.

One diagnostic image is appended only as a query. Its references are selected
from the unchanged 12-image pilot pool; this is not a 13-image accuracy test.
"""
from __future__ import annotations
import hashlib,json,time
from pathlib import Path
import cv2,numpy as np
from cross_image_features import FrozenDino,build_entry
from defect_adaptive import detect_adaptive
from defect_neural_v5 import NeuralCrossBank,quality_assessment,review_decisions
from prepare_neural_perturbations_v5 import VARIANTS,perturb_cells
from surface_core import pack_cells
from detect_defects_v5 import table_image,color_tiers,imwrite


def main():
    cv2.setNumThreads(1);started=time.monotonic()
    pilot=Path('outputs/dinov2_pilot');probes_dir=Path('outputs/dinov2_perturbations_v5')
    output=Path('outputs/defect_validation_v5_known_mark');output.mkdir(exist_ok=True)
    target='IMG_4936_0f51586f_panel_01';path=Path('outputs/panels_3x2/panels')/(target+'.jpg')
    prior_dir=Path('outputs/defect_detection_v4')
    old=json.loads((prior_dir/'metadata'/f'{target}.json').read_text())
    image=cv2.imread(str(path))
    if image is None:raise ValueError(str(path))
    if hashlib.sha256(path.read_bytes()).hexdigest()!=old['input_sha256']:raise ValueError('Input changed')
    model=FrozenDino(Path('dinov2_assets/dinov2'),Path('dinov2_assets/dinov2_vits14_pretrain.pth'),threads=2)
    if model.weight_sha256!=json.loads((pilot/'settings.json').read_text())['dino_weights_sha256']:
        raise ValueError('Different pretrained checkpoint')
    ids=json.loads((pilot/'reference_groups.json').read_text())['ids']
    entries=[];perturbations=[]
    with np.load(pilot/'feature_cache.npz') as cache:
        for i,name in enumerate(ids):
            entries.append({'id':name,**{k:cache[f'{i}_{k}'].copy() for k in ['descriptors','profile','signature']}})
            with np.load(probes_dir/f'{name}.npz') as data:perturbations.append([data[v].copy() for v in VARIANTS])
    entry=build_entry(path,old['lattice'],model);entries.append(entry)
    print(f'[known mark] original features extracted {time.monotonic()-started:.1f}s',flush=True)
    pack=pack_cells(image,old['lattice'],192,72)
    features=[]
    for variant in VARIANTS:
        features.append(model.describe(perturb_cells(pack['cells'],variant)))
        print(f'[known mark] {variant} extracted {time.monotonic()-started:.1f}s',flush=True)
    perturbations.append(features)
    np.savez_compressed(output/'actual_features.npz',original=entry['descriptors'],**dict(zip(VARIANTS,features)))
    bank=NeuralCrossBank(entries,perturbations)
    result=detect_adaptive(image);quality=quality_assessment(image,result['pack'])
    cross=bank.score(len(entries)-1,result['pack'],quality)
    assert target not in cross['reference_image_ids']
    old_mask=cv2.imread(str(prior_dir/'masks'/f'{target}.png'),cv2.IMREAD_GRAYSCALE)
    prior_review=cv2.imread(str(prior_dir/'all_review_masks'/f'{target}.png'),cv2.IMREAD_GRAYSCALE)
    if prior_review is None:raise ValueError('Historical whole-cell review mask missing')
    if not np.array_equal(result['strict_mask'],old_mask):raise ValueError('Historical strict mask changed')
    masks,decisions,_=review_decisions(result,cross,quality,prior_review)
    union=sum((m>0).astype(np.uint8) for m in masks.values())
    assert union.max()<=1 and np.all(union[old_mask>0]==1) and np.all(union[prior_review>0]==1)
    x,y,w,h=141,167,42,77;roi=np.s_[y:y+h,x:x+w]
    imwrite(output/'overlay.jpg',color_tiers(image,masks))
    for tier,mask in masks.items():imwrite(output/f'{tier}_mask.png',mask)
    old_overlay=cv2.imread(str(prior_dir/'overlays'/f'{target}.jpg'))
    table_image(output/'known_mark_comparison.jpg',[
        ('ORIGINAL WHITE-MARK EXAMPLE',image[roi]),
        ('PRIOR V4',old_overlay[roi]),
        ('V5: CANDIDATE / REVIEW / UNKNOWN',color_tiers(image,masks)[roi])],
        'Previously documented box, not a pixel-accurate defect label; blue=review; gray=insufficient')
    report={'input_id':target,'input_sha256':old['input_sha256'],'weights_sha256':model.weight_sha256,
            'neural_features_executed':True,'actual_perturbation_features_executed':True,
            'diagnostic_roi_xywh':[x,y,w,h],'roi_is_pixel_ground_truth':False,
            'labels_used_for_training_or_threshold_selection':False,
            'reference_image_ids':cross['reference_image_ids'],
            'reference_scope':'query-only diagnostic using unchanged 12-image pilot reference pool; self/duplicate excluded',
            'roi_prior_alarm_pixels':int((old_mask[roi]>0).sum()),
            'roi_prior_review_pixels':int((prior_review[roi]>0).sum()),
            **{f'roi_{tier}_pixels':int((mask[roi]>0).sum()) for tier,mask in masks.items()},
            'all_prior_alarm_pixels_retained':True,'all_prior_whole_cell_review_pixels_retained':True,
            'roi_quality_mean':float(quality['maps']['reliability'][roi].mean()),
            'roi_neural_eligible_fraction':float(cross['eligible'][roi].mean()),
            'roi_neural_score_max':float(cross['score'][roi].max()),
            'physical_defect_class_verified':False,'real_defect_accuracy_measured':False,
            'component_decisions':decisions,'elapsed_seconds':round(time.monotonic()-started,3)}
    (output/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='component_decisions'},indent=2),flush=True)


if __name__=='__main__':main()
