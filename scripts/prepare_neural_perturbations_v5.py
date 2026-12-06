#!/usr/bin/env python3
"""Measure real frozen-DINO feature changes under deterministic nuisances.

This is unlabeled within-image sensitivity measurement, not normal-set training
or a ground-truth accuracy evaluation. Each image is independently resumable.
"""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import cv2
import numpy as np
from cross_image_features import FrozenDino
from surface_core import pack_cells

VARIANTS = ('exposure_098', 'exposure_102_scale098_subpixel_roundtrip')


def perturb_cells(cells, variant):
    if variant not in VARIANTS:
        raise ValueError(f'Unknown perturbation: {variant}')
    out=[]
    for cell in cells:
        gain=.98 if variant==VARIANTS[0] else 1.02
        changed=np.uint8(np.clip(cell.astype(np.float32)*gain,0,255))
        if variant==VARIANTS[1]:
            h,w=changed.shape[:2]
            changed=cv2.resize(cv2.resize(changed,(round(w*.98),round(h*.98))), (w,h))
            for dx,dy in ((.35,-.25),(-.35,.25)):
                changed=cv2.warpAffine(changed,np.float32([[1,0,dx],[0,1,dy]]),(w,h),
                                       borderMode=cv2.BORDER_REFLECT_101)
        out.append(changed)
    return np.asarray(out)


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    settings=json.loads((args.pilot/'settings.json').read_text())
    groups=json.loads((args.pilot/'reference_groups.json').read_text())
    model=FrozenDino(args.repo,args.weights,threads=args.threads)
    if model.weight_sha256!=settings['dino_weights_sha256']:
        raise ValueError('Perturbations must use original pilot checkpoint')
    manifest={'variants':list(VARIANTS),'weights_sha256':model.weight_sha256,
              'pilot_feature_cache_sha256':digest(args.pilot/'feature_cache.npz'),
              'extractor_source_sha256':digest(Path(__file__).with_name('cross_image_features.py')),
              'perturbation_source_sha256':digest(Path(__file__)),
              'neural_features_executed':True,'labels_used':False,'images':[]}
    started=time.monotonic()
    with np.load(args.pilot/'feature_cache.npz') as original:
        for i,name in enumerate(groups['ids']):
            record=json.loads((args.pilot/'metadata'/f'{name}.json').read_text())
            path=Path(record['input_path']);input_hash=digest(path)
            if input_hash!=record['input_sha256']:raise ValueError(f'Input changed: {name}')
            target=args.output/f'{name}.npz';meta=args.output/f'{name}.json'
            expected={'input_sha256':input_hash,'variants':list(VARIANTS),
                      'weights_sha256':model.weight_sha256,
                      'extractor_source_sha256':manifest['extractor_source_sha256'],
                      'perturbation_source_sha256':manifest['perturbation_source_sha256'],
                      'pilot_feature_cache_sha256':manifest['pilot_feature_cache_sha256']}
            if target.exists() and meta.exists():
                previous=json.loads(meta.read_text())
                if any(previous.get(k)!=v for k,v in expected.items()):
                    raise ValueError(f'Refusing stale perturbation cache: {name}')
                if previous['cache_sha256']!=digest(target):raise ValueError('Perturbation cache changed')
                with np.load(target) as data:
                    if any(data[v].shape!=original[f'{i}_descriptors'].shape for v in VARIANTS):
                        raise ValueError('Perturbation cache has invalid shape')
                manifest['images'].append({'id':name,**previous})
                print(f'[cached {i+1}/{len(groups["ids"])}] {name}',flush=True)
                continue
            image=cv2.imread(str(path))
            if image is None:raise ValueError(str(path))
            pack=pack_cells(image,record['lattice'],192,72)
            features={}
            for variant in VARIANTS:
                features[variant]=model.describe(perturb_cells(pack['cells'],variant)).astype(np.float32)
                if features[variant].shape!=original[f'{i}_descriptors'].shape or not np.isfinite(features[variant]).all():
                    raise ValueError('Invalid actual perturbed features')
                print(f'[features {i+1}/{len(groups["ids"])} {variant}] elapsed={time.monotonic()-started:.1f}s',flush=True)
            np.savez_compressed(target,**features)
            expected.update(cache_sha256=digest(target),neural_features_executed=True)
            meta.write_text(json.dumps(expected,indent=2))
            manifest['images'].append({'id':name,**expected})
            (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    manifest['elapsed_seconds']=round(time.monotonic()-started,3)
    manifest['complete']=len(manifest['images'])==len(groups['ids'])
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({k:v for k,v in manifest.items() if k!='images'},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',type=Path,default=Path('outputs/dinov2_pilot'))
    p.add_argument('--output',type=Path,default=Path('outputs/dinov2_perturbations_v5'))
    p.add_argument('--repo',type=Path,default=Path('dinov2_assets/dinov2'))
    p.add_argument('--weights',type=Path,default=Path('dinov2_assets/dinov2_vits14_pretrain.pth'))
    p.add_argument('--threads',type=int,default=2)
    run(p.parse_args())
