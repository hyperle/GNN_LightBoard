#!/usr/bin/env python3
"""Independent raster/metadata/source-coordinate audit of the V5 pilot."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image


def load(path):return json.loads(path.read_text())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def mask(path):
    image=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    if image is None:raise ValueError(f'Cannot decode {path}')
    if not np.isin(image,[0,255]).all():raise ValueError(f'Non-binary tier mask: {path}')
    return image>0


def audit(args):
    run=args.run;settings=load(run/'settings.json');summary=load(run/'summary.json')
    pilot=Path(settings['original_pilot']);groups=load(pilot/'reference_groups.json')
    checks=0;maximum_error=0.;coordinate_checks=0
    if summary['image_count']!=len(groups['ids']):raise ValueError('Incomplete run')
    for name,value in {**settings['historical_code_sha256'],**settings['new_code_sha256']}.items():
        assert digest(Path(__file__).with_name(name))==value,(name,'source changed')
        checks+=1
    sources={}
    first=load(pilot/'metadata'/f'{groups["ids"][0]}.json')
    for path in (Path(first['input_path']).parent.parent/'metadata').glob('*.json'):
        record=load(path)
        for panel in record.get('panels',[]):sources[Path(panel['file']).name]=panel
    totals={k:0 for k in ['prior_alarm_pixels','prior_alarm_pixels_supported','prior_alarm_pixels_review',
                           'prior_alarm_pixels_insufficient','supported_candidate_count','review_component_count',
                           'insufficient_component_count','supported_pixels']}
    for name in groups['ids']:
        record=load(run/'metadata'/f'{name}.json');prior=load(pilot/'metadata'/f'{name}.json')
        assert digest(Path(record['input_path']))==record['input_sha256']==prior['input_sha256']
        checks+=1
        tiers={tier:mask(run/f'{tier}_masks'/f'{name}.png') for tier in ['supported','review','insufficient']}
        old=mask(pilot/'adaptive_masks'/f'{name}.png');prior_review=mask(pilot/'review_masks'/f'{name}.png')
        union=sum(m.astype(np.uint8) for m in tiers.values())
        assert union.shape==old.shape and union.max()<=1
        assert np.all(union[old]==1) and np.all(union[prior_review]==1)
        checks+=3
        for tier,m in tiers.items():
            count,_,stats,_=cv2.connectedComponentsWithStats(np.uint8(m),8)
            boxes=sorted(stats[1:,:4].tolist());areas=sorted(stats[1:,4].tolist())
            items=record['detections'][tier]
            assert len(items)==count-1
            assert boxes==sorted(item['box_rectified_xywh'] for item in items)
            assert areas==sorted(item['area_pixels'] for item in items)
            checks+=3
            panel=sources.get(Path(record['input_path']).name)
            if panel and items:
                matrix=np.asarray(panel['homography_source_to_output'],np.float64)
                for i in sorted(set([0,len(items)//2,len(items)-1])):
                    d=items[i];x,y,w,h=d['box_rectified_xywh']
                    expected=np.asarray([[x,y],[x+w-1,y],[x+w-1,y+h-1],[x,y+h-1]],np.float32)
                    actual=cv2.perspectiveTransform(np.asarray(d['polygon_oriented_source'],np.float32)[None],matrix)[0]
                    error=float(np.max(np.abs(actual-expected)));maximum_error=max(maximum_error,error)
                    assert error<.01,(name,tier,error)
                    coordinate_checks+=1
        assert record['supported_pixels']==int(tiers['supported'].sum())
        assert record['prior_alarm_pixels']==int(old.sum())
        for tier in tiers:
            assert record[f'prior_alarm_pixels_{tier}']==int((old&tiers[tier]).sum())
        assert record['prior_alarm_pixels_lost']==record['prior_review_pixels_lost']==0
        checks+=6
        with np.load(run/'maps'/f'{name}.npz') as maps:
            for key in maps.files:
                assert np.isfinite(maps[key]).all(),(name,key)
                checks+=1
            assert maps['probe_scores'].shape==(2,*old.shape)
            assert maps['eligible'].dtype==np.bool_
            assert np.array_equal(maps['eligible'],np.load(pilot/'maps'/f'{name}.npz')['cross_eligible'])
            assert (maps['quality_reliability']>=0).all() and (maps['quality_reliability']<=1).all()
            checks+=4
        for folder in ['comparisons','score_comparisons','quality_maps','overlays']:
            with Image.open(run/folder/f'{name}.jpg') as im:im.verify()
            checks+=1
        for key in totals:totals[key]+=record[key]
    for key,value in totals.items():assert summary[key]==value;checks+=1
    assert totals['prior_alarm_pixels']==sum(totals[f'prior_alarm_pixels_{tier}'] for tier in tiers)
    assert not list(run.rglob('*.html'));checks+=2
    report={'passed':True,'image_count':len(groups['ids']),'consistency_checks':checks,
            'source_coordinate_checks':coordinate_checks,'maximum_source_roundtrip_error_pixels':maximum_error,
            'all_prior_alarm_and_review_pixels_retained':True,'tier_masks_disjoint':True,
            'all_component_boxes_and_areas_match_masks':True,'historical_source_hashes_unchanged':True,
            'all_inputs_unchanged':True,'real_perturbation_manifest_complete':load(Path(settings['perturbations'])/'manifest.json')['complete'],
            'real_defect_accuracy_measured':False,'html_generated':False}
    (run/'artifact_audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=Path('outputs/defect_detection_v5'))
    audit(p.parse_args())
