#!/usr/bin/env python3
"""Audit V4 artifacts and write a region CSV; this does not measure accuracy."""
from __future__ import annotations
import argparse,csv,hashlib,json
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
from PIL import Image


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('outputs/defect_detection_v4'));args=p.parse_args()
    root=args.output;settings=json.loads((root/'settings.json').read_text());summary=json.loads((root/'summary.json').read_text())
    records=[json.loads(p.read_text()) for p in sorted((root/'metadata').glob('*.json'))]
    errors=[];checks=0
    def check(value,message):
        nonlocal checks
        checks+=1
        if not value:errors.append(message)
    check(len(records)==summary['image_count']==settings['image_count'],'Record count mismatch')
    for name,digest in settings['code_sha256'].items():check(sha(Path(__file__).parent/name)==digest,f'Code changed: {name}')
    check(not list(root.rglob('*.html')),'Unexpected HTML')
    sources={};original_count=0
    for p in (Path(settings['input']).parent/'metadata').glob('*.json'):
        r=json.loads(p.read_text())
        if r.get('source_sha256'):
            check(sha(Path(r['source_path']))==r['source_sha256'],f'Original HEIC changed: {p.name}');original_count+=1
        for panel in r.get('panels',[]):sources[Path(panel['file']).stem]=np.array(panel['homography_source_to_output'])
    groups=json.loads((root/'reference_groups.json').read_text());groupmap=dict(zip(groups['ids'],groups['groups']))
    totals=Counter();roundtrips=0;max_error=0.;promoted=0
    for r in records:
        name=r['id'];check(sha(Path(r['input_path']))==r['input_sha256'],f'Input changed: {name}')
        with Image.open(r['input_path']) as image:w,h=image.size
        for folder in ('overlays','adaptive_overlays','review_overlays','comparisons','cross_heatmaps'):
            path=root/folder/f'{name}.jpg';check(path.is_file(),f'Missing {path}')
            if path.exists():
                with Image.open(path) as image:check(image.size==((w*5,h+56) if folder=='comparisons' else (w,h)),f'Wrong size: {path}')
        masks={}
        for folder in ('masks','adaptive_masks','review_masks','proposal_masks','unassessed_masks','reference_eligible_masks','inferred_masks'):
            pixels=cv2.imread(str(root/folder/f'{name}.png'),0);check(pixels is not None and pixels.shape==(h,w),f'Invalid mask: {name}/{folder}')
            masks[folder]=pixels>0
        m=masks['masks'];infer=masks['inferred_masks'];direct=m&~infer;review=masks['review_masks']
        check(not np.any(m&review),f'Accepted/review overlap: {name}')
        check(np.all(~m|masks['proposal_masks']),f'Candidate outside proposals: {name}')
        check(np.all(~review|masks['proposal_masks']),f'Review outside proposals: {name}')
        check(np.all(~infer|m),f'Inference outside accepted: {name}')
        if not settings['neural_features_executed']:
            check(np.array_equal(m,masks['adaptive_masks']),f'Handcrafted features promoted an alarm: {name}')
        with np.load(root/'maps'/f'{name}.npz') as data:
            check(data['reference_count'].dtype==np.float32,f'Exact counts not float32: {name}')
            check(all(np.isfinite(data[k]).all() for k in data.files),f'Nonfinite map: {name}')
            coverage=data['coverage'];eligible=coverage&(data['reference_count']>=settings['config']['minimum_donors'])
            check(np.array_equal(eligible,data['reference_eligible']),f'Exact eligibility mismatch: {name}')
            check(np.array_equal(eligible,masks['reference_eligible_masks']),f'Eligibility mask mismatch: {name}')
            prior_unknown=cv2.imread(str(Path(settings['baseline'])/'unassessed_masks'/f'{name}.png'),0)
            if prior_unknown is not None:
                prior_eligible=coverage & (prior_unknown==0)
                check(np.all(~prior_eligible | eligible),f'Previously eligible pixel lost: {name}')
            check(np.array_equal(coverage&~eligible,masks['unassessed_masks']),f'Unknown mask mismatch: {name}')
            check(np.array_equal(direct,data['observed_evidence']),f'Observed/inferred mismatch: {name}')
            check(np.all(~direct|eligible) or settings['neural_features_executed'],f'Strict alarm lacks references: {name}')
            fraction=float(eligible.sum()/max(1,coverage.sum()))
            check(abs(fraction-r['eligible_fraction_of_coverage'])<1e-10,f'Coverage fraction mismatch: {name}')
            check(not data['cross_eligible'].any() or len(r['cross_image']['reference_image_ids'])>=5,f'Insufficient independent image votes: {name}')
            cross_fraction=float(data['cross_eligible'][coverage].mean())
            check(abs(cross_fraction-r['ablation']['C_cross_eligible_fraction'])<1e-10,f'Cross eligibility mismatch: {name}')
        n,labels,stats,_=cv2.connectedComponentsWithStats(np.uint8(m),8)
        check(n-1==len(r['detections'])==r['defect_count'],f'Candidate components/count mismatch: {name}')
        bybox={tuple(map(int,s[:4])):label for label,s in enumerate(stats[1:],1)}
        for d in r['detections']:
            bbox=tuple(d['box_rectified_xywh']);check(bbox in bybox,f'Box is not actual accepted region: {name}')
            x,y,bw,bh=bbox;region=labels[y:y+bh,x:x+bw]==bybox[bbox]
            obs=region&direct[y:y+bh,x:x+bw]
            check(int(region.sum())==d['area_pixels'],f'Region area mismatch: {name}')
            check(int(obs.sum())==d['observed_area_pixels'],f'Observed region area mismatch: {name}')
            check(d['inferred_pixels_used_for_scoring'] is False,f'Inferred score contamination: {name}')
            check(not d['review_reasons'],f'Review reason on accepted candidate: {name}')
            promoted+=d['decision']=='local_and_cross_image_supported'
        for d in r['detections'][:3]:
            matrix=sources.get(name);polygon=d.get('polygon_oriented_source')
            check(matrix is not None and polygon is not None,f'Missing original coordinates: {name}')
            if matrix is not None and polygon is not None:
                actual=cv2.perspectiveTransform(np.array(polygon,np.float64)[None],matrix)[0]
                x,y,bw,bh=d['box_rectified_xywh'];expected=np.array([[x,y],[x+bw-1,y],[x+bw-1,y+bh-1],[x,y+bh-1]])
                error=float(np.max(np.abs(actual-expected)));max_error=max(max_error,error);roundtrips+=1
                check(error<.001,f'Coordinate roundtrip failed: {name}')
        group_by_cell={i:mode for mode,indices in r['mode_info']['groups'].items() for i in indices}
        for registration in r['registration']:
            i=registration['cell_index'];attempts=registration['attempts'];donors=registration['donors']
            check(len(attempts)<=settings['adaptive_config']['attempt_budget'],f'Search budget exceeded: {name}/{i}')
            check(len(set(d['cell_index'] for d in attempts))==len(attempts),f'Duplicate attempts: {name}/{i}')
            check(len(donors)==registration['accepted_reference_count']<=settings['config']['donors'],f'Donor count mismatch: {name}/{i}')
            check(len(donors)>=registration['initial_accepted_reference_count'],f'Successful fit lost: {name}/{i}')
            check(len(set(d['slot'] for d in donors))==len(donors),f'Duplicate active slot: {name}/{i}')
            for donor in attempts:
                j=donor['cell_index'];check(j!=i and group_by_cell.get(i)==group_by_cell.get(j),f'Self/foreign mode reference: {name}/{i}/{j}')
        refs=r['cross_image']['reference_image_ids']
        check(name not in refs,f'Cross-image self reference: {name}')
        check(all(groupmap[j]!=groupmap[name] for j in refs),f'Cross-image group leakage: {name}')
        check(len(set(groupmap[j] for j in refs))==len(refs),f'Duplicate group votes: {name}')
        check(r['cross_image']['physical_component_identity_verified'] is False,f'Unverified physical identity claimed: {name}')
        for key,expected in [('candidate_pixels',int(m.sum())),('observed_candidate_pixels',int(direct.sum())),('inferred_gap_pixels',int(infer.sum())),('unassessed_pixels',int(masks['unassessed_masks'].sum()))]:
            check(r[key]==expected,f'Pixel count mismatch {key}: {name}');totals[key]+=expected
        totals['candidate_count']+=r['defect_count'];totals['high_priority_review_count']+=r['high_priority_review_count']
    if (root/'prior_review_preservation.json').exists():
        preservation=json.loads((root/'prior_review_preservation.json').read_text())
        check(len(preservation['records'])==len(records),'Historical review record count mismatch')
        check(sum(len(r['prior_whole_cell_units']) for r in preservation['records'])==preservation['preserved_unit_count'],'Historical unit count mismatch')
        for r in records:
            name=r['id']
            history=cv2.imread(str(root/'prior_whole_cell_masks'/f'{name}.png'),0)>0
            current=cv2.imread(str(root/'review_masks'/f'{name}.png'),0)>0
            accepted=cv2.imread(str(root/'masks'/f'{name}.png'),0)>0
            combined=cv2.imread(str(root/'all_review_masks'/f'{name}.png'),0)>0
            check(np.array_equal(combined,(history|current)&~accepted),f'Historical review union mismatch: {name}')
    check(totals['candidate_count']==summary['candidate_count'],'Total count mismatch')
    check(totals['high_priority_review_count']==summary['high_priority_review_count'],'Priority count mismatch')
    check(abs(float(np.mean([r['eligible_fraction_of_coverage'] for r in records]))-summary['mean_reference_eligible_fraction'])<1e-10,'Coverage summary mismatch')
    with (root/'ablation.csv').open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
    check(len(rows)==len(records),'Ablation row count mismatch')
    fields=['image','id','appearance_hypothesis','decision','x','y','width','height','observed_area_pixels','inferred_gap_pixels',
        'local_score_trimmed_mean','local_conditional_stability','reference_eligible_fraction','cross_eligible_fraction','cross_score_trimmed_mean','ranking_score']
    with (root/'detections.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for r in records:
            for d in r['detections']:
                x,y,w,h=d['box_rectified_xywh'];row={'image':r['id'],'x':x,'y':y,'width':w,'height':h}
                row.update({key:d[key] for key in fields if key in d});writer.writerow(row)
    report={'passed':not errors,'checks':checks,'errors':errors,'image_count':len(records),
        'original_photo_hashes_checked':original_count,'source_coordinate_regions_checked':roundtrips,
        'maximum_source_coordinate_roundtrip_error':max_error,**dict(totals),
        'neural_features_executed':settings['neural_features_executed'],
        'new_alarms_from_cross_branch':promoted,'html_files_found':len(list(root.rglob('*.html'))),
        'real_defect_accuracy_measured':False}
    (root/'artifact_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
