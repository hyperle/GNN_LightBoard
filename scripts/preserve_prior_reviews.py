#!/usr/bin/env python3
"""Keep prior whole-cell ambiguities visible without reclassifying them as defects."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import cv2
import numpy as np
from surface_core import pack_cells,unpack_cells
from inspect_surfaces import imwrite,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,default=Path('outputs/defect_detection_v4'));args=p.parse_args()
    cv2.setNumThreads(1);root=args.run;settings=json.loads((root/'settings.json').read_text());prior=Path(settings['baseline'])
    for folder in ('prior_whole_cell_masks','all_review_masks','all_review_overlays'):(root/folder).mkdir(exist_ok=True)
    records=[];kept_units=0;kept_photos=0
    for path in sorted((root/'metadata').glob('*.json')):
        current=json.loads(path.read_text());name=current['id'];oldpath=prior/'metadata'/f'{name}.json'
        old=json.loads(oldpath.read_text()) if oldpath.exists() else {}
        units=old.get('whole_cell_reviews',[]);image=cv2.imread(current['input_path'])
        history=np.zeros(image.shape[:2],bool)
        if units:
            pack=pack_cells(image,old['lattice'],settings['config']['width'],settings['config']['height'])
            values=np.zeros(pack['valid'].shape,np.float32)
            for item in units:values[item['cell_index']]=1
            rendered,_=unpack_cells(values,pack);history=rendered>.5
            kept_units+=len(units);kept_photos+=1
        original_review=cv2.imread(str(root/'review_masks'/f'{name}.png'),0)>0
        accepted=cv2.imread(str(root/'masks'/f'{name}.png'),0)>0
        unknown=cv2.imread(str(root/'unassessed_masks'/f'{name}.png'),0)>0
        combined=(original_review|history)&~accepted
        overlay=image.copy();overlay[unknown]=np.uint8(.65*overlay[unknown]+.35*np.array([135,135,135]))
        overlay[combined]=np.uint8(.5*overlay[combined]+.5*np.array([255,150,35]))
        imwrite(root/'prior_whole_cell_masks'/f'{name}.png',np.uint8(history)*255)
        imwrite(root/'all_review_masks'/f'{name}.png',np.uint8(combined)*255)
        imwrite(root/'all_review_overlays'/f'{name}.jpg',overlay)
        records.append({'id':name,'prior_whole_cell_units':units,'prior_pixels':int(history.sum()),
                        'combined_review_pixels':int(combined.sum()),'physical_class_verified':False})
    report={'prior_method':'V3 whole-cell offset ambiguity review, preserved without rerunning or asserting defect truth',
        'preserved_photo_count':kept_photos,'preserved_unit_count':kept_units,'image_count':len(records),
        'reused_prior_judgments_are_new_model_detections':False,'labels_used':False,'records':records}
    write_json(root/'prior_review_preservation.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='records'},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
