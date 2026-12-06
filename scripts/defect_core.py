"""Unlabeled surface-defect proposals with bounded registration and nuisance explanations.

No defect-class training data, reference clean image or learned weights are used.
The output types are visual hypotheses, not verified physical failure diagnoses.
"""
from __future__ import annotations

import math
import cv2
import numpy as np
from scipy import ndimage

from surface_core import loo_median, pack_cells, recover_lattice, unpack_cells

VERSION = '0.2.0'


def align_cell_references(pack: dict, donor_count: int = 3) -> tuple[np.ndarray, list[dict]]:
    """Register and select an actual structural donor before comparison.

    A pointwise median of unaligned fingers erases the fingers themselves. Donor
    selection uses robust column/row profiles, so localized stains do not choose
    their own reference. No target cell is allowed to reference itself.
    """
    cells=pack['cells']
    n,h,w,_=cells.shape
    grays=np.asarray([cv2.cvtColor(cell,cv2.COLOR_BGR2GRAY) for cell in cells],np.float32)/255
    columns=np.median(grays[:,5:-5],axis=1)
    rows=np.median(grays[:,:,5:-5],axis=2)
    columns-=np.median(columns,axis=1,keepdims=True)
    rows-=np.median(rows,axis=1,keepdims=True)
    profiles=np.concatenate([columns,rows],axis=1)
    profiles/=np.maximum(np.linalg.norm(profiles,axis=1,keepdims=True),.01)
    distance=((profiles[:,None]-profiles[None])**2).sum(axis=-1)
    np.fill_diagonal(distance,np.inf)
    donor_indices=np.argsort(distance,axis=1)[:,:min(donor_count,n-1)]
    predicted=np.empty(cells.shape,np.float32)
    diagnostics=[]
    eye=np.eye(2,3,dtype=np.float32)
    corners=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    for index in range(n):
        observed=cells[index].astype(np.float32)/255
        observed_gray=grays[index]
        a=observed_gray-cv2.GaussianBlur(observed_gray,(0,0),3)
        mask=np.uint8(pack['valid'][index])*255
        registered=[]
        donors=[]
        for donor in donor_indices[index]:
            reference=cells[donor].astype(np.float32)/255
            reference_gray=grays[donor]
            b=reference_gray-cv2.GaussianBlur(reference_gray,(0,0),3)
            transform=eye.copy()
            accepted=False
            reason='no_converged_small_affine_fit'
            correlation=None
            try:
                correlation,transform=cv2.findTransformECC(a,b,transform,cv2.MOTION_AFFINE,
                    (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,25,3e-4),mask,3)
                displacement=np.linalg.norm(cv2.transform(corners[None],transform)[0]-corners,axis=1)
                if (np.max(np.abs(transform[:,:2]-np.eye(2)))<.045 and
                    displacement.max()<4.0 and correlation>.4):
                    warped=cv2.warpAffine(reference,transform,(w,h),
                        flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT_101)
                    gx=cv2.Sobel(reference_gray,cv2.CV_32F,1,0,ksize=3)
                    gy=cv2.Sobel(reference_gray,cv2.CV_32F,0,1,ksize=3)
                    supported=(np.hypot(gx,gy)>.04)&(mask>0)
                    before=np.abs(observed-reference).mean(axis=2)
                    after=np.abs(observed-warped).mean(axis=2)
                    if supported.sum()>30 and np.median(after[supported])<=np.median(before[supported])*1.02:
                        reference=warped
                        accepted=True;reason=None
                    else:
                        reason='registration_did_not_improve_structure'
                else:
                    reason='large_or_weak_affine_fit'
            except cv2.error:
                pass
            if not accepted:
                transform=eye.copy()
            registered.append(reference)
            donors.append({'index':int(donor),'accepted':accepted,'reason':reason,
                'correlation':float(correlation) if correlation is not None and math.isfinite(correlation) else None,
                'reference_sampling_transform':transform.tolist()})
        usable=[j for j,d in enumerate(donors) if d['accepted']]
        best=max(usable,key=lambda j:donors[j]['correlation']) if usable else 0
        predicted[index]=registered[best]*255
        diagnostics.append({'accepted':bool(usable),'chosen_donor':int(donor_indices[index,best]),'donors':donors})
    return predicted,diagnostics


def nuisance_tolerant_residual(features: np.ndarray, references: np.ndarray, valid: np.ndarray,
                               radius: int = 1) -> tuple[np.ndarray,np.ndarray,np.ndarray]:
    """Retain the nearest actual Lab vector, rather than mixing channel envelopes.

    A one-pixel reference neighborhood accounts for bounded phase uncertainty.
    Offset removal is a robust constant per cell; offsets are retained separately
    as whole-cell appearance evidence rather than discarded.
    """
    n,h,w,c=features.shape
    delta=features-references
    offsets=np.empty((n,c),np.float32)
    for i in range(n):
        offsets[i]=np.median(delta[i][valid[i].astype(bool)],axis=0)
    silicon_weight=np.clip((.78-references[...,0])/.25,0,1)
    centered=features-offsets[:,None,None,:]*silicon_weight[...,None]
    padded=np.pad(references,((0,0),(radius,radius),(radius,radius),(0,0)),mode='reflect')
    best=np.full((n,h,w),np.inf,np.float32)
    residual=np.zeros_like(features)
    for dy in range(2*radius+1):
        for dx in range(2*radius+1):
            candidate=centered-padded[:,dy:dy+h,dx:dx+w]
            distance=np.sum(candidate*candidate,axis=-1)
            better=distance<best
            residual[better]=candidate[better]
            best=np.minimum(best,distance)
    residual[~valid.astype(bool)]=0
    return residual,offsets,delta


def standardized_evidence(residual: np.ndarray, valid: np.ndarray) -> dict:
    """Estimate phase-conditioned dispersion and coherent multiscale evidence."""
    center=np.median(residual,axis=0)
    scale=np.maximum(1.4826*np.median(np.abs(residual-center),axis=0),2.5/255)
    whitened=(residual-center)/scale
    whitened[~valid.astype(bool)]=0
    magnitude=np.max(np.abs(whitened),axis=-1)
    coherent=np.zeros_like(magnitude)
    for sigma in (1.,2.5):
        smooth=ndimage.gaussian_filter(whitened,(0,sigma,sigma,0))
        mass=ndimage.gaussian_filter(valid[...,None].astype(np.float32),(0,sigma,sigma,0))
        smooth/=np.maximum(mass,.1)
        coherent=np.maximum(coherent,np.max(np.abs(smooth),axis=-1))
    return {'pixel':magnitude,'coherent':coherent,
            'absolute_difference':np.sqrt(np.mean(residual**2,axis=-1)),
            'signed_luminance':residual[...,0],
            'chroma_difference':np.linalg.norm(residual[...,1:],axis=-1)}


def hysteresis_regions(pixel, coherent, absolute, valid, seed=4.5, grow=2.2,
                       minimum_area=12) -> np.ndarray:
    """Grow coherent seeded regions. Nothing is forced to be positive per image."""
    strong=(pixel>=seed)&(coherent>=2.5)&(absolute>=.018)&valid
    weak=(pixel>=grow)&(absolute>=.012)&valid
    # Mild closing joins evidence fragmented by a normal finger, without erasing
    # a thin dark line by morphological opening.
    weak=cv2.morphologyEx(weak.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))>0
    weak &= valid
    count,labels,stats,_=cv2.connectedComponentsWithStats(np.uint8(weak),8)
    selected=np.zeros_like(weak)
    seeds=set(np.unique(labels[strong]))-{0}
    for label in seeds:
        if stats[label,cv2.CC_STAT_AREA]>=minimum_area:
            selected[labels==label]=True
    return selected



def repeated_line_explanation(features: np.ndarray, references: np.ndarray,
                              residual: np.ndarray) -> np.ndarray:
    """Explain a response only when an observed long bright line has a reference.

    This is not a permanent grid mask: interrupted/occluded lines lack support,
    and unusually dark material remains on a separate unexplained branch.
    """
    explanations=[]
    for observed,reference,difference in zip(features,references,residual):
        def lines(luminance):
            source=luminance.astype(np.float32)
            vertical=source-cv2.morphologyEx(source,cv2.MORPH_OPEN,np.ones((1,9),np.uint8))
            horizontal=source-cv2.morphologyEx(source,cv2.MORPH_OPEN,np.ones((9,1),np.uint8))
            v=cv2.morphologyEx(np.uint8(vertical>.055),cv2.MORPH_OPEN,np.ones((11,1),np.uint8))
            h=cv2.morphologyEx(np.uint8(horizontal>.055),cv2.MORPH_OPEN,np.ones((1,19),np.uint8))
            return v|h
        observed_lines=lines(observed[...,0])
        expected_lines=lines(reference[...,0])
        expected=cv2.dilate(expected_lines,np.ones((5,5),np.uint8))
        matching=observed_lines&expected
        explained=cv2.dilate(matching,np.ones((5,5),np.uint8))>0
        dark_foreign=(difference[...,0]<-.04)&(observed[...,0]<.45)
        explanations.append(explained&~dark_foreign)
    return np.asarray(explanations)


def within_cell_evidence(features: np.ndarray, valid: np.ndarray) -> dict:
    """An independent observed-column background preserves each actual finger.

    Short local marks disappear from a long robust column median, whereas
    normal vertical electrodes remain. Full-height/large-area marks are kept
    on the separate self-reference uncertainty branch, never called clean.
    """
    backgrounds=[]
    for size in (21,0):
        background=(ndimage.median_filter(features,size=(1,size,1,1),mode='reflect')
                    if size else np.broadcast_to(np.median(features,axis=1,keepdims=True),features.shape))
        backgrounds.append(background)
    residuals=[features-background for background in backgrounds]
    outputs=[standardized_evidence(residual,valid) for residual in residuals]
    # The larger scale can explain a broader stain; agreement with the donor
    # reference is still required before accepting the resulting hypothesis.
    chosen=outputs[1]['pixel']>outputs[0]['pixel']
    return {key:np.where(chosen,outputs[1][key],outputs[0][key]) for key in outputs[0]}

def detect_defects(image: np.ndarray, lattice: dict | None = None) -> dict:
    lattice=lattice or recover_lattice(image)
    if not lattice['reliable']:
        return {'status':'geometry_uncertain','lattice':lattice}
    pack=pack_cells(image,lattice,width=192,height=72)
    refs,registration=align_cell_references(pack)
    features=pack['features']
    lab_refs=np.asarray([cv2.cvtColor(np.uint8(np.clip(r,0,255)),cv2.COLOR_BGR2LAB)
                         for r in refs],np.float32)/255
    residual,offsets,raw=nuisance_tolerant_residual(features,lab_refs,pack['valid'])
    evidence=standardized_evidence(residual,pack['valid'])
    evidence['structure_explained']=repeated_line_explanation(features,lab_refs,residual).astype(np.float32)
    local=within_cell_evidence(features,pack['valid'])
    evidence['donor_pixel']=evidence['pixel'].copy()
    evidence['donor_coherent']=evidence['coherent'].copy()
    evidence['donor_absolute']=evidence['absolute_difference'].copy()
    evidence['local_pixel']=local['pixel']
    evidence['pixel']=np.minimum(evidence['pixel'],local['pixel'])
    evidence['coherent']=np.minimum(evidence['coherent'],local['coherent'])
    evidence['absolute_difference']=np.minimum(evidence['absolute_difference'],local['absolute_difference'])
    rasters={}
    for key,values in evidence.items():
        rasters[key],coverage=unpack_cells(values,pack)
    rawmask=hysteresis_regions(rasters['donor_pixel'],rasters['donor_coherent'],rasters['donor_absolute'],coverage)
    unexplained=coverage&(rasters['structure_explained']<.5)
    mask=hysteresis_regions(rasters['pixel'],rasters['coherent'],rasters['absolute_difference'],unexplained,seed=3.5)
    evidence_mask=mask.copy()
    pitch=lattice['y' if lattice['rotation_quarters']%2 else 'x']['period']
    gap=max(3,min(21,int(round(9*pitch/192))|1))
    kernel=np.ones((gap,1) if lattice['rotation_quarters']%2 else (1,gap),np.uint8)
    closed=cv2.morphologyEx(np.uint8(mask),cv2.MORPH_CLOSE,kernel)>0
    inferred=closed&~mask&(rasters['structure_explained']>=.5)&coverage
    mask|=inferred
    reference_image,_=unpack_cells(refs,pack)
    offset_center=np.median(offsets,axis=0)
    offset_scale=np.maximum(1.4826*np.median(np.abs(offsets-offset_center),axis=0),.01)
    offset_z=np.max(np.abs(offsets-offset_center)/offset_scale,axis=1)
    whole_cell_reviews=[{'cell_index':int(i),'row':pack['records'][i]['row'],
        'col':pack['records'][i]['col'],'offset_lab':offsets[i].tolist(),
        'robust_offset_score':float(offset_z[i]),
        'reason':'whole_cell_soiling_shadow_or_reflection_not_separable'}
        for i in np.flatnonzero(offset_z>=3.5)]
    return {'status':'analyzed','lattice':lattice,'pack':pack,'mask':mask,'coverage':coverage,
            'whole_cell_reviews':whole_cell_reviews,
            'evidence':rasters,'registration':registration,'offsets':offsets,'raw_mask':rawmask,
            'observed_evidence_mask':evidence_mask,'inferred_gap_mask':inferred,
            'structure_uncertain_mask':rawmask&~mask,
            'reference_image':np.uint8(np.clip(reference_image,0,255)),
            'statistics':{'threshold_kind':'fixed_unlabeled_evidence_hysteresis_not_a_calibrated_probability',
                          'seed_z':3.5,'grow_z':2.2,'minimum_difference_lab_rms':.012,
                          'guaranteed_false_alarm_control':False,
                          'reference_is_clean':False,'whole_cell_offsets_retained':True}}


def describe_defects(result: dict, min_area: int = 36) -> tuple[np.ndarray,np.ndarray,list[dict],list[dict]]:
    """Create visual hypotheses and separate ambiguous structure/illumination.

    The names describe appearance. They do not certify bird droppings, cracked
    glass, electrical faults or the absence of those faults.
    """
    mask=np.uint8(result['mask'])
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    accepted=np.zeros_like(mask)
    uncertain=np.uint8(result['structure_uncertain_mask'])*255
    detections=[];reviews=[]
    cell_area=result['lattice']['x']['period']*result['lattice']['y']['period']
    evidence=result['evidence']
    for label in range(1,count):
        x,y,w,h,area=map(int,stats[label])
        if area<min_area:
            uncertain[y:y+h,x:x+w][labels[y:y+h,x:x+w]==label]=255
            continue
        patch=labels[y:y+h,x:x+w]==label
        py,px=np.nonzero(patch)
        covariance=np.cov(np.stack([px,py])) if area>2 else np.eye(2)
        values,vectors=np.linalg.eigh(covariance)
        elongation=float(np.sqrt(max(values[-1],1e-6)/max(values[0],.25)))
        direction=vectors[:,-1]
        parallel=abs(float(direction[1 if result['lattice']['rotation_quarters']%2==0 else 0]))>.966
        mean_l=float(evidence['signed_luminance'][y:y+h,x:x+w][patch].mean())
        mean_chroma=float(evidence['chroma_difference'][y:y+h,x:x+w][patch].mean())
        kind='localized_deposit_or_occluder'
        reason=None
        if elongation>=4 and max(w,h)>=14:
            kind='linear_surface_mark'
            if parallel and mean_l>-.04:
                reason='parallel_to_electrodes_requires_review'
        if area>cell_area*.35:
            kind='diffuse_appearance_change'
            reason='diffuse_soiling_shadow_or_reflection_not_separable'
        if min(x,y)<3 or x+w>=mask.shape[1]-3 or y+h>=mask.shape[0]-3:
            reason='border_sampling_requires_review'
        contours,_=cv2.findContours(np.uint8(patch),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        contour=max(contours,key=cv2.contourArea)
        approximation=cv2.approxPolyDP(contour,1.,True).reshape(-1,2)+np.array([x,y])
        detection={'box_rectified_xywh':[x,y,w,h], 'polygon_rectified':approximation.tolist(),
            'area_pixels':area,'appearance_hypothesis':kind,'physical_defect_class':'unverified',
            'joint_score_peak':float(evidence['pixel'][y:y+h,x:x+w][patch].max()),
            'joint_score_median':float(np.median(evidence['pixel'][y:y+h,x:x+w][patch])),
            'coherent_score_median':float(np.median(evidence['coherent'][y:y+h,x:x+w][patch])),
            'mean_signed_luminance_difference':mean_l,'mean_chroma_difference':mean_chroma,
            'elongation':elongation,'parallel_to_electrodes':bool(parallel),
            'inferred_gap_pixels':int(result['inferred_gap_mask'][y:y+h,x:x+w][patch].sum()),
            'review_reason':reason,'probability_calibrated':False}
        if reason:
            uncertain[y:y+h,x:x+w][patch]=255
            reviews.append(detection)
        else:
            accepted[y:y+h,x:x+w][patch]=255
            detections.append(detection)
    for records in (detections,reviews):
        records.sort(key=lambda d:d['joint_score_peak'],reverse=True)
        for i,detection in enumerate(records,1):
            detection['id']=i
    return accepted,uncertain,detections,reviews
