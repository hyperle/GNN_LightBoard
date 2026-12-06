"""V3: conditional multi-reference evidence with registration uncertainty.

All scores are relative visual evidence. No clean dataset, target labels, neural
training or calibrated physical-defect diagnosis is used. V2 remains unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass,asdict
import math
import cv2
import numpy as np
from scipy import ndimage
from scipy.cluster.hierarchy import fcluster,linkage
from scipy.spatial.distance import pdist,squareform

from surface_core import pack_cells,recover_lattice,unpack_cells
from defect_core import (nuisance_tolerant_residual,repeated_line_explanation,
                         within_cell_evidence,hysteresis_regions)

VERSION='0.3.0'


@dataclass(frozen=True)
class ConsensusConfig:
    donors: int = 7
    minimum_donors: int = 5
    width: int = 192
    height: int = 72
    seed: float = 3.5
    grow: float = 2.2
    vote_fraction: float = .7
    reference_quantile: float = .3
    minimum_blob_observed_area: int = 36
    minimum_line_observed_area: int = 16
    region_trimmed_score: float = 2.5
    region_stability: float = .65
    line_stability: float = .4
    sampling_sigma_pixels: float = .12
    maximum_corner_shift: float = 4.


def texture_modes(pack: dict, config: ConsensusConfig) -> tuple[np.ndarray,np.ndarray,dict]:
    """Unsupervised structural modes from robust profiles, not anomaly labels."""
    gray=np.asarray([cv2.cvtColor(c,cv2.COLOR_BGR2GRAY) for c in pack['cells']],np.float32)/255
    columns=np.median(gray[:,5:-5],axis=1)
    rows=np.median(gray[:,:,5:-5],axis=2)
    columns-=np.median(columns,axis=1,keepdims=True)
    rows-=np.median(rows,axis=1,keepdims=True)
    profiles=np.concatenate([columns,rows],axis=1)
    norms=np.linalg.norm(profiles,axis=1,keepdims=True)
    profiles/=np.maximum(norms,.01)
    distance=squareform(pdist(profiles))
    ordered=np.sort(distance+np.eye(len(distance))*10,axis=1)
    neighbor=min(config.donors-1,len(distance)-2)
    cutoff=float(np.clip(np.median(ordered[:,neighbor])*2.0,.18,1.6))
    # Complete linkage avoids chaining different patterns through intermediate cells.
    labels=fcluster(linkage(pdist(profiles),method='complete'),cutoff,criterion='distance')-1
    groups={int(mode):np.flatnonzero(labels==mode).tolist() for mode in np.unique(labels)}
    diagnostics={'method':'complete_linkage_robust_structure_profiles',
        'distance_cutoff':cutoff,'groups':groups,
        'physical_material_classes_verified':False,
        'small_modes_abstain_instead_of_borrowing_other_modes':True}
    return labels,distance,diagnostics


def select_donors(modes,distance,config):
    indices=np.full((len(modes),config.donors),-1,np.int32)
    for index,mode in enumerate(modes):
        candidates=np.flatnonzero((modes==mode)&(np.arange(len(modes))!=index))
        order=candidates[np.argsort(distance[index,candidates],kind='stable')]
        chosen=order[:config.donors]
        indices[index,:len(chosen)]=chosen
    return indices


def registration_covariance(observed,reference,valid,sampling_sigma=.12):
    """Robust linearized affine-fit covariance; not a calibrated confidence set.

    Affine displacement parameters are in pixels with centered unit coordinates.
    Residual outliers are downweighted, so a local defect cannot inflate the
    whole fit variance without limit. Saturated/unsupported pixels are excluded.
    """
    h,w=observed.shape
    yy,xx=np.indices((h,w),np.float32)
    x=(xx-(w-1)/2)/max(1,w/2);y=(yy-(h-1)/2)/max(1,h/2)
    gx=cv2.Sobel(reference,cv2.CV_32F,1,0,ksize=3,scale=1/8)
    gy=cv2.Sobel(reference,cv2.CV_32F,0,1,ksize=3,scale=1/8)
    residual=observed-reference
    supported=valid&(np.hypot(gx,gy)>.008)
    if supported.sum()<24:
        cov=np.eye(6,dtype=np.float64)*.25
        fit_kind='weak_gradient_covariance_fallback'
    else:
        r=residual[supported]
        sigma=max(float(1.4826*np.median(np.abs(r-np.median(r)))),.003)
        j=np.stack([gx*x,gx*y,gx,gy*x,gy*y,gy],axis=-1)[supported].astype(np.float64)
        weight=np.minimum(1.,2.5*sigma/np.maximum(np.abs(r-np.median(r)),1e-6))
        information=j.T@(j*weight[:,None])
        ridge=max(float(np.trace(information))*1e-7,1e-8)
        cov=sigma*sigma*np.linalg.pinv(information+ridge*np.eye(6),rcond=1e-8)
        eigen,vectors=np.linalg.eigh(cov)
        cov=(vectors*np.clip(eigen,0,.64))@vectors.T
        fit_kind='robust_linearized_affine_covariance'
    basis=np.stack([x,y,np.ones_like(x)],axis=-1).astype(np.float64)
    vx=np.einsum('...i,ij,...j->...',basis,cov[:3,:3],basis)+sampling_sigma**2
    vy=np.einsum('...i,ij,...j->...',basis,cov[3:,3:],basis)+sampling_sigma**2
    vxy=np.einsum('...i,ij,...j->...',basis,cov[:3,3:],basis)
    return vx.astype(np.float32),vy.astype(np.float32),vxy.astype(np.float32),cov,fit_kind


def register_reference_bank(pack,indices,config):
    cells=pack['cells'];n,h,w,_=cells.shape;k=indices.shape[1]
    bank=np.zeros((n,k,h,w,3),np.float32)
    variance=np.zeros_like(bank)
    validity=np.zeros((n,k,h,w),bool)
    grays=np.asarray([cv2.cvtColor(c,cv2.COLOR_BGR2GRAY) for c in cells],np.float32)/255
    highpasses=np.asarray([g-cv2.GaussianBlur(g,(0,0),3) for g in grays])
    corners=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    diagnostics=[]
    for i in range(n):
        donors=[]
        for slot,j in enumerate(indices[i]):
            if j<0:
                continue
            transform=np.eye(2,3,dtype=np.float32)
            correlation=None;accepted=False;reason='ecc_not_converged'
            try:
                correlation,transform=cv2.findTransformECC(highpasses[i],highpasses[j],transform,cv2.MOTION_AFFINE,
                    (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,25,3e-4),np.uint8(pack['valid'][i])*255,3)
                displacement=np.linalg.norm(cv2.transform(corners[None],transform)[0]-corners,axis=1)
                if (np.max(np.abs(transform[:,:2]-np.eye(2)))<.045 and
                    displacement.max()<config.maximum_corner_shift and correlation>.4):
                    warped=cv2.warpAffine(cells[j],transform,(w,h),
                        flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT_101)
                    warped_valid=cv2.warpAffine(pack['valid'][j],transform,(w,h),
                        flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT)>0
                    valid=(pack['valid'][i]>0)&warped_valid
                    reference_gray=cv2.cvtColor(warped,cv2.COLOR_BGR2GRAY).astype(np.float32)/255
                    before=np.abs(grays[i]-grays[j]);after=np.abs(grays[i]-reference_gray)
                    gradient=np.hypot(cv2.Sobel(reference_gray,cv2.CV_32F,1,0),cv2.Sobel(reference_gray,cv2.CV_32F,0,1))
                    structure=valid&(gradient>.04)
                    if structure.sum()>30 and np.median(after[structure])<=np.median(before[structure])*1.02+.001:
                        accepted=True;reason=None
                        bank[i,slot]=cv2.cvtColor(warped,cv2.COLOR_BGR2LAB).astype(np.float32)/255
                        validity[i,slot]=valid
                        vx,vy,vxy,cov,kind=registration_covariance(grays[i],reference_gray,valid,config.sampling_sigma_pixels)
                        for channel in range(3):
                            gx=cv2.Sobel(bank[i,slot,...,channel],cv2.CV_32F,1,0,scale=1/8)
                            gy=cv2.Sobel(bank[i,slot,...,channel],cv2.CV_32F,0,1,scale=1/8)
                            variance[i,slot,...,channel]=np.maximum(gx*gx*vx+2*gx*gy*vxy+gy*gy*vy,0)
                    else:
                        reason='affine_fit_did_not_improve_structure'
                else:
                    reason='weak_or_large_affine_fit'
            except cv2.error:
                pass
            acceptance_kind='affine_ecc' if accepted else None
            if not accepted:
                valid=(pack['valid'][i]>0)&(pack['valid'][j]>0)
                ai=highpasses[i][valid];bj=highpasses[j][valid]
                identity_correlation=float(np.dot(ai,bj)/max(float(np.linalg.norm(ai)*np.linalg.norm(bj)),1e-9))
                if identity_correlation>.9 and np.median(np.abs(grays[i][valid]-grays[j][valid]))<.035:
                    accepted=True;reason=None;acceptance_kind='identity_already_aligned'
                    transform=np.eye(2,3,dtype=np.float32);correlation=identity_correlation
                    bank[i,slot]=pack['features'][j];validity[i,slot]=valid
                    vx,vy,vxy,cov,kind=registration_covariance(grays[i],grays[j],valid,config.sampling_sigma_pixels)
                    for channel in range(3):
                        gx=cv2.Sobel(bank[i,slot,...,channel],cv2.CV_32F,1,0,scale=1/8)
                        gy=cv2.Sobel(bank[i,slot,...,channel],cv2.CV_32F,0,1,scale=1/8)
                        variance[i,slot,...,channel]=np.maximum(gx*gx*vx+2*gx*gy*vxy+gy*gy*vy,0)
            record={'acceptance_kind':acceptance_kind,'slot':slot,'cell_index':int(j),'accepted':accepted,'reason':reason,
                'correlation':float(correlation) if correlation is not None and np.isfinite(correlation) else None,
                'sampling_transform':transform.tolist() if accepted else None}
            if accepted:
                record.update({'covariance_kind':kind,'affine_displacement_covariance':cov.tolist(),
                    'sampling_sigma_pixels':config.sampling_sigma_pixels})
            donors.append(record)
        diagnostics.append({'cell_index':i,'accepted_reference_count':sum(d['accepted'] for d in donors),'donors':donors})
    return bank,variance,validity,diagnostics


def _masked_median(values,valid,axis=0):
    values,valid=np.broadcast_arrays(values,valid)
    return masked_quantile(np.moveaxis(values,axis,1),np.moveaxis(valid,axis,1),.5)


def reference_residuals(features,bank,validity):
    n,k,h,w,c=bank.shape
    residuals=np.zeros_like(bank)
    offsets=np.zeros((n,k,c),np.float32)
    for slot in range(k):
        active=np.flatnonzero(validity[:,slot].sum(axis=(1,2))>0)
        if len(active):
            r,o,_=nuisance_tolerant_residual(features[active],bank[active,slot],validity[active,slot])
            residuals[active,slot]=r;offsets[active,slot]=o
    return residuals,offsets


def reference_evidence(features,bank,geometry_variance,validity,modes,config,normalizers=None):
    residuals,offsets=reference_residuals(features,bank,validity)
    n,k,h,w,c=residuals.shape
    if normalizers is None:
        centers=np.zeros_like(residuals);scales=np.full_like(residuals,2.5/255)
        for mode in np.unique(modes):
            members=np.flatnonzero(modes==mode)
            for slot in range(k):
                valid=validity[members,slot,...,None]
                center=_masked_median(residuals[members,slot],valid)
                scale=np.maximum(1.4826*_masked_median(np.abs(residuals[members,slot]-center),valid),2.5/255)
                centers[members,slot]=center;scales[members,slot]=scale
        normalizers=(centers,scales)
    centers,scales=normalizers
    delta=residuals-centers
    whitened=delta/np.sqrt(scales*scales+geometry_variance)
    whitened[~validity]=0
    magnitudes=np.max(np.abs(whitened),axis=-1)
    unadjusted=np.max(np.abs(delta)/scales,axis=-1)
    coherent=np.zeros_like(magnitudes)
    for sigma in (1.,2.5):
        smoothed=ndimage.gaussian_filter(whitened,(0,0,sigma,sigma,0))
        mass=ndimage.gaussian_filter(validity[...,None].astype(np.float32),(0,0,sigma,sigma,0))
        smoothed/=np.maximum(mass,.1)
        coherent=np.maximum(coherent,np.max(np.abs(smoothed),axis=-1))
    summary=summarize_references(magnitudes,coherent,validity,config)
    summary['unadjusted_reference_score']=masked_quantile(unadjusted,validity,.3)
    summary['absolute_difference']=_masked_median(np.sqrt(np.mean(residuals**2,axis=-1)),validity,axis=1)
    summary['signed_luminance']=_masked_median(residuals[...,0],validity,axis=1)
    summary['chroma_difference']=_masked_median(np.linalg.norm(residuals[...,1:],axis=-1),validity,axis=1)
    summary['registration_sigma_lab']=np.sqrt(_masked_median(np.mean(geometry_variance,axis=-1),validity,axis=1))
    return summary,normalizers,offsets


def masked_quantile(values,valid,quantile):
    """Vectorized exact linear quantile over the small donor axis.

    NumPy's general nanquantile loops over each image pixel on this host; explicit
    order statistics have the same result and avoid that Python-loop overhead.
    """
    ordered=np.sort(np.where(valid,values,np.inf),axis=1)
    count=valid.sum(axis=1)
    rank=quantile*np.maximum(count-1,0)
    low=np.floor(rank).astype(np.intp);high=np.ceil(rank).astype(np.intp)
    a=np.where(count>0,np.take_along_axis(ordered,low[:,None],axis=1)[:,0],0)
    b=np.where(count>0,np.take_along_axis(ordered,high[:,None],axis=1)[:,0],0)
    return (a+(b-a)*(rank-low)).astype(np.float32)


def summarize_references(magnitudes,coherent,validity,config):
    count=validity.sum(axis=1)
    votes=((magnitudes>=config.seed)&validity).sum(axis=1)/np.maximum(count,1)
    growth_votes=((magnitudes>=config.grow)&validity).sum(axis=1)/np.maximum(count,1)
    score=masked_quantile(magnitudes,validity,config.reference_quantile)
    q75=masked_quantile(magnitudes,validity,.75)
    q25=masked_quantile(magnitudes,validity,.25)
    median=masked_quantile(magnitudes,validity,.5)
    disagreement=(q75-q25)/(median+.5)
    return {'pixel':score,'coherent':masked_quantile(coherent,validity,config.reference_quantile),
        'reference_count':count.astype(np.float32),'consensus':votes.astype(np.float32),
        'growth_consensus':growth_votes.astype(np.float32),'reference_disagreement':disagreement,
        'reference_eligible':(count>=config.minimum_donors).astype(np.float32)}


def local_evidence_cached(features,valid,normalizers=None):
    """Same column-background model with fixed baseline phase noise for probes."""
    outputs=[];computed=[]
    for level,size in enumerate((21,0)):
        background=(ndimage.median_filter(features,size=(1,size,1,1),mode='reflect')
                    if size else np.broadcast_to(np.median(features,axis=1,keepdims=True),features.shape))
        residual=features-background
        if normalizers is None:
            center=np.median(residual,axis=0)
            scale=np.maximum(1.4826*np.median(np.abs(residual-center),axis=0),2.5/255)
        else:
            center,scale=normalizers[level]
        computed.append((center,scale))
        z=(residual-center)/scale;z[~valid]=0
        coherent=np.zeros(features.shape[:3],np.float32)
        for sigma in (1.,2.5):
            smoothed=ndimage.gaussian_filter(z,(0,sigma,sigma,0))
            mass=ndimage.gaussian_filter(valid[...,None].astype(np.float32),(0,sigma,sigma,0))
            smoothed/=np.maximum(mass,.1)
            coherent=np.maximum(coherent,np.max(np.abs(smoothed),axis=-1))
        outputs.append({'pixel':np.max(np.abs(z),axis=-1),'coherent':coherent,
            'absolute_difference':np.sqrt(np.mean(residual**2,axis=-1))})
    chosen=outputs[1]['pixel']>outputs[0]['pixel']
    return {key:np.where(chosen,outputs[1][key],outputs[0][key]) for key in outputs[0]},computed


def score_fixed_bank(features,bank,variance,validity,modes,config,normalizers=None):
    reference_norm=normalizers[:2] if normalizers is not None else None
    evidence,reference_norm,offsets=reference_evidence(features,bank,variance,validity,modes,config,reference_norm)
    local,local_norm=local_evidence_cached(features,validity.any(axis=1),normalizers[2] if normalizers is not None else None)
    normalizers=(*reference_norm,local_norm)
    evidence['donor_score']=evidence['pixel'].copy()
    evidence['local_score']=local['pixel']
    evidence['pixel']=np.minimum(evidence['pixel'],local['pixel'])
    evidence['coherent']=np.minimum(evidence['coherent'],local['coherent'])
    evidence['absolute_difference']=np.minimum(evidence['absolute_difference'],local['absolute_difference'])
    # This actual donor is only a display/line-explanation template. All valid
    # donors above contribute to the detection score and the agreement tests.
    first=np.argmax(validity.sum(axis=(2,3)),axis=1)
    display=bank[np.arange(len(bank)),first]
    evidence['structure_explained']=repeated_line_explanation(features,display,features-display).astype(np.float32)
    return evidence,normalizers,offsets,display


def candidate_support(evidence,coverage,config):
    eligible=(evidence['reference_count']>=config.minimum_donors)&coverage
    seed_ok=(evidence['consensus']>=config.vote_fraction)&(evidence['reference_disagreement']<=1.0)
    pixel=evidence['pixel'].copy()
    # The same score drives region growth; unsupported peaks cannot seed it.
    pixel[(pixel>=config.seed)&~seed_ok]=config.seed-.001
    valid=eligible&(evidence['growth_consensus']>=.6)&(evidence['structure_explained']<.5)
    proposed=hysteresis_regions(pixel,evidence['coherent'],evidence['absolute_difference'],valid,
                                seed=config.seed,grow=config.grow)
    # Closing helps connect a proposal, but unsupported fill pixels are not
    # counted as directly observed evidence.
    return proposed&(evidence['pixel']>=config.grow)&(evidence['absolute_difference']>=.012)&valid


def conditional_stability(pack,bank,variance,validity,modes,normalizers,base,config):
    """Re-score candidate positions under real exposure/subpixel perturbations.

    Reference bank, modes and noise stay fixed. The offset probe uses a fixed
    4-pixel grid. This is conditional candidate-evidence stability, not full raw
    pipeline invariance. Outside the explicit evaluated mask, no test is claimed.
    """
    n,h,w=pack['valid'].shape
    evaluated=(base['pixel']>=config.grow)&(base['coherent']>=1.8)&        (base['growth_consensus']>=.6)&(base['reference_count']>=config.minimum_donors)
    cell,yy,xx=np.nonzero(evaluated)
    if not len(cell):
        zero=np.zeros((n,h,w),np.float32)
        return zero,[zero.copy(),zero.copy()],evaluated
    centers,scales,local_norm=normalizers
    point_valid=validity[cell,:,yy,xx]
    ref=bank[cell,:,yy,xx]
    point_center=centers[cell,:,yy,xx]
    denominator=np.sqrt(scales[cell,:,yy,xx]**2+variance[cell,:,yy,xx])
    variants=[];supports=[]
    for gain,dx,dy in ((.97,0.,0.),(1.02,.35,-.25)):
        changed=[]
        for pixels in pack['cells']:
            image=np.uint8(np.clip(pixels.astype(np.float32)*gain,0,255))
            if dx or dy:
                image=cv2.warpAffine(image,np.float32([[1,0,dx],[0,1,dy]]),(w,h),
                    flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
                # Bring the perturbed observations back to baseline coordinates.
                image=cv2.warpAffine(image,np.float32([[1,0,-dx],[0,1,-dy]]),(w,h),
                    flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
            changed.append(cv2.cvtColor(image,cv2.COLOR_BGR2LAB))
        features=np.asarray(changed,np.float32)/255
        offsets=np.zeros((n,bank.shape[1],3),np.float32)
        for i in range(n):
            for j in range(bank.shape[1]):
                sample=validity[i,j,::4,::4]
                if sample.any():
                    difference=features[i,::4,::4]-bank[i,j,::4,::4]
                    offsets[i,j]=np.median(difference[sample],axis=0)
        observed=features[cell,yy,xx][:,None,:]
        silicon=np.clip((.78-ref[...,0])/.25,0,1)
        corrected=observed-offsets[cell]*silicon[...,None]
        best=np.full(point_valid.shape,np.inf,np.float32)
        residual=np.zeros_like(ref)
        for sy in (-1,0,1):
            for sx in (-1,0,1):
                # Match the baseline reflect padding at the outer cell edge.
                cy=np.abs(yy+sy);cy=np.minimum(cy,2*h-2-cy)
                cx=np.abs(xx+sx);cx=np.minimum(cx,2*w-2-cx)
                candidate=corrected-bank[cell,:,cy,cx]
                distance=np.sum(candidate*candidate,axis=-1)
                take=distance<best
                residual[take]=candidate[take];best=np.minimum(best,distance)
        z=np.max(np.abs(residual-point_center)/denominator,axis=-1)
        donor=masked_quantile(z,point_valid,config.reference_quantile)
        votes=((z>=config.grow)&point_valid).sum(axis=1)/np.maximum(point_valid.sum(axis=1),1)
        local_score=np.zeros(len(cell),np.float32)
        for level,size in enumerate((21,0)):
            background=(ndimage.median_filter(features,size=(1,size,1,1),mode='reflect')
                if size else np.broadcast_to(np.median(features,axis=1,keepdims=True),features.shape))
            center,scale=local_norm[level]
            local=np.max(np.abs(features[cell,yy,xx]-background[cell,yy,xx]-center[yy,xx])/scale[yy,xx],axis=-1)
            local_score=np.maximum(local_score,local)
        joint=np.minimum(donor,local_score)
        support=(joint>=config.grow)&(votes>=.6)&(point_valid.sum(axis=1)>=config.minimum_donors)
        support_map=np.zeros((n,h,w),bool);score_map=np.zeros((n,h,w),np.float32)
        support_map[cell,yy,xx]=support;score_map[cell,yy,xx]=joint
        supports.append(support_map);variants.append(score_map)
    stability=(evaluated.astype(np.float32)+supports[0]+supports[1])/3
    return stability,variants,evaluated


def detect_consensus(image,config=None,check_stability=True):
    config=config or ConsensusConfig()
    lattice=recover_lattice(image)
    if not lattice['reliable']:
        return {'status':'geometry_uncertain','lattice':lattice,'config':asdict(config)}
    pack=pack_cells(image,lattice,config.width,config.height)
    modes,distance,mode_info=texture_modes(pack,config)
    indices=select_donors(modes,distance,config)
    bank,variance,validity,registrations=register_reference_bank(pack,indices,config)
    evidence,normalizers,offsets,display=score_fixed_bank(pack['features'],bank,variance,validity,modes,config)
    if check_stability:
        stability,variants,evaluated=conditional_stability(pack,bank,variance,validity,modes,normalizers,evidence,config)
    else:
        stability=np.zeros(pack['valid'].shape,np.float32)
        variants=[]
        evaluated=np.zeros(pack['valid'].shape,bool)
    evidence['stability_evaluated']=evaluated.astype(np.float32)
    evidence['conditional_stability']=stability
    for i,variant in enumerate(variants):
        evidence[f'perturbed_score_{i+1}']=variant
    rasters={}
    for key,values in evidence.items():
        rasters[key],coverage=unpack_cells(values,pack)
    observed=candidate_support(rasters,coverage,config)
    # Inference can connect supported fragments, but never contributes to score,
    # consensus, area-of-observation, stability or physical type evidence.
    pitch=lattice['y' if lattice['rotation_quarters']%2 else 'x']['period']
    gap=max(3,min(21,int(round(9*pitch/config.width))|1))
    kernel=np.ones((gap,1) if lattice['rotation_quarters']%2 else (1,gap),np.uint8)
    completed=cv2.morphologyEx(np.uint8(observed),cv2.MORPH_CLOSE,kernel)>0
    inferred=completed&~observed&(rasters['structure_explained']>=.5)&coverage
    reference_bgr=np.asarray([cv2.cvtColor(np.uint8(np.clip(r*255,0,255)),cv2.COLOR_LAB2BGR) for r in display])
    reference_image,_=unpack_cells(reference_bgr,pack)
    target_offsets=_masked_median(offsets,validity.any(axis=(2,3))[...,None],axis=1)
    center=np.median(target_offsets,axis=0)
    scale=np.maximum(1.4826*np.median(np.abs(target_offsets-center),axis=0),.01)
    offset_score=np.max(np.abs(target_offsets-center)/scale,axis=1)
    whole_cell_reviews=[{'cell_index':int(i),'row':pack['records'][i]['row'],'col':pack['records'][i]['col'],
        'offset_score':float(offset_score[i]),'reason':'whole_cell_soiling_shadow_or_reflection_ambiguous'}
        for i in np.flatnonzero(offset_score>=3.5)]
    return {'status':'analyzed','config':asdict(config),'lattice':lattice,'pack':pack,
        'observed_mask':observed,'inferred_gap_mask':inferred,'mask':observed|inferred,
        'coverage':coverage,'evidence':rasters,'mode_info':mode_info,'modes':modes,
        'donor_indices':indices,'registration':registrations,
        'reference_image':np.uint8(np.clip(reference_image,0,255)),
        'whole_cell_reviews':whole_cell_reviews,'stability_checked':check_stability,
        'statistical_probability_calibrated':False,
        'uncertainty_model':'robust_linearized_affine_covariance_plus_sampling_floor'}


def trimmed_mean(values,fraction=.1):
    ordered=np.sort(np.asarray(values,np.float32))
    if not len(ordered):
        return 0.
    trim=int(len(ordered)*fraction)
    return float(ordered[trim:len(ordered)-trim].mean())


def region_statistics(evidence,observed):
    """Every metric explicitly excludes inferred pixels."""
    if not observed.any():
        raise ValueError('Region requires directly observed evidence')
    score=evidence['pixel'][observed]
    stability=float(evidence['conditional_stability'][observed].mean())
    votes=float(evidence['growth_consensus'][observed].mean())
    robust=trimmed_mean(score)
    return {'observed_area_pixels':int(observed.sum()),'score_trimmed_mean':robust,
        'score_q75':float(np.quantile(score,.75)),
        'diagnostic_peak_score':float(score.max()),
        'mean_growth_reference_agreement':votes,
        'mean_seed_reference_agreement':float(evidence['consensus'][observed].mean()),
        'mean_reference_disagreement':float(evidence['reference_disagreement'][observed].mean()),
        'mean_conditional_stability':stability,
        'minimum_valid_reference_count':int(np.floor(evidence['reference_count'][observed].min()+1e-4)),
        'ranking_score':robust*math.sqrt(max(0,votes))*stability,
        'inferred_pixels_used_for_scoring':False,'probability_calibrated':False}


def describe_consensus(result):
    config=ConsensusConfig(**result['config'])
    mask=np.uint8(result['mask']);observed=result['observed_mask']
    evidence=result['evidence'];count,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    accepted=np.zeros_like(mask);review=np.zeros_like(mask)
    detections=[];reviews=[]
    cell_area=result['lattice']['x']['period']*result['lattice']['y']['period']
    for label in range(1,count):
        x,y,w,h,area=map(int,stats[label]);region=labels[y:y+h,x:x+w]==label
        obs=region&observed[y:y+h,x:x+w]
        if not obs.any():
            continue
        py,px=np.nonzero(obs)
        covariance=np.cov(np.stack([px,py])) if len(px)>2 else np.eye(2)
        eigen,vectors=np.linalg.eigh(covariance)
        elongation=float(np.sqrt(max(eigen[-1],1e-6)/max(eigen[0],.25)))
        parallel=abs(float(vectors[1 if result['lattice']['rotation_quarters']%2==0 else 0,-1]))>.966
        kind='linear_surface_mark' if elongation>=4 and max(w,h)>=14 else 'localized_deposit_or_occluder'
        local={key:value[y:y+h,x:x+w] for key,value in evidence.items()}
        metrics=region_statistics(local,obs)
        reasons=[]
        minimum=config.minimum_line_observed_area if kind=='linear_surface_mark' else config.minimum_blob_observed_area
        if metrics['observed_area_pixels']<minimum:
            reasons.append('insufficient_directly_observed_area')
        if metrics['score_trimmed_mean']<config.region_trimmed_score or metrics['score_q75']<config.seed:
            reasons.append('weak_region_body_despite_peak')
        if metrics['mean_growth_reference_agreement']<.7:
            reasons.append('multiple_references_disagree')
        if metrics['mean_reference_disagreement']>1.:
            reasons.append('large_reference_dispersion')
        limit=config.line_stability if kind=='linear_surface_mark' else config.region_stability
        if not result['stability_checked']:
            reasons.append('conditional_stability_not_evaluated')
        elif metrics['mean_conditional_stability']<limit:
            reasons.append('unstable_under_fixed_reference_perturbations')
        luminance=float(local['signed_luminance'][obs].mean())
        if kind=='linear_surface_mark' and parallel and luminance>-.04:
            reasons.append('electrode_parallel_mark_is_ambiguous')
        if metrics['observed_area_pixels']>cell_area*.35:
            reasons.append('diffuse_appearance_change_is_ambiguous')
            kind='diffuse_appearance_change'
        if min(x,y)<3 or x+w>=mask.shape[1]-3 or y+h>=mask.shape[0]-3:
            reasons.append('border_sampling_uncertain')
        contours,_=cv2.findContours(np.uint8(region),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        contour=max(contours,key=cv2.contourArea)
        polygon=(cv2.approxPolyDP(contour,1.,True).reshape(-1,2)+np.array([x,y])).tolist()
        item={'box_rectified_xywh':[x,y,w,h],'polygon_rectified':polygon,
            'area_pixels':area,'inferred_gap_pixels':int((region&result['inferred_gap_mask'][y:y+h,x:x+w]).sum()),
            'appearance_hypothesis':kind,'physical_defect_class':'unverified','elongation_from_observed_pixels':elongation,
            'mean_signed_luminance_difference':luminance,'review_reasons':reasons,**metrics}
        if reasons:
            review[y:y+h,x:x+w][region]=255;reviews.append(item)
        else:
            accepted[y:y+h,x:x+w][region]=255;detections.append(item)
    for items in (detections,reviews):
        items.sort(key=lambda r:r['ranking_score'],reverse=True)
        for i,item in enumerate(items,1):
            item['id']=i
    return accepted,review,detections,reviews
