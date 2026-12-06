"""Frozen neural scoring with measured nuisance scale, quality and explicit review.

No learned target classifier, calibrated probabilities or physical diagnoses.
Historical V4 modules are deliberately unchanged.
"""
from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np
from scipy import ndimage
from cross_image_features import CrossImageBank, area_pool_features
from surface_core import unpack_cells


@dataclass(frozen=True)
class NeuralConfig:
    minimum_images: int = 5
    minimum_context_samples: int = 32
    numeric_distance_floor: float = 1e-5  # L2 roundoff protection, not an alarm threshold.
    seed: float = 3.5
    grow: float = 2.5
    minimum_quality: float = .65
    minimum_neural_stability: float = .8
    minimum_neural_coverage: float = .8
    maximum_clip_fraction: float = .1


def score_normalization(raw, eligible, nuisance, contexts=None, config=None, fitted=None):
    """Use L2 units throughout; freeze original-image center/scale for probes.

    Background location/MAD are estimated from the unlabeled target pool within
    the image, assuming a majority background in each stratum. This assumption
    and the absence of false-alarm calibration are reported by the runner.
    """
    config=config or NeuralConfig()
    raw=np.asarray(raw,np.float32);eligible=np.asarray(eligible,bool)
    nuisance=np.asarray(nuisance,np.float32)
    contexts=np.zeros(raw.shape,np.uint8) if contexts is None else np.asarray(contexts,np.uint8)
    if not (raw.shape==eligible.shape==nuisance.shape==contexts.shape):
        raise ValueError('Normalization arrays must have identical shapes')
    if not np.isfinite(raw[eligible]).all() or not np.isfinite(nuisance).all() or (nuisance<0).any():
        raise ValueError('Invalid measured distances or nuisance scales')
    if fitted is None:
        stats={}
        all_values=raw[eligible]
        for key in np.unique(contexts):
            own=(contexts==key)&eligible
            values=raw[own]
            fallback=len(values)<config.minimum_context_samples
            selection=eligible if fallback else own
            values=all_values if fallback else values
            center=float(np.median(values)) if len(values) else 0.
            mad=float(1.4826*np.median(np.abs(values-center))) if len(values) else 0.
            noise=float(np.median(nuisance[selection])) if selection.any() else 0.
            stats[str(int(key))]={'center_l2':center,'mad_scale_l2':mad,
                'measured_nuisance_floor_l2':noise,'sample_count':int(own.sum()),
                'fallback_to_image_pool':fallback,
                'scale_l2':max(mad,noise,config.numeric_distance_floor)}
        center_grid=np.zeros_like(raw);scale_grid=np.zeros_like(raw)
        for key,stat in stats.items():
            select=contexts==int(key)
            center_grid[select]=stat['center_l2']
            # Local unstable patches never receive a smaller denominator than
            # their measured perturbation distance.
            scale_grid[select]=np.maximum(stat['scale_l2'],nuisance[select])
        fitted={'center':center_grid,'scale':scale_grid,'context_statistics':stats}
    if fitted['center'].shape!=raw.shape or fitted['scale'].shape!=raw.shape:
        raise ValueError('Frozen normalizer shape mismatch')
    score=np.zeros_like(raw)
    score[eligible]=np.maximum((raw[eligible]-fitted['center'][eligible])/fitted['scale'][eligible],0)
    return score,fitted


def measured_distance_nuisance(raw, eligible, changed):
    """Noise of the scored order statistic, not displacement of its input vector."""
    if len(changed)!=2:raise ValueError('Two actual matched-distance probes are required')
    deltas=[]
    for distance,ok in changed:
        if distance.shape!=raw.shape or not np.array_equal(ok,eligible):
            raise ValueError('Nuisance probes must keep reference eligibility fixed')
        delta=np.abs(distance-raw).astype(np.float32)
        delta[~eligible]=0
        deltas.append(delta)
    return np.quantile(np.asarray(deltas),.9,axis=0).astype(np.float32)


def _line_flags(cells):
    """Repeated bright-line template, not arbitrary bright marks in one cell."""
    gray=np.asarray([cv2.cvtColor(c,cv2.COLOR_BGR2GRAY) for c in cells],np.float32)/255
    template=np.median(gray,axis=0)
    row=np.median(template[:,3:-3],axis=1)
    col=np.median(template[3:-3],axis=0)
    def peaks(values):
        residual=values-ndimage.gaussian_filter1d(values,2.,mode='reflect')
        threshold=max(.025,float(3*1.4826*np.median(np.abs(residual-np.median(residual)))))
        return ndimage.binary_dilation(residual>threshold,iterations=1)
    flags=peaks(row)[:,None]|peaks(col)[None,:]
    return np.broadcast_to(flags,gray.shape).copy()


def quality_assessment(image,pack):
    n,h,w=pack['valid'].shape
    yy,xx=np.mgrid[:h,:w]
    cell_edge=(np.minimum.reduce([xx/w,(w-1-xx)/w,yy/h,(h-1-yy)/h])<.04)
    cell_edge=np.broadcast_to(cell_edge,(n,h,w)).copy()
    outer=np.zeros((n,h,w),bool)
    rh,rw=pack['rotated_shape']
    for i,record in enumerate(pack['records']):
        left,top,right,bottom=record['bounds'];dx,dy=record['shift']
        x=left+(xx+dx)*(right-left)/w;y=top+(yy+dy)*(bottom-top)/h
        outer[i]=np.minimum.reduce([x/rw,(rw-1-x)/rw,y/rh,(rh-1-y)/rh])<.03
    lines=_line_flags(pack['cells'])
    # Saturation/low information is an image-quality flag. A white deposit may
    # also trigger it, so flagged candidates are retained for review.
    clipped=np.min(pack['cells'],axis=-1)>=248
    clipped=ndimage.maximum_filter(clipped,size=(1,3,3))>0
    weak=np.asarray([r.get('alignment_response',0.)<.05 for r in pack['records']])[:,None,None]
    weak=np.broadcast_to(weak,(n,h,w))
    reliability=((1-.55*outer)*(1-.35*cell_edge)*(1-.30*lines)*(1-.85*clipped)*(1-.15*weak)).astype(np.float32)
    reliability[pack['valid']==0]=0
    grid={}
    for name,values in [('frame',outer),('cell_edge',cell_edge),('repeated_lines',lines),
                        ('clipped',clipped),('weak_alignment',weak),('reliability',reliability)]:
        grid[name]=np.asarray([area_pool_features(a[...,None].astype(np.float32),8,4)[...,0] for a in values])
    context=np.zeros((n,4,8),np.uint8)
    context[(grid['cell_edge']>.15)|(grid['repeated_lines']>.15)]=1
    context[grid['frame']>.10]=2
    context[grid['clipped']>.02]=3
    maps={}
    for name,values in [('reliability',reliability),('frame',outer),('cell_edge',cell_edge),
                        ('repeated_lines',lines),('clipped',clipped),('weak_alignment',weak)]:
        maps[name]=unpack_cells(values.astype(np.float32),pack)[0]
    return {'contexts':context,'grid':grid,'maps':maps,
            'physical_reflection_identification':False,'quality_weights_are_heuristic':True}


class NeuralCrossBank:
    def __init__(self,entries,perturbations,config=None):
        self.entries=entries;self.perturbations=perturbations;self.config=config or NeuralConfig()
        self.group_bank=CrossImageBank(entries,backend='frozen_dinov2_vits14')
        self.groups=self.group_bank.groups
        self.physical_ids=[entry.get('physical_id') for entry in entries]
        if len(perturbations)!=len(entries):raise ValueError('Missing per-image perturbation features')
        for entry,probes in zip(entries,perturbations):
            q=entry['descriptors']
            if q.shape[-3:]!=(4,8,768) or not np.isfinite(q).all():raise ValueError('Expected real DINOv2 descriptors')
            if len(probes)!=2 or any(p.shape!=q.shape or not np.isfinite(p).all() for p in probes):
                raise ValueError('Need two real, shape-matched perturbation feature arrays')

    def donors(self,index):
        pid_i=self.physical_ids[index]
        allowed=[
            j for j in range(len(self.entries))
            if self.groups[j]!=self.groups[index]
            and (pid_i is None or self.physical_ids[j]!=pid_i)
        ]
        qi=self.entries[index]['profile'].mean(axis=0)
        allowed.sort(key=lambda j:float(np.linalg.norm(qi-self.entries[j]['profile'].mean(axis=0))))
        selected=[];seen=set();seen_pids=set()
        for j in allowed:
            group=int(self.groups[j])
            pid_j=self.physical_ids[j]
            if group in seen:continue
            if pid_j is not None and pid_j in seen_pids:continue
            selected.append(j);seen.add(group)
            if pid_j is not None:seen_pids.add(pid_j)
            if len(selected)>=self.group_bank.maximum_images:break
        return selected

    def distances(self,index,descriptors,donors):
        entry=self.entries[index];per_image=[]
        for j in donors:
            other=self.entries[j];ref=other['descriptors']
            dstructure=np.maximum(0,2-2*(entry['profile']@other['profile'].T))
            chosen=np.argsort(dstructure,axis=1,kind='stable')[:,:min(8,len(ref))]
            compatible=np.take_along_axis(dstructure,chosen,axis=1)<.8**2
            best=np.full(descriptors.shape[:-1],np.inf,np.float32)
            for sy,sx in ((0,0),(0,-1),(0,1),(-1,0),(1,0)):
                candidate=np.roll(ref,(sy,sx),axis=(1,2))[chosen]
                # L2 distance, including actual norms to avoid unit-norm assumptions.
                square=np.sum(descriptors**2,axis=-1)[:,None]+np.sum(candidate**2,axis=-1)
                square-=2*np.einsum('nhwc,nkhwc->nkhw',descriptors,candidate,optimize=True)
                d=np.sqrt(np.maximum(square,0));d[~compatible]=np.inf
                if sy<0:d[:,:,-1]=np.inf
                if sy>0:d[:,:,0]=np.inf
                if sx<0:d[:,:,:,-1]=np.inf
                if sx>0:d[:,:,:,0]=np.inf
                best=np.minimum(best,d.min(axis=1))
            per_image.append(best)
        shape=descriptors.shape[:-1]
        if not per_image:return np.zeros(shape,np.float32),np.zeros(shape,bool)
        stack=np.asarray(per_image);support=np.isfinite(stack).sum(axis=0)
        rank=np.floor(.3*np.maximum(support-1,0)).astype(int)
        raw=np.take_along_axis(np.sort(stack,axis=0),rank[None],axis=0)[0]
        eligible=support>=self.config.minimum_images
        raw[~eligible]=0
        return raw,eligible

    def score(self,index,pack,quality):
        entry=self.entries[index];probes=self.perturbations[index];donors=self.donors(index)
        q=entry['descriptors']
        descriptor_displacement=np.quantile(np.stack([np.linalg.norm(q-p,axis=-1) for p in probes]),.9,axis=0).astype(np.float32)
        raw,eligible=self.distances(index,q,donors)
        changed=[self.distances(index,p,donors) for p in probes]
        nuisance=measured_distance_nuisance(raw,eligible,changed)
        global_score,global_fit=score_normalization(raw,eligible,nuisance,config=self.config)
        contextual,context_fit=score_normalization(raw,eligible,nuisance,quality['contexts'],self.config)
        scores=[];global_probes=[]
        for distance,ok in changed:
            global_probes.append(score_normalization(distance,ok,nuisance,config=self.config,fitted=global_fit)[0])
            scores.append(score_normalization(distance,ok,nuisance,quality['contexts'],self.config,context_fit)[0])
        def restore(grid):
            values=np.asarray([cv2.resize(a,(pack['valid'].shape[2],pack['valid'].shape[1])) for a in grid])
            return unpack_cells(values.astype(np.float32),pack)[0]
        eligible_cells=np.asarray([cv2.resize(a.astype(np.uint8),(pack['valid'].shape[2],pack['valid'].shape[1]),interpolation=cv2.INTER_NEAREST)>0 for a in eligible])
        eligible_cells&=pack['valid']>0
        eligibility,coverage=unpack_cells(eligible_cells.astype(np.float32),pack)
        eligible_map=(eligibility>=.999)&coverage
        original_global=restore(global_score)
        changed_global=np.asarray([restore(s) for s in global_probes])
        original_context=restore(contextual)
        changed_context=np.asarray([restore(s) for s in scores])
        reliability=quality['maps']['reliability']
        quality_score=original_context*reliability
        quality_probes=changed_context*reliability[None]
        return {'score':quality_score,'global_score':original_global,'contextual_score':original_context,
                'probe_scores':quality_probes,'global_probe_scores':changed_global,
                'eligible':eligible_map,'raw_distance':restore(raw),'nuisance_l2':restore(nuisance),
                'descriptor_displacement_l2':restore(descriptor_displacement),
                'stability':((quality_score>=self.config.grow).astype(np.float32)+(quality_probes>=self.config.grow).sum(axis=0))/3,
                'normalization':{'global':global_fit['context_statistics'],'contextual':context_fit['context_statistics'],
                                 'distance_units':'l2','normalizer_frozen_for_perturbations':True,
                                 'nuisance_variants':2,'noise_statistic':'actual_matched_reference_order_statistic_changes',
                                 'descriptor_displacement_not_assumed_score_noise':True,'probability_calibrated':False},
                'backend':'frozen_dinov2_vits14_v5_measured_l2',
                'reference_image_indices':donors,'reference_image_ids':[self.entries[j]['id'] for j in donors],
                'physical_component_identity_verified':False,'remaining_same_component_leakage_possible':True}


def _trimmed(values):
    values=np.sort(np.asarray(values).ravel())
    if not len(values):return 0.
    trim=int(len(values)*.1)
    return float(values[trim:len(values)-trim].mean())


def region_metrics(region,sl,result,cross,quality):
    observed=region&~result['inferred_gap_mask'][sl]
    local=result['local_evidence'];n=int(observed.sum())
    neural=observed&cross['eligible'][sl]
    valid_fraction=float(neural.sum()/max(n,1))
    pixels=local['pixel'][sl][observed]
    stable=local['stability'][sl][observed]
    confidence=quality['maps']['reliability'][sl][observed]
    joint=observed&(local['pixel'][sl]>=2.5)&(local['stability'][sl]>=.65)&(cross['score'][sl]>=2.5)&cross['eligible'][sl]
    cell_area=result['lattice']['x']['period']*result['lattice']['y']['period']
    return {'observed_area_pixels':n,'local_score':_trimmed(pixels),
            'local_stability':float(stable.mean()) if n else 0.,
            'neural_coverage':valid_fraction,'neural_score':_trimmed(cross['score'][sl][neural]),
            'neural_stability':float(cross['stability'][sl][neural].mean()) if neural.any() else 0.,
            'quality':_trimmed(confidence),'clipped_fraction':float(quality['maps']['clipped'][sl][observed].mean()) if n else 0.,
            'frame_fraction':float(quality['maps']['frame'][sl][observed].mean()) if n else 0.,
            'repeated_line_fraction':float(quality['maps']['repeated_lines'][sl][observed].mean()) if n else 0.,
            'joint_support_fraction':float(joint.sum()/max(n,1)),
            'neural_resolution_limited':n<.25*cell_area/32,
            'bounded_region':n<=.35*cell_area}


def route_region(metrics,config=None):
    config=config or NeuralConfig();m=metrics;reasons=[]
    if m['neural_coverage']<config.minimum_neural_coverage:reasons.append('neural_reference_evidence_insufficient')
    if m['quality']<.35:reasons.append('image_quality_too_low')
    if m['clipped_fraction']>.2:reasons.append('saturated_pixels_limit_evidence')
    if reasons:return 'insufficient',reasons
    checks=[(m['quality']>=config.minimum_quality,'quality_support_weak'),
            (m['clipped_fraction']<=config.maximum_clip_fraction,'saturation_needs_review'),
            (m['local_score']>=4.5 and m['local_stability']>=.65,'local_support_or_stability_weak'),
            (m['neural_score']>=config.seed,'neural_evidence_does_not_corroborate'),
            (m['neural_stability']>=config.minimum_neural_stability,'neural_response_unstable'),
            (m['joint_support_fraction']>=.5,'channels_do_not_overlap_sufficiently'),
            (not m['neural_resolution_limited'],'neural_resolution_insufficient_for_small_region'),
            (m['bounded_region'],'diffuse_change_needs_review')]
    reasons=[reason for ok,reason in checks if not ok]
    return ('review',reasons) if reasons else ('supported',[])


def review_decisions(result,cross,quality,prior_review=None,config=None):
    """Existing alerts are evidence to reconsider; unsupported never means normal."""
    config=config or NeuralConfig();shape=result['coverage'].shape
    strict=result['strict_mask']>0
    cross_support=(cross['score']>=config.grow)&cross['eligible']
    seeds=(cross['score']>=config.seed)&cross_support
    cross_proposal=ndimage.binary_propagation(seeds,mask=cross_support)
    proposals=(strict|result['local_evidence']['proposal']|cross_proposal)&result['coverage']
    outputs={k:np.zeros(shape,np.uint8) for k in ('supported','review','insufficient')}
    if prior_review is not None:outputs['review'][prior_review>0]=255
    component_decisions=[]
    # Keep inherited connected components separate from larger neural proposal
    # envelopes so a broad heatmap cannot enlarge or dilute an old small mark.
    for origin,candidate in [('prior_alarm',strict),('new_proposal',proposals&~strict)]:
        count,labels,stats,_=cv2.connectedComponentsWithStats(np.uint8(candidate),8)
        for label in range(1,count):
            x,y,w,h,area=map(int,stats[label]);sl=np.s_[y:y+h,x:x+w]
            region=labels[sl]==label
            if area<16 and origin!='prior_alarm':continue
            metrics=region_metrics(region,sl,result,cross,quality)
            if not metrics['observed_area_pixels']:continue
            tier,reasons=route_region(metrics,config)
            outputs[tier][sl][region]=255
            component_decisions.append({'origin':origin,'tier':tier,'reasons':reasons,
                'box_rectified_xywh':[x,y,w,h],'proposal_area_pixels':area,**metrics})
    # Mutually exclusive raster decisions; imported prior review never masks an
    # insufficient-evidence decision or a newly supported candidate.
    outputs['review'][(outputs['supported']>0)|(outputs['insufficient']>0)]=0
    union=(outputs['supported']>0)|(outputs['review']>0)|(outputs['insufficient']>0)
    if np.any(strict&~union):raise AssertionError('A prior alarm was silently discarded')
    if prior_review is not None and np.any((prior_review>0)&~union):
        raise AssertionError('A prior review was silently discarded')
    return outputs,component_decisions,proposals
