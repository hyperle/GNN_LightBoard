"""V4 adaptive reference search and independent proposal channels.

V3 code remains immutable. Missing references represent unknown evidence.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
import cv2
import numpy as np
from scipy import ndimage
from defect_consensus import (ConsensusConfig, texture_modes, select_donors,
    register_reference_bank, score_fixed_bank, conditional_stability,
    candidate_support, local_evidence_cached, describe_consensus, trimmed_mean)
from defect_core import hysteresis_regions
from surface_core import recover_lattice, pack_cells, unpack_cells

VERSION = '0.4.0'

@dataclass(frozen=True)
class AdaptiveConfig:
    attempt_budget: int = 21
    local_seed: float = 4.5
    local_grow: float = 2.5
    local_stability: float = .65
    local_minimum_area: int = 36
    cross_seed: float = 3.5
    cross_grow: float = 2.5


def adaptive_reference_bank(pack, modes, distance, config=None, adaptive=None):
    config = config or ConsensusConfig()
    adaptive = adaptive or AdaptiveConfig()
    indices = select_donors(modes, distance, config)
    bank, variance, valid, records = register_reference_bank(pack, indices, config)
    # Preserve successful initial fits, and replace only rejected slots.
    attempts = [[dict(d, attempt_rank=q+1, original_slot=d['slot'])
                 for q, d in enumerate(r['donors'])] for r in records]
    active = [[dict(d) for d in r['donors'] if d['accepted']] for r in records]
    orders = []
    cursors = np.full(len(modes), config.donors, int)
    for i, mode in enumerate(modes):
        candidates = np.flatnonzero((modes == mode) & (np.arange(len(modes)) != i))
        order = candidates[np.argsort(distance[i, candidates], kind='stable')]
        orders.append(order[:adaptive.attempt_budget])
    for _ in range(max(0, adaptive.attempt_budget-config.donors)):
        next_indices = np.full((len(modes), 1), -1, np.int32)
        target_slots = {}
        for i, order in enumerate(orders):
            empty = np.flatnonzero(~valid[i].any(axis=(1, 2)))
            if len(empty) and cursors[i] < len(order):
                next_indices[i, 0] = order[cursors[i]]
                target_slots[i] = int(empty[0])
                cursors[i] += 1
        if not target_slots:
            break
        b, v, ok, diagnostics = register_reference_bank(pack, next_indices, config)
        for i, slot in target_slots.items():
            donor = dict(diagnostics[i]['donors'][0])
            donor['slot'] = slot
            donor['attempt_rank'] = int(cursors[i])
            attempts[i].append(dict(donor))
            if donor['accepted']:
                bank[i, slot] = b[i, 0]
                variance[i, slot] = v[i, 0]
                valid[i, slot] = ok[i, 0]
                indices[i, slot] = next_indices[i, 0]
                active[i].append(donor)
    for i, record in enumerate(records):
        original_count = record['accepted_reference_count']
        record.update(initial_accepted_reference_count=original_count,
                      accepted_reference_count=len(active[i]), donors=active[i],
                      attempts=attempts[i], attempted_count=len(attempts[i]),
                      possible_same_mode_reference_count=len(orders[i]),
                      search_budget=adaptive.attempt_budget)
        valid_slots = {d['slot'] for d in active[i]}
        for slot in range(config.donors):
            if slot not in valid_slots:
                indices[i, slot] = -1
    return bank, variance, valid, records, indices


def _proposal(local, valid, seed, grow):
    if valid.ndim == 3:
        return np.asarray([_proposal({key:value[i] for key,value in local.items()}, valid[i], seed, grow)
                           for i in range(len(valid))])
    proposal = hysteresis_regions(local['pixel'], local['coherent'],
        local['absolute_difference'], valid, seed=seed, grow=grow)
    return proposal & valid & (local['pixel'] >= grow) & (local['absolute_difference'] >= .012)


def independent_local(pack, adaptive):
    valid = pack['valid'] > 0
    local, normalizers = local_evidence_cached(pack['features'], valid)
    supported = _proposal(local, valid, adaptive.local_seed, adaptive.local_grow)
    evaluated = (local['pixel'] >= adaptive.local_grow) & valid
    supports = []
    for gain, dx, dy in ((.97, 0., 0.), (1.02, .35, -.25)):
        pixels = []
        for image in pack['cells']:
            changed = np.uint8(np.clip(image.astype(np.float32)*gain, 0, 255))
            if dx or dy:
                h, w = image.shape[:2]
                changed = cv2.warpAffine(changed, np.float32([[1,0,dx],[0,1,dy]]), (w,h), borderMode=cv2.BORDER_REFLECT_101)
                changed = cv2.warpAffine(changed, np.float32([[1,0,-dx],[0,1,-dy]]), (w,h), borderMode=cv2.BORDER_REFLECT_101)
            pixels.append(cv2.cvtColor(changed, cv2.COLOR_BGR2LAB))
        changed = np.asarray(pixels, np.float32)/255
        probe, _ = local_evidence_cached(changed, valid, normalizers)
        supports.append((probe['pixel'] >= adaptive.local_grow) & (probe['absolute_difference'] >= .012) & valid)
    local['stability'] = (evaluated.astype(np.float32)+supports[0]+supports[1])/3
    local['stability_evaluated'] = evaluated
    local['proposal'] = supported
    return local


def detect_adaptive(image, config=None, adaptive=None):
    config = config or ConsensusConfig()
    adaptive = adaptive or AdaptiveConfig()
    lattice = recover_lattice(image)
    if not lattice['reliable']:
        return {'status':'geometry_uncertain', 'lattice':lattice, 'config':asdict(config)}
    pack = pack_cells(image, lattice, config.width, config.height)
    modes, distance, mode_info = texture_modes(pack, config)
    bank, variance, valid, registration, indices = adaptive_reference_bank(pack, modes, distance, config, adaptive)
    evidence, normalizers, _, display = score_fixed_bank(pack['features'], bank, variance, valid, modes, config)
    stability, variants, evaluated = conditional_stability(pack, bank, variance, valid, modes, normalizers, evidence, config)
    evidence.update(conditional_stability=stability, stability_evaluated=evaluated.astype(np.float32))
    for i, variant in enumerate(variants):
        evidence[f'perturbed_score_{i+1}'] = variant
    independent = independent_local(pack, adaptive)
    rasters = {}
    for key, value in evidence.items():
        rasters[key], coverage = unpack_cells(value, pack)
    local = {key:unpack_cells(value.astype(np.float32), pack)[0] for key,value in independent.items()}
    local['proposal'] = local['proposal'] > .5
    observed = candidate_support(rasters, coverage, config)
    pitch = lattice['y' if lattice['rotation_quarters']%2 else 'x']['period']
    gap = max(3,min(21,int(round(9*pitch/config.width))|1))
    kernel = np.ones((gap,1) if lattice['rotation_quarters']%2 else (1,gap),np.uint8)
    completed = cv2.morphologyEx(np.uint8(observed),cv2.MORPH_CLOSE,kernel)>0
    inferred = completed & ~observed & (rasters['structure_explained']>=.5) & coverage
    result = {'status':'analyzed','config':asdict(config),'adaptive_config':asdict(adaptive),
        'lattice':lattice,'pack':pack,'mode_info':mode_info,'modes':modes,
        'donor_indices':indices,'registration':registration,'coverage':coverage,
        'evidence':rasters,'local_evidence':local,'observed_mask':observed,
        'inferred_gap_mask':inferred,'mask':observed|inferred,'stability_checked':True,
        'whole_cell_reviews':[]}
    accepted, review, detections, reviews = describe_consensus(result)
    result.update(strict_mask=accepted, strict_review_mask=review,
                  strict_detections=detections, strict_reviews=reviews)
    return result


def fuse_regions(result, cross=None, adaptive=None):
    """Union proposals, then route independent evidence into explicit decisions.

    Cross-image rarity may corroborate but never diagnoses a physical defect.
    No references and low rarity are not synonymous with normal.
    """
    adaptive = adaptive or AdaptiveConfig()
    shape = result['coverage'].shape
    if cross is None:
        cross = {'score':np.zeros(shape,np.float32),'eligible':np.zeros(shape,bool),
                 'raw_distance':np.zeros(shape,np.float32),'backend':'unavailable'}
    local = result['local_evidence']; e = result['evidence']
    cross_support = (cross['score'] >= adaptive.cross_grow) & cross['eligible']
    cross_seed = (cross['score'] >= adaptive.cross_seed) & cross_support
    # Cross-only broad changes remain proposals, even if local background removes
    # a whole-cell offset. They cannot become alerts without local corroboration.
    cross_proposal = ndimage.binary_propagation(cross_seed, mask=cross_support)
    proposal = (result['strict_mask']>0) | local['proposal'] | cross_proposal
    proposal &= result['coverage']
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(proposal),8)
    accepted = np.zeros(shape,np.uint8); review = np.zeros(shape,np.uint8)
    items = []; review_items = []
    strict = result['strict_mask'] > 0
    reference_eligible = e['reference_count'] >= 5
    for label in range(1,count):
        x,y,w,h,area = map(int,stats[label]); region = labels[y:y+h,x:x+w]==label
        sl = np.s_[y:y+h,x:x+w]
        # Exclude any inferred connection when measuring an observed proposal.
        observed = region & ~result['inferred_gap_mask'][sl]
        if not observed.any():
            continue
        n = int(observed.sum())
        ly,lx = np.nonzero(observed)
        eig = np.linalg.eigvalsh(np.cov(np.stack([lx,ly]))) if n>2 else np.ones(2)
        elongation = float(np.sqrt(max(eig[-1],1e-6)/max(eig[0],.25)))
        kind = 'linear_surface_mark' if elongation>=4 and max(w,h)>=14 else 'localized_deposit_or_occluder'
        minimum = 16 if kind=='linear_surface_mark' else adaptive.local_minimum_area
        if n < minimum and not (strict[sl] & observed).any():
            continue  # Raw speckle proposals remain in proposal_masks, not review objects.
        local_score = trimmed_mean(local['pixel'][sl][observed])
        local_stable = float(local['stability'][sl][observed].mean())
        strict_fraction = float(strict[sl][observed].mean())
        ref_fraction = float(reference_eligible[sl][observed].mean())
        ref_votes = float(e['growth_consensus'][sl][observed].mean())
        cross_fraction = float(cross['eligible'][sl][observed].mean())
        cross_score = trimmed_mean(cross['score'][sl][observed]) if cross_fraction else None
        strong_local = (n>=adaptive.local_minimum_area and local_score>=adaptive.local_seed and local_stable>=adaptive.local_stability)
        cross_corroborates = cross_fraction>=.8 and cross_score is not None and cross_score>=adaptive.cross_seed
        reasons = []
        cell_area = result.get('lattice',{}).get('x',{}).get('period',1000)*result.get('lattice',{}).get('y',{}).get('period',1000)
        bounded_region = n <= cell_area*.35
        frozen_cross = cross['backend'].startswith('frozen_')
        if (strict[sl] & observed).any():
            decision = 'multi_reference_supported'
        elif strong_local and cross_corroborates and frozen_cross and bounded_region and min(x,y)>=3 and x+w<shape[1]-3 and y+h<shape[0]-3:
            decision = 'local_and_cross_image_supported'
        else:
            decision = 'review'
            if ref_fraction<.8: reasons.append('reference_evidence_unknown_or_partial')
            elif ref_votes<.7: reasons.append('reference_evidence_disagrees')
            if not strong_local: reasons.append('local_region_support_or_stability_weak')
            if not bounded_region: reasons.append('diffuse_whole_cell_change_needs_review')
            if strong_local and cross_corroborates and not frozen_cross:
                reasons.append('handcrafted_cross_evidence_is_correlated_requires_review')
            if cross_fraction<.8: reasons.append('cross_image_evidence_unavailable_or_partial')
            elif not cross_corroborates: reasons.append('cross_image_rarity_does_not_corroborate')
        # Avoid turning a few inherited pixels into a much larger accepted blob.
        output_region = region if decision=='local_and_cross_image_supported' else (region & strict[sl] if decision=='multi_reference_supported' else region)
        if not output_region.any():
            continue
        item = {'box_rectified_xywh':[x,y,w,h],'appearance_hypothesis':kind,
            'observed_area_pixels':n,'proposal_area_pixels':area,'elongation':elongation,
            'local_score_trimmed_mean':local_score,'local_conditional_stability':local_stable,
            'strict_support_fraction':strict_fraction,'reference_eligible_fraction':ref_fraction,
            'mean_reference_growth_agreement':ref_votes,'cross_eligible_fraction':cross_fraction,
            'cross_score_trimmed_mean':cross_score,'cross_backend':cross['backend'],
            'decision':decision,'review_reasons':reasons,
            'review_priority':'high' if strong_local and cross_corroborates else 'standard',
            'physical_defect_class':'unverified',
            'inferred_pixels_used_for_scoring':False,'probability_calibrated':False,
            'ranking_score':local_score*local_stable*(1+min(cross_score or 0,10)/10)}
        if decision=='review':
            review[sl][output_region]=255;review_items.append(item)
        else:
            accepted[sl][output_region]=255;items.append(item)
            review[sl][region&~output_region]=255
    # Export boxes and counts from the actual accepted mask, never from a larger
    # merged proposal. Otherwise cross-only review regions could make a small
    # inherited detection look like a whole-panel alarm.
    count, accepted_labels, accepted_stats, _ = cv2.connectedComponentsWithStats(accepted,8)
    actual_items=[]
    for label in range(1,count):
        x,y,w,h,area=map(int,accepted_stats[label]);sl=np.s_[y:y+h,x:x+w]
        region=accepted_labels[sl]==label
        observed=region&~result['inferred_gap_mask'][sl]
        if not observed.any():continue
        py,px=np.nonzero(observed)
        eig=np.linalg.eigvalsh(np.cov(np.stack([px,py]))) if len(px)>2 else np.ones(2)
        elongation=float(np.sqrt(max(eig[-1],1e-6)/max(eig[0],.25)))
        kind='linear_surface_mark' if elongation>=4 and max(w,h)>=14 else 'localized_deposit_or_occluder'
        local_score=trimmed_mean(local['pixel'][sl][observed])
        stable=float(local['stability'][sl][observed].mean())
        cross_fraction=float(cross['eligible'][sl][observed].mean())
        cross_score=trimmed_mean(cross['score'][sl][observed]) if cross_fraction else None
        inherited=bool((strict[sl]&observed).any())
        actual_items.append({'box_rectified_xywh':[x,y,w,h],'appearance_hypothesis':kind,
            'observed_area_pixels':int(observed.sum()),'area_pixels':area,
            'inferred_gap_pixels':int((region&result['inferred_gap_mask'][sl]).sum()),
            'elongation':elongation,'local_score_trimmed_mean':local_score,
            'local_conditional_stability':stable,
            'strict_support_fraction':float(strict[sl][observed].mean()),
            'reference_eligible_fraction':float(reference_eligible[sl][observed].mean()),
            'mean_reference_growth_agreement':float(e['growth_consensus'][sl][observed].mean()),
            'cross_eligible_fraction':cross_fraction,'cross_score_trimmed_mean':cross_score,
            'cross_backend':cross['backend'],
            'decision':'multi_reference_supported' if inherited else 'local_and_cross_image_supported',
            'review_reasons':[],'physical_defect_class':'unverified',
            'inferred_pixels_used_for_scoring':False,'probability_calibrated':False,
            'ranking_score':local_score*stable*(1+min(cross_score or 0,10)/10)})
    items=actual_items
    for collection in (items,review_items):
        collection.sort(key=lambda d:d['ranking_score'],reverse=True)
        for i,item in enumerate(collection,1): item['id']=i
    return accepted,review,items,review_items,proposal
