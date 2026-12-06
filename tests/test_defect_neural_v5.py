"""Behavior checks for L2 units, actual-noise contracts and conservative review."""
from dataclasses import replace
from pathlib import Path
import sys,unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
from cross_image_features import CrossImageBank
from defect_neural_v5 import (NeuralConfig,NeuralCrossBank,score_normalization,
                              quality_assessment,route_region,review_decisions,measured_distance_nuisance)
from prepare_neural_perturbations_v5 import perturb_cells,VARIANTS
from surface_core import pack_cells,recover_lattice
from test_surface_inspection import repeated_panel


def good_metrics():
    return {'observed_area_pixels':225,'local_score':6.,'local_stability':1.,
            'neural_coverage':1.,'neural_score':6.,'neural_stability':1.,
            'quality':1.,'clipped_fraction':0.,'frame_fraction':0.,
            'repeated_line_fraction':0.,'joint_support_fraction':1.,
            'neural_resolution_limited':False,'bounded_region':True}


def fusion_example():
    shape=(100,100);one=np.ones(shape,np.float32);zero=np.zeros(shape,np.float32)
    strict=np.zeros(shape,np.uint8);strict[25:40,25:40]=255
    result={'coverage':np.ones(shape,bool),'strict_mask':strict,'inferred_gap_mask':np.zeros(shape,bool),
            'local_evidence':{'pixel':one*6,'stability':one,'proposal':strict>0},
            'lattice':{'x':{'period':30.},'y':{'period':30.}}}
    cross={'eligible':np.ones(shape,bool),'score':one*6,'stability':one}
    quality={'maps':{'reliability':one,'clipped':zero,'frame':zero,'repeated_lines':zero}}
    return result,cross,quality


class ScaleTests(unittest.TestCase):
    def test_noise_is_measured_in_scored_distance_not_feature_vector_displacement(self):
        raw=np.array([.2,.3],np.float32);ok=np.ones(2,bool)
        # A changed feature vector can keep its nearest-reference distance:
        # it must not induce a spurious large score-noise floor.
        noise=measured_distance_nuisance(raw,ok,[(raw.copy(),ok.copy()),(raw.copy(),ok.copy())])
        np.testing.assert_array_equal(noise,np.zeros_like(raw))
        changed=raw+np.array([.01,.04],np.float32)
        noise=measured_distance_nuisance(raw,ok,[(changed,ok.copy()),(changed,ok.copy())])
        np.testing.assert_allclose(noise,[.01,.04],atol=1e-7)

    def test_joint_distance_and_noise_unit_change_does_not_change_score(self):
        raw=np.linspace(.2,.8,128,dtype=np.float32).reshape(4,4,8)
        raw[0,0,0]=1.6
        ok=np.ones_like(raw,bool);noise=np.full_like(raw,.03)
        a,_=score_normalization(raw,ok,noise)
        b,_=score_normalization(raw*23,ok,noise*23,config=replace(NeuralConfig(),numeric_distance_floor=23e-5))
        np.testing.assert_allclose(a,b,atol=3e-6)

    def test_scale_cannot_be_below_actual_local_perturbation_distance(self):
        raw=np.ones((4,4,8),np.float32)*.3;noise=np.ones_like(raw)*.02
        raw[0,0,0]=1;noise[0,0,0]=.5
        score,fit=score_normalization(raw,np.ones_like(raw,bool),noise)
        self.assertGreaterEqual(float(fit['scale'][0,0,0]),.5)
        self.assertLessEqual(float(score[0,0,0]),1.41)

    def test_contexts_separate_bright_structural_background_from_surface(self):
        raw=np.concatenate([np.ones(64)*.2,np.ones(64)*.8]).astype(np.float32)
        context=np.repeat(np.arange(2,dtype=np.uint8),64)
        score,fit=score_normalization(raw,np.ones(128,bool),np.ones(128,np.float32)*.01,context)
        self.assertFalse(score.any())
        self.assertAlmostEqual(fit['context_statistics']['0']['center_l2'],.2,places=6)
        self.assertAlmostEqual(fit['context_statistics']['1']['center_l2'],.8,places=6)

    def test_missing_references_never_become_high_scores(self):
        raw=np.ones((2,4,8),np.float32)*100;ok=np.zeros_like(raw,bool)
        score,_=score_normalization(raw,ok,np.ones_like(raw))
        self.assertFalse(score.any())

    def test_probe_uses_frozen_center_and_scale(self):
        raw=np.ones(64,np.float32)*.2;ok=np.ones(64,bool);noise=np.ones(64,np.float32)*.05
        _,fit=score_normalization(raw,ok,noise)
        changed,_=score_normalization(raw+.2,ok,noise,fitted=fit)
        np.testing.assert_allclose(changed,4.,atol=1e-6)

    def test_sparse_context_reports_fallback_and_bad_noise_is_rejected(self):
        raw=np.arange(64,dtype=np.float32)/64;ok=np.ones(64,bool);noise=np.ones_like(raw)*.01
        context=np.zeros(64,np.uint8);context[0]=3
        _,fit=score_normalization(raw,ok,noise,context)
        self.assertTrue(fit['context_statistics']['3']['fallback_to_image_pool'])
        noise[0]=np.nan
        with self.assertRaises(ValueError):score_normalization(raw,ok,noise)


class NeuralReferenceTests(unittest.TestCase):
    def entries(self,count=7):
        rng=np.random.default_rng(902)
        features=np.zeros((3,4,8,768),np.float32);features[...,0]=1
        return [{'id':str(i),'descriptors':features.copy(),
                 'profile':np.tile(np.eye(1,8,0,dtype=np.float32),(3,1)),
                 'signature':rng.normal(size=64).astype(np.float32)} for i in range(count)]

    def test_l2_distance_is_not_dimension_divided_rms(self):
        entries=self.entries()
        for e in entries[1:]:e['descriptors'][...,0]=0;e['descriptors'][...,1]=1
        probes=[[e['descriptors'].copy(),e['descriptors'].copy()] for e in entries]
        bank=NeuralCrossBank(entries,probes)
        raw,ok=bank.distances(0,entries[0]['descriptors'],bank.donors(0))
        self.assertTrue(ok.all());np.testing.assert_allclose(raw,np.sqrt(2),atol=1e-6)

    def test_self_and_duplicate_group_are_excluded(self):
        entries=self.entries();entries[1]['signature']=entries[0]['signature'].copy()
        probes=[[e['descriptors'].copy(),e['descriptors'].copy()] for e in entries]
        bank=NeuralCrossBank(entries,probes)
        self.assertNotIn(0,bank.donors(0));self.assertNotIn(1,bank.donors(0))
        self.assertEqual(len(bank.donors(0)),5)

    def test_fewer_than_five_independent_references_are_unknown(self):
        entries=self.entries(5);probes=[[e['descriptors'].copy(),e['descriptors'].copy()] for e in entries]
        bank=NeuralCrossBank(entries,probes)
        raw,ok=bank.distances(0,entries[0]['descriptors'],bank.donors(0))
        self.assertFalse(ok.any());self.assertFalse(raw.any())

    def test_pixel_eligibility_matches_previous_backend_at_invalid_cell_borders(self):
        entries=self.entries();probes=[[e['descriptors'].copy(),e['descriptors'].copy()] for e in entries]
        valid=np.ones((3,12,24),np.uint8);valid[:,:,:2]=0;valid[:,-1]=0
        records=[{'shift':[.35,-.2], 'box':[i*24,0,(i+1)*24,12],
                  'bounds':[float(i*24),0.,float((i+1)*24),12.]} for i in range(3)]
        pack={'valid':valid,'records':records,'rotated_shape':(12,72),'rotation_quarters':0}
        quality={'contexts':np.zeros((3,4,8),np.uint8),
                 'maps':{'reliability':np.ones((12,72),np.float32)}}
        old=CrossImageBank(entries,backend='frozen_dinov2_vits14').score(0,pack)
        new=NeuralCrossBank(entries,probes).score(0,pack,quality)
        np.testing.assert_array_equal(old['eligible'],new['eligible'])

    def test_missing_or_wrong_perturbation_features_fail_instead_of_fallback(self):
        entries=self.entries();probes=[[e['descriptors'].copy()] for e in entries]
        with self.assertRaises(ValueError):NeuralCrossBank(entries,probes)


class DecisionTests(unittest.TestCase):
    def test_two_strong_stable_channels_can_support_candidate(self):
        tier,reasons=route_region(good_metrics());self.assertEqual(tier,'supported');self.assertFalse(reasons)

    def test_missing_neural_evidence_is_insufficient_not_normal(self):
        m=good_metrics();m['neural_coverage']=.1
        self.assertEqual(route_region(m)[0],'insufficient')

    def test_neural_disagreement_revises_old_alarm_to_review(self):
        result,cross,quality=fusion_example();cross['score'][:]=0
        masks,decisions,_=review_decisions(result,cross,quality)
        self.assertFalse(masks['supported'].any());self.assertTrue(masks['review'][30,30])
        self.assertEqual(decisions[0]['origin'],'prior_alarm')
        self.assertIn('neural_evidence_does_not_corroborate',decisions[0]['reasons'])

    def test_saturated_or_low_quality_candidate_is_retained_with_unknown_tier(self):
        result,cross,quality=fusion_example();quality['maps']['clipped'][25:40,25:40]=1
        masks,_,_=review_decisions(result,cross,quality)
        self.assertFalse(masks['supported'].any());self.assertTrue(masks['insufficient'][30,30])

    def test_small_mark_is_kept_for_review_when_neural_resolution_is_insufficient(self):
        m=good_metrics();m['neural_resolution_limited']=True
        tier,reasons=route_region(m);self.assertEqual(tier,'review')
        self.assertIn('neural_resolution_insufficient_for_small_region',reasons)

    def test_unstable_neural_response_cannot_promote(self):
        m=good_metrics();m['neural_stability']=2/3
        self.assertEqual(route_region(m)[0],'review')

    def test_tiers_are_disjoint_and_all_prior_evidence_is_retained(self):
        result,cross,quality=fusion_example();prior=np.zeros_like(result['strict_mask']);prior[28:65,28:65]=255
        masks,_,_=review_decisions(result,cross,quality,prior)
        union=sum((m>0).astype(np.uint8) for m in masks.values())
        self.assertLessEqual(int(union.max()),1)
        self.assertTrue(np.all(union[result['strict_mask']>0]==1))
        self.assertTrue(np.all(union[prior>0]==1))

    def test_large_cross_proposal_cannot_enlarge_inherited_alarm_as_supported(self):
        result,cross,quality=fusion_example()
        result['local_evidence']['pixel'][:]=0;result['local_evidence']['pixel'][25:40,25:40]=6
        masks,decisions,_=review_decisions(result,cross,quality)
        np.testing.assert_array_equal(masks['supported'],result['strict_mask'])
        self.assertTrue(masks['review'][60,60])


class QualityAndPerturbationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cv2.setNumThreads(1)

    def test_quality_is_soft_and_bounded_and_flags_frame(self):
        image=repeated_panel();pack=pack_cells(image,recover_lattice(image),192,72)
        quality=quality_assessment(image,pack);maps=quality['maps']
        self.assertGreaterEqual(float(maps['reliability'].min()),0)
        self.assertLessEqual(float(maps['reliability'].max()),1)
        frame=maps['frame']>.5;interior=(maps['frame']<.1)&(maps['cell_edge']<.1)&(maps['repeated_lines']<.1)
        self.assertTrue(frame.any());self.assertTrue(interior.any())
        self.assertLess(float(maps['reliability'][frame].mean()),float(maps['reliability'][interior].mean()))
        self.assertFalse(quality['physical_reflection_identification'])

    def test_actual_image_perturbations_are_deterministic_same_shape_and_nontrivial(self):
        cell=np.tile(np.arange(192,dtype=np.uint8)[None,:,None],(72,1,3))
        cells=np.stack([cell,cell])
        for variant in VARIANTS:
            a=perturb_cells(cells,variant);b=perturb_cells(cells,variant)
            self.assertEqual(a.shape,cells.shape);self.assertEqual(a.dtype,np.uint8)
            np.testing.assert_array_equal(a,b);self.assertTrue(np.any(a!=cells))
        with self.assertRaises(ValueError):perturb_cells(cells,'unknown')


if __name__=='__main__':unittest.main()
