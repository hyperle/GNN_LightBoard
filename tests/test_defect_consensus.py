"""V3 reference, uncertainty and region-behavior regressions; no real accuracy claims."""
from dataclasses import asdict
from pathlib import Path
import sys
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
from defect_consensus import (ConsensusConfig,detect_consensus,describe_consensus,
    masked_quantile,reference_evidence,region_statistics,select_donors,summarize_references)
from test_surface_inspection import repeated_panel


class ReferenceTests(unittest.TestCase):
    def test_only_same_mode_other_cells_can_be_references(self):
        modes=np.array([0]*8+[1]*4)
        distance=np.abs(np.arange(12)[:,None]-np.arange(12)[None,:]).astype(float)
        donors=select_donors(modes,distance,ConsensusConfig())
        for i,row in enumerate(donors):
            valid=row[row>=0]
            self.assertNotIn(i,valid)
            self.assertTrue(np.all(modes[valid]==modes[i]))
        self.assertTrue(np.all((donors[8:]>=0).sum(axis=1)<5))

    def test_one_bad_reference_cannot_create_anomaly_consensus(self):
        scores=np.ones((1,7,3,4),np.float32)*.5
        scores[:,0]=100
        result=summarize_references(scores,scores,np.ones_like(scores,bool),ConsensusConfig())
        np.testing.assert_allclose(result['pixel'],.5)
        self.assertLess(float(result['consensus'].max()),.2)

    def test_single_contaminated_reference_does_not_hide_strong_consensus(self):
        scores=np.full((1,7,3,4),6,np.float32);scores[:,0]=0
        result=summarize_references(scores,scores,np.ones_like(scores,bool),ConsensusConfig())
        self.assertGreater(float(result['pixel'].min()),5)
        self.assertGreater(float(result['consensus'].min()),.8)

    def test_insufficient_references_are_explicitly_ineligible(self):
        scores=np.full((1,7,3,4),8,np.float32)
        valid=np.ones_like(scores,bool);valid[:,3:]=False
        result=summarize_references(scores,scores,valid,ConsensusConfig())
        self.assertFalse(result['reference_eligible'].any())
        self.assertEqual(float(result['reference_count'].max()),3)

    def test_vectorized_order_statistics_match_quantile_with_missing_donors(self):
        rng=np.random.default_rng(6)
        values=rng.normal(size=(2,7,5,6)).astype(np.float32)
        valid=rng.random(values.shape)>.3
        valid[:,0]=True
        for q in [.25,.3,.5,.75]:
            expected=np.nanquantile(np.where(valid,values,np.nan),q,axis=1)
            np.testing.assert_allclose(masked_quantile(values,valid,q),expected,atol=1e-6)
        self.assertFalse(masked_quantile(values,np.zeros_like(valid),.3).any())

    def test_registration_variance_reduces_only_uncertain_location_evidence(self):
        features=np.full((8,8,12,3),.3,np.float32);features[0,4,5]=.7
        bank=np.full((8,7,8,12,3),.3,np.float32)
        valid=np.ones((8,7,8,12),bool);modes=np.zeros(8,int);config=ConsensusConfig()
        clear,normalizers,_=reference_evidence(features,bank,np.zeros_like(bank),valid,modes,config)
        variance=np.zeros_like(bank);variance[:,:,4,5]=.09
        uncertain,_,_=reference_evidence(features,bank,variance,valid,modes,config,normalizers)
        self.assertLess(float(uncertain['pixel'][0,4,5]),float(clear['pixel'][0,4,5])*.2)
        self.assertEqual(float(uncertain['pixel'][0,1,1]),float(clear['pixel'][0,1,1]))


def evidence(shape,score=5.,stability=1.):
    return {'pixel':np.full(shape,score,np.float32),'coherent':np.full(shape,score,np.float32),
        'growth_consensus':np.ones(shape,np.float32),'consensus':np.ones(shape,np.float32),
        'reference_count':np.full(shape,7,np.float32),'reference_disagreement':np.zeros(shape,np.float32),
        'conditional_stability':np.full(shape,stability,np.float32),
        'signed_luminance':np.full(shape,-.2,np.float32)}


def fake_result(line=False,stability=1.):
    shape=(80,80);mask=np.zeros(shape,bool)
    mask[30:50,30:31]=True if line else False
    if not line:
        mask[30:37,30:36]=True
    return {'config':asdict(ConsensusConfig()),'mask':mask,'observed_mask':mask,
        'inferred_gap_mask':np.zeros(shape,bool),'evidence':evidence(shape,stability=stability),
        'stability_checked':True,'lattice':{'x':{'period':40},'y':{'period':40},'rotation_quarters':0}}


class RegionTests(unittest.TestCase):
    def test_extreme_peak_does_not_dominate_trimmed_region_ranking(self):
        e=evidence((12,12),score=2.6);observed=np.zeros((12,12),bool);observed[:10,:10]=True
        e['pixel'][0,0]=1000
        a=region_statistics(e,observed)
        self.assertAlmostEqual(a['score_trimmed_mean'],2.6,places=4)
        e['pixel'][10:]=5000
        b=region_statistics(e,observed)
        self.assertEqual(a,b)
        self.assertFalse(a['inferred_pixels_used_for_scoring'])

    def test_unstable_region_moves_to_review_with_reason(self):
        mask,review,detections,reviews=describe_consensus(fake_result(stability=.1))
        self.assertFalse(mask.any());self.assertTrue(review.any());self.assertFalse(detections)
        self.assertIn('unstable_under_fixed_reference_perturbations',reviews[0]['review_reasons'])

    def test_thin_dark_mark_uses_its_own_observed_area_and_stability_limits(self):
        mask,_,detections,_=describe_consensus(fake_result(line=True,stability=.5))
        self.assertEqual(int((mask>0).sum()),20)
        self.assertEqual(detections[0]['appearance_hypothesis'],'linear_surface_mark')


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def test_clean_repetition_can_have_zero_candidates(self):
        r=detect_consensus(repeated_panel())
        mask,_,detections,_=describe_consensus(r)
        self.assertFalse(mask.any());self.assertFalse(detections)
        for i,row in enumerate(r['donor_indices']):
            self.assertNotIn(i,row)

    def test_faint_local_mark_is_not_deleted_with_small_responses(self):
        image=repeated_panel();yy,xx=np.indices(image.shape[:2])
        spot=((xx-235)/11)**2+((yy-215)/7)**2<=1
        image[spot]=np.uint8(.75*image[spot]+.25*np.array([205,220,235]))
        r=detect_consensus(image);mask,_,detections,_=describe_consensus(r)
        self.assertTrue(detections)
        self.assertGreater(float((mask[spot]>0).mean()),.2)
        self.assertTrue(all(not d['inferred_pixels_used_for_scoring'] for d in detections))
        tested=r['evidence']['stability_evaluated']>.5
        self.assertTrue(tested.any())
        self.assertGreater(float(np.abs(r['evidence']['perturbed_score_2'][tested]-r['evidence']['pixel'][tested]).max()),1e-3)

    def test_geometry_failure_abstains(self):
        r=detect_consensus(np.full((480,576,3),100,np.uint8))
        self.assertEqual(r['status'],'geometry_uncertain')
        self.assertNotIn('mask',r)



class OutputTests(unittest.TestCase):
    def test_direct_jpg_exports_no_html_and_keeps_unknowns_and_observation_masks(self):
        import hashlib,json,tempfile,io
        from contextlib import redirect_stdout
        from detect_defects_v3 import parse_args,run
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);inputs=root/'input';inputs.mkdir()
            source=inputs/'panel.jpg';image=repeated_panel();cv2.circle(image,(235,215),8,(220,215,210),-1)
            cv2.imwrite(str(source),image);digest=hashlib.sha256(source.read_bytes()).hexdigest()
            output=root/'output';args=parse_args(['--input',str(inputs),'--output',str(output),'--workers','1','--baseline',str(root/'absent')])
            with redirect_stdout(io.StringIO()):
                summary=run(args)
            self.assertFalse(list(output.glob('*.html')))
            self.assertFalse(summary['html_generated'])
            self.assertTrue((output/'comparisons/panel.jpg').exists())
            self.assertTrue((output/'unassessed_masks/panel.png').exists())
            record=json.loads((output/'metadata/panel.json').read_text())
            self.assertEqual(record['defect_count'],summary['local_candidate_count'])
            self.assertEqual(digest,hashlib.sha256(source.read_bytes()).hexdigest())
            mask=cv2.imread(str(output/'masks/panel.png'),0)>0
            inferred=cv2.imread(str(output/'inferred_masks/panel.png'),0)>0
            self.assertTrue(np.all(~inferred|mask))
            self.assertTrue(all(not r['inferred_pixels_used_for_scoring'] for r in record['detections']))
            with self.assertRaisesRegex(ValueError,'empty'):
                run(args)

if __name__=='__main__':
    unittest.main()
