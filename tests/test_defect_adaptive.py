"""V4 behavior tests: abstention, preservation, cross-image isolation and export."""
from dataclasses import replace
from pathlib import Path
import sys,unittest
from unittest.mock import patch
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
from defect_consensus import ConsensusConfig
from defect_adaptive import AdaptiveConfig,adaptive_reference_bank,detect_adaptive,fuse_regions
from cross_image_features import CrossImageBank,exclusion_groups,handcrafted_descriptors,area_pool_features
from surface_core import pack_cells,recover_lattice
from test_surface_inspection import repeated_panel


class AdaptiveReferenceTests(unittest.TestCase):
    def test_failed_donors_are_replaced_without_losing_success_or_crossing_modes(self):
        modes=np.array([0]*6+[1]);dist=np.abs(np.arange(7)[:,None]-np.arange(7)[None,:]).astype(float)
        config=replace(ConsensusConfig(),donors=2,minimum_donors=2)
        def register(pack,indices,config):
            n,k=indices.shape;b=np.zeros((n,k,2,3,3),np.float32);v=b.copy();valid=np.zeros((n,k,2,3),bool);records=[]
            for i in range(n):
                donors=[]
                for slot,j in enumerate(indices[i]):
                    if j<0:continue
                    success=j in (1,4)
                    if success:b[i,slot]=j;v[i,slot]=j/10;valid[i,slot]=True
                    donors.append({'slot':slot,'cell_index':int(j),'accepted':success,'reason':None if success else 'fit_failed'})
                records.append({'cell_index':i,'donors':donors,'accepted_reference_count':sum(d['accepted'] for d in donors)})
            return b,v,valid,records
        with patch('defect_adaptive.register_reference_bank',side_effect=register):
            b,v,valid,records,indices=adaptive_reference_bank({},modes,dist,config,AdaptiveConfig(attempt_budget=5))
        self.assertEqual(set(indices[0]),{1,4})
        self.assertEqual(records[0]['initial_accepted_reference_count'],1)
        self.assertEqual(records[0]['accepted_reference_count'],2)
        self.assertEqual(records[0]['attempted_count'],4)
        self.assertTrue(np.all(b[0,0]==1));self.assertTrue(np.all(v[0,0]==np.float32(.1)))
        self.assertFalse(valid[6].any())
        for i,r in enumerate(records):
            self.assertLessEqual(r['attempted_count'],5)
            self.assertTrue(all(d['cell_index']!=i and modes[d['cell_index']]==modes[i] for d in r['attempts']))


def fusion_result():
    shape=(100,100);one=np.ones(shape,np.float32);zero=np.zeros(shape,np.float32)
    proposal=np.zeros(shape,bool);proposal[25:40,25:40]=True
    return {'coverage':np.ones(shape,bool),'strict_mask':np.zeros(shape,np.uint8),
        'inferred_gap_mask':np.zeros(shape,bool),
        'local_evidence':{'proposal':proposal,'pixel':one*6,'stability':one},
        'evidence':{'reference_count':zero,'growth_consensus':zero}}


class FusionTests(unittest.TestCase):
    def test_strong_local_with_missing_reference_remains_review_not_normal(self):
        r=fusion_result();m,review,items,reviews,p=fuse_regions(r)
        self.assertFalse(m.any());self.assertTrue(review[30,30]);self.assertTrue(p[30,30])
        self.assertFalse(items)
        self.assertIn('reference_evidence_unknown_or_partial',reviews[0]['review_reasons'])

    def test_missing_cross_features_cannot_become_positive_evidence(self):
        r=fusion_result();shape=r['coverage'].shape
        cross={'score':np.full(shape,100,np.float32),'eligible':np.zeros(shape,bool),'backend':'missing'}
        m,_,items,_,_=fuse_regions(r,cross)
        self.assertFalse(m.any());self.assertFalse(items)

    def test_cross_only_whole_region_can_be_proposed_without_local_response(self):
        r=fusion_result();r['local_evidence']['proposal'][:]=False;r['local_evidence']['pixel'][:]=0
        shape=r['coverage'].shape;score=np.zeros(shape,np.float32);score[20:60,20:60]=6
        cross={'score':score,'eligible':np.ones(shape,bool),'backend':'test_features'}
        m,review,_,reviews,p=fuse_regions(r,cross)
        self.assertFalse(m.any());self.assertTrue(p[30,30]);self.assertTrue(review[30,30])

    def test_two_available_channels_can_corroborate_and_inferred_pixels_are_excluded(self):
        r=fusion_result();r['inferred_gap_mask'][25,25:40]=True;shape=r['coverage'].shape
        score=np.zeros(shape,np.float32);score[25:40,25:40]=6
        cross={'score':score,'eligible':np.ones(shape,bool),'backend':'frozen_test_features'}
        m,_,items,_,_=fuse_regions(r,cross)
        self.assertTrue(m[30,30]);self.assertEqual(items[0]['observed_area_pixels'],210)
        self.assertFalse(items[0]['inferred_pixels_used_for_scoring'])

    def test_handcrafted_support_prioritizes_review_without_claiming_independent_confirmation(self):
        r=fusion_result();shape=r['coverage'].shape;score=np.zeros(shape,np.float32);score[25:40,25:40]=6
        cross={'score':score,'eligible':np.ones(shape,bool),'backend':'handcrafted_lab_gradient_two_scale'}
        m,review,items,reviews,_=fuse_regions(r,cross)
        self.assertFalse(m.any());self.assertTrue(review[30,30]);self.assertFalse(items)
        self.assertEqual(reviews[0]['review_priority'],'high')

    def test_inherited_strict_pixels_survive_a_large_merged_proposal(self):
        r=fusion_result();r['strict_mask'][30:32,30:32]=255
        r['local_evidence']['proposal'][5:90,5:90]=True
        m,review,items,_,_=fuse_regions(r)
        np.testing.assert_array_equal(m,r['strict_mask'])
        self.assertTrue(review[50,50]);self.assertEqual(items[0]['decision'],'multi_reference_supported')


class CrossImageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1);image=repeated_panel()
        cls.pack=pack_cells(image,recover_lattice(image),192,72)

    def entries(self,count=7):
        n=len(self.pack['cells']);rng=np.random.default_rng(11)
        return [{'id':str(i),'profile':np.tile(np.eye(1,12,0,dtype=np.float32),(n,1)),
                 'descriptors':np.zeros((n,4,8,18),np.float32),'signature':rng.normal(size=64)} for i in range(count)]

    def test_cross_references_exclude_self_and_possible_duplicate_family(self):
        entries=self.entries();entries[1]['signature']=entries[0]['signature'].copy()
        bank=CrossImageBank(entries);out=bank.score(0,self.pack)
        self.assertNotIn(0,out['reference_image_indices']);self.assertNotIn(1,out['reference_image_indices'])
        self.assertTrue(out['eligible'].any());self.assertFalse(out['score'].any())
        self.assertFalse(out['physical_component_identity_verified'])

    def test_fewer_than_five_independent_images_are_explicitly_unassessed(self):
        bank=CrossImageBank(self.entries(5));out=bank.score(0,self.pack)
        self.assertFalse(out['eligible'].any());self.assertEqual(len(out['reference_image_indices']),4)

    def test_dense_feature_pooling_handles_high_channel_count_and_fractional_grid(self):
        rng=np.random.default_rng(12);features=rng.normal(size=(16,16,768)).astype(np.float32)
        pooled=area_pool_features(features,5,4)
        self.assertEqual(pooled.shape,(4,5,768))
        for c in (0,383,767):
            expected=cv2.resize(features[...,c],(5,4),interpolation=cv2.INTER_AREA)
            np.testing.assert_allclose(pooled[...,c],expected,atol=1e-6)

    def test_descriptor_retains_whole_cell_darkening_relative_to_other_cells(self):
        cells=self.pack['cells'].copy();normal=handcrafted_descriptors(cells)
        cells[10]=np.uint8(cells[10].astype(np.float32)*.5)
        changed=handcrafted_descriptors(cells)
        self.assertGreater(float(np.abs(changed[10]-normal[10]).mean()),.01)
        self.assertTrue(np.isfinite(changed).all())


class PipelineTests(unittest.TestCase):
    def test_known_clean_repetition_does_not_alert_or_collapse_coverage(self):
        cv2.setNumThreads(1);r=detect_adaptive(repeated_panel());m,_,items,_,_=fuse_regions(r)
        self.assertFalse(m.any());self.assertFalse(items)
        eligible=r['evidence']['reference_count']>=5
        self.assertGreater(float(eligible[r['coverage']].mean()),.8)


if __name__=='__main__':unittest.main()
