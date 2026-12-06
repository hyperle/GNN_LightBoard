"""Behavior checks for reference-free inspection; synthetic evidence is not real accuracy."""
from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
from surface_core import (analyze_image, candidate_regions, mutual_scores, pack_cells,
                          rank_correspondence_map, recover_lattice, unpack_cells)
from inspect_surfaces import parse_args, run


def repeated_panel():
    rng=np.random.default_rng(19)
    tile=np.full((48,96,3),(132,94,57),np.uint8)
    # Exactly repeated fine texture plus busbar/finger structure.
    noise=rng.integers(-3,4,tile.shape[:2],dtype=np.int16)
    tile=np.uint8(np.clip(tile.astype(np.int16)+noise[...,None],0,255))
    for x in range(12,96,12):
        cv2.line(tile,(x,0),(x,47),(181,175,170),1)
    tile[:2]=(242,242,242)
    tile[:,:2]=(242,242,242)
    return np.tile(tile,(10,6,1))


class SelfReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def test_lattice_recovers_counts_and_rotated_direction(self):
        image=repeated_panel()
        a=recover_lattice(image)
        b=recover_lattice(np.ascontiguousarray(np.rot90(image)))
        self.assertTrue(a['reliable'])
        self.assertEqual((a['x']['count'],a['y']['count']),(6,10))
        self.assertTrue(b['reliable'])
        self.assertEqual((b['x']['count'],b['y']['count']),(10,6))
        self.assertEqual(b['rotation_quarters'] % 2,1)

    def test_flat_and_unstructured_images_abstain(self):
        for image in [np.full((480,576,3),100,np.uint8),
                      np.random.default_rng(3).integers(0,255,(480,576,3),dtype=np.uint8)]:
            self.assertFalse(recover_lattice(image)['reliable'])
            self.assertEqual(analyze_image(image)['status'],'geometry_uncertain')

    def test_normal_repetition_does_not_force_any_detections(self):
        result=analyze_image(repeated_panel())
        mask,regions=candidate_regions(result['log10_nfa']<=0,result['z'],result['fca'],result['lattice'])
        self.assertEqual(len(regions),0)
        self.assertEqual(np.count_nonzero(mask),0)

    def test_local_occlusion_has_local_response_and_survives_rotation(self):
        image=repeated_panel()
        cx,cy=2*96+43,4*48+24
        cv2.circle(image,(cx,cy),7,(225,220,210),-1)
        result=analyze_image(image)
        self.assertGreater(float(result['z'][cy,cx]),10)
        self.assertLess(float(result['log10_nfa'][cy,cx]),0)
        self.assertGreater(float(result['fca'][cy,cx]),.03)
        self.assertLess(float(np.median(result['z'][20:60,20:90])),2)
        rotated=analyze_image(np.ascontiguousarray(np.rot90(image)))
        restored=np.rot90(rotated['z'],-1)
        self.assertGreater(float(restored[cy,cx]),8)
        np.testing.assert_allclose(np.rot90(rotated['fca'],-1),result['fca'],atol=1e-6)

    def test_occluded_separator_is_not_permanently_masked_out(self):
        image=repeated_panel()
        cx,cy=3*96,4*48+22
        cv2.rectangle(image,(cx-6,cy-7),(cx+6,cy+7),(20,20,20),-1)
        result=analyze_image(image)
        self.assertTrue(result['coverage'][cy,cx])
        self.assertGreater(float(result['z'][cy,cx]),5)

    def test_rank_correspondence_returns_pixel_locations_not_patch_scalar(self):
        features=np.full((9,24,32,3),.3,np.float32)
        features[0,10:13,14:17]=.8
        score=rank_correspondence_map(features)
        self.assertGreater(float(score[0,11,15]),.1)
        self.assertLess(float(score[0,1,1]),1e-6)
        self.assertLess(float(score[1:].max()),1e-6)

    def test_raster_mapping_preserves_rotated_cell_coordinates(self):
        image=np.ascontiguousarray(np.rot90(repeated_panel()))
        pack=pack_cells(image,recover_lattice(image))
        labels=np.stack([np.full((48,128),i+1,np.float32) for i in range(len(pack['records']))])
        raster,coverage=unpack_cells(labels,pack)
        self.assertEqual(raster.shape,image.shape[:2])
        self.assertGreater(coverage.mean(),.96)
        for i,record in enumerate(pack['records']):
            x0,y0,x1,y1=record['box']
            canonical=np.rot90(raster,pack['rotation_quarters'])
            self.assertAlmostEqual(float(canonical[(y0+y1)//2,(x0+x1)//2]),i+1,places=4)


class MutualScoringTests(unittest.TestCase):
    def test_exact_duplicates_do_not_change_independent_reference_scores(self):
        rng=np.random.default_rng(5)
        descriptors=[rng.normal(0,.02,(8,4,12)).astype(np.float32)+.3 for _ in range(5)]
        groups=list('abcde')
        a=mutual_scores(descriptors,groups,reference_limit=10)
        b=mutual_scores(descriptors+[descriptors[1].copy()]*4,groups+['b']*4,reference_limit=10)
        for i in range(5):
            np.testing.assert_allclose(a[i]['score'],b[i]['score'],rtol=1e-5,atol=1e-6)
            refs=b[i]['reference_indices']
            self.assertEqual(len(refs),len(set(groups[j] if j<5 else 'b' for j in refs)))
            self.assertNotIn(i,refs)

    def test_one_visual_group_cannot_provide_independent_references(self):
        d=np.ones((8,4,12),np.float32)
        result=mutual_scores([d]*4,['same']*4)
        self.assertTrue(all(r['score'] is None for r in result))


class RunTests(unittest.TestCase):
    def test_end_to_end_outputs_are_traceable_and_input_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            inputs=base/'input'
            outputs=base/'inspection'
            inputs.mkdir()
            source=inputs/'panel.jpg'
            image=repeated_panel()
            cv2.circle(image,(235,215),7,(225,220,215),-1)
            cv2.imwrite(str(source),image)
            before=hashlib.sha256(source.read_bytes()).hexdigest()
            args=parse_args(['--input',str(inputs),'--output',str(outputs),'--workers','1'])
            with redirect_stdout(io.StringIO()):
                summary=run(args)
            self.assertEqual(summary['analyzed_count'],1)
            self.assertTrue(summary['input_hashes_unchanged'])
            self.assertFalse(summary['labels_used'])
            self.assertFalse(summary['official_deep_feature_MuSc_executed'])
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),before)
            self.assertTrue((outputs/'review.html').exists())
            record=json.loads((outputs/'metadata/panel.json').read_text())
            self.assertEqual(record['cross_image']['status'],'insufficient_independent_visual_groups')
            self.assertEqual(record['physical_identity'],'unknown')
            self.assertFalse(record['statistics']['guaranteed_false_alarm_control'])
            with self.assertRaisesRegex(ValueError,'empty'):
                run(args)


if __name__=='__main__':
    unittest.main()
