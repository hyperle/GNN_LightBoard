"""Known synthetic defects and normal nuisance changes; not real-world accuracy."""
from __future__ import annotations
import sys
from pathlib import Path
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
from defect_core import detect_defects, describe_defects, hysteresis_regions
from test_surface_inspection import repeated_panel


class DefectDetectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def test_clean_repetition_has_no_local_defect(self):
        image=repeated_panel()
        r=detect_defects(image)
        mask,_,detections,_=describe_defects(r)
        self.assertFalse(mask.any())
        self.assertEqual(detections,[])
        for i,record in enumerate(r['registration']):
            self.assertTrue(all(d['index']!=i for d in record['donors']))

    def test_faint_local_deposit_is_detected(self):
        image=repeated_panel()
        yy,xx=np.indices(image.shape[:2])
        spot=((xx-235)/11)**2+((yy-215)/7)**2<=1
        image[spot]=np.uint8(image[spot]*.75+np.array([205,220,235])*.25)
        r=detect_defects(image)
        mask,_,detections,_=describe_defects(r)
        self.assertGreater((mask[spot]>0).mean(),.3)
        self.assertTrue(detections)

    def test_interrupted_white_separator_is_not_a_permanent_exclusion(self):
        image=repeated_panel()
        image[205:223,282:294]=(18,18,18)
        r=detect_defects(image)
        mask,uncertain,detections,_=describe_defects(r)
        self.assertGreater((mask[207:221,284:292]>0).mean(),.25)
        self.assertTrue(detections)

    def test_diagonal_dark_surface_mark_is_preserved(self):
        image=repeated_panel()
        cv2.line(image,(215,205),(250,230),(8,8,8),2)
        r=detect_defects(image)
        mask,_,detections,_=describe_defects(r)
        self.assertGreater(np.count_nonzero(mask[200:235,210:255]),25)
        self.assertTrue(any(d['appearance_hypothesis']=='linear_surface_mark' for d in detections))

    def test_whole_cell_change_is_reviewed_when_local_background_absorbs_it(self):
        image=repeated_panel()
        image[194:238,290:382]=np.uint8(image[194:238,290:382]*.45)
        r=detect_defects(image)
        self.assertTrue(r['whole_cell_reviews'])
        self.assertTrue(any('not_separable' in d['reason'] for d in r['whole_cell_reviews']))

    def test_known_normal_affine_finger_variation_is_not_reported_as_defect(self):
        from validate_defects import nuisance_panel
        r=detect_defects(nuisance_panel())
        mask,_,detections,_=describe_defects(r)
        self.assertFalse(mask.any())
        self.assertFalse(detections)

    def test_geometry_failure_abstains(self):
        r=detect_defects(np.full((480,576,3),100,np.uint8))
        self.assertEqual(r['status'],'geometry_uncertain')
        self.assertNotIn('mask',r)

    def test_hysteresis_rejects_unseeded_noise(self):
        z=np.ones((50,60),np.float32)*2.5
        mask=hysteresis_regions(z,z,np.full(z.shape,.02),np.ones(z.shape,bool))
        self.assertFalse(mask.any())

    def test_rotation_preserves_local_evidence_and_masks(self):
        image=repeated_panel()
        cv2.circle(image,(235,215),8,(220,210,205),-1)
        a=detect_defects(image)
        b=detect_defects(np.ascontiguousarray(np.rot90(image)))
        np.testing.assert_allclose(a['evidence']['pixel'],np.rot90(b['evidence']['pixel'],-1),atol=1e-5)
        np.testing.assert_array_equal(a['mask'],np.rot90(b['mask'],-1))


class DefectOutputTests(unittest.TestCase):
    def test_full_run_produces_masks_csv_and_preserves_input(self):
        import hashlib,json,tempfile
        from contextlib import redirect_stdout
        import io
        from detect_defects import parse_args,run
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);inputs=root/'photos';inputs.mkdir()
            source=inputs/'sample.jpg'
            image=repeated_panel();cv2.circle(image,(235,215),8,(230,225,215),-1)
            cv2.imwrite(str(source),image)
            before=hashlib.sha256(source.read_bytes()).hexdigest()
            args=parse_args(['--input',str(inputs),'--output',str(root/'out'),'--workers','1',
                             '--baseline',str(root/'missing_baseline')])
            with redirect_stdout(io.StringIO()):
                summary=run(args)
            self.assertTrue(summary['inputs_unchanged'])
            self.assertFalse(summary['physical_defect_classes_verified'])
            self.assertEqual(before,hashlib.sha256(source.read_bytes()).hexdigest())
            record=json.loads((root/'out/metadata/sample.json').read_text())
            mask=cv2.imread(str(root/'out/masks/sample.png'),cv2.IMREAD_GRAYSCALE)>0
            inferred=cv2.imread(str(root/'out/inferred_masks/sample.png'),cv2.IMREAD_GRAYSCALE)>0
            self.assertTrue(np.all(~inferred|mask))
            self.assertEqual(len(record['detections']),summary['local_candidate_count'])
            self.assertTrue((root/'out/detections.csv').is_file())
            self.assertTrue((root/'out/review.html').is_file())
            with self.assertRaisesRegex(ValueError,'empty'):
                run(args)

if __name__=='__main__':
    unittest.main()
