"""Asset integrity and truthful readiness behavior; no pretrained stand-ins."""
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch
import io,json,sys,tempfile,unittest,urllib.error,zipfile
sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
from prepare_dinov2_assets import extract_source,inspect_assets,main,WEIGHTS_NAME
from smoke_dinov2 import run,parse_args


def make_present_assets(root):
    (root/'dinov2/dinov2/models').mkdir(parents=True)
    (root/'dinov2/hubconf.py').write_text('# test source marker only\n')
    (root/'dinov2/dinov2/models/vision_transformer.py').write_text('# test source marker only\n')
    with (root/WEIGHTS_NAME).open('wb') as f:
        f.truncate(10_000_001)  # File presence fixture, never loaded as model weights.


class AssetTests(unittest.TestCase):
    def test_source_archive_is_validated_before_escaping_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);archive=root/'source.zip'
            with zipfile.ZipFile(archive,'w') as z:
                z.writestr('dinov2-main/hubconf.py','# source\n')
                z.writestr('../escape.py','raise RuntimeError()')
            with self.assertRaisesRegex(ValueError,'archive path'):extract_source(archive,root/'repo')
            self.assertFalse((root/'repo').exists())
            self.assertFalse((root.parent/'escape.py').exists())

    def test_valid_source_archive_is_placed_under_expected_local_repo(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);archive=root/'source.zip'
            with zipfile.ZipFile(archive,'w') as z:
                z.writestr('dinov2-main/hubconf.py','# source\n')
                z.writestr('dinov2-main/dinov2/models/vision_transformer.py','# source\n')
            extract_source(archive,root/'repo')
            self.assertTrue((root/'repo/dinov2/models/vision_transformer.py').is_file())
            with self.assertRaisesRegex(ValueError,'overwrite'):extract_source(archive,root/'repo')

    def test_missing_or_tiny_checkpoint_does_not_qualify_as_resource_ready(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);make_present_assets(root)
            (root/WEIGHTS_NAME).write_bytes(b'<html>not weights</html>')
            report=inspect_assets(root)
            self.assertFalse(report['resource_files_present'])
            self.assertIn('weights_too_small_for_vits14',report['missing'])
            self.assertFalse(report['pretrained_model_verified'])

    def test_file_presence_is_never_claimed_as_pretrained_execution(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);make_present_assets(root)
            report=inspect_assets(root)
            self.assertTrue(report['resource_files_present'])
            self.assertFalse(report['pretrained_model_verified'])
            self.assertFalse(report['neural_features_executed'])

    def test_tampering_does_not_replace_previous_integrity_baseline(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);make_present_assets(root)
            with redirect_stdout(io.StringIO()):self.assertEqual(main(['--output',str(root)]),0)
            baseline=(root/'assets_status.json').read_bytes()
            (root/'dinov2/hubconf.py').write_text('# changed source\n')
            for _ in range(2):
                with redirect_stdout(io.StringIO()):self.assertEqual(main(['--output',str(root)]),3)
                self.assertEqual((root/'assets_status.json').read_bytes(),baseline)
            failure=json.loads((root/'assets_check_failure.json').read_text())
            self.assertFalse(failure['neural_features_executed'])

    def test_network_failure_records_source_and_weights_and_never_falls_back(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch('prepare_dinov2_assets.download',side_effect=urllib.error.URLError('DNS unavailable')):
                with redirect_stdout(io.StringIO()):code=main(['--fetch','--output',temporary])
            self.assertEqual(code,3)
            report=json.loads((Path(temporary)/'assets_status.json').read_text())
            self.assertEqual({e['stage'] for e in report['errors']},{'source','weights'})
            self.assertFalse(report['resource_files_present']);self.assertFalse(report['neural_features_executed'])

    def test_missing_runtime_is_not_reported_as_model_inference(self):
        with tempfile.TemporaryDirectory() as temporary:
            args=parse_args(['--output',temporary,'--assets',str(Path(temporary)/'missing')])
            with patch('smoke_dinov2.importlib.util.find_spec',return_value=None):
                with redirect_stdout(io.StringIO()):code=run(args)
            self.assertEqual(code,3)
            report=json.loads((Path(temporary)/'readiness.json').read_text())
            self.assertEqual(report['status'],'runtime_dependencies_missing')
            self.assertFalse(report['neural_features_executed'])
            self.assertFalse((Path(temporary)/'verified_features.npz').exists())

if __name__=='__main__':unittest.main()
