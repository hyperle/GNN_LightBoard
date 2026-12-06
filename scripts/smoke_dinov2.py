#!/usr/bin/env python3
"""Check runtime, then verify real frozen DINOv2 inference when assets exist.

Missing weights never trigger random-weight or handcrafted substitutions.
No neural anomaly-detection accuracy is inferred from this smoke test.
"""
from __future__ import annotations
import argparse,hashlib,importlib.util,json,platform,sys,time
from datetime import datetime,timezone
from pathlib import Path
from prepare_dinov2_assets import inspect_assets,WEIGHTS_NAME


def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    report={'checked_utc':datetime.now(timezone.utc).isoformat(),'python':sys.version.split()[0],
            'python_executable':sys.executable,'architecture':platform.machine(),
            'neural_features_executed':False,'pretrained_weights_loaded':False,
            'real_defect_accuracy_measured':False,'labels_used':False}
    def finish(code,status):
        report['status']=status
        (args.output/'readiness.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        print(json.dumps(report,ensure_ascii=False,indent=2))
        return code
    names=['torch','numpy','scipy','cv2','PIL']
    report['module_available']={name:importlib.util.find_spec(name) is not None for name in names}
    report['optional_torchvision_installed']=importlib.util.find_spec('torchvision') is not None
    if not all(report['module_available'].values()):return finish(3,'runtime_dependencies_missing')
    try:
        import torch,numpy as np,scipy,cv2,PIL
        torch.set_num_threads(args.threads)
        report['versions']={'torch':torch.__version__,'numpy':np.__version__,'scipy':scipy.__version__,
                            'cv2':cv2.__version__,'pillow':PIL.__version__}
        report['cuda_available']=torch.cuda.is_available();report['inference_device']='cpu'
        report['cv2_module_path']=cv2.__file__
        x=np.arange(12,dtype=np.float32).reshape(3,4)
        actual=(torch.from_numpy(x)@torch.from_numpy(x).T).numpy()
        np.testing.assert_allclose(actual,x@x.T,atol=1e-6)
        report['cpu_tensor_and_numpy_bridge_passed']=True
    except Exception as exc:
        report['runtime_error']=f'{type(exc).__name__}: {exc}'
        return finish(3,'runtime_import_or_operation_failed')
    assets=inspect_assets(args.assets);report['assets']=assets
    if not assets['resource_files_present']:return finish(3,'runtime_ready_pretrained_assets_missing')
    baseline=args.assets/'assets_status.json'
    if baseline.exists():
        previous=json.loads(baseline.read_text())
        if previous.get('resource_files_present') and any(previous.get(key)!=assets[key] for key in ('weights_sha256','source_sha256')):
            return finish(3,'asset_integrity_check_failed')
    try:
        from cross_image_features import FrozenDino
        from surface_core import pack_cells,recover_lattice
        cv2.setNumThreads(1)
        image=cv2.imread(str(args.input))
        if image is None:raise ValueError(f'Cannot decode {args.input}')
        lattice=recover_lattice(image)
        if not lattice['reliable']:raise ValueError('Input lattice is unreliable')
        pack=pack_cells(image,lattice,192,72)
        indices=[min(59,len(pack['cells'])-1),min(1,len(pack['cells'])-1)]
        if indices[0]==indices[1]:raise ValueError('Need two distinct real image cells')
        cells=pack['cells'][indices]
        start=time.monotonic()
        extractor=FrozenDino(args.assets/'dinov2',args.assets/WEIGHTS_NAME,threads=args.threads)
        report['pretrained_weights_loaded']=True;report['weights_sha256']=extractor.weight_sha256
        if extractor.model.training or any(p.requires_grad for p in extractor.model.parameters()):
            raise ValueError('Model is not in frozen inference mode')
        rgb=cv2.cvtColor(cv2.resize(cells[0],(224,224)),cv2.COLOR_BGR2RGB).astype(np.float32)/255
        rgb=(rgb-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        tensor=torch.from_numpy(rgb.transpose(2,0,1)[None])
        with torch.inference_mode():
            a=extractor.model.forward_features(tensor)['x_norm_patchtokens'].cpu().numpy()
            b=extractor.model.forward_features(tensor)['x_norm_patchtokens'].cpu().numpy()
        if a.shape!=(1,256,384) or not np.isfinite(a).all():raise ValueError(f'Unexpected patch tokens: {a.shape}')
        np.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-6)
        descriptors=extractor.describe(cells)
        if descriptors.shape!=(2,4,8,768) or not np.isfinite(descriptors).all():
            raise ValueError(f'Unexpected descriptors: {descriptors.shape}')
        if float(np.abs(descriptors[0]-descriptors[1]).max())<1e-8:
            raise ValueError('Distinct real cells produced indistinguishable descriptors')
        np.savez_compressed(args.output/'verified_features.npz',patch_tokens=a,descriptors=descriptors)
        target=args.output/'real_cell_inputs.jpg'
        if not cv2.imwrite(str(target),np.concatenate([cv2.resize(c,(384,144)) for c in cells],axis=1)):
            raise OSError(str(target))
        report.update(neural_features_executed=True,patch_tokens_shape=list(a.shape),descriptor_shape=list(descriptors.shape),
            repeat_inference_maximum_difference=float(np.abs(a-b).max()),cell_indices=indices,
            frozen_model_confirmed=True,input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
            elapsed_seconds=round(time.monotonic()-start,3))
        return finish(0,'real_pretrained_inference_passed_not_accuracy_evaluation')
    except Exception as exc:
        report['model_error']=f'{type(exc).__name__}: {exc}'
        return finish(3,'pretrained_model_load_or_inference_failed')


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,default=Path('dinov2_assets'))
    p.add_argument('--input',type=Path,default=Path('outputs/panels_3x2/panels/IMG_4936_0f51586f_panel_01.jpg'))
    p.add_argument('--output',type=Path,default=Path('outputs/dinov2_readiness'))
    p.add_argument('--threads',type=int,default=2)
    args=p.parse_args(argv)
    if args.threads<1:p.error('threads must be positive')
    return args

if __name__=='__main__':raise SystemExit(run(parse_args()))
