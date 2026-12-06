#!/usr/bin/env python3
"""Fetch/check official DINOv2 source + ViT-S/14 weights using only stdlib.

Can run on a separate connected computer. No torch installation is required.
File presence/integrity is never reported as successful neural inference.
"""
from __future__ import annotations
import argparse,hashlib,json,shutil,stat,tempfile,urllib.request,zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path,PurePosixPath

SOURCE_URL='https://github.com/facebookresearch/dinov2/archive/refs/heads/main.zip'
WEIGHTS_URL='https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth'
WEIGHTS_NAME='dinov2_vits14_pretrain.pth'


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def download(url,target,timeout):
    temporary=target.with_name(target.name+'.part')
    request=urllib.request.Request(url,headers={'User-Agent':'pv-dinov2-offline-setup/1.0'})
    with urllib.request.urlopen(request,timeout=timeout) as response,temporary.open('wb') as stream:
        shutil.copyfileobj(response,stream,1024*1024)
    temporary.replace(target)


def extract_source(archive,destination):
    if destination.exists():raise ValueError(f'Refusing to overwrite existing source: {destination}')
    with zipfile.ZipFile(archive) as z:
        infos=z.infolist();roots=set()
        if sum(i.file_size for i in infos)>1024**3:raise ValueError('Source archive unexpectedly large')
        # Validate every path before creating source files.
        for info in infos:
            path=PurePosixPath(info.filename)
            if path.is_absolute() or '..' in path.parts or '\\' in info.filename:
                raise ValueError('Invalid archive path')
            if stat.S_ISLNK(info.external_attr>>16):raise ValueError('Source archive contains a symlink')
            if path.parts:roots.add(path.parts[0])
        if len(roots)!=1:raise ValueError('Expected one repository root in source archive')
        with tempfile.TemporaryDirectory(dir=destination.parent,prefix='source_extract_') as temporary:
            z.extractall(temporary)
            source=Path(temporary)/next(iter(roots))
            if not (source/'hubconf.py').is_file() or not (source/'dinov2/models/vision_transformer.py').is_file():
                raise ValueError('Archive is not the expected DINOv2 source')
            source.rename(destination)


def inspect_assets(output):
    repo=output/'dinov2';weights=output/WEIGHTS_NAME;missing=[]
    for name,path in [('source_hubconf',repo/'hubconf.py'),
                      ('source_vision_transformer',repo/'dinov2/models/vision_transformer.py'),('weights',weights)]:
        if not path.is_file():missing.append(name)
    if weights.is_file() and weights.stat().st_size<10_000_000:missing.append('weights_too_small_for_vits14')
    return {'resource_files_present':not missing,'missing':missing,
            'weights_sha256':sha256(weights) if weights.is_file() else None,
            'source_sha256':{str(p.relative_to(repo)):sha256(p) for p in sorted(repo.rglob('*.py'))} if repo.is_dir() else {},
            'pretrained_model_verified':False,'neural_features_executed':False}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('dinov2_assets'));p.add_argument('--fetch',action='store_true')
    p.add_argument('--timeout',type=float,default=30.)
    args=p.parse_args(argv);output=args.output;output.mkdir(parents=True,exist_ok=True)
    previous_path=output/'assets_status.json'
    previous=json.loads(previous_path.read_text()) if previous_path.exists() else None
    errors=[]
    if args.fetch:
        def fetch_source():
            if (output/'dinov2/hubconf.py').is_file():return
            archive=output/'dinov2_source.zip'
            if not archive.exists():download(SOURCE_URL,archive,args.timeout)
            extract_source(archive,output/'dinov2')
        def fetch_weights():
            path=output/WEIGHTS_NAME
            if not path.exists():download(WEIGHTS_URL,path,args.timeout)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures={pool.submit(fn):name for name,fn in [('source',fetch_source),('weights',fetch_weights)]}
            for future,name in futures.items():
                try:future.result()
                except Exception as exc:errors.append({'stage':name,'type':type(exc).__name__,'error':str(exc)})
    report=inspect_assets(output)
    if previous and previous.get('resource_files_present'):
        if previous.get('weights_sha256')!=report['weights_sha256']:errors.append({'stage':'integrity','error':'Checkpoint hash changed'})
        if previous.get('source_sha256')!=report['source_sha256']:errors.append({'stage':'integrity','error':'Source snapshot hash changed'})
    report.update(checked_utc=datetime.now(timezone.utc).isoformat(),source_url=SOURCE_URL,weights_url=WEIGHTS_URL,
                  errors=errors,status='files_present_not_model_verified' if report['resource_files_present'] and not errors else 'missing_or_invalid_resources')
    # Preserve the first successful integrity baseline rather than accepting
    # changed files as a new trusted snapshot on the next check.
    if previous and previous.get('resource_files_present') and errors:
        (output/'assets_check_failure.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    else:
        previous_path.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},ensure_ascii=False,indent=2))
    return 0 if report['resource_files_present'] and not errors else 3

if __name__=='__main__':raise SystemExit(main())
