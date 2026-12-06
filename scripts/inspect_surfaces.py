#!/usr/bin/env python3
"""Run traceable, training-free cell-conditioned surface inspection on rectified PV photos."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from surface_core import (VERSION, analyze_image, candidate_regions, image_fingerprint,
                          mutual_scores, pack_cells, pair_overlap, prepare_overlap_features,
                          recover_lattice, score_anchor_raster)


def write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def imwrite(path: Path, pixels):
    if not cv2.imwrite(str(path), pixels):
        raise OSError(f'Could not write {path}')


def source_polygon(region: dict, source_record: dict | None, panel_name: str):
    if source_record is None:
        return None
    panel = next((p for p in source_record.get('panels', []) if Path(p['file']).name == panel_name), None)
    if panel is None:
        return None
    matrix = np.linalg.inv(np.asarray(panel['homography_source_to_output'], float))
    x, y, w, h = region['box_rectified_xywh']
    corners = np.float32([[x,y],[x+w-1,y],[x+w-1,y+h-1],[x,y+h-1]])
    return cv2.perspectiveTransform(corners[None], matrix)[0].tolist()


def draw_grid(image, lattice):
    out = image.copy()
    for axis, key in enumerate(('x','y')):
        grid = lattice.get(key)
        if not grid:
            continue
        for position in grid['positions']:
            v = round(position)
            a, b = ((v,0),(v,image.shape[0]-1)) if axis == 0 else ((0,v),(image.shape[1]-1,v))
            cv2.line(out,a,b,(0,210,255),1,cv2.LINE_AA)
    return out


def run_single(path: Path, output: Path, batch_size: int, source_record: dict | None):
    start = time.monotonic()
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f'Cannot decode {path.name}')
    analysis = analyze_image(image,batch_size=batch_size)
    record = {'id':path.stem,'input_path':str(path.resolve()),
              'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
              'source_photo':source_record.get('source_path') if source_record else None,
              'status':analysis['status'],'lattice':analysis['lattice'],
              'labels_used':False,'normal_reference_selected':False,
              'trained_on_target_data':False,'semantic_diagnosis_available':False,
              'physical_identity':'unknown', 'defect_ground_truth':'unavailable'}
    imwrite(output/'grids'/f'{path.stem}.jpg',draw_grid(image,analysis['lattice']))
    if analysis['status'] != 'analyzed':
        record['candidate_count'] = 0
        write_json(output/'metadata'/f'{path.stem}.json',record)
        return record, None, None
    rawmask = (analysis['log10_nfa'] <= 0) & analysis['coverage']
    mask, regions = candidate_regions(rawmask,analysis['z'],analysis['fca'],analysis['lattice'])
    for region in regions:
        region['polygon_oriented_source'] = source_polygon(region,source_record,path.name)
    overlay = image.copy()
    selected = mask > 0
    overlay[selected] = np.uint8(.3*overlay[selected] + .7*np.array([0,100,255]))
    # Mark the strongest candidates without replacing the exact evidence mask.
    for index, region in enumerate(regions[:20]):
        x,y,w,h = region['box_rectified_xywh']
        if w*h > 120:
            cv2.rectangle(overlay,(max(0,x-3),max(0,y-3)),(x+w+3,y+h+3),(0,170,255),1)
    heat = cv2.applyColorMap(np.uint8(np.clip(analysis['fca']/.06,0,1)*255),cv2.COLORMAP_INFERNO)
    imwrite(output/'overlays'/f'{path.stem}.jpg',overlay)
    imwrite(output/'masks'/f'{path.stem}.png',mask)
    imwrite(output/'fca'/f'{path.stem}.jpg',heat)
    imwrite(output/'references'/f'{path.stem}.jpg',analysis['reference_image'])
    preview = cv2.resize(overlay,(600,400),interpolation=cv2.INTER_AREA)
    imwrite(output/'thumbnails'/f'{path.stem}.jpg',preview)
    np.savez_compressed(output/'maps'/f'{path.stem}.npz',
                        fca=analysis['fca'].astype(np.float16),
                        residual_z=analysis['z'].astype(np.float16),
                        approximate_log10_nfa=analysis['log10_nfa'].astype(np.float16),
                        coverage=analysis['coverage'])
    np.savez_compressed(output/'descriptors'/f'{path.stem}.npz',values=analysis['descriptors'])
    geometry = {key:analysis['pack'][key] for key in ('records','rotation_quarters','rotated_shape','source_shape','canonical_size')}
    record.update({'cell_count':len(analysis['pack']['records']),
                   'candidate_count':len(regions),'candidate_area_pixels':int(selected.sum()),
                   'candidate_area_fraction_of_covered_pixels':float(selected.sum()/max(1,analysis['coverage'].sum())),
                   'coverage_fraction':float(analysis['coverage'].mean()),
                   'single_image_score_z_max':float(analysis['z'].max()),
                   'fca_p99':float(np.percentile(analysis['fca'][analysis['coverage']],99)),
                   'statistics':analysis['statistics'],'regions':regions,
                   'cell_geometry':geometry,
                   'uncertainties':['uniform_common_soiling_is_not_identifiable_from_internal_reference',
                                    'no_semantic_class_or_power_loss_estimation',
                                    'canonical_downsampling_may_miss_fine_cracks'],
                   'elapsed_seconds_single':round(time.monotonic()-start,3)})
    if analysis['statistics']['null_warning']:
        record['uncertainties'].append(analysis['statistics']['null_warning'])
    write_json(output/'metadata'/f'{path.stem}.json',record)
    fingerprint = image_fingerprint(image,analysis['lattice'])
    return record, analysis['descriptors'], fingerprint


def overlap_graph(paths, records, fingerprints, output, workers):
    n = len(paths)
    proposals = set()
    if n > 1:
        f = np.stack(fingerprints)
        # Both half-turn arrangements are proposals only, never identity labels.
        distances = f@f.T
        for i in range(n):
            order = np.argsort(-distances[i])
            for j in [int(j) for j in order if j != i][:3]:
                proposals.add(tuple(sorted((i,j))))
            if i+1 < n:
                proposals.add((i,i+1))
    prepared = {}
    def prepare(index):
        image = cv2.imread(str(paths[index]))
        return index,prepare_overlap_features(image,records[index]['lattice'])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index,features in pool.map(prepare,range(n)):
            prepared[index]=features
    parents = list(range(n))
    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index
    def merge(a,b):
        ra,rb=root(a),root(b)
        parents[max(ra,rb)]=min(ra,rb)
    # Exact same raster is always excluded as a mutual-scoring reference.
    by_hash={}
    for i,record in enumerate(records):
        sha=record['input_sha256']
        if sha in by_hash:
            merge(i,by_hash[sha])
        by_hash[sha]=i
    edges=[]
    def evaluate(pair):
        a,b=pair
        evidence=pair_overlap(None,None,records[a]['lattice'],records[b]['lattice'],prepared[a],prepared[b])
        return {'a':a,'b':b,**evidence}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,evidence in enumerate(pool.map(evaluate,sorted(proposals)),1):
            edges.append(evidence)
            if evidence['supported']:
                merge(evidence['a'],evidence['b'])
            if i % 100 == 0:
                print(f'[overlap {i}/{len(proposals)}] supported={sum(e["supported"] for e in edges)}',flush=True)
    groups=[f'visual_group_{root(i):04d}' for i in range(n)]
    write_json(output/'visual_overlap.json',{
        'group_semantics':'conservative_visual_reference_exclusion_groups_not_verified_physical_ids',
        'cycle_consistency_verified':False,
        'group_uncertainty':'transitive_grouping_can_merge_wrong_matches_or_split_true_views',
        'proposal_policy':'three_thumbnail_neighbors_and_next_file_no_assumption_of_identity',
        'ids':[r['id'] for r in records],'groups':groups,'edges':edges})
    return groups,edges


def view_consistency(records, edges, output):
    results=[[] for _ in records]
    supported=[e for e in edges if e['supported']]
    for edge in supported:
        a,b=edge['a'],edge['b']
        h=np.asarray(edge['homography_b_to_a'])
        for target,source,matrix in ((a,b,h),(b,a,np.linalg.inv(h))):
            rt,rs=records[target],records[source]
            target_mask=cv2.imread(str(output/'masks'/f'{rt["id"]}.png'),cv2.IMREAD_GRAYSCALE)>0
            source_mask=cv2.imread(str(output/'masks'/f'{rs["id"]}.png'),cv2.IMREAD_GRAYSCALE)
            size=(target_mask.shape[1],target_mask.shape[0])
            warped=cv2.warpPerspective(source_mask,matrix,size,flags=cv2.INTER_NEAREST)>0
            tolerance=max(3,round(3*target_mask.shape[0]/900))
            dilated=cv2.dilate(np.uint8(warped),np.ones((2*tolerance+1,2*tolerance+1),np.uint8))>0
            coverage=cv2.warpPerspective(np.ones_like(source_mask),matrix,size,flags=cv2.INTER_NEAREST)>0
            target_area=int((target_mask&coverage).sum())
            fraction=float((target_mask&dilated&coverage).sum()/target_area) if target_area else None
            results[target].append({'other_image':rs['id'],'candidate_pixel_repeat_fraction':fraction,
                                    'tested_candidate_pixels':target_area,'tolerance_rectified_px':tolerance,
                                    'reference_has_own_independent_self_score':True,
                                    'interpretation':'supporting_evidence_only_not_identity_or_defect_confirmation'})
    for i,record in enumerate(records):
        record['multi_view_evidence']=results[i]
        if not results[i]:
            record['uncertainties'].append('no_supported_multiview_correspondence')


def build_review(records,output,summary):
    cards=[]
    for record in sorted(records,key=lambda r:r.get('candidate_area_pixels',0),reverse=True):
        ident=html.escape(record['id'])
        if record['status'] != 'analyzed':
            cards.append(f'<article><h3>{ident}</h3><p>几何不确定，未生成异常判断。</p><a href="grids/{ident}.jpg">查看晶格</a></article>')
            continue
        area=record['candidate_area_fraction_of_covered_pixels']*100
        cross=record.get('cross_image',{})
        input_href=html.escape(os.path.relpath(record['input_path'],output.resolve()),quote=True)
        cards.append(f'''<article data-name="{ident}"><h3>{ident}</h3>
<p>{record['candidate_count']} 个候选 · 候选像素 {area:.3f}% · 网格 {record['lattice']['x']['count']}×{record['lattice']['y']['count']} · 可用重叠视角 {len(record.get('multi_view_evidence',[]))}</p>
<a href="overlays/{ident}.jpg"><img loading="lazy" src="thumbnails/{ident}.jpg" alt="{ident} 候选叠加"></a>
<div class="links"><a href="{input_href}">输入照片</a><a href="grids/{ident}.jpg">晶格</a><a href="references/{ident}.jpg">内部参照</a><a href="fca/{ident}.jpg">对应误差</a><a href="masks/{ident}.png">候选掩膜</a><a href="cross/{ident}.jpg">跨图分数</a><a href="metadata/{ident}.json">证据 JSON</a></div>
<p class="note">跨图参照：{len(cross.get('reference_ids',[]))} 组；统计背景：{html.escape(str(record['statistics']['null_warning'] or '未触发尾部诊断警告'))}</p></article>''')
    text=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>光伏表面自参考检测</title>
<style>body{{margin:0;background:#10161d;color:#e6edf3;font:16px system-ui}}header{{padding:28px;max-width:1100px}}h1{{margin-top:0}}p{{line-height:1.6}}input{{padding:10px;width:300px;max-width:80%}}main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:18px;padding:20px}}article{{background:#1b2530;border-radius:10px;padding:16px}}article img{{width:100%;height:auto}}h3{{font-size:15px;overflow-wrap:anywhere}}a{{color:#83c8ff}}.links{{display:flex;gap:14px;flex-wrap:wrap;margin:12px 0}}.note{{font-size:13px;color:#adbdca}}@media(max-width:500px){{main{{grid-template-columns:1fr}}}}</style>
<header><h1>光伏板表面自参考检测</h1><p>处理 {summary['image_count']} 张，晶格通过 {summary['analyzed_count']} 张。无需人工训练标签或指定干净样本。点击叠加图查看完整分辨率。</p>
<p>橙色表示统计候选，并非已确诊污渍或裂纹。热图使用固定色标：对应误差 0–0.06，跨图距离 0–4；不按每张图强制取最高比例。统计尾概率使用近似背景模型，不能保证真实虚警率。均匀积灰及细小裂纹可能漏检。</p>
<p>当前使用 CPU 传统特征的 FCA 结构改造与跨图互评分，未运行论文原版深度特征 MuSc。视角匹配为候选证据，尚未确认物理组件身份。</p><input id="search" placeholder="按文件名筛选"><p><a href="summary.json">运行统计</a> · <a href="visual_overlap.json">视角匹配证据</a> · <a href="RESULTS.md">结果说明</a></p></header><main>{''.join(cards)}</main>
<script>document.querySelector('#search').addEventListener('input',e=>{{let q=e.target.value.toLowerCase();document.querySelectorAll('article').forEach(a=>a.hidden=!a.textContent.toLowerCase().includes(q));}});</script></html>'''
    (output/'review.html').write_text(text,encoding='utf-8')


def run(args):
    cv2.setNumThreads(1)
    paths=sorted(args.input.glob('*.jpg'))
    if args.sample:
        indices=np.linspace(0,len(paths)-1,min(args.sample,len(paths))).round().astype(int)
        paths=[paths[i] for i in indices]
    if not paths:
        raise ValueError('No JPG images found')
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Output must be empty; choose a new run directory')
    if args.output.resolve().is_relative_to(args.input.resolve()):
        raise ValueError('Output must be outside the input photo directory')
    for name in ('metadata','grids','overlays','thumbnails','references','fca','maps','masks','descriptors','cross'):
        (args.output/name).mkdir(parents=True,exist_ok=True)
    code_hashes={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                 for name in ('surface_core.py','inspect_surfaces.py')}
    write_json(args.output/'settings.json',{'version':VERSION,'source_code_sha256':code_hashes,'input':str(args.input.resolve()),
              'image_count':len(paths),'algorithm':'cell_conditioned_rank_correspondence_and_robust_residual',
              'feature_backend':'Lab_and_handcrafted_multiscale_statistics',
              'canonical_cell_size':[128,48],'fca_patch_sizes':[5,9],
              'nfa_threshold':1,'minimum_region_area_rectified_px':6,'reference_limit':args.references,
              'statistical_control':'approximate_null_only_with_batch_multiplicity_correction',
              'official_MuSc_executed':False,'target_training':False})
    start=time.monotonic()
    source_records={}
    for p in (args.input.parent/'metadata').glob('*.json'):
        record=json.loads(p.read_text())
        for panel in record.get('panels',[]):
            source_records[Path(panel['file']).name]=record
    completed={}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run_single,p,args.output,len(paths),source_records.get(p.name)):i for i,p in enumerate(paths)}
        for future in as_completed(futures):
            index=futures[future]
            try:
                completed[index]=future.result()
            except Exception as error:
                raise RuntimeError(f'Inspection failed for {paths[index].name}') from error
            done=len(completed)
            if done%10==0 or done==len(paths):
                print(f'[self {done}/{len(paths)}] elapsed={time.monotonic()-start:.1f}s',flush=True)
    all_records=[completed[i][0] for i in range(len(paths))]
    valid=[i for i,r in enumerate(all_records) if r['status']=='analyzed']
    records=[all_records[i] for i in valid]
    active_paths=[paths[i] for i in valid]
    descriptors=[completed[i][1] for i in valid]
    fingerprints=[completed[i][2] for i in valid]
    if records:
        groups,edges=overlap_graph(active_paths,records,fingerprints,args.output,args.workers)
        print(f'[cross] {len(set(groups))} visual exclusion groups; {sum(e["supported"] for e in edges)} supported pairs',flush=True)
        cross=mutual_scores(descriptors,groups,reference_limit=args.references)
        for i,(record,evidence) in enumerate(zip(records,cross)):
            record['visual_reference_group']=groups[i]
            score=evidence.pop('score')
            indices=evidence.pop('reference_indices')
            record['cross_image']={**evidence,'reference_ids':[records[j]['id'] for j in indices]}
            if score is not None:
                record['cross_image']['anchor_score_p99']=float(np.percentile(score,99))
                np.savez_compressed(args.output/'descriptors'/f'{record["id"]}_cross.npz',score=score)
                geometry=record['cell_geometry']
                geometry['valid']=np.ones((len(geometry['records']),48,128),np.uint8)
                # Undo the actual small alignment shifts, including unsupported borders.
                for c,cell in enumerate(geometry['records']):
                    dx,dy=cell['shift']
                    geometry['valid'][c]=cv2.warpAffine(geometry['valid'][c],np.float32([[1,0,-dx],[0,1,-dy]]),(128,48),flags=cv2.INTER_NEAREST)
                raster=score_anchor_raster(score,geometry)
                geometry.pop('valid')
                heat=cv2.applyColorMap(np.uint8(np.clip(raster/4,0,1)*255),cv2.COLORMAP_INFERNO)
                imwrite(args.output/'cross'/f'{record["id"]}.jpg',heat)
            else:
                record['uncertainties'].append('insufficient_independent_visual_reference_groups')
                shape=tuple(record['cell_geometry']['source_shape'])
                imwrite(args.output/'cross'/f'{record["id"]}.jpg',np.full((*shape,3),30,np.uint8))
        view_consistency(records,edges,args.output)
        for record in records:
            write_json(args.output/'metadata'/f'{record["id"]}.json',record)
    else:
        groups,edges=[],[]
    hashes_ok=all(hashlib.sha256(path.read_bytes()).hexdigest()==record['input_sha256'] for path,record in zip(paths,all_records))
    summary={'version':VERSION,'created_utc':datetime.now(timezone.utc).isoformat(),
             'image_count':len(paths),'analyzed_count':len(records),
             'geometry_uncertain_count':len(paths)-len(records),
             'candidate_region_count':sum(r.get('candidate_count',0) for r in all_records),
             'images_with_candidates':sum(r.get('candidate_count',0)>0 for r in all_records),
             'visual_exclusion_group_count':len(set(groups)),
             'supported_overlap_pairs':sum(e['supported'] for e in edges),
             'images_with_cross_score':sum(r.get('cross_image',{}).get('status')=='available' for r in records),
             'null_diagnostic_warning_count':sum(bool(r['statistics']['null_warning']) for r in records),
             'labels_used':False,'specified_normal_samples_used':False,'target_network_training':False,
             'official_deep_feature_MuSc_executed':False,'ground_truth_accuracy_measured':False,
             'input_hashes_unchanged':hashes_ok,'elapsed_seconds':round(time.monotonic()-start,2)}
    write_json(args.output/'summary.json',summary)
    build_review(all_records,args.output,summary)
    (args.output/'RESULTS.md').write_text(f'''# 第一轮实际结果\n\n处理 {len(paths)} 张；晶格程序检查通过 {len(records)} 张；几何不确定 {len(paths)-len(records)} 张。候选区域共 {summary['candidate_region_count']} 个，均未经缺陷类别确认。\n\n这是无需人工训练标签、无需指定正常图的 CPU 首轮实现。已运行：晶格恢复、细栅线小位移对齐、按相对位置进行的排序对应误差、留一稳健背景残差、多尺度近似显著性、传统特征跨图互评分、保守 SIFT 视角匹配及候选位置重复证据。没有训练网络，没有运行论文原版深度特征 MuSc，也没有验证真实缺陷准确率。\n\n统计候选使用近似高斯残差模型与全批次检验数校正；{summary['null_diagnostic_warning_count']} 张触发尾部诊断警告，因此 NFA 只作排序和候选依据，不宣称真实虚警保证。晶格通过是几何证据，不是识别正确率。\n\n匹配得到 {summary['supported_overlap_pairs']} 对视觉重叠证据，形成 {summary['visual_exclusion_group_count']} 个参照排除组。这些组未经物理身份确认，未做完整循环一致性核验。跨图分数只在参考组足够时给出，不与单图分数任意合成为概率。\n\n候选掩膜可为空。对每张图使用固定热图范围，不强制取最高百分比。保存对应误差与残差原始数组、逐区域坐标、来源逆映射、参照图编号和不确定原因。\n\n已知限制：统一积灰缺少参照时可能不可辨识；阴影、反光、栅线和边缘仍可误报；128×48 单元采样可能漏掉细小裂纹；跨图传统特征只提供粗粒度证据。面积比例是候选像素占已覆盖校正图区域的比例，不是积灰透射损失或功率损失。\n\n输入文件 SHA-256 复查：{hashes_ok}。耗时 {summary['elapsed_seconds']} 秒。\n''',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return summary


def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path('outputs/panels_3x2/panels'))
    parser.add_argument('--output',type=Path,default=Path('outputs/surface_inspection'))
    parser.add_argument('--sample',type=int,default=0)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--references',type=int,default=24)
    args=parser.parse_args(argv)
    if args.workers<1 or args.references<3 or args.sample<0:
        parser.error('workers >= 1, references >= 3 and sample >= 0 are required')
    return args


if __name__=='__main__':
    run(parse_args())
