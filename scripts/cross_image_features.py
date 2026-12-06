"""Leave-image/group-out patch rarity, with explicit frozen or handcrafted backend.

This is a project-specific cross-image scorer, not a reproduction of MuSc.
Handcrafted features are never reported as DINO features. No target training.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage
from surface_core import pack_cells, unpack_cells


def area_pool_features(features, output_width, output_height):
    """Exact area pooling for arbitrary feature channels (OpenCV limits some paths)."""
    h,w=features.shape[:2]
    def weights(size,out):
        lo=np.arange(out,dtype=np.float64)*size/out
        hi=(np.arange(out,dtype=np.float64)+1)*size/out
        grid=np.arange(size,dtype=np.float64)
        return (np.maximum(0,np.minimum(hi[:,None],grid[None]+1)-np.maximum(lo[:,None],grid[None]))/(size/out)).astype(np.float32)
    return np.einsum('ah,hwc,bw->abc',weights(h,output_height),features,weights(w,output_width),optimize=True)


class FrozenDino:
    """Load official local DINOv2 source + weights; never fetch from the network."""
    backend = 'frozen_dinov2_vits14'

    def __init__(self, repo, weights, threads=4):
        import torch
        if not (Path(repo)/'hubconf.py').is_file() or not Path(weights).is_file():
            raise ValueError('Local DINOv2 repository and checkpoint are required')
        torch.set_num_threads(threads)
        self.torch = torch
        self.model = torch.hub.load(str(repo), 'dinov2_vits14', source='local', pretrained=False)
        state = torch.load(str(weights), map_location='cpu', weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval().requires_grad_(False)
        self.weight_sha256 = hashlib.sha256(Path(weights).read_bytes()).hexdigest()

    def describe(self, cells):
        # Overlapping 112x112 source crops retain more detail than one whole-cell
        # resize. Pool two patch-token neighborhoods (fine and contextual).
        outputs = []
        for cell in cells:
            features = np.zeros((4, 8, 768), np.float32)
            mass = np.zeros((4, 8, 1), np.float32)
            for start in (0, 40, 80):
                crop = cell[:, start:min(start+112, cell.shape[1])]
                rgb = cv2.cvtColor(cv2.resize(crop,(224,224)),cv2.COLOR_BGR2RGB).astype(np.float32)/255
                rgb = (rgb-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
                tensor = self.torch.from_numpy(rgb.transpose(2,0,1)[None])
                with self.torch.inference_mode():
                    tokens = self.model.forward_features(tensor)['x_norm_patchtokens'][0].cpu().numpy().reshape(16,16,384)
                contextual = ndimage.uniform_filter(tokens,size=(3,3,1),mode='reflect')
                dense = np.concatenate([tokens,contextual],axis=-1)
                pooled = area_pool_features(dense,5,4)
                for col in range(8):
                    px = (col+.5)*cell.shape[1]/8
                    if start<=px<start+crop.shape[1]:
                        k=min(4,int((px-start)/crop.shape[1]*5))
                        features[:,col]+=pooled[:,k];mass[:,col]+=1
            features/=np.maximum(mass,1)
            features/=np.maximum(np.linalg.norm(features,axis=-1,keepdims=True),1e-8)
            outputs.append(features)
        return np.asarray(outputs)


def handcrafted_descriptors(cells):
    """Two-scale 18-D Lab/contrast/gradient descriptors; not learned features."""
    descriptors = []
    global_luminance = float(np.median([np.median(cv2.cvtColor(c,cv2.COLOR_BGR2LAB)[...,0])/255 for c in cells]))
    for cell in cells:
        lab = cv2.cvtColor(cell,cv2.COLOR_BGR2LAB).astype(np.float32)/255
        gray = cv2.cvtColor(cell,cv2.COLOR_BGR2GRAY).astype(np.float32)/255
        gx = cv2.Sobel(gray,cv2.CV_32F,1,0,scale=1/8)
        gy = cv2.Sobel(gray,cv2.CV_32F,0,1,scale=1/8)
        parts = []
        for sigma in (1.5, 4.):
            mean = cv2.GaussianBlur(lab,(0,0),sigma)
            square = cv2.GaussianBlur(lab*lab,(0,0),sigma)
            std = np.sqrt(np.maximum(square-mean*mean,0))
            gradient = np.stack([np.abs(gx),np.abs(gy),np.hypot(gx,gy)],axis=-1)
            grad = cv2.GaussianBlur(gradient,(0,0),sigma)
            # Center luminance only; preserve absolute chroma and gradient energy.
            mean[...,0]-=global_luminance
            parts.append(cv2.resize(np.concatenate([mean,std,grad],axis=-1),(8,4),interpolation=cv2.INTER_AREA))
        descriptors.append(np.concatenate(parts,axis=-1))
    return np.asarray(descriptors,np.float32)


def structure_profiles(cells):
    gray=np.asarray([cv2.cvtColor(c,cv2.COLOR_BGR2GRAY) for c in cells],np.float32)/255
    col=np.median(gray[:,5:-5],axis=1);row=np.median(gray[:,:,5:-5],axis=2)
    col-=np.median(col,axis=1,keepdims=True);row-=np.median(row,axis=1,keepdims=True)
    p=np.concatenate([col,row],axis=1)
    return p/np.maximum(np.linalg.norm(p,axis=1,keepdims=True),.01)


def duplicate_signatures(image):
    """Appearance similarity, not verified component identity."""
    small=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(96,64)).astype(np.float32)/255
    residual=small-cv2.GaussianBlur(small,(0,0),2)
    return residual.reshape(-1)


def exclusion_groups(signatures, threshold=.985):
    """Conservatively exclude transitive appearance-near-duplicate families."""
    signatures=np.asarray(signatures,np.float32)
    normalized=signatures/np.maximum(np.linalg.norm(signatures,axis=1,keepdims=True),1e-8)
    similarity=normalized@normalized.T
    parent=list(range(len(signatures)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i in range(len(parent)):
        for j in range(i):
            if similarity[i,j]>=threshold: parent[find(i)]=find(j)
    return np.array([find(i) for i in range(len(parent))]), similarity


class CrossImageBank:
    def __init__(self, entries, backend='handcrafted_lab_gradient_two_scale', maximum_images=12):
        self.entries=entries;self.backend=backend;self.maximum_images=maximum_images
        self.groups,self.similarity=exclusion_groups([e['signature'] for e in entries])
        self.group_sizes={int(g):int((self.groups==g).sum()) for g in np.unique(self.groups)}
        if backend.startswith('handcrafted'):
            pooled=np.concatenate([e['descriptors'].reshape(-1,e['descriptors'].shape[-1])[::8] for e in entries])
            self.scale=np.maximum(1.4826*np.median(np.abs(pooled-np.median(pooled,axis=0)),axis=0),.005)
        else:
            self.scale=1.

    def score(self,index,pack):
        entry=self.entries[index];q=entry['descriptors']/self.scale
        # Choose at most one image per possible near-duplicate family.
        allowed=[j for j in range(len(self.entries)) if self.groups[j]!=self.groups[index]]
        # Retrieval uses whole-image structural profile, not anomaly scores.
        qi=entry['profile'].mean(axis=0)
        allowed.sort(key=lambda j:float(np.linalg.norm(qi-self.entries[j]['profile'].mean(axis=0))))
        donors=[];seen=set()
        for j in allowed:
            g=int(self.groups[j])
            if g not in seen:
                donors.append(j);seen.add(g)
            if len(donors)>=self.maximum_images:break
        shape=pack['valid'].shape
        if len(donors)<5:
            raw=np.zeros(shape,np.float32);score=raw.copy();eligible=np.zeros(shape,bool)
        else:
            per_image=[]
            for j in donors:
                other=self.entries[j];ref=other['descriptors']/self.scale
                distance=np.maximum(0,2-2*(entry['profile']@other['profile'].T))
                chosen=np.argsort(distance,axis=1,kind='stable')[:,:min(8,len(ref))]
                compatible=np.take_along_axis(distance,chosen,axis=1)<.8**2
                # Small phase neighborhood compensates descriptor-grid rounding.
                best=np.full(q.shape[:-1],np.inf,np.float32)
                for sy,sx in ((0,0),(0,-1),(0,1),(-1,0),(1,0)):
                    shifted=np.roll(ref,(sy,sx),axis=(1,2))
                    candidate=shifted[chosen]
                    delta=(q[:,None]-candidate)
                    d=np.sqrt(np.mean(delta*delta,axis=-1))
                    d[~compatible]=np.inf
                    if sy<0:d[:,:,-1]=np.inf
                    if sy>0:d[:,:,0]=np.inf
                    if sx<0:d[:,:,:,-1]=np.inf
                    if sx>0:d[:,:,:,0]=np.inf
                    best=np.minimum(best,d.min(axis=1))
                per_image.append(best)
            stack=np.asarray(per_image)
            support=np.isfinite(stack).sum(axis=0)
            # Exact order statistic with missing images, one vote per image.
            ordered=np.sort(stack,axis=0)
            rank=np.floor(.3*np.maximum(support-1,0)).astype(int)
            raw_grid=np.take_along_axis(ordered,rank[None],axis=0)[0]
            ok=support>=5
            raw_grid[~ok]=0
            values=raw_grid[ok]
            center=float(np.median(values)) if len(values) else 0.
            floor=.12 if self.backend.startswith('handcrafted') else .01
            scale=max(float(1.4826*np.median(np.abs(values-center))) if len(values) else 0.,floor)
            z=np.maximum((raw_grid-center)/scale,0)
            raw=np.asarray([cv2.resize(a,(shape[2],shape[1])) for a in raw_grid])
            score=np.asarray([cv2.resize(a,(shape[2],shape[1])) for a in z])
            eligible=np.asarray([cv2.resize(a.astype(np.uint8),(shape[2],shape[1]),interpolation=cv2.INTER_NEAREST)>0 for a in ok])&(pack['valid']>0)
        score_map,coverage=unpack_cells(score.astype(np.float32),pack)
        eligible_map,_=unpack_cells(eligible.astype(np.float32),pack)
        raw_map,_=unpack_cells(raw.astype(np.float32),pack)
        return {'score':score_map,'raw_distance':raw_map,'eligible':(eligible_map>=.999)&coverage,
                'backend':self.backend,'reference_image_indices':donors,
                'reference_image_ids':[self.entries[j]['id'] for j in donors],
                'excluded_appearance_group':int(self.groups[index]),
                'physical_component_identity_verified':False,
                'remaining_same_component_leakage_possible':True,
                'rarity_is_probability':False}


def build_entry(path,lattice,extractor=None):
    image=cv2.imread(str(path))
    pack=pack_cells(image,lattice,192,72)
    descriptors=extractor.describe(pack['cells']) if extractor else handcrafted_descriptors(pack['cells'])
    return {'id':path.stem,'descriptors':descriptors,'profile':structure_profiles(pack['cells']),
            'signature':duplicate_signatures(image),'lattice':lattice}
