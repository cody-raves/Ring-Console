"""Read-only cross-check of near-input Atlas pairs; requires private snapshots."""
from pathlib import Path
import hashlib
import sys
import cv2
import numpy as np
from replay import forward_data as fd


def check(root,k,g,centers):
    data = (root/g['file']).read_bytes()
    if hashlib.sha256(data).hexdigest()!=g['sha256']:
        raise ValueError('Snapshot mismatch')
    image = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_UNCHANGED)
    top = 324 if k=='WE' else fd.sp_atlas_import.framing(image,g['split'])
    raw = centers*2048/1355+[1288,top,0]
    theta = np.arange(720)*np.pi/360
    directions = np.c_[np.cos(theta),np.sin(theta)]
    offsets = np.arange(-10,10.01,.5)
    results = []
    for x,y,r in raw:
        coords = [x,y]+directions[:,None,:]*(r+offsets[:,None])
        i,j = np.rint(coords).astype(int).T
        white = (image[j,i,:]>=235).all(2).T
        valid = (white.sum(1)>=3)&(white.sum(1)<=16)&~white[:,[0,-1]].any(1)
        mid = white[valid]@offsets/white[valid].sum(1)
        design = np.c_[directions[valid],np.ones(valid.sum())]
        if len(mid)<360 or white[:,18:23].any(1).sum()<684:
            raise ValueError('Insufficient stroke support')
        for _ in range(3):
            step = np.linalg.lstsq(design,mid,rcond=None)[0]
            keep = abs(mid-design@step)<1.5
            mid,design = mid[keep],design[keep]
        results.append([len(mid),np.linalg.norm(step[:2]),abs(step[2])])
    return np.array(results)


def run(root,k):
    atlas = fd.we_atlas if k=='WE' else fd.sp_atlas
    games = {g['id']:g for g in fd.we_atlas.read(atlas.SNAPSHOT)['games']}
    paths,ids,splits = fd.full(k)
    d = np.linalg.norm(paths[:,None,:,:2]-paths[None,:,:,:2],axis=-1)
    i,j = np.where(np.triu(d[:,:,:2].max(2)<=20,1))
    delta = d[i,j,2]
    indices = np.unique(np.r_[i,j])
    print(k,len(i),len(indices),np.percentile(delta,[50,90,100]),flush=True)
    for group in (np.equal.outer(splits,splits)[i,j],np.not_equal.outer(splits,splits)[i,j]):
        print('pairs, >100px',group.sum(),sum(delta[group]>100),flush=True)
    stats = np.vstack([check(root,k,games[ids[n]],paths[n,:3]) for n in indices])
    print(k,len(stats),stats[:,0].min(),stats[:,1:].max(0),flush=True)


if __name__=='__main__':
    for key in ('WE','SP'):
        run(Path(sys.argv[1]),key)
