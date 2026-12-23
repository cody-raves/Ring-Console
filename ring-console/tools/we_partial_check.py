"""Quarantined late-round diagnostic. Never modify the canonical snapshot."""
from hashlib import sha256
from pathlib import Path
from scipy.optimize import least_squares
import cv2
import numpy as np
from replay import forward_data, grid_learning_curve, we_atlas, we_atlas_import as imp
from replay.recent_heading import norm, score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def propose(points):
    rng = np.random.default_rng(12)
    circles = []
    for _ in range(6):
        a,b,c = points[rng.integers(len(points),size=(3,4000))]
        u,v = b-a,c-a
        det = u[:,0]*v[:,1]-u[:,1]*v[:,0]
        good = abs(det)>100
        u,v = u[good],v[good]
        h = ((u*u).sum(1)[:,None]*v[:,::-1]-(v*v).sum(1)[:,None]*u[:,::-1])*[1,-1]/(2*det[good,None])
        candidates = np.c_[a[good]+h,norm(h)]
        candidates = candidates[candidates[:,2]<800]
        sample = points[rng.integers(len(points),size=500)]
        def residual(p,z):
            return np.hypot(p[:,0,None]-z[:,0],p[:,1,None]-z[:,1])-z[:,2]
        best = candidates[(abs(residual(sample,candidates))<3).sum(0).argmax()]
        for eps in (6,4,3):
            ok = abs(residual(points,best[None])[:,0])<eps
            best = least_squares(lambda s: residual(points[ok],s[None])[:,0],best).x
        circles.append(np.rint(best/2)*2)
        points = points[~ok]
    return np.array(sorted(circles,key=lambda row:-row[2]),dtype=int)


def recover():
    rejected, = we_atlas.read(we_atlas.SNAPSHOT)['rejected']
    root = (Path.home()/'Downloads').resolve()
    file = (root/rejected['file']).resolve()
    assert file.is_relative_to(root) and imp.SOURCES[file.parent.name]==rejected['split']=='S30S1'
    data = file.read_bytes()
    assert sha256(data).hexdigest()==rejected['sha256']
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    imp.check_image(image, rejected['split'])
    panel = image[50:2630,1050:3630,:3].copy()
    panel[image[50:2630,1050:3630,3]<235] = 0
    mask = cv2.inRange(panel,(246,)*3,(255,)*3)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    y,x = np.nonzero(labels==1+stats[1:,4].argmax())
    circles = propose(np.c_[x+1050.5,y+50.5])
    assert np.array_equal(circles[0,:2],circles[1,:2])
    assert np.array_equal(circles[:2,2],[442,432])
    for cx,cy,r in circles[:2]:
        radius = np.hypot(x+1050.5-cx, y+50.5-cy)
        mask = abs(radius-r)<=4
        assert mask.sum()>6000
        panel[y[mask],x[mask]]=0
    # Verify each proposed circle independently on the original ink, including
    # intersections with the two atypical strokes. No synthesized pixels.
    raw = circles[2:]
    support = []
    for (cx,cy,r), expected in zip(raw,imp.RADII[1:],strict=True):
        keep = abs(np.hypot(x+1050.5-cx,y+50.5-cy)-r)<=4
        single = np.zeros_like(panel)
        single[y[keep],x[keep]]=255
        fitted, bins = imp.fit_strokes(single, radii=[expected])
        np.testing.assert_array_equal(fitted[0]+[1050,50,0], [cx,cy,r])
        support.append(bins)
        panel[y[keep],x[keep]]=0
    assert cv2.countNonZero(cv2.inRange(panel,(246,)*3,(255,)*3))<80
    imp.check_marker(image, rejected['split'], *raw[-1,:2])
    assert np.all(norm(np.diff(raw[:,:2],axis=0))+np.diff(raw[:,2])<=4)
    return (raw-[imp.LEFT,imp.TOP,0])*1355/imp.SIDE, support


if __name__=='__main__':
    path, support = recover()
    paths, _, _ = forward_data.full('WE')
    separation = norm(paths[:,1:,:2]-path[:,:2]).max(1).min()
    print('angular support', support, 'nearest maximum center gap', separation)
    assert separation>5
    bank = forward_data.cases('WE','S30S2',3)[0]
    for t in (4,5):
        x = path[None,t-4:t-2]
        assert np.all(norm(bank[:,t-3:t-1,:2]-x[:,:,:2]).max(1)>5)
        z = grid_learning_curve.estimate('WE',t,bank,x)
        call = list(ladder.phase.options(bank,x,z,t))[ladder.INDEX['WE',t]]
        print(t, 'retrospective IoU', score(call,path[None,t-2]))
