"""Static-mask scores on frozen paths. Coordinates in 1355-grid pixels."""
import cv2
import numpy as np
from itertools import product

names = ['destination','corridor','compression','future','reverse']


def disk(a, radius):
    r = int(round(radius))
    y,x = np.ogrid[-r:r+1,-r:r+1]
    kernel = (x*x+y*y <= r*r).astype('float32')
    return cv2.filter2D(a,-1,kernel/kernel.sum(),borderType=cv2.BORDER_CONSTANT).clip(0,1)


def fields(mask, radii):
    free = (~mask.astype(bool)).astype('float32')
    area = [disk(free,r) for r in radii]
    r3,r4,r5 = radii
    # An unmasked R4 center must lead to an unmasked R5 center.
    f4 = disk(free,r4-r5)
    f3 = disk(free*f4,r3-r4)
    return free,area,[f3,f4]


def sample(a,xy):
    x,y = np.moveaxis(np.rint(xy).astype(int),-1,0)
    return a[y.clip(0,1354),x.clip(0,1354)]*((x>=0)&(y>=0)&(x<1355)&(y<1355))


def features(paths,field):
    free,area,future = field
    end = paths[...,2:,:2]
    start = paths[...,1:-1,:2]
    line = start[...,None,:]+(end-start)[...,None,:]*(np.arange(1,17)/17)[:,None]
    dest = sample(free,end)
    travel = sample(free,line).mean(-1)
    cover = np.stack([sample(a,end[...,j,:]) for j,a in enumerate(area)],-1)
    space = np.zeros_like(cover)
    for j,a in enumerate(future):
        space[...,j] = sample(a,end[...,j,:])
    consistency = -abs(cover-cover[...,2:3])
    return np.stack([dest,travel,cover,space,consistency],-1)


def scores(h,p,field):
    paths = np.concatenate([np.repeat(h[:,None],50,axis=1),p],2)
    return features(paths,field)


def tune(raw,sig,hits,means):
    from contact_test import choose
    def objective(w):
        j = choose(raw,sig,w)
        i = np.arange(len(j))
        return hits[i,j].sum(),means[i,j].mean(),-sum(map(abs,w[1:]))
    return max((w for w in product(range(5), *([[0,.25,-.25,.75,-.75]]*3))
                if w[0]<3 or not w[3]),key=objective)


def controls(paths,field):
    # Reflect the whole suffix through its parent center, keeping every gap.
    actual = features(paths,field)
    alt = np.zeros_like(actual)
    for j in range(3):
        other = paths.copy()
        other[:,j+2:,:2] = 2*paths[:,j+1:j+2,:2]-paths[:,j+2:,:2]
        alt[:,j] = features(other,field)[:,j]
    return np.stack([actual,alt],-1)
