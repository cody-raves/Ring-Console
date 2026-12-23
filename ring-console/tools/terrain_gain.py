"""Relative terrain quality of competing R3 circles on fixed map masks."""
import numpy as np
from replay import hybrid
if __package__:
    from . import paired_gain as pg
else:
    import paired_gain as pg


def terrain(k):
    valid,mountain,clearance,_ = hybrid.layers(k)
    playable = valid & ~mountain
    angles = np.arange(32)*np.pi/16
    rays = np.c_[np.cos(angles),np.sin(angles)]
    offsets = rays[None]*np.sqrt((np.arange(6)+.5)/6)[:,None,None]

    def extract(b,x,z):
        calls,ok,f = pg.features(b,x,z)
        center = calls[:,:,:2]
        points = center[:,:,None,None]+calls[:,:,2:,None,None]*offsets
        i,j = np.rint(points).astype(int).transpose(4,0,1,2,3)
        inside = (i>=0)&(j>=0)&(i<valid.shape[1])&(j<valid.shape[0])
        i,j = np.clip(i,0,valid.shape[1]-1),np.clip(j,0,valid.shape[0]-1)
        land = playable[j,i]&inside
        coverage = land.mean(2)
        v = pg.unit(center-x[:,None,1,:2])
        outer = (v@rays.T)>0
        features = [coverage.mean(2),coverage.std(2),land[:,:,:2].mean((2,3)),
                    (valid[j,i]&inside).mean((2,3)),(coverage*outer).mean(2),
                    (coverage>.8).mean(2),(land*np.minimum(1,clearance[j,i]/25)).mean((2,3))]
        a = np.stack(features,2)
        return calls,ok,np.concatenate([f,a[:,1:]-a[:,:1]],2)
    return extract


if __name__=='__main__':
    for key in ('WE','SP'):
        pg.run(key,terrain(key))
