"""Diagnostics for ccamfpsApex's 2022 Endzone & Ring Prediction wiki.
Not a reconstruction of its judgment calls. Requires private Atlas data.
"""
import numpy as np
from replay import forward_data
from replay.recent_heading import norm, unit, score


def audit(k):
    a,_,splits = forward_data.full(k)
    r1,r2,r3,_,r5 = a.transpose(1,0,2)
    p = r2[:,:2]
    axis = unit(r1[:,:2]-677.5)
    room = r2[:,2]-r3[:,2]
    gap = r1[:,2]-r2[:,2]-norm(p-r1[:,:2])
    travel = norm(r3[:,:2]-p)/room
    print(k,"median ratios",np.median(a[:,1:3,2]/a[:,:2,2],axis=0))
    for name,m in (("archive",np.ones(len(p),bool)),("S31",np.char.startswith(splits,"S31"))):
        print(name,m.sum(),"R1 center outside R2",sum(norm(p-r1[:,:2])[m]>r2[m,2]))
        for label,mask in (("touch",abs(gap)<=2),("gap",gap>3)):
            rows = m & mask
            print(label,rows.sum(),"median available travel used",np.median(travel[rows]))
        # C1 + (C2-C1) +/- V1 = C2 +/- V1. Give this axis the best
        # possible sign and distance after reveal and the measured radius.
        delta = r3[:,:2]-p
        along = (delta*axis).sum(1)
        oracle = np.c_[p+axis*np.clip(along,-room,room)[:,None],r3[:,2]]
        print("axis only, hindsight mean",score(oracle[m],r3[m]).mean())
        # Necessary condition for the raw axis to contain an ending inside R5.
        end = r5[:,:2]-p
        miss = norm(end-axis*(end*axis).sum(1,keepdims=True))
        print("axis intersects R5",sum(miss[m]<=r5[m,2]),"median miss to center",np.median(miss[m]))


if __name__=="__main__":
    for key in ("WE","SP"):
        audit(key)
