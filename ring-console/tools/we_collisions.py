"""Descriptive only. Pairs share games; these are not independent trials."""
from replay.forward_data import full
import numpy as np
from replay.recent_heading import norm, unit
a=full('WE')[0]
for t in (3,4,5):
    p=a[:,t-2,:2]
    v=a[:,t-1,:2]-p
    i,j=np.triu_indices(len(a),1)
    gap=norm(a[i,:t-1,:2]-a[j,:t-1,:2])
    opposite=(unit(v[i])*unit(v[j])).sum(1)<0
    for width in (10,20,40):
        m=gap[:,-2:].max(1)<=width
        h=gap.max(1)<=width
        for name,mask in [('pair',m),('full',h)]:
            if mask.any():
                print(t,width,name,mask.sum(),opposite[mask].sum(),np.median(norm(v[i]-v[j])[mask]).round(1))
    k=gap[:,-2:].max(1).argmin()
    print('closest pair: previous centers, target center',np.round([*gap[k],norm(a[i[k],t-1,:2]-a[j[k],t-1,:2])],1))
