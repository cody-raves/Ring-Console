"""Retrospective, not forward validation: change archive density and locality."""
from unittest.mock import patch
import numpy as np
from scipy.spatial.distance import cdist
from replay import forward_data, transfer_field
from replay.recent_heading import score, norm
if __package__:
    from . import fresh_local as f
else:
    import fresh_local as f


def forecast(t, bank, x):
    # WE uses the concatenated bank only. Preserve order for inner folds.
    with patch.object(transfer_field,'banks',return_value=(bank,bank[:0])):
        z = f.frame_shift.forecast('WE',t,x,'gameplay')
    assert np.all(norm(z[:, :2]-x[:,1,:2])+z[:,2]<=x[:,1,2]+1e-5)
    return z


def trial(t, seed):
    paths, ids, splits = forward_data.full('WE')
    assert len(paths)==len(set(ids))==306
    rng = np.random.default_rng(seed)
    result = np.full((306,4),np.nan)
    for test in np.split(rng.permutation(len(paths)),17):
        train = np.setdiff1d(np.arange(len(paths)),test)
        assert len(train)==288 and not np.intersect1d(test,train).size
        x = paths[test,t-3:t-1].copy()
        bank = paths[train]
        distance = cdist(bank[:,t-2,:2],x[:,1,:2]).min(1)
        # Half-history arms: random; remote only; nearest to the test batch.
        random = np.sort(rng.choice(len(train),144,replace=False))
        near, far = np.split(distance.argsort(),2)
        calls = [forecast(t,b,x) for b in (bank[random],bank[np.sort(far)],
                                         bank[np.sort(near)],bank)]
        y = paths[test,t-1]
        result[test] = np.column_stack([score(z,y) for z in calls])
    assert np.isfinite(result).all()
    return result


def run(t):
    values = np.stack([trial(t,s) for s in (731,732,733)])
    for label,mask in [('all',np.ones(306,bool)),
                       ('S31',np.array([s.startswith('S31') for s in forward_data.full('WE')[2]]))]:
        a = values[:,mask]
        print(t,label,len(a[0]),(100*a.mean((0,1))).round(2),
              'hits',(a>=.8).sum(1).mean(0).round(1),
              'severe',(a<.3).sum(1).mean(0).round(1),
              'full by partition',(100*a[:,:,3].mean(1)).round(2),flush=True)


if __name__=='__main__':
    for target in (3,4,5):
        run(target)
