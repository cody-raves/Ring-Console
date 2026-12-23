"""Retrospective R3 replay after adding scored manual triples to training only."""
from pathlib import Path
import json
import numpy as np
from replay import transfer_field, grid_learning_curve, forward_data, side_rank
from unittest.mock import patch
from replay.recent_heading import score, norm
if __package__:
    from . import source_mix, profile_ladder as ladder, outward_probe
else:
    import source_mix, profile_ladder as ladder, outward_probe


def manual(key):
    rows = [json.loads(p.read_text(encoding="utf-8-sig"))
            for p in sorted(Path("replay/manual_calls").glob("*-r3.json"))]
    rows = [r for r in rows if r["map"]==key and r["status"]=="scored"]
    assert rows and len({r["name"] for r in rows})==len(rows)
    a = np.asarray([r["inputs"]+[r["actual"]] for r in rows])
    assert a.shape==(len(rows),3,3) and np.all(np.diff(a[:,:,2],axis=1)<0)
    return a


def replay(k,s,examples):
    out = []
    for b,x,y,ref,_ in ladder.phase.batches(k,3,s):
        # Flag possible duplicates on visible inputs alone.
        assert norm(x[:,None,:,:2]-examples[None,:,:2,:2]).max(2).min()>3
        if s in ladder.TEST:
            public,extra = transfer_field.banks(k,s)
            def predict(add):
                # The SP side ranker needs real R5 centers. Freeze its full-path bank.
                def rank(pairs,calls,split):
                    return side_rank.rotate(np.vstack([extra,public]),pairs,calls)
                with patch.object(side_rank,"predict",rank):
                    return source_mix.forecast(k,3,s,x,np.vstack([public[:,:3],add]),extra[:,:3])
        else:
            def predict(add):
                bank = np.vstack([b[:,:3],add])
                z = grid_learning_curve.estimate(k,3,bank,x)
                return outward_probe.extend(bank,x,outward_probe.adjust(k,bank,x,z))
        np.testing.assert_allclose(predict(examples[:0]),ref,atol=1e-6)
        new = predict(examples)
        assert np.all(norm(new[:,:2]-x[:,1,:2])+new[:,2]<=x[:,1,2]+1e-6)
        distance = norm(x[:,None,1,:2]-examples[None,:,1,:2]).min(1)
        # Exploratory follow-up: taper the refit over the inspected 100px region.
        local = ref + np.maximum(0.,1.-distance[:,None]/100)*(new-ref)
        out.append(np.column_stack([score(ref,y),score(new,y),distance,score(local,y)]))
    return np.vstack(out)


def main():
    for k in ("WE","SP"):
        a = manual(k)
        groups = [replay(k,s,a) for s in ("S30S1",*ladder.phase.TRAIN,*ladder.TEST)]
        archive = np.vstack(groups[:-1])
        assert len(archive)==len(forward_data.full(k)[0])
        for label,rows in (("mixed",archive),("S31",np.vstack(groups[4:6])),
                           ("hand",groups[-1]),("near",archive[archive[:,2]<100]),
                           ("far",archive[archive[:,2]>=100])):
            delta = rows[:,1]-rows[:,0]
            print(k,len(a),label,[ladder.summary(c) for c in rows[:,[0,1,3]].T],
                  "moves >1pp",sum(delta>.01),sum(delta<-.01),flush=True)


if __name__=="__main__":
    main()
