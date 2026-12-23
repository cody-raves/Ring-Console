"""Offline two-resolution R3 distillation. Use prior cohorts only."""
import numpy as np
if __package__:
    from . import sp_compact as compact
else:
    import sp_compact as compact


def lookup(key, bank, x, size):
    p = x[:, 1, :2]
    coords = np.clip(p*size/compact.SIDE-.5, 0, size-1)
    left = np.minimum(coords.astype(int), size-2)
    corners = left[:, None]+[[0,0],[1,0],[0,1],[1,1]]
    loc, index = np.unique(corners.reshape(-1,2), axis=0, return_inverse=True)
    chunks = [compact.cells(bank, (part+.5)*compact.SIDE/size, key)
              for part in np.array_split(loc, (len(loc)+511)//512)]
    ratio = chunks[0][1]
    assert all(r == ratio for _,r in chunks)
    values = np.concatenate([v for v,_ in chunks], axis=1)
    dx, dy = (coords-left).T
    w = np.stack([(1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy], 1)
    raw = values[0][index].reshape(-1,4,2)/127.
    spread = compact.norm(raw-raw.mean(1, keepdims=True)).max(1)
    def forecast(table):
        v = table[index].reshape(-1,4,2)/127.
        length = np.minimum(1, (compact.norm(v)*w).sum(1, keepdims=True))
        heading = compact.unit((w[..., None]*v).sum(1))
        r = x[:, 1, 2:]
        return np.c_[p+heading*length*r*(1-ratio), r*ratio]
    return forecast(values[-1]), spread


def calls(key, bank, x):
    coarse, spread = lookup(key, bank, x, 64)
    fine, _ = lookup(key, bank, x, 128)
    gate = spread > {"WE":.2, "SP":.4}[key]
    return coarse, np.where(gate[:, None], fine, coarse), fine, (coarse+fine)/2


def evaluate(key, s):
    rows = []
    for public, x, y in compact.gap_travel_check.cases(key, 3, s):
        bank = np.vstack(compact.transfer_field.banks(key, s)) if s in compact.ladder.TEST else public
        rows.append(np.column_stack([compact.score(z, y) for z in calls(key, bank, x)]))
    return np.vstack(rows)


if __name__ == "__main__":
    for key in ("WE", "SP"):
        data = {s:evaluate(key,s) for s in (*compact.ladder.phase.TRAIN, *compact.ladder.TEST, "S30S1")}
        for s,a in [*data.items(), ("S31", np.vstack([data["S31S1"],data["S31S2"]])),
                    ("mixed", np.vstack([v for k,v in data.items() if k!="gameplay"]))]:
            print(key, s, *[compact.ladder.summary(c) for c in a.T], flush=True)
