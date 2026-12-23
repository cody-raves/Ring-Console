"""Distill R3 to the browser grid format. Defaults to Storm Point."""
import base64
import numpy as np
from replay import grid_train, grid_learning_curve, hybrid, side_rank, gap_travel_check, transfer_field
from replay.recent_heading import norm, unit, score
from ring_console import grid_model, terrain_route
if __package__:
    from . import outward_probe as op, profile_ladder as ladder
else:
    import outward_probe as op, profile_ladder as ladder

SIZE, SIDE = grid_model.SIZE, grid_model.SIDE


def cells(bank, points, key="SP"):
    vec, ratio = grid_train._cells(key, 3, bank, points)
    outer, inner = np.median(bank[:, :2, 2], axis=0)
    prev = points-unit(points-SIDE/2)*(outer-inner)
    pairs = np.stack([np.c_[v, np.full(len(v), r)]
                      for v,r in ((prev, outer), (points, inner))], axis=1)
    room = inner*(1-ratio)
    call = np.c_[points+vec/127*room, np.full(len(points), inner*ratio)]
    if key == "SP":
        layers = terrain_route.layers(hybrid.layers("SP")[2])
        fit = terrain_route.fit(bank[:, :3], layers, 100)
        first = terrain_route.rotate(pairs, call, layers, fit)
        second = side_rank.rotate(bank, pairs, first)
        full = op.extend(bank, pairs, op.adjust(key, bank, pairs, second))
    else:
        # WE already includes terrain in the base grid.
        first = op.adjust(key, bank, pairs, call)
        second = op.extend(bank, pairs, call)
        full = op.extend(bank, pairs, first)
    def pack(z):
        v = (z[:, :2]-points)/room
        return np.rint(127*v/np.maximum(1, norm(v)[:, None])).astype(np.int8)
    return [vec, pack(first), pack(second), pack(full)], ratio


def grids(bank, query=None, key="SP"):
    if query is None:
        index = np.arange(SIZE**2)
    else:
        xy = np.floor(np.clip(query*SIZE/SIDE-.5, 0, SIZE-2)).astype(int)
        index = np.unique((xy[:, 0]+SIZE*xy[:, 1])[:, None]+[0,1,SIZE,SIZE+1])
    points = (np.c_[index%SIZE, index//SIZE]+.5)*SIDE/SIZE
    tables = np.zeros((4, SIZE**2, 2), dtype=np.int8)
    # Synthetic points only. Keep destination features bounded in memory.
    for chunk in np.array_split(np.arange(len(index)), (len(index)+511)//512):
        values, ratio = cells(bank, points[chunk], key)
        tables[:, index[chunk]] = values
    return tables.reshape(4, SIZE, SIZE, 2), ratio


def predict(table, ratio, x):
    raw = base64.b64encode(table.tobytes())
    restored = np.frombuffer(base64.b64decode(raw, validate=True), np.int8).reshape(table.shape)
    p, radius = x[:, 1, :2], x[:, 1, 2:]
    delta = grid_model.interpolate(restored, p)*radius*(1-ratio)
    assert np.all(norm(delta) <= radius[:, 0]*(1-ratio)+1e-6)
    return np.c_[p+delta, radius*ratio]


def evaluate(s, key="SP"):
    rows = []
    for public, x, y in gap_travel_check.cases(key, 3, s):
        p = x[:, 1, :2]
        bank = np.vstack(transfer_field.banks(key, s)) if s in ladder.TEST else public
        tables, ratio = grids(bank, p, key)
        control = grid_learning_curve.estimate(key, 3, public, x)
        calls = [control, *[predict(table, ratio, x) for table in tables]]
        if bank is public:
            np.testing.assert_allclose(control, calls[1])
        rows.append(np.column_stack([score(z, y) for z in calls]))
    return np.vstack(rows)


def verify(s, key="SP"):
    public, x, y = next(gap_travel_check.cases(key, 3, s))
    bank = np.vstack(transfer_field.banks(key, s))
    full, ratio = grids(bank, key=key)
    sparse, r = grids(bank, x[:, 1, :2], key)
    np.testing.assert_allclose(predict(full[-1], ratio, x), predict(sparse[-1], r, x))
    control, cr = grid_train.train(key, 3, public)
    if s == "gameplay":
        shipped, sr = grid_model.load(next(m for m,k in grid_model.MAPS.items() if k==key), 3)
        np.testing.assert_array_equal(control, shipped)
        assert cr == sr
    deltas = []
    for seed in range(16):
        trial = x.copy()
        trial[:, 1, :2] += np.random.default_rng(seed).normal(0, 2, (len(x), 2))
        deltas.append(100*(score(predict(full[-1], ratio, trial), y)-
                           score(predict(control, cr, trial), y)).mean())
    print(s, "2px noise delta range", min(deltas), max(deltas))
    return {"ratio":ratio, "vectors":base64.b64encode(full[-1].tobytes()).decode("ascii")}


def run(key):
    data = {s:evaluate(s, key) for s in (*ladder.phase.TRAIN, *ladder.TEST, "S30S1")}
    for s,a in [*data.items(), ("S31", np.vstack([data["S31S1"],data["S31S2"]])),
                ("mixed", np.vstack([v for k,v in data.items() if k!="gameplay"]))]:
        print(s, *[ladder.summary(c) for c in a.T], flush=True)
    for split in ladder.TEST:
        verify(split, key)


if __name__ == "__main__":
    for key in ("WE", "SP"):
        print(key, flush=True)
        run(key)
