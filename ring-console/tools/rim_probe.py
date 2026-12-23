"""R3 offline: prefer headings where only the circumference avoids obstacles."""
import numpy as np
from replay import combined_field, hybrid, side_rank, transfer_check, transfer_field
from replay.recent_heading import score, norm
if __package__:
    from . import outward_probe
else:
    import outward_probe


def rotate(p, v, angle):
    return p + v*np.cos(angle) + np.column_stack((-v[:, 1], v[:, 0]))*np.sin(angle)


def costs(key, centers, radius):
    valid, terrain, _, _ = hybrid.layers(key)
    theta = np.arange(360)*np.pi/180
    rim = centers[:, None] + radius[:, None, None]*np.column_stack((np.cos(theta), np.sin(theta)))
    x, y = np.rint(rim).astype(int).T
    outside = (x < 0) | (y < 0) | (x >= valid.shape[1]) | (y >= valid.shape[0])
    x = x.clip(0, valid.shape[1]-1)
    y = y.clip(0, valid.shape[0]-1)
    blocked = terrain[y, x] & ~outside
    crossings = blocked != np.roll(blocked, 1, axis=0)
    return np.column_stack((blocked.mean(0), crossings.sum(0)/40,
                            (blocked | ~valid[y, x] | outside).mean(0)))


def check(key, split):
    _, pairs, actual = zip(*transfer_check.inputs(key, 3, split))
    x = np.array(pairs, float)
    bank = np.vstack(transfer_field.banks(key, split))
    z = combined_field.predict(key, 3, x, split)
    if key == "SP":
        z = side_rank.predict(x, z, split)
    ref = outward_probe.extend(bank, x, outward_probe.adjust(key, bank, x, z))
    p = x[:, 1, :2]
    v = ref[:, :2]-p
    minus, plus = [costs(key, rotate(p, v, a), ref[:, 2]) for a in (-.25, .25)]
    scores = [score(ref, actual)]
    for delta in (minus-plus).T:
        for scale in (1., -1.):
            call = ref.copy()
            call[:, :2] = rotate(p, v, (scale*delta[:, None]).clip(-.25, .25))
            np.testing.assert_allclose(norm(call[:, :2]-p), norm(v), atol=1e-8)
            scores.append(score(call, actual))
    return np.column_stack(scores)


def report(label, a):
    print(label, len(a), 'ref %', round(100*a[:, 0].mean(), 3),
          'delta pp', (100*(a[:, 1:]-a[:, :1]).mean(0)).round(3), flush=True)


if __name__ == "__main__":
    print("avoid / seek pairs: terrain fraction, terrain transitions, terrain or invalid fraction")
    pooled = []
    for key in ("SP", "WE"):
        groups = []
        for split in ("S31S1", "S31S2", "gameplay"):
            result = check(key, split)
            report(key+" "+split, result)
            if split != "gameplay":
                groups.append(result)
        pooled.extend(groups)
        report(key+" S31", np.vstack(groups))
    report("S31", np.vstack(pooled))
