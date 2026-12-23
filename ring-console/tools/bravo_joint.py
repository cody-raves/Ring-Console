"""WE R4: jointly refine heading and travel by local equal-radius IoU."""
import numpy as np
from replay.recent_heading import norm, score
if __package__:
    from .bravo_we4 import batches, ladder
else:
    from bravo_we4 import batches, ladder


def variants(bank, x, ref):
    yield ref
    p = x[:, 1, :2]
    q = bank[:, 2, :2]
    room = (x[:, 1, 2] - ref[:, 2])[:, None]
    base = (ref[:, :2] - p) / room
    moves = (bank[:, 3, :2] - q) / (bank[:, 2, 2:] - bank[:, 3, 2:])
    dist = norm(p[:, None] - q)
    incoming = (p - x[:, 0, :2]) / (x[:, 0, 2:] - x[:, 1, 2:])
    prev = (q - bank[:, 1, :2]) / (bank[:, 1, 2:] - bank[:, 2, 2:])
    mismatch = norm(incoming[:, None] - prev)
    for width in (35., 75., 150.):
        for conditional in (False, True):
            w = np.exp(-.5*((dist / width)**2 + conditional*mismatch**2))
            w /= w.sum(1, keepdims=True) + .5
            z = base.copy()
            # Iteratively reweight by -d(IoU)/d(squared separation).
            # A tiny distance floor keeps coincident centers finite.
            for _ in range(8):
                r = np.clip(norm(z[:, None] - moves)*room/(2*ref[:, 2:]), .01, 1.)
                h = np.sqrt(1-r*r)
                a = np.arccos(r)-r*h
                vote = w*h/(r*(np.pi-a)**2)
                z = (vote @ moves + .1*base)/(vote.sum(1, keepdims=True)+.1)
                z /= np.maximum(1., norm(z)[:, None])
            for gain in (.25, .65, 1.):
                yield np.c_[p + room*(base + gain*(z-base)), ref[:, 2]]


def evaluate(split):
    rows = []
    for bank, x, y, ref in batches(split):
        calls = list(variants(bank, x, ref))
        for c in calls:
            assert np.all(norm(c[:, :2]-x[:, 1, :2])+c[:, 2] <= x[:, 1, 2]+1e-5)
        rows.append(np.column_stack([score(c, y) for c in calls]))
    return np.vstack(rows)


if __name__ == "__main__":
    dev = np.vstack([evaluate(s) for s in ladder.phase.TRAIN])
    choice = 1 + int(dev[:, 1:].mean(0).argmax())
    print("dev", choice, (100*dev.mean(0)).round(4))
    first, second, hand = map(evaluate, ladder.TEST)
    s31 = np.vstack([first, second])
    mixed = np.vstack([evaluate("S30S1"), dev, s31])
    for name, a in (("hand", hand), ("S31", s31), ("mixed", mixed)):
        print(name, ladder.summary(a[:, 0]), ladder.summary(a[:, choice]), ladder.phase.guard(a, choice))
