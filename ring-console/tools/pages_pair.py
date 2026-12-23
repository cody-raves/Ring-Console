"""Replay Pages defaults and research profiles on identical measured pairs."""
import numpy as np
from replay import direction_blind
from replay.recent_heading import norm, score
from ring_console import vision
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def forecasts(k, t, x, ref):
    def default(pair):
        circles = [vision.RingCircle(j, *row) for j, row in enumerate(pair, t-2)]
        return direction_blind.default(k, circles)
    app = np.array([default(pair) for pair in x])
    yield ref
    yield app
    # Interpolating all three coordinates preserves containment.
    for weight in (.125, .25, .5):
        blend = ref+weight*(app-ref)
        assert np.all(norm(blend[:, :2]-x[:, 1, :2])+blend[:, 2]<=x[:, 1, 2]+1e-4)
        yield blend


def evaluate(k, t, s):
    rows = []
    for bank, x, y, z, _ in ladder.phase.batches(k, t, s):
        ref = next(c for i,c in enumerate(ladder.phase.options(bank,x,z,t))
                   if i==ladder.INDEX[k,t])
        rows.append(np.column_stack([score(c, y) for c in forecasts(k, t, x, ref)]))
    return np.vstack(rows)


def main():
    for k,t in ladder.INDEX:
        dev = np.vstack([evaluate(k,t,s) for s in ladder.phase.TRAIN])
        choice = 2+int(dev[:, 2:].mean(0).argmax())
        first, second, hand = [evaluate(k,t,s) for s in ladder.TEST]
        s31 = np.vstack([first,second])
        mixed = np.vstack([evaluate(k,t,"S30S1"), dev, s31])
        print(k, t, "dev", (100*dev.mean(0)).round(2), "blend col", choice)
        for name,a in [("mixed",mixed),("S31",s31),("hand", hand)]:
            app, ref = a[:,1], a[:,0]
            print(name, *[ladder.summary(c) for c in (app,ref,a[:,choice])],
                  "best",round(100*np.maximum(app,ref).mean(),2),
                  "rescues", sum((ref<.3)&(app>=.8)), flush=True)


if __name__ == "__main__":
    main()
