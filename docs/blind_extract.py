"""Extract the fixed blind cohort from the private replay directory, not historical validation."""
import csv
from pathlib import Path
from blind_baselines import iou, continuation
import json, hashlib

root = Path("replay")
out = Path(__file__).with_name("blind-offsets.csv")
rows = []
ids = {}


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def add(m, name, t, history, call, actual, saved, tier="none", pull=None):
    key = (m, name)
    match = ids.setdefault(key, f"{m}{1+sum(k[0]==m for k in ids)}")
    prev, parent = history[-2:]
    def relative(circle):
        return circle[0]-parent[0], circle[1]-parent[1], circle[2]
    assert abs(iou(call, actual) - saved) < 0.0001, (name,t,call,actual,saved)
    if pull is not None:
        calc = continuation(relative(prev), parent[2], call[2])
        assert max(abs(x-y) for x,y in zip(calc,relative(pull))) < .01, (name,t,calc,relative(pull))
    rows.append([match,t,tier,*relative(prev),parent[2],*relative(call),*relative(actual)])


for p in sorted(root.glob("??-*-blind.json")):
    a = p
    for t, suffix in zip(["R3","R4","R5"], ["R3-R4","R4-R5","R5-result"]):
        b = p.with_name(p.name.replace("blind",suffix))
        if not b.exists():
            close = read(p.with_name(p.name.replace("blind","closure")))
            assert t == "R5" and not close[t]["includeInAccuracy"]
            break
        d,e = read(a),read(b)
        c = d.get(t+"confidence",{})
        if not c and p.name.startswith("SP-69"):
            c = read(p.with_name(p.name.replace("blind","blind-confidence")))
            assert c["lock"] == sha(a) and c["utc"] < e["utc"]
        z = e[t+"scores"][d["primary"]]
        assert d["utc"] < e["utc"] and d[t][d["primary"]] == z["call"]
        assert e.get("priorSHA",sha(a)) == sha(a)
        add(p.name[:2],p.stem,t,d["observed"],z["call"],e["observed"][-1],
            z["IoU"],c.get("tier","none"),d[t].get("continue-pull"))
        a = b

for p in sorted(root.glob("fresh_vector/*/*.scores.json")):
    d = read(p)
    a = p.with_name(p.name.replace("scores","lock"))
    l = read(a)
    m = p.parent.name[:2].upper()
    if m == "ED":
        assert d["lock_sha256"] == sha(a) and l["blind_locked"]
        z = d["scores"]["terrain_v4"]
        assert l["experimental"]["terrain_v4"] == z["circle"]
    else:
        assert m == "SP" and d["locks"][a.name] == sha(a)
        z = d["scores"][a.name]["hybrid_v2"]
        assert l["calls"]["hybrid_v2"]["circle"] == z["circle"]
    add(m,p.parent.name,p.name[:2],l["inputs"],z["circle"],d["actual"],z["overlap"],
        pull=l.get("circles",{}).get("continue-pull"))

for p in sorted(root.glob("provisional/*.json")):
    d = read(p)
    m = p.name[:2].upper()
    k = "terrain_v4" if m == "ED" else "hybrid_v2"
    if d.get("status") != "scored" or not (d.get("prospective") or d.get("locked_utc")):
        continue
    if k not in d.get("experimental",{}):
        continue
    v = d["verification"]
    add(m,p.stem[:-3],"R"+str(d["target"]),d["inputs"],d["experimental"][k],
        v["actual"],v["scores"][k]["overlap"],pull=d["circles"].get("continue-pull"))

assert len(rows) == len({tuple(r[:2]) for r in rows}) == 42
with out.open("w",newline="") as fp:
    writer = csv.writer(fp,lineterminator="\n")
    writer.writerow("match ring tier prev_x prev_y prev_r parent_r call_x call_y call_r actual_x actual_y actual_r".split())
    writer.writerows(rows)
