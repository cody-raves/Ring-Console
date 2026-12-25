"""Paired blind IoU in parent-relative 1355-panel pixels. Standard library only."""
import csv
import math
import statistics
from pathlib import Path


def continuation(prev, parent_r, child_r):
    # vision.py at 03ef07a: desired_child_gap + clamp_inside_parent.
    x,y,r = prev
    distance = math.hypot(x,y)
    gap = r - parent_r - distance
    room = max(0, parent_r-child_r)
    if gap > max(6, .025*r):
        room -= min(.55*room, max(10, .09*parent_r, .5*gap*parent_r/max(r,1)))
    scale = min(1,room/distance) if distance else 0
    return -x*scale,-y*scale,child_r


def iou(a,b):
    d = math.dist(a[:2],b[:2])
    r,s = a[2],b[2]
    if d >= r+s:
        return 0.
    if d <= abs(r-s):
        return (min(r,s)/max(r,s))**2
    def segment(u,v):
        t = math.acos(max(-1,min(1,(d*d+u*u-v*v)/(2*d*u))))
        return u*u*(t-math.sin(t)*math.cos(t))
    area = segment(r,s)+segment(s,r)
    return area/(math.pi*(r*r+s*s)-area)


def evaluate():
    rows = []
    with Path(__file__).with_name("blind-offsets.csv").open() as fp:
        reader = csv.reader(fp)
        next(reader)
        for match,ring,tier,*data in reader:
            x,y,r,parent,u,v,s,a,b,c = map(float,data)
            calls = [(u,v,s),(0,0,s),continuation((x,y,r),parent,s)]
            scores = [iou(call,(a,b,c)) for call in calls]
            hits = [math.dist(call[:2],(a,b)) <= c/2 for call in calls]
            rows.append((match,ring,tier,scores,hits))
    assert len(rows)==len({row[:2] for row in rows})==42
    return rows


def report(rows):
    print("subset,map,ring,matches,n,primary,center,pull,vs_center_pp,vs_pull_pp,primary_half,center_half,pull_half")
    for label,tiers in [("all",{"none","low","medium","high"}),("high",{"high"}),
                        ("low_medium",{"low","medium"}),("untiered",{"none"})]:
        for m in ["","WE","SP","ED"]:
            for t in ["R3","R4","R5","all"]:
                g = [z for z in rows if z[0].startswith(m) and (t=="all" or z[1]==t) and z[2] in tiers]
                if not g:
                    continue
                p,c,k = [100*statistics.mean(x) for x in zip(*(z[3] for z in g))]
                hits = [sum(x) for x in zip(*(z[4] for z in g))]
                print(label,m or "all",t,len({z[0] for z in g}),len(g),
                      *(f"{v:.2f}" for v in [p,c,k,p-c,p-k]),*hits,sep=",")


if __name__ == "__main__":
    report(evaluate())
