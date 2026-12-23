"""Paired WE R3 audit at blind-call precision. Run from the private replay workspace."""
import numpy as np
if __package__:
    from . import band_gate as bg
else:
    import band_gate as bg


def audit(train,b,x,y,z):
    calls = [z,*bg.shadow_we3(train,b,x,z)]
    rounded = [np.rint(c) for c in calls]
    excess = [bg.norm(c[:,:2]-x[:,1,:2])+c[:,2]-x[:,1,2] for c in rounded]
    return np.column_stack([bg.score(c,y) for c in calls+rounded]+excess)


def report(name,a):
    print(name,len(a),"outside",(a[:,6:]>0).sum(0))
    for mode,start in (("raw",0),("pixel",3)):
        ref,shadow,both = a[:,start:start+3].T
        print(mode,[bg.ladder.summary(c) for c in (ref,shadow,both)])
        for label,base in (("ref",ref),("shadow",shadow)):
            d = (both-base)*100
            draws = np.random.default_rng(333).choice(d,(10000,len(d))).mean(1)
            print(label,round(d.mean(),4),np.quantile(draws,[.025,.975]).round(4),
                  "W/L",sum(d>1e-7),sum(d< -1e-7),
                  "hits +/-",sum((base<.8)&(both>=.8)),sum((base>=.8)&(both<.8)))


if __name__=="__main__":
    phase = bg.ladder.phase
    train = np.vstack([bg.collect("WE",s) for s in phase.TRAIN])
    groups = {}
    for s in (*bg.ladder.TEST,"S30S1",*phase.TRAIN):
        groups[s] = np.vstack([audit(train if s in bg.ladder.TEST else bg.crossfit("WE",b),b,x,y,z)
                               for b,x,y,z,_ in phase.batches("WE",3,s)])
        report(s,groups[s])
    report("S31",np.vstack([groups[s] for s in bg.ladder.TEST[:2]]))
    report("archive",np.vstack([v for k,v in groups.items() if k!="gameplay"]))
