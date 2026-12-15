import pickle, numpy as np, json, sys
from scipy.optimize import linear_sum_assignment
from paths import B
sw=pickle.load(open(B+"out/swolca2024.pkl","rb")); th=sw["theta"].mean(0); K=th.shape[1]
CN=json.load(open(B+"code/class_names.json"))["short"]
out={}
for Kf in (5,7):
    try: f=pickle.load(open(B+f"out/sens_k{Kf}.pkl","rb"))
    except FileNotFoundError: continue
    t2=f["theta"].mean(0); p2=f["pi"].mean(0)
    cost=np.abs(th[:,:,None,:]-t2[:,None,:,:]).sum((0,3))/th.shape[0]   # K6 x Kf
    # each Kf class -> nearest K6 class
    near=cost.argmin(0)
    rows=[]
    for c in range(Kf):
        rows.append(dict(cls=c+1, pi=float(p2[c]), nearest=int(near[c])+1, name=CN[near[c]], dist=float(cost[near[c],c]),
                         beta=float(f["beta"][:,c].mean())))
    out[Kf]=rows
    print("K=",Kf); [print(r) for r in rows]
json.dump(out,open(B+"out/sens_match.json","w"),ensure_ascii=False,indent=1)
