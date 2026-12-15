import numpy as np, pandas as pd

def covariates(d):
    V = pd.DataFrame(index=d.index)
    for k, nm in {2: "loc_aimag", 3: "loc_soum", 4: "loc_rural"}.items():
        V[nm] = (d.location == k).astype(float)
    V["n40p"] = d.n_adult_40p.fillna(0).clip(upper=4)
    V["any60p"] = (d.n_60p.fillna(0) > 0).astype(float)
    V["head_female"] = d.head_female.fillna(0)
    V["head_age10"] = (d.head_age.fillna(d.head_age.median()) - 50) / 10
    V["hhsize_c"] = d.n_members.fillna(d.hhsize).clip(upper=10) - 3.5
    V["herder"] = d.herder
    for q in (2, 3, 4):
        V[f"q{q}"] = (d.quarter == q).astype(float)
    return V

