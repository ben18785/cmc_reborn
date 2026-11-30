"""Long-format data (ID, TIME, DV, EVID, DOSE, WT) for the nlmixr2 baseline on a population-PK example:
the same individuals, designs and concentrations the other methods fit. The closed-form model in
fit_nlmixr2_pk.R takes the dose as a covariate, so there are no dosing records."""
import argparse

import numpy as np

from cmc.pk import Designs

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
z = np.load(a.data)
d = Designs.from_npz(z)
with open(a.out, "w") as f:
    f.write("ID,TIME,DV,EVID,DOSE,WT\n")
    for i in range(d.n):
        for t, y in zip(d.times[i][d.mask[i]], d.y[i][d.mask[i]]):
            f.write(f"{i + 1},{t:g},{y:.6f},0,{d.dose[i]:g},{d.wt[i]:g}\n")
