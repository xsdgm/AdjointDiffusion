#!/usr/bin/env python3
import csv,json
from pathlib import Path
import h5py,numpy as np
R=Path(__file__).resolve().parent; W=R/"edge_optimization"
baseline=json.loads((W/"baseline_ports.json").read_text()); bei=json.loads((W/"result.json").read_text())
original=json.loads((R/"summary.json").read_text())
def mode(wl,port):
 with h5py.File(W/f"best_edge_3d_mode_{wl}nm.mat","r") as f:return float(f[f"R_{port}"]["T_forward"][()].squeeze())
rows=[]
for wl,desired,cross in [(1310,"bottom","top"),(1550,"top","bottom")]:
 b=baseline[str(wl)]; o=next(x for x in original["results"] if x["wavelength_nm"]==wl)
 d3=mode(wl,desired); c3=mode(wl,cross)
 rows.append({"wavelength_nm":wl,"desired_port":desired,"bei_baseline_desired":b[desired],"bei_baseline_cross":b[cross],
 "bei_optimized_desired":bei["ports"][str(wl)][desired],"bei_optimized_cross":bei["ports"][str(wl)][cross],
 "original_3d_desired":o["desired_te0"],"original_3d_cross":o["cross_te0"],"optimized_3d_desired":d3,"optimized_3d_cross":c3,
 "optimized_3d_er_db":float(10*np.log10(d3/c3))})
report={"status":"completed","method":"64-parameter bounded signed-distance edge optimization; Lumerical BEI FDTD; SPSA; paper-style soft-min margin FOM",
"iterations":20,"edge_shift_bound_nm":20,"conservative_top_linewidth_lower_bound_nm":164.82,"best_bei_fom":bei["fom"],"results":rows,
"conclusion":"BEI objective improved, but the manufacturability cleanup plus reduced-model mismatch lowers full-3D performance versus the original uncleaned design."}
(W/"edge_optimization_summary.json").write_text(json.dumps(report,indent=2)+"\n")
(W/"progress.json").write_text(json.dumps({"status":"completed","iterations":20,"best_fom":bei["fom"]},indent=2)+"\n")
with open(W/"edge_optimization_summary.csv","w",newline="") as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(json.dumps(report,indent=2))
