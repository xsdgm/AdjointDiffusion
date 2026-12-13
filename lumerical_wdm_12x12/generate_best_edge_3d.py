#!/usr/bin/env python3
"""Reconstruct the optimized BEI edge as a 63-degree anisotropic 3-D volume."""
from pathlib import Path
import sys
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.io import savemat
from scipy.ndimage import distance_transform_edt

ROOT=Path(__file__).resolve().parent; WORK=ROOT/"edge_optimization"
sys.path.insert(0,str(ROOT)); import edge_optimize_lumerical_bei as eo
raw=np.squeeze(np.load(ROOT/"best_structure_bin_top150nm_cleaned.npz")["arr_0"]); mask=raw>(0.5 if raw.max()<=1 else 127.5)
best=np.load(WORK/"checkpoint.npz")["best_params"]
c=-6+(np.arange(128)+.5)*eo.PITCH_UM
sdf=(distance_transform_edt(mask)-distance_transform_edt(~mask))*eo.PITCH_UM
x=np.linspace(-16,16,641); y=np.linspace(-10,10,401); z=np.array([-.15,-.125,-.075,-.025,0,.025,.075,.125,.15])
xx,yy=np.meshgrid(x,y,indexing="ij")
base=RectBivariateSpline(c,c,sdf,kx=1,ky=1)(x,y)
disp=eo.MAX_EDGE_SHIFT_UM*RectBivariateSpline(np.linspace(-6,6,8),np.linspace(-6,6,8),best.reshape(8,8),kx=3,ky=3)(x,y)
mid=base+disp
left=xx<-6; right=xx>6
external=np.full_like(mid,-1.0); external[left]=.5-np.abs(yy[left]); external[right]=np.maximum(.5-np.abs(yy[right]-1),.5-np.abs(yy[right]+1))
mid=np.where(left|right,external,mid)
ncl=np.sqrt(2.085); bulk={1310:(4.904464833051687,4.607265369150982),1550:(4.873,4.585)}
for wl,(eo2,ee2) in bulk.items():
 eps=np.full((len(x),len(y),len(z),3),ncl*ncl)
 core=np.array([eo2,ee2,eo2])
 for iz,zv in enumerate(z):
  if zv<0: occ=np.ones_like(mid)
  else:
   threshold=(zv-.075)*np.tan(np.deg2rad(27))
   occ=np.clip(.5+(mid-threshold)/.05,0,1)
  eps[:,:,iz,:]=eps[:,:,iz,:]+occ[:,:,None]*(core[None,None,:]-eps[:,:,iz,:])
 savemat(WORK/f"best_edge_anisotropic_{wl}nm.mat",{"n":np.sqrt(eps),"x":x[:,None]*1e-6,"y":y[:,None]*1e-6,"z":z[:,None]*1e-6,"n_clad":np.array([[ncl]])},do_compression=True)
 print(wl,np.min(mid),np.max(mid))
 # Reuse the already validated full-3D project setup and change only artifacts.
 run=(ROOT/f"run_{wl}nm.lsf").read_text()
 run=run.replace(f"anisotropic_index_{wl}nm.mat",f"edge_optimization/best_edge_anisotropic_{wl}nm.mat")
 run=run.replace(f"wdm_{wl}nm.fsp",f"edge_optimization/best_edge_3d_{wl}nm.fsp")
 run=run.replace(f"raw_results_{wl}nm.mat",f"edge_optimization/best_edge_3d_raw_{wl}nm.mat")
 run=run.replace(f"result_names_{wl}nm.txt",f"edge_optimization/best_edge_3d_result_names_{wl}nm.txt")
 run=run.replace(f"total_power_{wl}nm.txt",f"edge_optimization/best_edge_3d_total_power_{wl}nm.txt")
 (WORK/f"run_best_edge_3d_{wl}nm.lsf").write_text(run)
 ext=(ROOT/f"extract_{wl}nm.lsf").read_text()
 ext=ext.replace(f"wdm_{wl}nm.fsp",f"edge_optimization/best_edge_3d_{wl}nm.fsp")
 ext=ext.replace(f"mode_results_{wl}nm.mat",f"edge_optimization/best_edge_3d_mode_{wl}nm.mat")
 (WORK/f"extract_best_edge_3d_{wl}nm.lsf").write_text(ext)
