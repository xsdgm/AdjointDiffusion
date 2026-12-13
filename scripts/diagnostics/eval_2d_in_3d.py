"""
验证 2D 优化结构在 3D FDTD 环境下的 FOM。
用法: python eval_2d_in_3d.py
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

STRUCTURES = [
    {
        "tag": "tfln2d 64x64",
        "npz": "logs/sim-guided/pbs_tfln2d_img=64_tsr=200_class=0_eta=1_20260506_152317/best_structure_bin.npz",
    },
]

PLATFORM = "tfln_topo"   # 90°侧壁 + grid_nz=1，当前3D环境
PROP_DIR = "pbs"

os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import wandb
wandb.init(mode="disabled")

import meep as mp
import meep.adjoint as mpa
from guided_diffusion.simulation import pbs_sim

for entry in STRUCTURES:
    tag = entry["tag"]
    npz_path = entry["npz"]

    print(f"\n{'='*60}")
    print(f"评估: {tag}")
    print(f"结构: {npz_path}")
    print(f"平台: {PLATFORM}")
    print("="*60)
    sys.stdout.flush()

    arr = np.load(npz_path)["arr_0"].squeeze()   # (H, W) 0-255
    struct_np = (arr / 255.0).astype(float)       # -> [0, 1]

    fom, _ = pbs_sim(struct_np, t=0, exp_name=tag, platform=PLATFORM, prop_dir=PROP_DIR)

    # metrics 由 pbs_sim 内部 print 到日志，这里再汇总一次
    print(f"\n[结果汇总] {tag}")
    print(f"  平台: {PLATFORM}  结构形状: {struct_np.shape}")
    print(f"  Total FOM = {float(fom):.4f}")
    sys.stdout.flush()

print("\n所有评估完成。")
