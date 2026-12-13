"""
验证 FDTD resolution=30 下 TM 传输率是否改善（只跑 forward，不跑 adjoint）。

基准（resolution=21, tfln_topo）:
  fom_tm_desired ≈ 0.163%,  fom_tm_cross ≈ 0.213%,  TM total ≈ 0.377%

本脚本评估同一结构在 resolution=30 下，不需要 adjoint 梯度，节省约一半时间。
"""
import sys, os
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import wandb
wandb.init(mode="disabled")

import meep as mp
import meep.adjoint as mpa
import autograd.numpy as npa

from guided_diffusion.pbs_builder import build_pbs_simulation, build_pbs_ports
from guided_diffusion.pbs_platform import get_pbs_platform_config

PLATFORM = "tfln_topo"   # resolution=21, 90° sidewall, grid_nz=1
NPZ_PATH = (
    "logs/sim-guided/"
    "pbs_tfln_topo90_scratch_img=64_tsr=50_class=0_eta=1_20260613_135559/"
    "best_structure_bin.npz"
)

arr = np.load(NPZ_PATH)["arr_0"].squeeze()
struct = (arr / 255.0).astype(float)
print(f"结构形状: {struct.shape}  fill={struct.mean():.3f}")
print(f"平台: {PLATFORM}  (resolution=21, 90°, grid_nz=1, output_wg_width=2.0µm)")
print()
sys.stdout.flush()


def run_forward_pol(pol):
    """运行单个偏振的 forward 仿真，返回 (top_fom, bottom_fom)。"""
    try:
        mp.reset_meep()
    except Exception:
        pass

    cfg = get_pbs_platform_config(PLATFORM)
    fcen = 1.0 / cfg.wavelength_um

    print(f"[{pol}] 构建仿真...", flush=True)
    sim_data = build_pbs_simulation(mp, mpa, struct, pol, platform=PLATFORM, fcen=fcen)
    sim = sim_data["sim"]
    design_region = sim_data["design_region"]
    parity = sim_data["parity"]
    flattened_weights = sim_data["flattened_weights"]

    print(f"[{pol}] 构建 ports...", flush=True)
    port_source, port_top, port_bottom = build_pbs_ports(
        mp, mpa, sim, cfg, parity, sim_data["pol"], sim_data["fcen"]
    )

    def J_top(source_coef, top_coef, bottom_coef):
        denom = source_coef + 1e-12
        return npa.abs(top_coef / denom) ** 2

    def J_bottom(source_coef, top_coef, bottom_coef):
        denom = source_coef + 1e-12
        return npa.abs(bottom_coef / denom) ** 2

    opt = mpa.OptimizationProblem(
        simulation=sim,
        objective_functions=[J_top, J_bottom],
        objective_arguments=[port_source, port_top, port_bottom],
        design_regions=[design_region],
        fcen=fcen,
        df=0,
        nf=1,
        decay_by=1e-3,
        maximum_run_time=cfg.default_max_run_time,
    )

    print(f"[{pol}] update_design...", flush=True)
    opt.update_design([flattened_weights])

    print(f"[{pol}] forward_run 开始 (max_run_time={cfg.default_max_run_time} meep units)...", flush=True)
    opt.forward_run()
    print(f"[{pol}] forward_run 完成", flush=True)

    f0 = opt.f0   # [top_fom, bottom_fom]
    top_fom = float(np.asarray(f0[0]).item())
    bottom_fom = float(np.asarray(f0[1]).item())
    return top_fom, bottom_fom


results = {}
for pol in ["TE", "TM"]:
    print(f"\n{'='*60}")
    print(f"偏振: {pol}")
    print(f"{'='*60}", flush=True)
    top_fom, bottom_fom = run_forward_pol(pol)
    results[pol] = {"top": top_fom, "bottom": bottom_fom}
    print(f"\n[{pol}] top_port={top_fom:.4f}  bottom_port={bottom_fom:.4f}", flush=True)

print("\n" + "=" * 60)
print("最终结果汇总")
print("=" * 60)

te_top = results["TE"]["top"]
te_bot = results["TE"]["bottom"]
tm_top = results["TM"]["top"]
tm_bot = results["TM"]["bottom"]

# PBS约定: TE→top(desired), TM→bottom(desired)
print(f"  TE  desired(top)  = {te_top*100:.3f}%   cross(bottom) = {te_bot*100:.3f}%")
print(f"  TM  desired(bot)  = {tm_bot*100:.3f}%   cross(top)    = {tm_top*100:.3f}%")
print(f"  TM total (desired+cross) = {(tm_top+tm_bot)*100:.3f}%")
print()
print("对比基准 (output_wg=0.8µm, resolution=21):")
print("  TM total ≈ 0.377%")
if (tm_top + tm_bot) * 100 > 5.0:
    print(">>> TM 显著改善！output_wg_width=2.0µm 修复了 TM 导模问题。")
else:
    print(">>> TM 改善不显著，仍存在其他问题。")
sys.stdout.flush()
