#!/usr/bin/env python3
"""Stage 2: 3D FDTD AdjointDiffusion (SDEdit) coupler refinement.

Takes a 2D BEI diffusion-generated binary coupler mask, forward-diffuses it to
``t_init`` on the pretrained 128x256 rectangular cosine diffusion model
(`ema_0.9999_025000.pt`), and runs ``t_init + 1`` reverse DPS denoising steps
guided by full-vector 3D CUDA Meep (res=20, 70-deg sidewall, exact 4-band Zelmon
dispersion) adjoint gradients plus mild 220/300 nm DRC penalty gradients.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import autograd.numpy as anp
from autograd import grad, tensor_jacobian_product
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import meep as mp
import meep.adjoint as mpa
import numpy as np
import torch as th
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from guided_diffusion.guidance_utils import exact_vjp
from guided_diffusion.pbs_builder import make_design_grid
import scripts.wdm.optimize_hybrid_coupler_3d_gpu as ohc
import scripts.wdm.sample_hybrid_coupler_2d_diffusion as s2d


def _load_init_xstart(init_npz: Path, device: th.device) -> tuple[np.ndarray, th.Tensor]:
    with np.load(init_npz) as z:
        arr = np.squeeze(np.asarray(z["arr_0"], dtype=np.float64))
    if arr.ndim != 2:
        raise ValueError(f"--init-npz must be 2D, got shape {arr.shape} from {init_npz}")
    bm = (arr > (127.5 if float(np.max(arr)) > 1.5 else 0.5)).astype(np.float64)
    bm = ((0.5 * (bm + bm[:, ::-1])) >= 0.5).astype(np.float64)
    # Map (nx, ny) -> UNet (1, 1, 128, 256) in [-1, 1]
    t_xy = th.from_numpy(bm).float().to(device)[None, None]
    d_rs = F.interpolate(t_xy, size=(256, 128), mode="bilinear", align_corners=False)
    d_img = d_rs.transpose(-2, -1)  # (1, 1, 128, 256)
    x_start = (2.0 * d_img - 1.0).clamp(-1.0, 1.0)
    return bm, x_start


def _plot_trajectory_3d(out_png: Path, rows: list[dict], best_mask: np.ndarray, cfg, kind: str, t_init: int, eta: float, best_meta: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3), dpi=165)
    steps = [r["step"] for r in rows]
    axes[0].plot(steps, [r["fom"] for r in rows], color="#1d4ed8", lw=1.8, marker="o", ms=3.5, label="3D continuous x0_hat")
    b_rows = [r for r in rows if r["bin_fom"] != ""]
    if b_rows:
        axes[0].scatter([r["step"] for r in b_rows], [float(r["bin_fom"]) for r in b_rows], color="#dc2626", s=40, zorder=4, label="3D binary check")
    axes[0].set_title(f"{kind} 3D AdjointDiffusion (t_init={t_init}, eta={eta}) FOM")
    axes[0].set_xlabel("3D DPS step")
    axes[0].set_ylabel("FOM (higher better)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(steps, [r["il_mean_db"] for r in rows], color="#0f766e", lw=1.8, marker="o", ms=3.5, label="IL mean (dB)")
    axes[1].plot(steps, [r["max_imb_db"] for r in rows], color="#d97706", lw=1.5, marker="s", ms=3.0, label="max|imb| (dB)")
    axes[1].set_title(f"IL / Imbalance (best bin IL={best_meta['il_mean_db']:.3f} dB)")
    axes[1].set_xlabel("3D DPS step")
    axes[1].set_ylabel("dB")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    sx, sy = float(cfg.design_region_size_x_um), float(cfg.design_region_size_y_um)
    axes[2].imshow(best_mask.T, origin="lower", extent=[-0.5 * sx, 0.5 * sx, -0.5 * sy, 0.5 * sy], cmap="gray_r", vmin=0, vmax=1, aspect="equal")
    axes[2].set_title(f"Best 3D Diff Binary (step {best_meta['step']}, conn={best_meta['connected']})\nφ={best_meta['mean_phase_deg']:.1f}° |imb|={best_meta['max_imb_db']:.2f}dB")
    axes[2].set_xlabel("x (um)")
    axes[2].set_ylabel("y (um)")

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=("1x2", "2x2"), required=True)
    p.add_argument("--init-npz", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model-path", type=Path, default=s2d.DEFAULT_MODEL_PATH)
    p.add_argument("--physical-gpu", type=int, default=3)
    p.add_argument("--resolution", type=int, default=20)
    p.add_argument("--tsr", type=int, default=100)
    p.add_argument("--t-init", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eta", type=float, default=0.08)
    p.add_argument("--drc-grad-ratio", type=float, default=0.12)
    p.add_argument("--drc-w-max", type=float, default=500.0)
    p.add_argument("--drc-beta", type=float, default=32.0)
    p.add_argument("--filter-radius-um", type=float, default=0.30)
    p.add_argument("--eta-e", type=float, default=0.70)
    p.add_argument("--eta-d", type=float, default=0.22)
    p.add_argument("--constraint-c", type=float, default=1.0)
    p.add_argument("--max-run-time", type=float, default=0.0)
    p.add_argument("--decay-by", type=float, default=1e-5)
    p.add_argument("--source-width", type=float, default=0.20)
    p.add_argument("--verify-after", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    mp.verbosity(0)
    ohc.mp = mp
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    kind = args.kind
    t_init = int(args.t_init)
    T = int(args.tsr)
    total_steps = t_init + 1
    if not (1 <= t_init < T):
        raise ValueError(f"t_init={t_init} must lie in [1, {T - 1}]")

    cfg = ohc.make_coupler_cfg(kind, resolution=args.resolution)
    if args.max_run_time > 0.0:
        from dataclasses import replace
        cfg = replace(cfg, default_max_run_time=float(args.max_run_time))
    shape = (cfg.grid_nx, cfg.grid_ny)
    size_x = float(cfg.design_region_size_x_um)
    size_y = float(cfg.design_region_size_y_um)
    design_res = ((cfg.grid_nx - 1) / size_x, (cfg.grid_ny - 1) / size_y)
    fixed_mask = ohc.get_coupler_fixed_mask(cfg, kind)
    freqs = [1.0 / (w * 1e-3) for w in ohc.OPT_WLS_NM]
    device = th.device("cuda:0" if th.cuda.is_available() else "cpu")

    th.manual_seed(args.seed)
    np.random.seed(args.seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(args.seed)

    bm_init, x_start = _load_init_xstart(args.init_npz.resolve(), device)
    model, diffusion = s2d._load_diffusion_model(args.model_path.resolve(), T, device)
    fixed_t = th.as_tensor(fixed_mask, device=device, dtype=th.bool)

    sym_filter = lambda z: mpa.conic_filter(0.5 * (anp.reshape(z, shape) + anp.reshape(z, shape)[:, ::-1]), args.filter_radius_um, size_x, size_y, design_res)
    tf_drc = lambda z: mpa.tanh_projection(z, args.drc_beta, 0.5)
    solid_f = lambda z: mpa.constraint_solid(z, args.constraint_c, args.eta_e, sym_filter, tf_drc, design_res)
    void_f = lambda z: mpa.constraint_void(z, args.constraint_c, args.eta_d, sym_filter, tf_drc, design_res)
    g_solid_fn = grad(solid_f)
    g_void_fn = grad(void_f)

    t0_tensor = th.tensor([t_init], device=device, dtype=th.long)
    x_init = diffusion.q_sample(x_start, t0_tensor)

    if args.dry_run:
        os.environ["RESOLUTION"] = str(cfg.resolution)
        nx, ny, nz = (int(round(v)) for v in make_design_grid(mp, cfg))
        with th.no_grad():
            pmv = diffusion.p_mean_variance(model, x_init, t0_tensor, clip_denoised=True)
            d_top_np = s2d._xstart_to_top_density_th(pmv["pred_xstart"], shape, fixed_t, beta_proj=2.0).detach().cpu().numpy()
        w3d = np.asarray(ohc._slanted_3d_weights_coupler(d_top_np, cfg, kind), dtype=np.float64)
        rng = np.random.default_rng(0)
        g_opt = np.asarray(
            tensor_jacobian_product(ohc._slanted_3d_weights_coupler, 0)(d_top_np, cfg, kind, rng.standard_normal((nx, ny, nz))),
            dtype=np.float64,
        )
        g_opt[fixed_mask] = 0.0
        flat = d_top_np.ravel()
        gs, gv = float(solid_f(flat)), float(void_f(flat))
        g_drc = (np.asarray(g_solid_fn(flat), dtype=np.float64) + np.asarray(g_void_fn(flat), dtype=np.float64)).reshape(shape)
        g_drc[fixed_mask] = 0.0
        w_drc = min(args.drc_grad_ratio * float(np.linalg.norm(g_opt)) / max(float(np.linalg.norm(g_drc)), 1e-12), args.drc_w_max)
        g_tot = g_opt - w_drc * g_drc
        g_tot = 0.5 * (g_tot + g_tot[:, ::-1])
        g_tot[fixed_mask] = 0.0
        with th.enable_grad():
            xr = x_init.detach().clone().requires_grad_(True)
            pmvg = diffusion.p_mean_variance(model, xr, t0_tensor, clip_denoised=True)
            dtg = s2d._xstart_to_top_density_th(pmvg["pred_xstart"], shape, fixed_t, beta_proj=2.0)
            xg = exact_vjp(dtg, xr, th.as_tensor(g_tot, device=device, dtype=th.float32))
        assert th.isfinite(xg).all() and float(xg.norm().item()) > 0.0
        print(json.dumps({
            "mode": "dry-run", "kind": kind, "shape": list(shape), "sim_grid": [nx, ny, nz],
            "w3d_shape": list(w3d.shape), "t_init": t_init, "total_steps": total_steps,
            "d_top_range": [float(d_top_np.min()), float(d_top_np.max())],
            "drc_gs_gv": [gs, gv], "w_drc": w_drc, "xt_grad_norm": float(xg.norm().item()),
            "init_connected": bool(s2d._check_port_connectivity(bm_init, cfg, kind)),
        }, indent=2), flush=True)
        return

    os.environ["MEEP_BACKEND"] = "cuda"
    os.environ.setdefault("MEEP_ALLOW_CPU_FALLBACK", "0")
    status_path = out_dir / "status.txt"
    status_path.write_text("running\n", encoding="utf-8")
    hist_path = out_dir / "history.csv"
    if hist_path.exists():
        hist_path.unlink()

    sim, opt, src_band = ohc._build_opt_problem(cfg, kind, freqs, cfg.default_max_run_time, args.decay_by, args.source_width)
    nx, ny, nz = (int(round(v)) for v in make_design_grid(mp, cfg))
    n_vars_3d = nx * ny * nz
    print(
        f"[diff3d-{kind}] init={args.init_npz.name} res={cfg.resolution} sim_grid=({nx},{ny},{nz}) "
        f"src_band={src_band} t_init={t_init} ({total_steps} steps) eta={args.eta} drc_ratio={args.drc_grad_ratio}",
        flush=True,
    )

    check_steps = sorted(set(s for s in (t_init // 2, t_init - 3, t_init - 1, t_init, total_steps) if 1 <= s <= total_steps))
    fields = [
        "step", "t_cur", "eta", "beta_proj", "fom", "il_mean_db", "il_max_db",
        "max_imb_db", "mean_phase_deg", "max_refl", "bin_err", "gs", "gv", "w_drc",
        "adj_norm", "xt_norm", "bin_fom", "fwd_s", "adj_s", "elapsed_s",
        "pid_vram_mib", "gpu_free_mib", "cpu_fb",
    ]
    rows: list[dict] = []
    best_score = (0, float("-inf"))
    best_mask = None
    best_meta = None
    t_start = time.perf_counter()

    def _update_phys(phys_2d: np.ndarray):
        w3d = np.asarray(ohc._slanted_3d_weights_coupler(phys_2d, cfg, kind), dtype=np.float64).ravel()
        opt.update_design([w3d])

    def _eval_binary_3d(d_cont: np.ndarray, step_num: int, tag: str) -> float:
        nonlocal best_score, best_mask, best_meta
        cand_best_f = float("-inf")
        for thr in (0.45, 0.50, 0.55):
            bm = (d_cont >= thr).astype(np.float64)
            bm = ((0.5 * (bm + bm[:, ::-1])) >= 0.5).astype(np.float64)
            bm[fixed_mask] = 1.0
            cm, cstats = ohc._clean_binary_specks_sym(bm, 4, fixed_mask)
            for variant, vmask in (("raw", bm), ("clean", cm)):
                if variant == "clean" and cstats["changed_pixels"] == 0:
                    continue
                _update_phys(vmask)
                opt.forward_run()
                f_b = float(np.asarray(opt.f0).reshape(-1)[0])
                m_b = ohc._summarize_coeffs(opt.get_objective_arguments(), kind)
                conn = s2d._check_port_connectivity(vmask, cfg, kind)
                if f_b > cand_best_f:
                    cand_best_f = f_b
                sc = (1 if conn else 0, f_b)
                if sc > best_score:
                    best_score = sc
                    best_mask = vmask.copy()
                    best_meta = {
                        "kind": kind, "t_init": t_init, "eta": float(args.eta),
                        "drc_grad_ratio": float(args.drc_grad_ratio), "seed": int(args.seed),
                        "step": int(step_num), "tag": f"{tag}_thr{thr:.2f}_{variant}",
                        "connected": bool(conn), "fom": float(f_b), **m_b,
                    }
                    s2d._atomic_npz(out_dir / "best_3d_diff_binary.npz", arr_0=((best_mask > 0.5).astype(np.uint8) * 255)[None, :, :, None])
                    s2d._atomic_json(out_dir / "best_3d_diff_meta.json", best_meta)
                print(
                    f"  [bin3d-{kind}:s{step_num}] {tag}_thr{thr:.2f}_{variant} conn={conn} "
                    f"FOM={f_b:+.5f} IL={m_b['il_mean_db']:.3f}dB |imb|={m_b['max_imb_db']:.2f}dB φ={m_b['mean_phase_deg']:.1f}°",
                    flush=True,
                )
        return cand_best_f

    try:
        x = x_init
        # Also evaluate the initial 2D mask in 3D inside this loop? Already done in gap_audit.
        for step_idx in range(total_steps):
            t_ev0 = time.perf_counter()
            step_num = step_idx + 1
            t_cur = t_init - step_idx
            progress = step_idx / float(max(t_init, 1))
            step_eta = float(args.eta) * (1.0 - 0.75 * progress)
            beta_proj = 2.0 + 10.0 * progress
            t_tensor = th.tensor([t_cur], device=device, dtype=th.long)

            with th.no_grad():
                out_pmv = diffusion.p_mean_variance(model, x, t_tensor, clip_denoised=True)
                d_top_np = s2d._xstart_to_top_density_th(out_pmv["pred_xstart"], shape, fixed_t, beta_proj).detach().cpu().numpy()

            _update_phys(d_top_np)
            tf0 = time.perf_counter()
            opt.forward_run()
            fom = float(np.asarray(opt.f0).reshape(-1)[0])
            tf1 = time.perf_counter()
            _, grad_raw = opt(need_value=False, need_gradient=True)
            ta1 = time.perf_counter()
            ga = np.asarray(grad_raw, dtype=np.float64)
            g_flat = ga.sum(axis=1) if (ga.ndim == 2 and ga.shape[0] == n_vars_3d) else (ga.sum(axis=0) if (ga.ndim == 2 and ga.shape[1] == n_vars_3d) else ga.reshape(n_vars_3d))
            g3d = g_flat.reshape(nx, ny, nz)
            g_opt_top = np.asarray(
                tensor_jacobian_product(ohc._slanted_3d_weights_coupler, 0)(d_top_np, cfg, kind, g3d),
                dtype=np.float64,
            )
            g_opt_top = 0.5 * (g_opt_top + g_opt_top[:, ::-1])
            g_opt_top[fixed_mask] = 0.0

            m = ohc._summarize_coeffs(opt.get_objective_arguments(), kind)
            bin_err = float(np.mean(4.0 * d_top_np * (1.0 - d_top_np)))

            # Mild 220/300 nm DRC penalty gradient (ascent on FOM - w_drc*(gs+gv))
            flat = d_top_np.ravel()
            gs, gv = float(solid_f(flat)), float(void_f(flat))
            if args.drc_grad_ratio > 0.0:
                g_drc = (np.asarray(g_solid_fn(flat), dtype=np.float64) + np.asarray(g_void_fn(flat), dtype=np.float64)).reshape(shape)
                g_drc[fixed_mask] = 0.0
                gn_opt = float(np.linalg.norm(g_opt_top))
                gn_drc = float(np.linalg.norm(g_drc))
                w_drc = float(min(args.drc_grad_ratio * max(gn_opt, 1e-4) / max(gn_drc, 1e-12), args.drc_w_max))
                g_total = g_opt_top - w_drc * g_drc
                g_total = 0.5 * (g_total + g_total[:, ::-1])
                g_total[fixed_mask] = 0.0
            else:
                w_drc = 0.0
                g_total = g_opt_top

            adj_norm = float(np.linalg.norm(g_total))
            with th.enable_grad():
                xt_r = x.detach().clone().requires_grad_(True)
                pmv_g = diffusion.p_mean_variance(model, xt_r, t_tensor, clip_denoised=True)
                d_top_g = s2d._xstart_to_top_density_th(pmv_g["pred_xstart"], shape, fixed_t, beta_proj)
                xt_grad = exact_vjp(d_top_g, xt_r, th.as_tensor(g_total, device=device, dtype=th.float32))
            xt_norm = float(xt_grad.norm().item())
            xt_rms = xt_grad.pow(2).mean().sqrt().clamp(min=1e-12)
            xt_step = xt_grad / xt_rms

            noise = th.randn_like(x)
            nonzero = 1.0 if t_cur != 0 else 0.0
            x = out_pmv["mean"] + nonzero * th.exp(0.5 * out_pmv["log_variance"]) * noise + step_eta * xt_step
            x = th.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)

            bin_fom_str = ""
            if step_num in check_steps:
                tag = "final_x0" if t_cur == 0 else f"ckpt{step_num}"
                bf = _eval_binary_3d(d_top_np, step_num, tag)
                bin_fom_str = f"{bf:.6f}"
                if t_cur == 0:
                    x0_final = (0.5 * x + 0.5).transpose(-2, -1)
                    x0_final = F.interpolate(x0_final, size=shape, mode="bilinear", align_corners=False).squeeze(0).squeeze(0)
                    x0_final = (0.5 * (x0_final + th.flip(x0_final, dims=[-1]))).detach().cpu().numpy()
                    _eval_binary_3d(x0_final, step_num, "final_sample")

            vram = ohc._query_pid_vram(os.getpid())
            _, free_mib = ohc._query_gpu_mem(args.physical_gpu)
            fb = ohc._cpu_fallback_calls(opt.sim)
            row = {
                "step": step_num, "t_cur": t_cur, "eta": step_eta, "beta_proj": beta_proj,
                "fom": fom, "il_mean_db": m["il_mean_db"], "il_max_db": m["il_max_db"],
                "max_imb_db": m["max_imb_db"], "mean_phase_deg": m["mean_phase_deg"],
                "max_refl": m["max_refl"], "bin_err": bin_err, "gs": gs, "gv": gv, "w_drc": w_drc,
                "adj_norm": adj_norm, "xt_norm": xt_norm, "bin_fom": bin_fom_str,
                "fwd_s": tf1 - tf0, "adj_s": ta1 - tf1, "elapsed_s": time.perf_counter() - t_ev0,
                "pid_vram_mib": vram, "gpu_free_mib": free_mib, "cpu_fb": fb,
            }
            rows.append(row)
            ex = hist_path.exists()
            with hist_path.open("a", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=fields)
                if not ex:
                    wr.writeheader()
                wr.writerow(row)
            bstr = f" binFOM={bin_fom_str}" if bin_fom_str else ""
            print(
                f"[diff3d-{kind}] step={step_num:02d}/{total_steps} t={t_cur:02d} eta={step_eta:.4f} beta={beta_proj:.1f} "
                f"FOM={fom:+.5f} IL={m['il_mean_db']:.2f}dB |imb|={m['max_imb_db']:.2f}dB φ={m['mean_phase_deg']:.1f}° "
                f"bin={bin_err:.3f} drc=({gs:.2e},{gv:.2e}){bstr} dt={row['elapsed_s']:.1f}s vram={vram}MiB fb={fb}",
                flush=True,
            )
            gc.collect()
    finally:
        try:
            sim.reset_meep()
        except Exception:
            pass
        gc.collect()

    assert best_mask is not None and best_meta is not None
    best_meta["total_elapsed_s"] = float(time.perf_counter() - t_start)
    s2d._atomic_json(out_dir / "best_3d_diff_meta.json", best_meta)
    _plot_trajectory_3d(out_dir / "trajectory_3d_diff.png", rows, best_mask, cfg, kind, t_init, float(args.eta), best_meta)

    if args.verify_after:
        print(f"[diff3d-{kind}] running exact 4-band res={cfg.resolution} verification on best binary...", flush=True)
        ohc.verify_coupler_exact_4band(best_mask, cfg, kind, out_dir, physical_gpu=args.physical_gpu)

    status_path.write_text("completed\n", encoding="utf-8")
    print(
        f"[diff3d-{kind}] DONE ({best_meta['total_elapsed_s']:.1f}s) | "
        f"best step={best_meta['step']} conn={best_meta['connected']} FOM={best_meta['fom']:+.5f} "
        f"IL={best_meta['il_mean_db']:.3f}dB |imb|={best_meta['max_imb_db']:.2f}dB φ={best_meta['mean_phase_deg']:.1f}°",
        flush=True,
    )


if __name__ == "__main__":
    main()
