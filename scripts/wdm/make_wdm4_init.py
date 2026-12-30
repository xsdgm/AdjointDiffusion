#!/usr/bin/env python3
"""Create a connected 1-to-4 fan-out + diffusion-prior initialization (480x480).

Generates an unconditional 256x256 sample from the repository's trained
AdjointDiffusion checkpoint on CUDA, bilinearly upsamples it to 480x480 as a
zero-mean symmetry-breaking prior texture (+/-0.12), and blends it onto a smooth
connected 1-to-4 fan-out core joining x=-24 um (y=0) to all four outputs at
x=+24 um (y=+9, +3, -3, -9 um).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np
from skimage.transform import resize
import torch as th

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from guided_diffusion.pbs_builder import (
    apply_fixed_port_mask,
    get_design_pixel_sizes_um,
    get_design_size_xy_um,
    get_output_port_specs,
)
from guided_diffusion.pbs_platform import get_pbs_platform_config
from guided_diffusion.script_util import create_model_and_diffusion


def sample_diffusion_prior(
    checkpoint_path: Path,
    sample_size: int,
    seed: int,
    timestep_respacing: str,
    class_id: int,
    device_str: str,
) -> np.ndarray:
    th.manual_seed(seed)
    np.random.seed(seed)
    device = th.device(device_str if th.cuda.is_available() else "cpu")

    # Match official_adjointdiffusion_64 architecture scaled to sample_size.
    if sample_size == 256:
        attn = "64,32"
    elif sample_size == 128:
        attn = "32,16"
    elif sample_size == 64:
        attn = "16,8"
    else:
        raise ValueError(f"Unsupported diffusion sample_size: {sample_size}")

    model, diffusion = create_model_and_diffusion(
        image_size=sample_size,
        class_cond=True,
        learn_sigma=True,
        num_channels=128,
        num_res_blocks=2,
        channel_mult="1,2,3,4",
        num_heads=4,
        num_head_channels=-1,
        num_heads_upsample=-1,
        attention_resolutions=attn,
        dropout=0.1,
        diffusion_steps=1000,
        noise_schedule="cosine",
        timestep_respacing=timestep_respacing,
        use_kl=False,
        predict_xstart=False,
        rescale_timesteps=False,
        rescale_learned_sigmas=False,
        use_checkpoint=False,
        use_scale_shift_norm=True,
        resblock_updown=False,
        use_fp16=False,
        use_new_attention_order=False,
        gray_imgs=True,
    )
    sd = th.load(str(checkpoint_path), map_location="cpu")
    model.load_state_dict(sd)
    model.to(device).eval()

    model_kwargs = {"y": th.tensor([class_id], dtype=th.long, device=device)}
    with th.no_grad():
        img = th.randn(1, 1, sample_size, sample_size, device=device)
        for i in reversed(range(diffusion.num_timesteps)):
            t = th.tensor([i], device=device)
            img = diffusion.ddim_sample(
                model,
                img,
                t,
                clip_denoised=True,
                model_kwargs=model_kwargs,
                eta=0.0,
            )["sample"]
        sample = img
    arr = ((sample.squeeze().cpu().numpy() + 1.0) * 0.5).astype(np.float64)
    return np.clip(arr, 0.0, 1.0)


def build_fanout_base(cfg) -> np.ndarray:
    nx, ny = cfg.grid_nx, cfg.grid_ny
    size_x, size_y = get_design_size_xy_um(cfg)
    dx, dy = get_design_pixel_sizes_um(cfg)
    x = -0.5 * size_x + (np.arange(nx) + 0.5) * dx
    y = -0.5 * size_y + (np.arange(ny) + 0.5) * dy
    xx, yy = np.meshgrid(x, y, indexing="ij")

    # Normalized propagation coordinate u in [0, 1].
    u = np.clip((xx + 0.5 * size_x) / size_x, 0.0, 1.0)

    # Smooth central fan-out envelope expanding from ~1.5 um half-width at input
    # to ~16 um half-width across the central interference region, giving every
    # wavelength immediate coupling to all 4 output ports.
    envelope_hw = 1.6 + 15.0 * np.sin(np.pi * np.clip(u, 0.0, 1.0)) ** 0.7 + 9.5 * u ** 2
    base = np.full((nx, ny), 0.12, dtype=np.float64)
    inside = 0.5 * (1.0 - np.tanh((np.abs(yy) - envelope_hw) / 1.5))
    base = base + 0.40 * inside  # ~0.52 in the central fan-out region

    # Subtle curved guiding arms (smooth S-bends) connecting input y=0 to each
    # of the 4 output ports so step-0 transmission is strongly nonzero on all 4.
    s_curve = 3.0 * u**2 - 2.0 * u**3
    arms = np.zeros((nx, ny), dtype=np.float64)
    for spec in get_output_port_specs(cfg):
        y_path = spec["center_y"] * s_curve
        sigma_w = 0.75 + 0.85 * np.sin(np.pi * u)
        arms = np.maximum(arms, np.exp(-0.5 * ((yy - y_path) / sigma_w) ** 2))
    base = np.clip(base + 0.22 * arms, 0.05, 0.90)
    return base


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-npz", type=Path, required=True)
    parser.add_argument("--platform", default="tfln_xcut_bei_400_200_wdm4_48x48")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "logs/train/official_adjointdiffusion_64/ema_0.9999_025000.pt",
    )
    parser.add_argument("--sample-size", type=int, default=256)
    parser.add_argument("--ddim-steps", default="25")
    parser.add_argument("--class-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--prior-amp", type=float, default=0.12)
    parser.add_argument("--init-mode", choices=("fanout", "uniform"), default="fanout")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skip-diffusion", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_pbs_platform_config(args.platform)
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)

    if args.init_mode == "uniform":
        base = np.full((cfg.grid_nx, cfg.grid_ny), 0.50, dtype=np.float64)
    else:
        base = build_fanout_base(cfg)
    prior_raw = None
    if not args.skip_diffusion:
        if not args.checkpoint.is_file():
            raise FileNotFoundError(f"Diffusion checkpoint not found: {args.checkpoint}")
        prior_raw = sample_diffusion_prior(
            checkpoint_path=args.checkpoint,
            sample_size=args.sample_size,
            seed=args.seed,
            timestep_respacing=args.ddim_steps,
            class_id=args.class_id,
            device_str=args.device,
        )
        prior_path = args.out_npz.parent / f"diffusion_prior_{args.sample_size}.npz"
        np.savez_compressed(prior_path, arr_0=(prior_raw * 255).astype(np.uint8)[None, :, :, None])
        prior_up = resize(
            prior_raw,
            (cfg.grid_nx, cfg.grid_ny),
            order=1,
            anti_aliasing=True,
            preserve_range=True,
        )
        prior_zero = prior_up - float(np.mean(prior_up))
        scale = float(np.max(np.abs(prior_zero)))
        if scale > 1e-8:
            prior_zero = prior_zero / scale
        init = np.clip(base + float(args.prior_amp) * prior_zero, 0.02, 0.98)
    else:
        rng = np.random.default_rng(args.seed)
        noise = rng.uniform(-args.prior_amp, args.prior_amp, size=base.shape)
        init = np.clip(base + noise, 0.02, 0.98)

    init = apply_fixed_port_mask(init, cfg).astype(np.float64)
    payload = np.rint(np.clip(init, 0.0, 1.0) * 255.0).astype(np.uint8)[None, :, :, None]
    np.savez_compressed(args.out_npz, arr_0=payload)

    # Save a quick preview PNG.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    preview_path = args.out_npz.with_suffix(".png")
    fig, axes = plt.subplots(1, 2 if prior_raw is not None else 1, figsize=(10 if prior_raw is not None else 5, 4.5))
    if prior_raw is not None:
        axes[0].imshow(prior_raw.T, origin="lower", cmap="gray", vmin=0, vmax=1)
        axes[0].set_title(f"AdjointDiffusion Prior ({args.sample_size}x{args.sample_size})")
        ax_init = axes[1]
    else:
        ax_init = axes
    im = ax_init.imshow(init.T, origin="lower", extent=[-24, 24, -24, 24], cmap="viridis", vmin=0, vmax=1)
    ax_init.set_title("48x48 Connected 1-to-4 Init (Top Plane)")
    ax_init.set_xlabel("x (um)")
    ax_init.set_ylabel("y (um)")
    plt.colorbar(im, ax=ax_init, fraction=0.046)
    fig.tight_layout()
    fig.savefig(preview_path, dpi=150)
    plt.close(fig)

    print(
        f"[make_wdm4_init] saved {args.out_npz} shape={init.shape} "
        f"mean={init.mean():.4f} min={init.min():.4f} max={init.max():.4f} "
        f"used_diffusion={prior_raw is not None}",
        flush=True,
    )


if __name__ == "__main__":
    main()
