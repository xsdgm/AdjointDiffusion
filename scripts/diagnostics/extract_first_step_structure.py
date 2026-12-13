#!/usr/bin/env python3
"""Reconstruct the structure that the 12x12 WDM sampler simulates at its FIRST
diffusion step, so it can be fed to a standalone forward simulation.

At every sampling step the simulator sees ``pred_xstart * 0.5 + 0.5`` (see
``image_sample.py`` / ``gaussian_diffusion.p_sample``).  The first step starts
from pure Gaussian noise seeded with ``SAMPLE_SEED`` and asks the model for its
x_0 prediction at the highest respaced timestep.  This script reproduces exactly
that, using the same model checkpoint, seed, timestep respacing and class label
as ``run_tfln_wdm_12x12_taper_100step.sh``.
"""

import os

os.environ.setdefault("DISABLE_TORCH_DISTRIBUTED", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import argparse

import numpy as np
import torch as th

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from guided_diffusion.script_util import (
    create_model_and_diffusion,
    model_and_diffusion_defaults,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model-path",
        default="logs/train/official_adjointdiffusion_64/ema_0.9999_025000.pt",
    )
    p.add_argument("--seed", type=int, default=20260806)
    p.add_argument("--tsr", type=int, default=100)
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--class-id", type=int, default=0)
    p.add_argument("--out", default="/tmp/wdm_firststep/first_step_structure.npz")
    return p.parse_args()


def main():
    args = parse_args()
    th.set_num_threads(max(1, os.cpu_count() // 4))

    # Exact model + diffusion config of the 12x12 WDM launcher.
    kwargs = model_and_diffusion_defaults()
    kwargs.update(
        dict(
            image_size=args.image_size,
            class_cond=True,
            learn_sigma=True,
            num_channels=128,
            num_res_blocks=2,
            channel_mult="1,2,3,4",
            attention_resolutions="16,8",
            num_heads=4,
            num_head_channels=-1,
            num_heads_upsample=-1,
            diffusion_steps=1000,
            noise_schedule="cosine",
            timestep_respacing=str(args.tsr),
            use_kl=False,
            predict_xstart=False,
            rescale_timesteps=True,
            rescale_learned_sigmas=False,
            use_scale_shift_norm=True,
            resblock_updown=False,
            use_fp16=False,
            use_new_attention_order=False,
            gray_imgs=True,
        )
    )

    model, diffusion = create_model_and_diffusion(**kwargs)
    state = th.load(args.model_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict) and "model" in state and not any(
        k.endswith(".weight") for k in state
    ):
        state = state["model"]
    model.load_state_dict(state)
    model.eval()
    device = th.device("cpu")
    model.to(device)

    print(f"diffusion respaced timesteps: {diffusion.num_timesteps}", flush=True)

    # Same seeding order as image_sample.py before the sampling loop.
    np.random.seed(args.seed)
    th.manual_seed(args.seed)
    th.cuda.manual_seed_all(args.seed)

    shape = (1, 1, args.image_size, args.image_size)
    img = th.randn(*shape, device=device)

    first_index = diffusion.num_timesteps - 1
    t = th.tensor([first_index], device=device, dtype=th.long)
    model_kwargs = {"y": th.tensor([args.class_id], device=device, dtype=th.long)}

    with th.no_grad():
        out = diffusion.p_mean_variance(
            model,
            img,
            t,
            clip_denoised=True,
            model_kwargs=model_kwargs,
        )

    pred_xstart = out["pred_xstart"]
    structure = (pred_xstart * 0.5 + 0.5).detach().cpu().numpy()
    structure = np.clip(np.nan_to_num(structure, nan=0.5), 0.0, 1.0)
    structure = np.squeeze(structure).astype(np.float32)

    print("structure shape:", structure.shape, flush=True)
    print(
        "value range: %.4f .. %.4f | mean %.4f | solid>0.5 frac %.4f"
        % (
            float(structure.min()),
            float(structure.max()),
            float(structure.mean()),
            float((structure > 0.5).mean()),
        ),
        flush=True,
    )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, structure)
    print("saved:", args.out, flush=True)


if __name__ == "__main__":
    main()
