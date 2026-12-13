#!/usr/bin/env python3
"""Plot training loss curves or sampling FOM trajectories from progress CSV files.

Consolidates scripts/plotting/plot_progress.py and scripts/plotting/plot_fom.py.
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    }
)


def read_progress_csv(csv_file: Path) -> dict[str, list[float]]:
    data: dict[str, list[float]] = {}
    with csv_file.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        headers = next(reader)
        for header in headers:
            data[header] = []
        for row in reader:
            if not row:
                continue
            for idx, value in enumerate(row):
                data[headers[idx]].append(float(value))
    return data


def plot_fom(csv_file: Path, out_dir: Path, stem: str = "fom_progress") -> None:
    steps: list[float] = []
    foms: list[float] = []

    with csv_file.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            steps.append(float(row["step"]))
            foms.append(float(row["fom"]))

    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(
        steps,
        foms,
        color="#1f77b4",
        linewidth=1.5,
        marker="o",
        markersize=3,
        label="Figure of Merit (FOM)",
    )
    ax.set_xlabel("Diffusion Step")
    ax.set_ylabel("Figure of Merit (FOM)")
    ax.set_title("Optimization Trajectory via Adjoint-Guided Diffusion", fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"Generated FOM plots in {out_dir}")


def plot_training_progress(csv_file: Path, out_dir: Path) -> None:
    data = read_progress_csv(csv_file)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    axes[0].plot(data["step"], data["loss"], color="tab:blue", alpha=0.9, label="Total Loss")
    axes[0].set_xlabel("Training Steps")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Total Loss During Training")

    axes[1].plot(data["step"], data["mse"], color="tab:orange", alpha=0.9, label="MSE")
    axes[1].set_xlabel("Training Steps")
    axes[1].set_ylabel("Mean Squared Error (MSE)")
    axes[1].set_title("MSE Loss")

    axes[2].plot(data["step"], data["vb"], color="tab:green", alpha=0.9, label="Variational Bound (VB)")
    axes[2].set_xlabel("Training Steps")
    axes[2].set_ylabel("Variational Bound")
    axes[2].set_title("VB Loss")

    plt.tight_layout()
    plt.savefig(out_dir / "training_progress.pdf", bbox_inches="tight", dpi=300)
    plt.savefig(out_dir / "training_progress.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    quartile_fig, quartile_ax = plt.subplots(figsize=(6, 4))
    for q in ("loss_q0", "loss_q1", "loss_q2", "loss_q3"):
        if q in data:
            quartile_ax.plot(data["step"], data[q], alpha=0.7, label=q.split("_")[-1])
    quartile_ax.set_xlabel("Training Steps")
    quartile_ax.set_ylabel("Quartile Losses")
    quartile_ax.set_title("Loss Across Timestep Quartiles")
    quartile_ax.legend()

    plt.tight_layout()
    plt.savefig(out_dir / "quartile_losses.pdf", bbox_inches="tight", dpi=300)
    plt.savefig(out_dir / "quartile_losses.png", bbox_inches="tight", dpi=300)
    plt.close(quartile_fig)

    print(f"Generated training progress plots in {out_dir}")


def _detect_mode(csv_file: Path) -> str:
    with csv_file.open("r", newline="", encoding="utf-8") as handle:
        headers = next(csv.reader(handle), [])
    if "fom" in headers:
        return "fom"
    if "loss" in headers:
        return "train"
    raise ValueError(f"Cannot auto-detect plot mode from CSV headers: {headers}")


def create_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot training losses or sampling FOM trajectories from a progress CSV."
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "train", "fom"),
        default="auto",
        help="Plotting mode: auto-detect from CSV columns, train, or fom.",
    )
    parser.add_argument(
        "--csv_file",
        type=Path,
        default=Path("logs/train/train_logs/progress.csv"),
        help="Path to the progress CSV file.",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("figures/train_progress"),
        help="Directory to store generated figures.",
    )
    parser.add_argument(
        "--stem",
        type=str,
        default="fom_progress",
        help="Base filename for generated FOM plot files (used in fom mode).",
    )
    return parser


def main() -> None:
    args = create_argparser().parse_args()
    mode = _detect_mode(args.csv_file) if args.mode == "auto" else args.mode
    if mode == "fom":
        plot_fom(args.csv_file, args.out_dir, stem=args.stem)
    else:
        plot_training_progress(args.csv_file, args.out_dir)


if __name__ == "__main__":
    main()
