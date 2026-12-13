#!/usr/bin/env python3
"""Safely switch a running WDM diffusion job after a completed checkpoint."""

import argparse
import csv
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import torch


def process_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def process_matches(pid, run_dir):
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
    except OSError:
        return False
    return b"image_sample.py" in command and str(run_dir).encode() in command


def matching_image_processes(run_dir):
    matches = []
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit() and process_matches(int(entry.name), run_dir):
            matches.append(int(entry.name))
    return matches


def csv_rows(path):
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def latest_step(path):
    rows = csv_rows(path)
    if not rows:
        return -1
    return int(float(rows[-1]["step"]))


def checkpoint_position(path):
    if not path.is_file():
        return -1
    try:
        checkpoint = torch.load(
            path, map_location="cpu", weights_only=False
        )
        return int(checkpoint["pos"])
    except (KeyError, OSError, RuntimeError, TypeError, ValueError):
        return -1


def write_state(path, state, **values):
    lines = [f"state={state}"]
    lines.extend(f"{key}={value}" for key, value in values.items())
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--run-stamp", required=True)
    parser.add_argument("--launcher", required=True)
    parser.add_argument("--current-pid", type=int, required=True)
    parser.add_argument("--target-step", type=int, required=True)
    parser.add_argument("--pilot-steps", type=int, default=5)
    parser.add_argument("--total-steps", type=int, default=100)
    parser.add_argument("--cross-weight", type=float, default=1.5)
    parser.add_argument("--throughput-weight", type=float, default=0.4)
    parser.add_argument(
        "--selection-metric", default="wdm_worst_margin_xtalk1p5_v3"
    )
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    launcher = Path(args.launcher).resolve()
    workspace = launcher.parent
    metrics_path = run_dir / "intermediate_steps.csv"
    mode_path = run_dir / "wdm_mode_mismatch_diagnostics.csv"
    checkpoint_path = run_dir / "resume_state.pt"
    launcher_log = run_dir / "launcher.out"
    state_path = run_dir / "stage2_xtalk_switch_state.txt"

    write_state(
        state_path,
        "waiting_for_checkpoint",
        target_step=args.target_step,
        current_pid=args.current_pid,
        cross_weight=args.cross_weight,
        throughput_weight=args.throughput_weight,
        selection_metric=args.selection_metric,
    )

    required_position = args.target_step - 1
    while True:
        step = latest_step(metrics_path)
        position = checkpoint_position(checkpoint_path)
        if step >= args.target_step and position >= required_position:
            break
        if not process_alive(args.current_pid):
            write_state(
                state_path,
                "blocked",
                reason="old process exited before target checkpoint",
                latest_step=step,
                checkpoint_position=position,
            )
            return 1
        time.sleep(args.poll_seconds)

    backup_dir = run_dir / f"pre_xtalk_stage_step{args.target_step}_backup"
    backup_dir.mkdir(exist_ok=True)
    for name in (
        "resume_state.pt",
        "best_structure.npz",
        "best_structure_bin.npz",
        "best_structure_meta.txt",
    ):
        source = run_dir / name
        if source.is_file():
            shutil.copy2(source, backup_dir / name)

    if process_alive(args.current_pid):
        if not process_matches(args.current_pid, run_dir):
            write_state(
                state_path,
                "blocked",
                reason="refused to signal a PID that no longer matches this run",
                current_pid=args.current_pid,
            )
            return 1
        os.kill(args.current_pid, signal.SIGTERM)

    stop_deadline = time.monotonic() + 180.0
    while matching_image_processes(run_dir):
        if time.monotonic() >= stop_deadline:
            write_state(
                state_path,
                "blocked",
                reason="old image_sample process did not stop after SIGTERM",
                matching_pids=",".join(
                    str(pid) for pid in matching_image_processes(run_dir)
                ),
            )
            return 1
        time.sleep(2.0)
    time.sleep(3.0)

    csv_start_row = len(csv_rows(metrics_path))
    mode_csv_start_row = len(csv_rows(mode_path))
    log_start_offset = launcher_log.stat().st_size if launcher_log.is_file() else 0
    remaining_steps = args.total_steps - args.target_step - args.pilot_steps
    if remaining_steps < 0:
        raise ValueError("pilot extends beyond total_steps")

    env = os.environ.copy()
    env.update({
        "RUN_STAMP": args.run_stamp,
        "SAMPLING_MAX_NEW_STEPS": str(args.pilot_steps),
        "WDM_CROSS_WEIGHT": str(args.cross_weight),
        "WDM_THROUGHPUT_WEIGHT": str(args.throughput_weight),
        "WDM_SELECTION_METRIC": args.selection_metric,
    })
    pilot_log_path = run_dir / "stage2_xtalk_pilot_launcher.out"
    with pilot_log_path.open("a", buffering=1) as pilot_log:
        pilot = subprocess.Popen(
            ["bash", str(launcher)],
            cwd=str(workspace),
            env=env,
            stdout=pilot_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    watcher_pid = ""
    if remaining_steps > 0:
        watcher = workspace / "scripts" / "watch_wdm_pilot_resume.py"
        watcher_command = [
            sys.executable,
            "-u",
            str(watcher),
            "--run-dir",
            str(run_dir),
            "--run-stamp",
            args.run_stamp,
            "--launcher",
            str(launcher),
            "--resume-steps",
            str(remaining_steps),
            "--pilot-steps",
            str(args.pilot_steps),
            "--warmup-steps",
            "1",
            "--window-steps",
            "2",
            "--log-start-offset",
            str(log_start_offset),
            "--csv-start-row",
            str(csv_start_row),
            "--mode-csv-start-row",
            str(mode_csv_start_row),
            "--require-mode-diagnostics",
            "--require-crosstalk-improvement",
            "--mode-purity-tolerance",
            "0.05",
            "--er-tolerance-db",
            "0.1",
            "--max-throughput-drop-fraction",
            "0.1",
            "--pid",
            str(pilot.pid),
            "--poll-seconds",
            "30",
        ]
        watcher_log_path = run_dir / "stage2_xtalk_watcher.out"
        with watcher_log_path.open("a", buffering=1) as watcher_log:
            watcher_process = subprocess.Popen(
                watcher_command,
                cwd=str(workspace),
                env=env,
                stdout=watcher_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        watcher_pid = str(watcher_process.pid)

    write_state(
        state_path,
        "pilot_started",
        target_step=args.target_step,
        checkpoint_position=checkpoint_position(checkpoint_path),
        backup_dir=backup_dir,
        csv_start_row=csv_start_row,
        mode_csv_start_row=mode_csv_start_row,
        log_start_offset=log_start_offset,
        pilot_steps=args.pilot_steps,
        remaining_steps=remaining_steps,
        pilot_pid=pilot.pid,
        watcher_pid=watcher_pid,
        cross_weight=args.cross_weight,
        throughput_weight=args.throughput_weight,
        selection_metric=args.selection_metric,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
