#!/usr/bin/env python3
"""Resume a WDM pilot when post-warm-up strict-routing metrics improve,
or switch a running WDM diffusion job to a new stage after a target checkpoint.

Consolidates scripts/watch_wdm_pilot_resume.py and
scripts/switch_wdm_stage_after_step.py (select via --action watch|switch-stage).
"""

import argparse
import csv
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import time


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
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return matches
    for entry in proc_root.iterdir():
        if entry.name.isdigit() and process_matches(int(entry.name), run_dir):
            matches.append(int(entry.name))
    return matches


def csv_rows(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def latest_step(path):
    rows = csv_rows(path)
    if not rows:
        return -1
    return int(float(rows[-1]["step"]))


def checkpoint_position(path):
    if not path.is_file():
        return -1
    # Lazy import keeps the pure-stdlib watcher testable even without torch loaded.
    import torch

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        return int(checkpoint["pos"])
    except (KeyError, OSError, RuntimeError, TypeError, ValueError):
        return -1


def write_state(path, state, **values):
    lines = [f"state={state}"]
    lines.extend(f"{key}={value}" for key, value in values.items())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def metric(row, key):
    return float(row[key])


def worst_margin(row):
    return min(metric(row, "wdm_short_fom"), metric(row, "wdm_long_fom"))


def mode_purity(metric_row, mode_row, wavelength):
    desired = metric(metric_row, f"wdm_{wavelength}_desired")
    higher = metric(mode_row, f"wdm_{wavelength}_higher_mode")
    return desired / (desired + higher + 1e-12)


def extinction_db(row, wavelength):
    desired = metric(row, f"wdm_{wavelength}_desired")
    cross = metric(row, f"wdm_{wavelength}_cross")
    return 10.0 * math.log10((desired + 1e-12) / (cross + 1e-12))


def evaluate_pilot(rows, pilot_steps, warmup_steps=1, window_steps=2):
    """Evaluate recovery after the initial unguided/warm-up sample."""
    reasons = []
    summary = []
    if pilot_steps <= 0:
        return summary, ["pilot_steps must be positive"]
    if warmup_steps < 0:
        return summary, ["warmup_steps must be non-negative"]
    if window_steps <= 0:
        return summary, ["window_steps must be positive"]
    if len(rows) < pilot_steps:
        return summary, [
            f"pilot produced {len(rows)} complete rows, expected {pilot_steps}"
        ]

    pilot_rows = rows[:pilot_steps]
    post_warmup = pilot_rows[warmup_steps:]
    if len(post_warmup) < 2 * window_steps:
        return summary, [
            "pilot needs at least "
            f"{warmup_steps + 2 * window_steps} rows for warm-up and trend windows"
        ]

    keys = ("fom", "wdm_short_fom", "wdm_long_fom")
    try:
        values = [metric(row, key) for row in pilot_rows for key in keys]
    except (KeyError, TypeError, ValueError) as exc:
        return summary, [f"pilot metric parse failed: {exc}"]
    if not all(math.isfinite(value) for value in values):
        return summary, ["pilot metrics contain non-finite values"]

    early = post_warmup[:window_steps]
    recent = post_warmup[-window_steps:]
    early_fom = statistics.median(metric(row, "fom") for row in early)
    recent_fom = statistics.median(metric(row, "fom") for row in recent)
    early_worst = statistics.median(worst_margin(row) for row in early)
    recent_worst = statistics.median(worst_margin(row) for row in recent)
    best_fom = max(metric(row, "fom") for row in pilot_rows)
    best_worst = max(worst_margin(row) for row in pilot_rows)

    summary = [
        f"warmup_steps={warmup_steps}",
        f"window_steps={window_steps}",
        f"early_fom_median={early_fom:.12g}",
        f"recent_fom_median={recent_fom:.12g}",
        f"fom_window_delta={recent_fom - early_fom:.12g}",
        f"early_worst_margin_median={early_worst:.12g}",
        f"recent_worst_margin_median={recent_worst:.12g}",
        f"worst_margin_window_delta={recent_worst - early_worst:.12g}",
        f"best_fom={best_fom:.12g}",
        f"best_worst_margin={best_worst:.12g}",
    ]
    if recent_fom < early_fom:
        reasons.append("recent FOM window is below the early guided window")
    if recent_worst < early_worst:
        reasons.append(
            "recent worst-margin window is below the early guided window"
        )
    return summary, reasons


def evaluate_mode_diagnostics(
    rows,
    mode_rows,
    pilot_steps,
    warmup_steps=1,
    window_steps=2,
    purity_tolerance=0.05,
):
    """Verify that the v2 objective ran and did not lose mode purity sharply."""
    reasons = []
    summary = []
    if len(rows) < pilot_steps or len(mode_rows) < pilot_steps:
        return summary, [
            "mode-aware pilot diagnostics are incomplete: "
            f"metrics={len(rows)}, mode_rows={len(mode_rows)}, expected={pilot_steps}"
        ]

    rows = rows[:pilot_steps]
    mode_rows = mode_rows[:pilot_steps]
    post_warmup = list(zip(rows, mode_rows))[warmup_steps:]
    if len(post_warmup) < 2 * window_steps:
        return summary, [
            "mode-aware pilot needs at least "
            f"{warmup_steps + 2 * window_steps} rows for trend windows"
        ]

    try:
        higher_values = [
            metric(row, key)
            for row in mode_rows
            for key in ("wdm_short_higher_mode", "wdm_long_higher_mode")
        ]
        desired_values = [
            metric(row, key)
            for row in rows
            for key in ("wdm_short_desired", "wdm_long_desired")
        ]
        weights = [metric(row, "wdm_higher_mode_weight") for row in mode_rows]
        counts = [metric(row, "wdm_higher_mode_count") for row in mode_rows]
        spans = [metric(row, "wdm_higher_mode_span_y_um") for row in mode_rows]
    except (KeyError, TypeError, ValueError) as exc:
        return summary, [f"mode diagnostic parse failed: {exc}"]

    values = higher_values + desired_values + weights + counts + spans
    if not all(math.isfinite(value) for value in values):
        return summary, ["mode diagnostics contain non-finite values"]
    if any(value < 0.0 for value in higher_values + desired_values):
        reasons.append("mode diagnostics contain negative powers")
    if any(weight <= 0.0 for weight in weights):
        reasons.append("higher-mode penalty was not active for every pilot step")
    if any(count < 2 for count in counts):
        reasons.append("higher-mode monitor count was below 2")
    if any(span <= 0.0 for span in spans):
        reasons.append("higher-mode monitor span was not positive")

    def worst_purity(pair):
        metric_row, mode_row = pair
        return min(
            mode_purity(metric_row, mode_row, "short"),
            mode_purity(metric_row, mode_row, "long"),
        )

    early = post_warmup[:window_steps]
    recent = post_warmup[-window_steps:]
    early_purity = statistics.median(worst_purity(pair) for pair in early)
    recent_purity = statistics.median(worst_purity(pair) for pair in recent)
    summary.extend(
        [
            f"early_worst_mode_purity_median={early_purity:.12g}",
            f"recent_worst_mode_purity_median={recent_purity:.12g}",
            f"mode_purity_window_delta={recent_purity - early_purity:.12g}",
            f"mode_purity_tolerance={purity_tolerance:.12g}",
            f"higher_mode_weight={weights[-1]:.12g}",
            f"higher_mode_count={counts[-1]:.12g}",
            f"higher_mode_span_y_um={spans[-1]:.12g}",
        ]
    )
    if recent_purity + purity_tolerance < early_purity:
        reasons.append("recent worst mode purity fell beyond the allowed tolerance")
    return summary, reasons


def evaluate_crosstalk_diagnostics(
    rows,
    pilot_steps,
    warmup_steps=1,
    window_steps=2,
    er_tolerance_db=0.1,
    max_throughput_drop_fraction=0.1,
):
    """Require both wavelength ERs to recover without collapsing throughput."""
    if len(rows) < pilot_steps:
        return [], [f"crosstalk pilot produced {len(rows)} rows, expected {pilot_steps}"]
    pilot_rows = rows[:pilot_steps]
    post_warmup = pilot_rows[warmup_steps:]
    if len(post_warmup) < 2 * window_steps:
        return [], [
            "crosstalk pilot needs at least "
            f"{warmup_steps + 2 * window_steps} rows for trend windows"
        ]

    keys = (
        "wdm_short_desired",
        "wdm_short_cross",
        "wdm_long_desired",
        "wdm_long_cross",
    )
    try:
        powers = [metric(row, key) for row in pilot_rows for key in keys]
    except (KeyError, TypeError, ValueError) as exc:
        return [], [f"crosstalk diagnostic parse failed: {exc}"]
    if not all(math.isfinite(power) for power in powers):
        return [], ["crosstalk diagnostics contain non-finite values"]
    if any(power < 0.0 for power in powers):
        return [], ["crosstalk diagnostics contain negative powers"]

    early = post_warmup[:window_steps]
    recent = post_warmup[-window_steps:]

    def window_median_er(window, wavelength):
        return statistics.median(extinction_db(row, wavelength) for row in window)

    def total_desired(row):
        return metric(row, "wdm_short_desired") + metric(row, "wdm_long_desired")

    early_short_er = window_median_er(early, "short")
    recent_short_er = window_median_er(recent, "short")
    early_long_er = window_median_er(early, "long")
    recent_long_er = window_median_er(recent, "long")
    early_throughput = statistics.median(total_desired(row) for row in early)
    recent_throughput = statistics.median(total_desired(row) for row in recent)
    throughput_floor = early_throughput * (1.0 - max_throughput_drop_fraction)

    summary = [
        f"early_short_er_db_median={early_short_er:.12g}",
        f"recent_short_er_db_median={recent_short_er:.12g}",
        f"short_er_window_delta_db={recent_short_er - early_short_er:.12g}",
        f"early_long_er_db_median={early_long_er:.12g}",
        f"recent_long_er_db_median={recent_long_er:.12g}",
        f"long_er_window_delta_db={recent_long_er - early_long_er:.12g}",
        f"er_tolerance_db={er_tolerance_db:.12g}",
        f"early_total_desired_median={early_throughput:.12g}",
        f"recent_total_desired_median={recent_throughput:.12g}",
        f"total_desired_window_delta={recent_throughput - early_throughput:.12g}",
        f"max_throughput_drop_fraction={max_throughput_drop_fraction:.12g}",
    ]
    reasons = []
    if recent_short_er + er_tolerance_db < early_short_er:
        reasons.append("recent 1310 nm extinction ratio did not recover")
    if recent_long_er + er_tolerance_db < early_long_er:
        reasons.append("recent 1550 nm extinction ratio did not recover")
    if recent_throughput < throughput_floor:
        reasons.append("recent desired throughput fell beyond the allowed limit")
    return summary, reasons


def run_switch_stage(args):
    if args.current_pid is None or args.target_step is None:
        raise ValueError("--current-pid and --target-step are required for --action switch-stage")

    run_dir = Path(args.run_dir).resolve()
    launcher = Path(args.launcher).resolve()
    workspace = Path(__file__).resolve().parents[1]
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
                matching_pids=",".join(str(pid) for pid in matching_image_processes(run_dir)),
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
    env.update(
        {
            "RUN_STAMP": args.run_stamp,
            "SAMPLING_MAX_NEW_STEPS": str(args.pilot_steps),
            "WDM_CROSS_WEIGHT": str(args.cross_weight),
            "WDM_THROUGHPUT_WEIGHT": str(args.throughput_weight),
            "WDM_SELECTION_METRIC": args.selection_metric,
        }
    )
    pilot_log_path = run_dir / "stage2_xtalk_pilot_launcher.out"
    with pilot_log_path.open("a", buffering=1, encoding="utf-8") as pilot_log:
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
        watcher = Path(__file__).resolve()
        watcher_command = [
            sys.executable,
            "-u",
            str(watcher),
            "--action",
            "watch",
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
        with watcher_log_path.open("a", buffering=1, encoding="utf-8") as watcher_log:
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


def run_watch(args):
    run_dir = Path(args.run_dir).resolve()
    launcher = Path(args.launcher).resolve()
    workspace = Path(__file__).resolve().parents[1]
    decision_path = run_dir / "auto_resume_decision.txt"

    decision_path.write_text(
        "decision=waiting\n"
        f"pilot_pid={','.join(str(pid) for pid in args.pid)}\n"
        f"pilot_steps={args.pilot_steps}\n"
        f"resume_steps={args.resume_steps}\n"
        f"csv_start_row={args.csv_start_row}\n"
        f"mode_csv_start_row={args.mode_csv_start_row}\n"
        f"require_mode_diagnostics={args.require_mode_diagnostics}\n"
        f"require_crosstalk_improvement={args.require_crosstalk_improvement}\n",
        encoding="utf-8",
    )

    while any(process_alive(pid) for pid in args.pid):
        time.sleep(args.poll_seconds)

    launcher_log = run_dir / "launcher.out"
    csv_path = run_dir / "intermediate_steps.csv"
    mode_csv_path = run_dir / "wdm_mode_mismatch_diagnostics.csv"
    text = ""
    for _ in range(20):
        if launcher_log.exists():
            with launcher_log.open("rb") as handle:
                handle.seek(max(0, args.log_start_offset))
                text = handle.read().decode(errors="replace")
        else:
            text = ""
        limit_pos = text.rfind("pilot limit reached")
        complete_pos = text.rfind("sampling complete")
        if csv_path.exists() and limit_pos >= 0 and complete_pos > limit_pos:
            break
        time.sleep(3.0)

    reasons = []
    rows = csv_rows(csv_path)[args.csv_start_row :] if csv_path.exists() else []
    mode_rows = csv_rows(mode_csv_path)[args.mode_csv_start_row :] if mode_csv_path.exists() else []
    limit_pos = text.rfind("pilot limit reached")
    complete_pos = text.rfind("sampling complete")
    if limit_pos < 0 or complete_pos <= limit_pos:
        reasons.append("pilot did not report a clean pilot-limit completion")

    summary = []
    if not reasons:
        summary, metric_reasons = evaluate_pilot(
            rows,
            pilot_steps=args.pilot_steps,
            warmup_steps=args.warmup_steps,
            window_steps=args.window_steps,
        )
        reasons.extend(metric_reasons)
        if args.require_mode_diagnostics:
            mode_summary, mode_reasons = evaluate_mode_diagnostics(
                rows,
                mode_rows,
                pilot_steps=args.pilot_steps,
                warmup_steps=args.warmup_steps,
                window_steps=args.window_steps,
                purity_tolerance=args.mode_purity_tolerance,
            )
            summary.extend(mode_summary)
            reasons.extend(mode_reasons)
        if args.require_crosstalk_improvement:
            crosstalk_summary, crosstalk_reasons = evaluate_crosstalk_diagnostics(
                rows,
                pilot_steps=args.pilot_steps,
                warmup_steps=args.warmup_steps,
                window_steps=args.window_steps,
                er_tolerance_db=args.er_tolerance_db,
                max_throughput_drop_fraction=args.max_throughput_drop_fraction,
            )
            summary.extend(crosstalk_summary)
            reasons.extend(crosstalk_reasons)

    if reasons:
        decision_path.write_text(
            "decision=stop\n" + "\n".join(summary + [f"reason={r}" for r in reasons]) + "\n",
            encoding="utf-8",
        )
        print(f"[wdm-auto-resume] stopped: {'; '.join(reasons)}", flush=True)
        return 0

    env = os.environ.copy()
    env["RUN_STAMP"] = args.run_stamp
    env["SAMPLING_MAX_NEW_STEPS"] = str(args.resume_steps)
    auto_log_path = run_dir / "auto_resume_launcher.out"
    with auto_log_path.open("a", buffering=1, encoding="utf-8") as auto_log:
        proc = subprocess.Popen(
            ["bash", str(launcher)],
            cwd=str(workspace),
            env=env,
            stdout=auto_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    decision_path.write_text(
        "decision=resume\n"
        + "\n".join(summary)
        + f"\nresume_steps={args.resume_steps}\nresume_pid={proc.pid}\n",
        encoding="utf-8",
    )
    print(
        f"[wdm-auto-resume] gate passed; started {args.resume_steps} steps as PID {proc.pid}",
        flush=True,
    )
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("watch", "switch-stage"), default="watch")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--run-stamp", required=True)
    parser.add_argument("--launcher", required=True)
    parser.add_argument("--resume-steps", type=int, default=95)
    parser.add_argument("--pilot-steps", type=int, default=5)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--window-steps", type=int, default=2)
    parser.add_argument("--log-start-offset", type=int, default=0)
    parser.add_argument("--csv-start-row", type=int, default=0)
    parser.add_argument("--mode-csv-start-row", type=int, default=0)
    parser.add_argument("--require-mode-diagnostics", action="store_true")
    parser.add_argument("--mode-purity-tolerance", type=float, default=0.05)
    parser.add_argument("--require-crosstalk-improvement", action="store_true")
    parser.add_argument("--er-tolerance-db", type=float, default=0.1)
    parser.add_argument("--max-throughput-drop-fraction", type=float, default=0.1)
    parser.add_argument("--pid", action="append", type=int, default=[])
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    # Arguments for --action switch-stage
    parser.add_argument("--current-pid", type=int, default=None)
    parser.add_argument("--target-step", type=int, default=None)
    parser.add_argument("--total-steps", type=int, default=100)
    parser.add_argument("--cross-weight", type=float, default=1.5)
    parser.add_argument("--throughput-weight", type=float, default=0.4)
    parser.add_argument("--selection-metric", default="wdm_worst_margin_xtalk1p5_v3")
    args = parser.parse_args()

    if args.action == "switch-stage":
        return run_switch_stage(args)
    return run_watch(args)


if __name__ == "__main__":
    raise SystemExit(main())
