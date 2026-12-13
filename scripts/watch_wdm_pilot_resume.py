#!/usr/bin/env python3
"""Resume a WDM pilot when post-warm-up strict-routing metrics improve."""

import argparse
import csv
import math
import os
from pathlib import Path
import statistics
import subprocess
import time


def process_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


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
    """Evaluate recovery after the initial unguided/warm-up sample.

    The first DPS step can have a zero denoiser Jacobian because the predicted
    x0 is clipped.  Comparing the final pilot row to that unguided row rejects
    healthy trajectories that dip on their first guided update and then
    recover.  Instead, compare robust early and recent post-warm-up windows.
    """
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
    summary.extend([
        f"early_worst_mode_purity_median={early_purity:.12g}",
        f"recent_worst_mode_purity_median={recent_purity:.12g}",
        f"mode_purity_window_delta={recent_purity - early_purity:.12g}",
        f"mode_purity_tolerance={purity_tolerance:.12g}",
        f"higher_mode_weight={weights[-1]:.12g}",
        f"higher_mode_count={counts[-1]:.12g}",
        f"higher_mode_span_y_um={spans[-1]:.12g}",
    ])
    if recent_purity + purity_tolerance < early_purity:
        reasons.append(
            "recent worst mode purity fell beyond the allowed tolerance"
        )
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
        return [], [
            f"crosstalk pilot produced {len(rows)} rows, expected {pilot_steps}"
        ]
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
        return metric(row, "wdm_short_desired") + metric(
            row, "wdm_long_desired"
        )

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


def main():
    parser = argparse.ArgumentParser()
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
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    launcher = Path(args.launcher).resolve()
    workspace = launcher.parent
    decision_path = run_dir / "auto_resume_decision.txt"

    decision_path.write_text(
        "decision=waiting\n"
        f"pilot_pid={','.join(str(pid) for pid in args.pid)}\n"
        f"pilot_steps={args.pilot_steps}\n"
        f"resume_steps={args.resume_steps}\n"
        f"csv_start_row={args.csv_start_row}\n"
        f"mode_csv_start_row={args.mode_csv_start_row}\n"
        f"require_mode_diagnostics={args.require_mode_diagnostics}\n"
        f"require_crosstalk_improvement={args.require_crosstalk_improvement}\n"
    )

    while any(process_alive(pid) for pid in args.pid):
        time.sleep(args.poll_seconds)

    launcher_log = run_dir / "launcher.out"
    csv_path = run_dir / "intermediate_steps.csv"
    mode_csv_path = run_dir / "wdm_mode_mismatch_diagnostics.csv"
    # Allow tee/filesystem buffers to settle after the pilot process exits.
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
    rows = []
    mode_rows = []
    if csv_path.exists():
        with csv_path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))[args.csv_start_row:]
    if mode_csv_path.exists():
        with mode_csv_path.open(newline="") as handle:
            mode_rows = list(csv.DictReader(handle))[args.mode_csv_start_row:]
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
            crosstalk_summary, crosstalk_reasons = (
                evaluate_crosstalk_diagnostics(
                    rows,
                    pilot_steps=args.pilot_steps,
                    warmup_steps=args.warmup_steps,
                    window_steps=args.window_steps,
                    er_tolerance_db=args.er_tolerance_db,
                    max_throughput_drop_fraction=(
                        args.max_throughput_drop_fraction
                    ),
                )
            )
            summary.extend(crosstalk_summary)
            reasons.extend(crosstalk_reasons)

    if reasons:
        decision_path.write_text(
            "decision=stop\n" + "\n".join(summary + [f"reason={r}" for r in reasons]) + "\n"
        )
        print(f"[wdm-auto-resume] stopped: {'; '.join(reasons)}", flush=True)
        return

    env = os.environ.copy()
    env["RUN_STAMP"] = args.run_stamp
    env["SAMPLING_MAX_NEW_STEPS"] = str(args.resume_steps)
    auto_log_path = run_dir / "auto_resume_launcher.out"
    with auto_log_path.open("a", buffering=1) as auto_log:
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
        + f"\nresume_steps={args.resume_steps}\nresume_pid={proc.pid}\n"
    )
    print(
        f"[wdm-auto-resume] gate passed; started {args.resume_steps} steps as PID {proc.pid}",
        flush=True,
    )


if __name__ == "__main__":
    main()
