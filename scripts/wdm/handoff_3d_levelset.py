#!/usr/bin/env python3
"""Wait for this pilot's gradient check, then replace its 3-step continuation.

Never interrupts the check. Only terminates the explicitly identified MPI
launcher after a passing result; preserves every pilot file.
"""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback


def read_json(path):
    return json.loads(path.read_text())


def passing(check):
    ad, fd = check['adjoint'], check['central_difference']
    return (check.get('passed') is True and math.isfinite(ad) and math.isfinite(fd)
            and ad * fd > 0
            and abs(ad - fd) / max(abs(ad), abs(fd), 1e-12) < .25)


def identity(pid):
    try:
        root = Path('/proc') / str(pid)
        stat = (root / 'stat').read_text().rsplit(')', 1)[1].split()
        if stat[0] == 'Z':
            return None
        return ((root / 'cmdline').read_bytes().split(b'\0'), stat[19])
    except FileNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', required=True, type=Path)
    parser.add_argument('--pilot-pid', required=True, type=int)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    os.chdir(repo)
    status_path = args.pilot / 'handoff_status.json'

    def status(state, **extra):
        data = {'status': state, 'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                'pilot_pid': args.pilot_pid, 'next_output': str(args.out), **extra}
        tmp = status_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(data, indent=2) + '\n')
        tmp.replace(status_path)
        print(json.dumps(data), flush=True)

    import fcntl
    lock = (args.pilot / 'handoff.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    original = identity(args.pilot_pid)
    if (not original or b'mpirun' not in original[0][0]
            or b'scripts/wdm/refine_wdm_3d_levelset.py' not in original[0]
            or str(args.pilot).encode() not in original[0]):
        raise ValueError('Pilot PID does not match the requested MPI job')
    cfg = read_json(args.pilot / 'config.json')
    env_dir = Path(os.environ.get('MEEP_ENV_BIN') or Path(sys.executable).resolve().parent)
    command = [str(env_dir / 'mpirun'), '-np', '8', str(env_dir / 'python'), '-u',
               'scripts/wdm/refine_wdm_3d_adaptive.py', '--pilot', str(args.pilot),
               '--npz', cfg['npz'], '--out', str(args.out), '--steps', '20',
               '--platform', cfg['platform'], '--resolution', str(cfg['resolution']),
               '--run-time', str(cfg['run_time'])]
    try:
        if args.out.exists():
            raise FileExistsError('Adaptive output already exists')
        status('waiting_for_gradient_check', command=command)
        gate = args.pilot / 'gradient_check.json'
        while not gate.exists():
            if identity(args.pilot_pid) != original:
                # Recheck after process exit in case the final write just landed.
                if gate.exists():
                    break
                status('blocked_pilot_ended_without_gradient_check')
                return
            time.sleep(10)
        check = read_json(gate)
        if not passing(check):
            status('stopped_gradient_check_failed', gradient_check=check)
            return
        if args.out.exists():
            raise FileExistsError('Adaptive output appeared while waiting')
        status('gradient_passed_switching', gradient_check=check)
        if identity(args.pilot_pid) == original:
            os.kill(args.pilot_pid, signal.SIGTERM)
            for _ in range(30):
                if identity(args.pilot_pid) != original:
                    break
                time.sleep(1)
            else:
                status('blocked_pilot_did_not_exit')
                return
        # Do not overlap old MPI workers with the replacement job.
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit():
                continue
            current = identity(int(proc.name))
            if (current and b'scripts/wdm/refine_wdm_3d_levelset.py' in current[0]
                    and str(args.pilot).encode() in current[0]):
                status('blocked_old_workers_still_running', pid=int(proc.name))
                return
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        with args.out.with_suffix('.log').open('x') as log:
            child = subprocess.Popen(command, cwd=repo, env=env,
                                     stdout=log, stderr=subprocess.STDOUT)
            status('adaptive_running', adaptive_pid=child.pid, command=command)
            code = child.wait()
        result_file = args.out / 'status.json'
        result = read_json(result_file) if result_file.exists() else None
        status('adaptive_finished' if code == 0 else 'adaptive_failed',
               exit_code=code, adaptive_status=result)
    except Exception:
        status('handoff_failed', traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
