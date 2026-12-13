#!/usr/bin/env python3
"""Short FDTD stepping benchmark with the production adjoint DFT monitors.

Not a transmission/convergence test. Existing jobs are left running.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import meep as mp
import meep.adjoint as mpa
from scripts.wdm.audit_wdm_power import _load_structure
from guided_diffusion import pbs_builder as b

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--npz', required=True)
p.add_argument('--output', required=True, type=Path)
args = p.parse_args()
os.environ['RESOLUTION'] = '20'
start = time.perf_counter()
structure, digest = _load_structure(Path(args.npz), 0)
data = b.build_pbs_simulation(mp, mpa, structure, 'TE',
    platform='tfln_xcut_300_150_wdm_top12x12_128_1310_1550_63_3d',
    fcen=1/1.31, fwidth=.8/1.31)
sim = data['sim']
ports = b.build_pbs_ports(mp, mpa, sim, data['cfg'], data['parity'], 'TE', 1/1.31)
opt = mpa.OptimizationProblem(simulation=sim, objective_functions=lambda s,t,b: 0.,
    objective_arguments=list(ports), design_regions=[data['design_region']],
    frequencies=[1/1.31], maximum_run_time=136.375)
opt.prepare_forward_run()
sim.run(until=1.25)
init_s = time.perf_counter() - start
windows = []
for _ in range(3):
    mp.all_wait()
    before_t = sim.meep_time()
    before_step = sim.fields.t
    start = time.perf_counter()
    sim.run(until=2.5)
    mp.all_wait()
    elapsed = time.perf_counter() - start
    count = sim.fields.t - before_step
    windows.append({'seconds': elapsed, 'steps': count, 'seconds_per_step': elapsed/count})
if mp.am_master():
    result = {'ranks': mp.count_processors(), 'structure_sha256': digest,
        'initialization_and_warmup_seconds': init_s, 'windows': windows,
        'median_seconds_per_step': float(np.median([w['seconds_per_step'] for w in windows])),
        'note': '1310nm forward stepping with adjoint DFT monitors; concurrent production job remains active'}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print('[benchmark]', json.dumps(result), flush=True)
