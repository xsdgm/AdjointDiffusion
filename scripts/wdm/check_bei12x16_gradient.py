"""Diagnostic only: full WDM adjoint directional derivative and step response."""
import os
import sys
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.update(WDM_OBJECTIVE='paper_minimax', WDM_SHORT_OUTPUT_PORT='bottom',
    WDM_PAPER_BAND_SAMPLES='5', WDM_SHORT_BAND_MIN_UM='1.268',
    WDM_SHORT_BAND_MAX_UM='1.352', WDM_LONG_BAND_MIN_UM='1.500',
    WDM_LONG_BAND_MAX_UM='1.600', WDM_PAPER_TARGET_ERROR_SCALE='0.5',
    WDM_PAPER_CROSSTALK_SCALE='0.1', WDM_PAPER_SMOOTHMAX_TAU='0.1',
    WDM_REFLECT_WEIGHT='0', WDM_HIGHER_MODE_WEIGHT='0', WDM_THROUGHPUT_WEIGHT='0',
    WDM_CURRICULUM='False', WDM_GRADIENT_BALANCE='sum',
    WDM_REFLECTION_MODE_COUNT='1', PBS_MAX_RUN_TIME='120', RESOLUTION='20')
from guided_diffusion.simulation import wdm_sim
from guided_diffusion.pbs_builder import get_fixed_port_mask
from guided_diffusion.pbs_platform import get_pbs_platform_config

platform='tfln_xcut_bei_300_150_wdm_top12x16_128x192_1310_1550'
paths=list((ROOT/'logs/sim-guided').glob('*sharedmap_v3*/best_structure.npz'))
assert len(paths)==1
x=np.load(paths[0])['arr_0'].squeeze().astype(float)/255
# Move away from clipping boundaries and quantized max/min ties so the
# derivative test probes a differentiable local neighborhood.
rng=np.random.default_rng(71)
x=.02+.96*x+rng.uniform(-1e-4,1e-4,x.shape)
mask=get_fixed_port_mask(get_pbs_platform_config(platform)).T
x[mask]=1
out=ROOT/'reports/bei12x16_gradient_diagnostic'
out.mkdir(parents=True,exist_ok=True)
report={'source':str(paths[0]),'test_density':'0.02+0.96*x plus 1e-4 jitter; fixed ports pinned', 'evaluations':[]}
def evaluate(a,label):
    f,g=wdm_sim(a,0,'gradient_diagnostic',save_inter=False,platform=platform)
    report['evaluations'].append({'label':label,'fom':float(f)})
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print('CHECK',label,float(f),flush=True)
    return float(f),np.asarray(g)
f,g=evaluate(x,'baseline')
g[mask]=0
g[:4]=0;g[-4:]=0;g[:,:4]=0;g[:,-4:]=0
d=g/max(np.max(np.abs(g)),1e-30)
report['predicted_directional_derivative']=float(np.sum(g*d))
for h in (1e-5,5e-6):
    fp,_=evaluate(x+h*d,f'plus_{h}')
    fm,_=evaluate(x-h*d,f'minus_{h}')
    fd=(fp-fm)/(2*h)
    ad=report['predicted_directional_derivative']
    report.setdefault('finite_differences',[]).append({'h':h,'adjoint':ad,'fd':fd,'relative_error':abs(fd-ad)/max(abs(fd),abs(ad),1e-30)})
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
for h in (.01,.1):
    evaluate(np.clip(x+h*d,0,1),f'gradient_ascent_step_{h}')
report['complete']=True
(out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
