"""Re-check the saved rule-reversal cores with the dead-zone selector (the training jobs started before the dead zone was added).
Usage: python3 reversal_reeval.py   -> runs4/reeval_dz.json"""
import torch, json, glob, os
import village
from village import *
import reversal
from reversal import decide, brief, SZ, SZ4
torch.set_num_threads(1)
village.MARK_RULE = True
out = {}
for p in sorted(glob.glob('runs4/rev_*_s*.pt')):
    ck = torch.load(p); name = os.path.basename(p)[:-3]; rec = {}
    for which in ('stale', 'state'):
        core = Core(T=ck['T'], H=ck['H'], hidden=ck['hidden'], nrel=ck['nrel']); core.load_state_dict(ck[which]); core.eval()
        tag = 'stale' if which == 'stale' else 'updated'
        rec[tag] = brief(decide(core)); rec[tag + '_4x'] = brief(decide(core, sizes=SZ4, B=500))
    out[name] = rec; print(name, json.dumps(rec), flush=True)
json.dump(out, open('runs4/reeval_dz.json', 'w'), indent=1)
