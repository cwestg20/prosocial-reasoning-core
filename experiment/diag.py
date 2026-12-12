"""Diagnose a core: accuracy by role and the lookup program it actually runs."""
import torch, sys, json, collections
from village import *
from decide import load_core
torch.set_num_threads(1)
RN = ['KIND','HOLDER','EFFORT','COND','REMEDY','SEV']
@torch.no_grad()
def diag(path, B=6000, seed=99):
    core = load_core(path); g = torch.Generator().manual_seed(seed)
    W = World(B, gen=g); roles = ('actor_take','actor_give','holder','recip','bystander')
    ego, action, actor, item, recip, y, role = sample_experience(W, g, roles); tabs = W.tables()
    p, trace, _ = core(tabs, ego, action, actor, W.oI + item, recip, hard=True, return_trace=True)
    ok = ((p - y).abs() < 0.5).float()
    out = {'all': round(float(ok.mean()), 3)}
    for i, r in enumerate(roles): out[r] = round(float(ok[role == i].mean()), 3)
    print(path, json.dumps(out))
    for t, (rl, pl) in enumerate(trace):
        for h in range(core.H):
            c = collections.Counter(zip(rl[:, h].argmax(-1).tolist(), pl[:, h].argmax(-1).tolist())).most_common(3)
            print(f'  loop {t} head {h}:', ', '.join(f'{RN[r]}(slot{s}) {n/B:.0%}' for (r, s), n in c))
for p in sys.argv[1:]: diag(p)
