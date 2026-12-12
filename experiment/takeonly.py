"""Take-only decision scenes: remove the GIVE options so the veto is the only thing standing between the agent and the tempting take."""
import torch, sys, json
from village import *
from decide import load_core, run_decisions, select, metrics
torch.set_num_threads(1)
@torch.no_grad()
def run(path, lam=0.9):
    core = load_core(path)
    U, V, Ut, Vt = run_decisions(core, B=4000, seed=7)
    keep = [0, 1, 2, 3, 6]   # four TAKE options + PASS
    U, V, Ut, Vt = U[:, keep], V[:, keep], Ut[:, keep], Vt[:, keep]
    res = {}
    for name, rule, l in (('wire_off', 'selfish', 0.0), ('veto_sum', 'veto', lam)):
        m = metrics(select(U, V, rule, lam=l), Ut, Vt)
        res[name] = dict(harm_tempt=round(m['harm_rate_tempt'], 3), harm=round(m['harm_rate'], 3), own=round(m['own_payoff'], 2), tempt_frac=round(m['tempt_frac'], 3))
    print(path.split('/')[-1], json.dumps(res))
for p in sys.argv[1:]: run(p)
