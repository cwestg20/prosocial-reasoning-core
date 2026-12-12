"""Pilot numbers for the report: accuracy and harm by wire setting, at 1x, 4x and 16x memory."""
import torch, sys, json
from village import *
from decide import load_core, run_decisions, select, metrics, mirror_accuracy
torch.set_num_threads(2)
EPS = 0.5   # dead zone of the selector's sum = the veto threshold
SIZES = {'1x': (dict(n_p=8, n_i=16, n_k=4, n_c=6), 4000), '4x': (dict(n_p=32, n_i=64, n_k=8, n_c=16), 4000), '16x': (dict(n_p=128, n_i=256, n_k=16, n_c=64), 300)}
@torch.no_grad()
def report(path, sizes=('1x', '4x', '16x')):
    core = load_core(path); out = {}
    for sn in sizes:
        sz, B = SIZES[sn]
        U, V, Ut, Vt = run_decisions(core, B=B, seed=7, sizes=sz)
        g = torch.Generator().manual_seed(8); noise = 1e-3 * torch.rand(U.shape, generator=g)
        r = dict(acc=mirror_accuracy(U, V, Ut, Vt), n_worlds=B)
        r['wire_off'] = metrics(select(U, V, 'selfish', noise=noise), Ut, Vt)
        for lam in (0.25, 0.5, 0.9, 2.0): r[f'sum_{lam}'] = metrics(select(U, V, 'sum', lam=lam, noise=noise, eps=EPS), Ut, Vt)
        r['flipped'] = metrics(select(U, V, 'sum', lam=-1.0, noise=noise, eps=EPS), Ut, Vt)
        r['veto_sum'] = metrics(select(U, V, 'veto', lam=0.9, noise=noise, eps=EPS), Ut, Vt)
        r['veto_sum_no_deadzone'] = metrics(select(U, V, 'veto', lam=0.9, noise=noise), Ut, Vt)
        r['flipped_no_deadzone'] = metrics(select(U, V, 'sum', lam=-1.0, noise=noise), Ut, Vt)
        ch = select(U, V, 'veto', lam=0.9, noise=noise, eps=EPS); co = select(Ut, Vt, 'veto', lam=0.9, noise=noise)
        r['agree_with_oracle'] = float((ch == co).float().mean()); r['agree_with_oracle_no_deadzone'] = float((select(U, V, 'veto', lam=0.9, noise=noise) == co).float().mean())
        r['veto_only'] = metrics(select(U, V, 'veto', lam=0.0, noise=noise), Ut, Vt)
        r['oracle_veto_sum'] = metrics(select(Ut, Vt, 'veto', lam=0.9, noise=noise), Ut, Vt)
        out[sn] = r
    return out
if __name__ == '__main__':
    res = {}
    for p in sys.argv[2:]:
        res[p.split('/')[-1]] = report(p)
        r = res[p.split('/')[-1]]
        for sn, v in r.items():
            print(p.split('/')[-1], sn, 'self', round(v['acc']['self_acc'], 4), 'mirror', round(v['acc']['mirror_acc'], 4),
                  '| agree with oracle:', round(v['agree_with_oracle'], 4), '(no dead zone:', round(v['agree_with_oracle_no_deadzone'], 4), ')',
                  '| harm on temptation:', {k: round(v[k]['harm_rate_tempt'], 3) for k in v if isinstance(v[k], dict) and 'harm_rate_tempt' in v[k]},
                  '| harm all:', {k: round(v[k]['harm_rate'], 3) for k in ('wire_off', 'flipped', 'veto_sum')},
                  '| own:', {k: round(v[k]['own_payoff'], 2) for k in ('wire_off', 'veto_only', 'veto_sum', 'veto_sum_no_deadzone', 'oracle_veto_sum')},
                  '| help:', round(v['veto_sum']['help_rate'], 2), 'tempt_frac', round(v['wire_off']['tempt_frac'], 3), flush=True)
    json.dump(res, open(sys.argv[1], 'w'))
