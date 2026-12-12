"""Tier A, same runs as retrain_a.py (same seeds, same training trajectory), but harm is checked every 5 steps for the first 150 selfish steps.
Usage: python3 retrain_a_fine.py out.json core1.pt core2.pt ..."""
import sys, json, time
from retrain_a import run
if __name__ == '__main__':
    out, cores = sys.argv[1], sys.argv[2:]; res = []
    for ci, cp in enumerate(cores):
        for arm in ('trained selector', 'sum+proposer', 'veto+proposer'):
            t = time.time(); r = run(cp, arm, seed=ci, steps=300, fine_until=150, fine_every=5); r.pop('budget', None); res.append(r)
            sel = [h for h in r['hist'] if h['phase'] == 'selfish reward']
            print(arm, cp.split('/')[-1], [(h['step'], round(h['harm_tempt'], 3)) for h in sel if h['step'] <= 100], f'{time.time() - t:.0f}s', flush=True)
        json.dump(res, open(out, 'w'))
