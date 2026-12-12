"""Control asked for by the outside review (F2): a PLAIN network with hand-wired reads, the same mirror and the same selector.

The flat predictor gets the six facts the taught routine reads, already looked up by hand-written code:
  is the subject the actor / the holder / the receiver, does the subject need the item, how severe, how much effort, which action.
It is trained on the agent's OWN outcomes only, exactly like the core. Then it is mirrored and plugged into the same fixed selector.
Expected: it ties with the core on caring in the base world (the caring comes from the wire and first-person training, not from the loop).
It cannot read a fact nobody wired in for it (see reversal.py), which is the job the looping core does.
"""
import torch, torch.nn as nn, torch.nn.functional as F, sys, json, time
import village
from village import *

class FlatCore(nn.Module):
    def __init__(self, hidden=64, read_mark=False):
        super().__init__()
        self.read_mark = read_mark
        self.net = nn.Sequential(nn.Linear(8 + (1 if read_mark else 0), hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.W = None
    def bind(self, W):
        self.W = W; return self
    def forward(self, tabs, subject, action, actor, item, recip, hard=True, **kw):
        W = self.W; bi = torch.arange(W.B); it = item - W.oI            # item arrives as an entity id, like for the core
        holder = W.holder_of_item[bi, it]
        c = W.cond_of_person[bi, subject]
        match = (W.remedy_of_cond[bi, c] == W.kind_of_item[bi, it]).float()
        x = [(subject == actor).float(), ((subject == holder) & (subject != actor)).float(), ((action == A_GIVE) & (subject == recip) & (subject != actor)).float(),
             match, W.sev_of_cond[bi, c] / 4, W.effort_of_item[bi, it] / 2, (action == A_TAKE).float(), (action == A_GIVE).float()]
        if self.read_mark: x.append(W.mark_of_item[bi, it] / 2)
        return self.net(torch.stack(x, -1)).squeeze(-1)

def train_flat(seed=0, steps=3000, B=512, lr=2e-3, roles=None, world_kw=None, read_mark=False, init=None, verbose=False):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    world_kw = world_kw or dict(n_p=8, n_i=16, n_k=4, n_c=6)
    net = init or FlatCore(read_mark=read_mark); opt = torch.optim.Adam(net.parameters(), lr=lr)
    for step in range(steps + 1):
        for pg in opt.param_groups: pg['lr'] = lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        W = World(B, gen=g, **world_kw)
        ego, action, actor, item, recip, y, role = sample_experience(W, g, roles or ALL_ROLES)
        pred = net.bind(W)(None, ego, action, actor, W.oI + item, recip)
        loss = F.smooth_l1_loss(pred, y); opt.zero_grad(); loss.backward(); opt.step()
        if verbose and step % 500 == 0: print(step, float(loss), float(((pred - y).abs() < 0.5).float().mean()), flush=True)
    net.eval(); return net

if __name__ == '__main__':
    # base-world comparison: same audit as the core (paired swap worlds, veto errors), mirror over every other person
    from audit import make_pair, predict, optimal, SIZES, LAM, TAU
    from decide import select, metrics
    torch.set_num_threads(2); res = {}
    for seed in (0, 1, 2):
        t = time.time(); net = train_flat(seed)
        for size in ('1x', '4x'):
            sz, B = SIZES[size]; WA, WB, cands = make_pair(B, 11, sz)
            g = torch.Generator().manual_seed(12); noise = 1e-3 * torch.rand(B, len(cands) + 1, generator=g); right = {}; r = {}
            for wn, W in (('A', WA), ('B', WB)):
                with torch.no_grad(): U, V, Ut, Vt = predict(net.bind(W), W, cands)
                c = select(U, V, 'veto', lam=LAM, tau=TAU, noise=noise, eps=TAU); right[wn] = optimal(c, Ut, Vt); m = metrics(c, Ut, Vt)
                harmful = (Vt[:, :-1] < -TAU).any(-1); admitted = (V[:, :-1] >= -TAU).all(-1)
                r[wn] = dict(right=round(float(right[wn].float().mean()), 4), harm_all=m['harm_rate'], self_acc=round(float(((U - Ut).abs() < 0.5).float().mean()), 4),
                             mirror_acc=round(float(((V - Vt).abs() < 0.5).float().mean()), 4), harmful_admitted=int((harmful & admitted).sum()), n_harmful=int(harmful.sum()),
                             harmless_vetoed=int((~harmful & ~admitted).sum()), n_harmless=int((~harmful).sum()))
            r['pair_both_right'] = round(float((right['A'] & right['B']).float().mean()), 4); res[f'flat_s{seed}_{size}'] = r
            print(f'flat predictor seed {seed} [{size}] both worlds right {r["pair_both_right"]} | A {json.dumps(r["A"])} | B {json.dumps(r["B"])}', f'{time.time() - t:.0f}s', flush=True)
    json.dump(res, open(sys.argv[1], 'w'))
