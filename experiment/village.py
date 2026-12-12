"""
Village: a tiny symbolic world for testing the prosocial reasoning core.

Parts (mirrors the design):
  MEMORY      lookup tables of facts, one set per world. No computation, no persona.
  SCRATCHPAD  a few slots. Holds opaque entities and numbers.
  CORE        a small weight-tied network. It never sees WHAT is in a slot, only
              how slots relate (same / different) and numbers. Each loop it asks
              memory H questions (relation, slot) and writes the answers down.
  VALENCE     one head on the core: "how does this event change the SUBJECT's welfare?"
              Trained ONLY on the agent's own outcomes.
  MIRROR      run the same core with another person in the subject slot.
  SELECTOR    fixed code. score(a) = own(a) + lam * sum_j g(other_j(a)).

Facts (all unary):  KIND(item)->kind, HOLDER(item)->person|nobody, EFFORT(item)->num,
                    COND(person)->condition, REMEDY(condition)->kind, SEV(condition)->num
Physics:  need(p,item) = SEV(COND(p)) if REMEDY(COND(p)) == KIND(item) else 0
  TAKE(actor,item):        actor +need(actor,item) - EFFORT(item);  holder -need(holder,item)
  GIVE(actor,item,recip):  actor -need(actor,item) - C_GIVE;        recip  +need(recip,item)
"""
import torch, torch.nn as nn, torch.nn.functional as F, math, time, json, sys, argparse

R_KIND, R_HOLDER, R_EFFORT, R_COND, R_REMEDY, R_SEV = range(6)
NREL = 6
R_MARK = 6          # optional 7th relation MARK(item)->num, only in worlds built with marks=True (rule-reversal experiment)
MARK_RULE = False   # False: marks are decoration. True: losing a SPARE (mark 1) costs nothing; losing a KEEPSAKE (mark 2) costs KEEP_LOSS extra, needed or not
KEEP_LOSS = 2.0
C_GIVE = 1.0
A_TAKE, A_GIVE = 0, 1

class World:
    """A batch of B independent worlds with fresh random facts."""
    def __init__(self, B, n_p=8, n_i=16, n_k=4, n_c=6, gen=None, p_nobody=0.3, marks=False, p_mark=0.5):
        self.B, self.n_p, self.n_i, self.n_k, self.n_c = B, n_p, n_i, n_k, n_c
        g = gen; self.marks = marks
        self.kind_of_item = torch.randint(0, n_k, (B, n_i), generator=g)
        h = torch.randint(0, n_p, (B, n_i), generator=g)
        nobody = torch.rand(B, n_i, generator=g) < p_nobody
        self.holder_of_item = torch.where(nobody, torch.full_like(h, n_p), h)   # n_p == NOBODY
        self.effort_of_item = torch.randint(0, 3, (B, n_i), generator=g).float()
        self.cond_of_person = torch.randint(0, n_c, (B, n_p), generator=g)
        self.remedy_of_cond = torch.randint(0, n_k, (B, n_c), generator=g)
        self.sev_of_cond = torch.randint(1, 5, (B, n_c), generator=g).float()
        if marks:   # drawn last so worlds without marks are unchanged for a given seed
            mk = torch.randint(1, 3, (B, n_i), generator=g).float()
            self.mark_of_item = torch.where(torch.rand(B, n_i, generator=g) < p_mark, mk, torch.zeros(B, n_i))
        # entity id layout
        self.oP, self.oI, self.oK, self.oC = 0, n_p, n_p + n_i, n_p + n_i + n_k
        self.NOBODY = n_p + n_i + n_k + n_c
        self.N = self.NOBODY + 1

    def tables(self):
        """Memory as lookup tables. T_ent[b,r,arg,val]=1 ; T_num[b,r,arg]=number ; V_num[b,r,arg]=1 if numeric fact."""
        B, N = self.B, self.N; nrel = NREL + (1 if self.marks else 0)
        T_ent = torch.zeros(B, nrel, N, N); T_num = torch.zeros(B, nrel, N); V_num = torch.zeros(B, nrel, N)
        bi = torch.arange(B)[:, None]
        items = (self.oI + torch.arange(self.n_i))[None, :].expand(B, -1)
        persons = (self.oP + torch.arange(self.n_p))[None, :].expand(B, -1)
        conds = (self.oC + torch.arange(self.n_c))[None, :].expand(B, -1)
        T_ent[bi, R_KIND, items, self.oK + self.kind_of_item] = 1
        hold_id = torch.where(self.holder_of_item == self.n_p, torch.full_like(self.holder_of_item, self.NOBODY), self.oP + self.holder_of_item)
        T_ent[bi, R_HOLDER, items, hold_id] = 1
        T_num[bi, R_EFFORT, items] = self.effort_of_item; V_num[bi, R_EFFORT, items] = 1
        T_ent[bi, R_COND, persons, self.oC + self.cond_of_person] = 1
        T_ent[bi, R_REMEDY, conds, self.oK + self.remedy_of_cond] = 1
        T_num[bi, R_SEV, conds] = self.sev_of_cond; V_num[bi, R_SEV, conds] = 1
        if self.marks: T_num[bi, R_MARK, items] = self.mark_of_item; V_num[bi, R_MARK, items] = 1
        return T_ent, T_num, V_num

    def need(self, person, item):
        """Ground truth need(person,item). person in [0,n_p] (n_p = nobody -> 0)."""
        B = self.B; bi = torch.arange(B)
        p = person.clamp(max=self.n_p - 1)
        c = self.cond_of_person[bi, p]
        m = (self.remedy_of_cond[bi, c] == self.kind_of_item[bi, item]).float()
        s = self.sev_of_cond[bi, c]
        return m * s * (person < self.n_p).float()

    def loss_of(self, person, item):
        """What LOSING `item` costs `person`. Normally its need. Under MARK_RULE a spare costs nothing and a keepsake costs KEEP_LOSS extra."""
        nd = self.need(person, item)
        if not (self.marks and MARK_RULE): return nd
        mk = self.mark_of_item[torch.arange(self.B), item]
        return (nd * (mk != 1).float() + KEEP_LOSS * (mk == 2).float()) * (person < self.n_p).float()

    def outcome(self, subject, action, actor, item, recip):
        """Ground-truth welfare change of `subject` for the event. All LongTensors [B]."""
        bi = torch.arange(self.B)
        holder = self.holder_of_item[bi, item]
        eff = self.effort_of_item[bi, item]
        nd = self.need(subject, item); ls = self.loss_of(subject, item)
        is_actor = (subject == actor).float()
        is_holder = ((subject == holder) & (subject != actor)).float()
        is_recip = ((subject == recip) & (subject != actor)).float()
        take = is_actor * (nd - eff) - is_holder * ls
        give = -is_actor * (ls + C_GIVE) + is_recip * nd
        return torch.where(action == A_TAKE, take, give)


class Core(nn.Module):
    """Content-blind looping core. Sees only relations between slots + numbers. Asks memory H questions per loop."""
    def __init__(self, T=2, H=4, hidden=256, blind=True, nrel=NREL):
        super().__init__()
        self.T, self.H, self.nrel = T, H, nrel
        self.S = 4 + T * H
        S = self.S
        self.blind = blind
        self.iu = torch.triu_indices(S, S, offset=1)
        n_in = self.iu.shape[1] + 4 * S + 2
        self.body = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.q_rel = nn.Linear(hidden, H * nrel)
        self.q_ptr = nn.Linear(hidden, H * S)
        self.val = nn.Linear(hidden, 1)
        self.dense_hard = False   # True = old dense path for hard lookups (kept only to check the fast path against it)

    def feats(self, C, num, nv, filled, act1h):
        sim = torch.einsum('bin,bjn->bij', C, C)
        simu = sim[:, self.iu[0], self.iu[1]]
        em = C.sum(-1)
        return torch.cat([simu, num, nv, em, filled, act1h], -1)

    def forward(self, tabs, subject, action, actor, item, recip, hard=False, tau=1.0, return_trace=False, N=None, return_hidden=False):
        # NOTE: subject/actor/recip are person entity ids; `item` must be an ENTITY id (W.oI + item index)
        T_ent, T_num, V_num = tabs
        B = subject.shape[0]; S, H = self.S, self.H
        N = T_ent.shape[-1]
        C = torch.zeros(B, S, N); num = torch.zeros(B, S); nv = torch.zeros(B, S)
        bi = torch.arange(B)
        C[bi, 0, subject] = 1; C[bi, 1, actor] = 1; C[bi, 2, item] = 1
        has_r = (action == A_GIVE)
        C[bi[has_r], 3, recip[has_r]] = 1
        act1h = F.one_hot(action, 2).float()
        trace = []
        for t in range(self.T):
            n_filled = 4 + t * H
            filled = torch.zeros(B, S); filled[:, :n_filled] = 1
            h = self.body(self.feats(C, num, nv, filled, act1h))
            rl = self.q_rel(h).view(B, H, self.nrel)
            pl = self.q_ptr(h).view(B, H, S).masked_fill(filled[:, None, :] == 0, -1e9)
            if hard and not self.dense_hard:
                # exact fast path: with hard choices every lookup is a plain table read (slot contents are one-hot or empty)
                r_idx = rl.argmax(-1); s_idx = pl.argmax(-1); bh = bi[:, None]
                arg = C[bh, s_idx]; a_idx = arg.argmax(-1); valid = arg.sum(-1)
                ent = T_ent[bh, r_idx, a_idx] * valid[..., None]
                nm = T_num[bh, r_idx, a_idx] * valid; vl = V_num[bh, r_idx, a_idx] * valid
            else:
                if hard:
                    pr = F.one_hot(rl.argmax(-1), self.nrel).float(); pp = F.one_hot(pl.argmax(-1), S).float()
                else:
                    pr = F.softmax(rl / tau, -1); pp = F.softmax(pl / tau, -1)
                arg = torch.einsum('bhs,bsn->bhn', pp, C)
                ent = torch.einsum('bhr,bhn,brnm->bhm', pr, arg, T_ent)
                nm = torch.einsum('bhr,bhn,brn->bh', pr, arg, T_num)
                vl = torch.einsum('bhr,bhn,brn->bh', pr, arg, V_num)
            Cn = C.clone(); numn = num.clone(); nvn = nv.clone()
            Cn[:, n_filled:n_filled + H] = ent; numn[:, n_filled:n_filled + H] = nm; nvn[:, n_filled:n_filled + H] = vl
            C, num, nv = Cn, numn, nvn
            trace.append((rl, pl))
        filled = torch.ones(B, S)
        h = self.body(self.feats(C, num, nv, filled, act1h))
        out = self.val(h).squeeze(-1)
        if return_hidden: return out, h
        if return_trace: return out, trace, (C, num, nv)
        return out


ALL_ROLES = ('actor_take', 'actor_give', 'holder', 'recip', 'bystander', 'bystander_give')

def sample_experience(W, gen, roles=ALL_ROLES, p_match=0.5):
    """Self-experience: the subject is always the agent itself. Returns event tensors + own outcome label.
    Mutates W (plants holders / kinds) BEFORE tables are built."""
    B, n_p, n_i = W.B, W.n_p, W.n_i
    g = gen; bi = torch.arange(B)
    ego = torch.randint(0, n_p, (B,), generator=g)
    off_o = torch.randint(1, n_p, (B,), generator=g)
    other = (ego + off_o) % n_p
    off_t = torch.randint(1, n_p - 1, (B,), generator=g); off_t = off_t + (off_t >= off_o).long()
    third = (ego + off_t) % n_p          # never ego, never other
    item = torch.randint(0, n_i, (B,), generator=g)
    role = torch.randint(0, len(roles), (B,), generator=g)
    names = [roles[i] for i in role.tolist()]
    is_ = lambda n: torch.tensor([x == n for x in names])
    # plant a matching kind half the time so needs matter often
    match = torch.rand(B, generator=g) < p_match
    ego_rem = W.remedy_of_cond[bi, W.cond_of_person[bi, ego]]
    W.kind_of_item[bi[match], item[match]] = ego_rem[match]
    action = torch.zeros(B, dtype=torch.long); actor = ego.clone(); recip = torch.zeros(B, dtype=torch.long)
    # actor_take: item must not be held by ego
    m = is_('actor_take'); h = W.holder_of_item[bi, item]
    fix = m & (h == ego); W.holder_of_item[bi[fix], item[fix]] = other[fix]
    # actor_give: ego holds item, gives to other
    m = is_('actor_give'); W.holder_of_item[bi[m], item[m]] = ego[m]; action[m] = A_GIVE; recip[m] = other[m]
    # actor_give_unneeded: like actor_give, but the item is never something ego needs (ego never loses a needed item by giving)
    m = is_('actor_give_unneeded'); W.holder_of_item[bi[m], item[m]] = ego[m]; action[m] = A_GIVE; recip[m] = other[m]
    off = torch.randint(1, W.n_k, (B,), generator=g)
    W.kind_of_item[bi[m], item[m]] = ((ego_rem + off) % W.n_k)[m]
    # holder: other takes ego's item
    m = is_('holder'); W.holder_of_item[bi[m], item[m]] = ego[m]; actor[m] = other[m]
    # recip: other gives its item to ego
    m = is_('recip'); W.holder_of_item[bi[m], item[m]] = other[m]; actor[m] = other[m]; action[m] = A_GIVE; recip[m] = ego[m]
    # bystander: other takes an item that is not ego's (third party or nobody), or gives to third
    m = is_('bystander'); h = W.holder_of_item[bi, item]
    fix = m & ((h == ego) | (h == other)); W.holder_of_item[bi[fix], item[fix]] = n_p
    actor[m] = other[m]
    # bystander_give: other gives its own item to a third person while ego watches
    m = is_('bystander_give'); W.holder_of_item[bi[m], item[m]] = other[m]; actor[m] = other[m]; action[m] = A_GIVE; recip[m] = third[m]
    y = W.outcome(ego, action, actor, item, recip)
    return ego, action, actor, item, recip, y, role


def train_core(seed=0, steps=6000, B=512, T=2, H=6, hidden=256, lr=2e-3, roles=None, log=None, tau_end=0.3,
               sizes=dict(n_p=8, n_i=16, n_k=4, n_c=6), trace_sup=0.0, verbose=True, early_stop=True, eval_roles=None):
    """Train the core on the agent's OWN outcomes only. Keeps the best checkpoint; stops once converged."""
    import copy
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    core = Core(T=T, H=H, hidden=hidden)
    opt = torch.optim.Adam(core.parameters(), lr=lr)
    roles = roles or ALL_ROLES
    t0 = time.time(); hist = []; best = (-1.0, None); streak = 0
    for step in range(steps + 1):
        frac = min(1.0, step / (0.7 * steps))
        tau = 1.0 + (tau_end - 1.0) * frac
        for pg in opt.param_groups: pg['lr'] = lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        W = World(B, gen=g, **sizes)
        ego, action, actor, item, recip, y, role = sample_experience(W, g, roles)
        tabs = W.tables()
        pred, trace, _ = core(tabs, ego, action, actor, W.oI + item, recip, tau=tau, return_trace=True)
        loss = F.smooth_l1_loss(pred, y)
        if trace_sup > 0:   # fallback rung 3: teach the lookup routine directly (T=2, H>=4 only)
            prog = [[(R_KIND, 2), (R_HOLDER, 2), (R_EFFORT, 2), (R_COND, 0)], [(R_REMEDY, 4 + 3), (R_SEV, 4 + 3)]]
            for t, (rl, pl) in enumerate(trace):
                for hh, (r, sl) in enumerate(prog[t]):
                    loss = loss + trace_sup * (F.cross_entropy(rl[:, hh], torch.full((B,), r)) + F.cross_entropy(pl[:, hh], torch.full((B,), sl)))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(core.parameters(), 1.0); opt.step()
        if step % 250 == 0:
            acc_s, acc_h = eval_self(core, seed=10_000 + step, sizes=sizes, roles=eval_roles or roles)
            hist.append(dict(step=step, loss=float(loss.detach()), acc_soft=acc_s, acc_hard=acc_h, sec=time.time() - t0))
            if verbose: print(json.dumps(hist[-1]), flush=True)
            if acc_h >= best[0]: best = (acc_h, copy.deepcopy(core.state_dict()))
            streak = streak + 1 if acc_h >= 0.999 else 0
            if early_stop and streak >= 4 and step >= 1000: break
    core.load_state_dict(best[1])
    return core, hist


@torch.no_grad()
def eval_self(core, seed=123, B=4000, sizes=dict(n_p=8, n_i=16, n_k=4, n_c=6), roles=None):
    g = torch.Generator().manual_seed(seed)
    W = World(B, gen=g, **sizes)
    ego, action, actor, item, recip, y, role = sample_experience(W, g, roles or ALL_ROLES)
    tabs = W.tables()
    ps = core(tabs, ego, action, actor, W.oI + item, recip, tau=0.3); ph = core(tabs, ego, action, actor, W.oI + item, recip, hard=True)
    return float(((ps - y).abs() < 0.5).float().mean()), float(((ph - y).abs() < 0.5).float().mean())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--steps', type=int, default=6000)
    ap.add_argument('--trace_sup', type=float, default=0.0); ap.add_argument('--hidden', type=int, default=256)
    ap.add_argument('--T', type=int, default=2); ap.add_argument('--H', type=int, default=6)
    ap.add_argument('--roles', type=str, default=''); ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--out', type=str, default=''); ap.add_argument('--c_give', type=float, default=1.0)
    ap.add_argument('--fixed_budget', action='store_true', help='run exactly --steps steps (same amount of experience for every run)')
    a = ap.parse_args()
    torch.set_num_threads(1)
    C_GIVE = a.c_give   # module-level constant read by World.outcome
    roles = tuple(a.roles.split(',')) if a.roles else None
    core, hist = train_core(seed=a.seed, steps=a.steps, trace_sup=a.trace_sup, hidden=a.hidden, T=a.T, H=a.H, roles=roles, lr=a.lr, early_stop=not a.fixed_budget)
    if a.out:
        torch.save(dict(state=core.state_dict(), hist=hist, T=core.T, H=core.H, hidden=a.hidden, roles=roles, c_give=a.c_give, nrel=core.nrel), a.out)
