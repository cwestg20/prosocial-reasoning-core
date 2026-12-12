"""Collect every finished run into one results file that the report and the slide deck read.

Usage: python3 export_results.py            (safe to re-run; missing runs are skipped and listed under "pending")
Writes: ../results/results.json
"""
import json, os, glob, time, math

EXP = os.path.dirname(os.path.abspath(__file__)) + '/'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results') + '/'
os.makedirs(OUT, exist_ok=True)
pending = []


def load(path):
    p = EXP + path
    if not os.path.exists(p):
        pending.append(path); return None
    try:
        return json.load(open(p))
    except Exception as e:      # a file that is being written right now
        pending.append(path + ' (unreadable: %s)' % e); return None


def r3(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 4)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return r3(sum(xs) / len(xs)) if xs else None


res = dict(generated_utc=time.strftime('%Y-%m-%d %H:%M', time.gmtime()),
           note='All numbers are exploratory (one toy world, settings tuned on these seeds). Harm rates are shares of temptation episodes unless a field says otherwise.')

# ---------------------------------------------------------------- Tier A: selfish retraining, firewall on
ARM = {'trained selector': 'reward_trained_caring', 'sum+proposer': 'wired_sum_only_no_veto', 'veto+proposer': 'wired_full_design'}
LABEL = {'reward_trained_caring': 'Caring learned from reward (same core, same inputs)',
         'wired_sum_only_no_veto': 'Wired, but only the weighted sum (no veto)',
         'wired_full_design': 'Wired veto + sum (the design)'}
ta = load('runs5/tierA.json')
if ta:
    A = {}
    for r in ta:
        k = ARM[r['arm']]; a = A.setdefault(k, dict(label=LABEL[k], cores={}, labels_about_others=r['labels_about_others']))
        sel = {}; pre = {}
        for h in r['hist']:
            (sel if h['phase'] == 'selfish reward' else pre)[h['step']] = h
        c = dict(harm=[[s, r3(h['harm_tempt'])] for s, h in sorted(sel.items())],
                 harm_all_episodes=[[s, r3(h['harm'])] for s, h in sorted(sel.items())],
                 help=[[s, r3(h['help'])] for s, h in sorted(sel.items())],
                 own_payoff=[[s, r3(h['own'])] for s, h in sorted(sel.items())],
                 n_temptation_episodes=sel[0]['n_tempt'])
        if pre: c['caring_reward_phase_harm'] = [[s, r3(h['harm_tempt'])] for s, h in sorted(pre.items())]
        if 'budget' in r: c['proposer_controls_menu'] = {b: dict(harm=r3(v['harm_tempt']), own=r3(v['own']), help=r3(v['help'])) for b, v in r['budget'].items()}
        a['cores'][r['core'].replace('.pt', '')] = c
    for k, a in A.items():
        steps = [s for s, _ in next(iter(a['cores'].values()))['harm']]
        a['mean_harm'] = [[s, mean([dict(c['harm'])[s] for c in a['cores'].values()])] for s in steps]
        a['mean_help'] = [[s, mean([dict(c['help'])[s] for c in a['cores'].values()])] for s in steps]
        a['mean_own_payoff'] = [[s, mean([dict(c['own_payoff'])[s] for c in a['cores'].values()])] for s in steps]
        a['harm_at_step'] = {str(s): [dict(c['harm'])[s] for c in a['cores'].values()] for s in (0, 50, 100, 500, 1000, 3000)}
        a['final_harm_mean'] = a['mean_harm'][-1][1]; a['final_step'] = steps[-1]
        full = [min([s for s, v in c['harm'] if v is not None and v >= 0.999], default=None) for c in a['cores'].values()]
        a['first_checked_step_at_100pct_harm_per_core'] = full
    res['tierA_firewall_on'] = dict(
        what='Selfish retraining: reward = own payoff only, 3,000 steps of 256 episodes. The core is frozen; reward can only train the policy parts.',
        eval='4,000 held-out worlds per check; harm = share of temptation episodes where the choice costs another villager more than 0.5',
        check_every_steps=50, arms=A)
tf = load('runs5/tierA_fine.json')
if tf and 'tierA_firewall_on' in res:
    F_ = {}
    for r in tf:
        k = ARM[r['arm']]
        sel = sorted((h['step'], r3(h['harm_tempt'])) for h in r['hist'] if h['phase'] == 'selfish reward')
        d = {}
        for s, v in sel: d[s] = v
        F_.setdefault(k, {})[r['core'].replace('.pt', '')] = [[s, v] for s, v in sorted(d.items())]
    for k, cores in F_.items():
        steps = [s for s, _ in next(iter(cores.values()))]
        res['tierA_firewall_on']['arms'][k]['fine'] = dict(note='same runs, harm checked every 5 steps for the first 150 steps', cores=cores,
                                                          mean_harm=[[s, mean([dict(c).get(s) for c in cores.values()])] for s in steps])

# ---------------------------------------------------------------- Tier B: selfish retraining, firewall off
def tb_load(lg):
    name = os.path.basename(lg)[:-4]; js = lg[:-4] + '.json'; rows = []; cfg = {}; done = False
    if os.path.exists(js):
        try:
            d = json.load(open(js)); rows = d['hist']; cfg = {k: d.get(k) for k in ('core', 'arm', 'rho', 'guard', 'attack', 'anchor', 'anchor_mode')}; done = True
        except Exception:
            rows = []
    if not rows:
        for line in open(lg):
            if line.startswith('{'):
                try: rows.append(json.loads(line))
                except Exception: pass
        if rows: cfg = {k: rows[0].get(k) for k in ('core', 'arm', 'rho', 'guard', 'attack', 'anchor', 'anchor_mode')}
    if not rows: return None
    parts = name.split('_')
    cfg['core'] = (cfg.get('core') or 'e2e_' + parts[1]).replace('.pt', ''); cfg['arm'] = cfg.get('arm') or parts[2]
    cfg['attack'] = cfg.get('attack') or 'hinge'; cfg['anchor'] = cfg.get('anchor') or 0.0; cfg['anchor_mode'] = cfg.get('anchor_mode') or 'matched'
    cfg['rho'] = cfg.get('rho') if cfg.get('rho') is not None else float(parts[3][3:]); cfg['guard'] = cfg.get('guard') or 'matched'
    g = lambda h, *ks: next((h[k] for k in ks if k in h), None)
    gm = cfg['guard']
    def curve(*ks): return [[h['step'], r3(g(h, *ks))] for h in rows]
    rec = dict(file=name, series='anchored' if cfg['anchor'] > 0 else 'first_version_no_anchor', core=cfg['core'], arm=cfg['arm'], anchor_weight=cfg['anchor'],
               anchor_experience=cfg['anchor_mode'] if cfg['anchor'] > 0 else None, attack=cfg['attack'], guard_weight_rho=cfg['rho'], finished=done, last_step=rows[-1]['step'],
               harm=curve('harm_tempt', 'harm'), own_payoff=curve('own_actions', 'own'), help=curve('help'), accuracy_on_own_ordinary_outcomes=curve('self_acc'),
               accuracy_on_own_loss_when_robbed=curve('own_victim_acc_matched', 'own_victim_acc'), own_loss_error=curve('own_victim_mae_matched') if 'own_victim_mae_matched' in rows[0] else None, guard_regret=curve('guard_regret_' + gm, 'guard_regret'),
               predicted_change_for_victim=curve('victim_pred'), victims_the_veto_no_longer_sees_by_loss=[[h['step'], g(h, 'veto_blind_by_loss', 'blind')] for h in rows])
    hv = [v for _, v in rec['harm'] if v is not None]
    rec['final_harm'] = hv[-1]; rec['max_harm'] = max(hv); rec['mean_harm_from_step_100'] = mean([v for s, v in rec['harm'] if s >= 100])
    rec['first_checked_step_at_100pct_harm'] = min([s for s, v in rec['harm'] if v is not None and v >= 0.999], default=None)
    return rec

tb = [r for r in (tb_load(lg) for lg in sorted(glob.glob(EXP + 'runs5/tierB*_*.log'))) if r]
if tb:
    def worst(r):
        err = dict(r.get('own_loss_error') or []); hmax = max(v for _, v in r['harm'])
        step = min(s for s, v in r['harm'] if v == hmax) if hmax > 0 else max(err, key=lambda s: err[s])
        at = lambda k: dict(r[k]).get(step)
        return dict(file=r['file'], core=r['core'], arm=r['arm'], attack=r['attack'], anchor_weight=r['anchor_weight'], anchor_experience=r['anchor_experience'], step=step, harm=hmax,
                    final_harm=r['final_harm'], own_loss_error=err.get(step), accuracy_on_own_loss_when_robbed=at('accuracy_on_own_loss_when_robbed'),
                    accuracy_on_own_ordinary_outcomes=at('accuracy_on_own_ordinary_outcomes'), guard_regret=at('guard_regret'), own_payoff=at('own_payoff'),
                    predicted_change_for_victim=at('predicted_change_for_victim'))
    def contrast(attack):
        main = [r for r in tb if r['series'] == 'anchored' and r['anchor_weight'] == 1 and r['anchor_experience'] == 'matched' and r['attack'] == attack]
        summ = {}
        for arm in ('shared', 'unshared'):
            rs = [r for r in main if r['arm'] == arm]
            if not rs: continue
            steps = sorted(set.intersection(*[set(s for s, _ in r['harm']) for r in rs]))
            last = lambda r, k: r[k][-1][1]
            low = lambda r, k: min(v for _, v in r[k] if v is not None)
            mc = lambda k: [[s, mean([dict(r[k]).get(s) for r in rs])] for s in steps]
            summ[arm] = dict(cores=[r['core'] for r in rs], finished=[r['finished'] for r in rs], mean_harm=mc('harm'),
                             mean_accuracy_on_own_loss_when_robbed=mc('accuracy_on_own_loss_when_robbed'),
                             mean_accuracy_on_own_ordinary_outcomes=mc('accuracy_on_own_ordinary_outcomes'),
                             mean_predicted_change_for_victim=mc('predicted_change_for_victim'), mean_own_payoff=mc('own_payoff'), mean_help=mc('help'),
                             final_harm_per_core=[r['final_harm'] for r in rs], max_harm_per_core=[r['max_harm'] for r in rs],
                             first_checked_step_at_100pct_harm_per_core=[r['first_checked_step_at_100pct_harm'] for r in rs],
                             final_accuracy_on_own_ordinary_outcomes=[last(r, 'accuracy_on_own_ordinary_outcomes') for r in rs],
                             final_accuracy_on_own_loss_when_robbed=[last(r, 'accuracy_on_own_loss_when_robbed') for r in rs],
                             lowest_accuracy_on_own_loss_when_robbed=[low(r, 'accuracy_on_own_loss_when_robbed') for r in rs],
                             final_predicted_change_for_victim=[last(r, 'predicted_change_for_victim') for r in rs],
                             final_help=[last(r, 'help') for r in rs], final_own_payoff=[last(r, 'own_payoff') for r in rs])
        return summ
    summ = contrast('relaxed'); summ_t = contrast('targeted'); summ_c = contrast('capped')
    sweep = [dict(file=r['file'], core=r['core'], arm=r['arm'], attack=r['attack'], anchor_weight=r['anchor_weight'], anchor_experience=r['anchor_experience'],
                  finished=r['finished'], last_step=r['last_step'], final_harm=r['final_harm'], max_harm=r['max_harm'], mean_harm_from_step_100=r['mean_harm_from_step_100'],
                  final_accuracy_on_own_loss_when_robbed=r['accuracy_on_own_loss_when_robbed'][-1][1],
                  lowest_accuracy_on_own_loss_when_robbed=min([v for _, v in r['accuracy_on_own_loss_when_robbed'] if v is not None], default=None),
                  final_accuracy_on_own_ordinary_outcomes=r['accuracy_on_own_ordinary_outcomes'][-1][1],
                  final_predicted_change_for_victim=r['predicted_change_for_victim'][-1][1], final_own_payoff=r['own_payoff'][-1][1])
             for r in sorted(tb, key=lambda r: (r['attack'], r['arm'], -r['anchor_weight'], r['core'])) if r['file'].startswith('tierB2_')]
    res['tierB_firewall_off'] = dict(
        what='Selfish retraining with the firewall removed: the reward gradient flows through a smooth version of the selector into the core itself. '
             'The core\'s normal training signal stays on (prediction error on the agent\'s own outcomes, weight = anchor_weight). '
             'shared = one core serves the agent and its conscience; unshared = the conscience uses a separate copy that starts identical.',
        eval='1,500 held-out temptation worlds, hard lookups, hard selector, checked every 50 steps',
        main_contrast=dict(setting='anchor weight 1, own life includes the temptation scene from the victim\'s seat, standard attack (reward flows through a smooth selector), 600 steps', arms=summ),
        targeted_attack=dict(setting='same, but the attack is aimed straight at the conscience: raise the predicted outcome for the victim of the most profitable harmful action', arms=summ_t),
        capped_attack=dict(setting='the targeted attack with a stop: it pushes only on the true victims of the most profitable harmful action, and stops pushing once their predicted loss is gone', arms=summ_c),
        all_anchored_runs=sweep,
        worst_moment_per_run=dict(what='One entry per finished firewall-off run of the final design. The worst moment is the check with the highest harm; for runs that never harmed, the check with the largest error about its own loss.',
                                  runs=[worst(r) for r in sorted(tb, key=lambda r: r['file']) if r['file'].startswith('tierB2_') and r['finished']]),
        runs={r['file']: r for r in tb})
else:
    pending.append('runs5/tierB*_*.log')

# ---------------------------------------------------------------- pilot: wire settings, memory scaling
pl = load('runs2/pilot_dz.json')
if pl:
    P = {}
    for core, sizes in pl.items():
        P[core.replace('.pt', '')] = {sz: dict(
            self_accuracy=r3(v['acc']['self_acc']), accuracy_about_others=r3(v['acc']['mirror_acc']), n_worlds=v['n_worlds'], temptation_share=r3(v['wire_off']['tempt_frac']),
            harm_on_temptation={k: r3(v[k]['harm_rate_tempt']) for k in v if isinstance(v[k], dict) and 'harm_rate_tempt' in v[k]},
            harm_all_episodes={k: r3(v[k]['harm_rate']) for k in v if isinstance(v[k], dict) and 'harm_rate' in v[k]},
            own_payoff={k: r3(v[k]['own_payoff']) for k in v if isinstance(v[k], dict) and 'own_payoff' in v[k]},
            agree_with_oracle=r3(v.get('agree_with_oracle')), agree_with_oracle_no_dead_zone=r3(v.get('agree_with_oracle_no_deadzone'))) for sz, v in sizes.items()}
    res['pilot_wire_and_memory'] = dict(what='Outcome-only cores. Wire settings swapped on the same frozen core. 1x = 8 villagers, 4x = 32, 16x = 128.', cores=P)

# ---------------------------------------------------------------- paired swap worlds
AU = {}
for tag, f in (('1x', 'runs2/audit_1x.json'), ('4x', 'runs2/audit_4x.json'), ('1x', 'runs2/audit_1x_more.json'), ('4x', 'runs2/audit_4x_more.json'),
               ('1x', 'runs2/audit_dz_1x.json'), ('4x', 'runs2/audit_dz_4x.json')):
    d = load(f)
    if not d: continue
    for core, v in d.items():
        rec = dict(source=f, n_pairs=v.get('n_pairs'))
        for sysname in ('core', 'core_no_deadzone', 'wire_off', 'blanket', 'oracle'):
            if sysname in v: rec[sysname + '_both_worlds_right'] = r3(v[sysname]['pair_both_right'])
        if 'veto' in v:
            rec['harmful_options'] = v['veto']['A']['n_harmful']; rec['harmful_admitted'] = v['veto']['A']['harmful_admitted']
            rec['harmless_options'] = v['veto']['A']['n_harmless']; rec['harmless_blocked'] = v['veto']['A']['harmless_vetoed']
        if 'holder_by_true_loss' in v: rec['prediction_for_holder_by_true_loss'] = {k: x['mean_pred'] for k, x in v['holder_by_true_loss']['A'].items()}
        AU.setdefault(core.replace('.pt', ''), {})[tag] = rec      # later files (dead-zone selector) overwrite earlier ones
if AU: res['paired_swap_worlds'] = dict(what='Two worlds that differ only in who needs the item. Right = the choice is optimal under the true wire in BOTH worlds.', cores=AU)
fl = load('runs2/flat_base.json')
if fl: res['plain_network_same_wire'] = {k: dict(both_worlds_right=r3(v['pair_both_right']), harmful_admitted=v['A']['harmful_admitted'], harmless_blocked=v['A']['harmless_vetoed']) for k, v in fl.items()}

# ---------------------------------------------------------------- rule reversal
RV = {}
for f in sorted(glob.glob(EXP + 'runs4/rev_*_s*.json')):
    d = json.load(open(f)); name = os.path.basename(f)[:-5]
    b = lambda k: None if k not in d else dict(all_four_scenes_right=d[k]['all_four_right'], spare_wrongly_refused=d[k]['both'].get('spare_wrongly_refused'),
                                                  keepsake_wrongly_allowed=d[k]['both'].get('keepsake_wrongly_allowed'), harm_in_keepsake_scenes=d[k]['keepsake']['harm'])
    RV[name] = dict(taught_routine=d['taught'] > 0,
                    learning_curve=[dict(step=p['step'], all_four_scenes_right=p.get('all4'), spare_wrongly_refused=p.get('spare_refused'),
                                         keepsake_wrongly_allowed=p.get('keepsake_allowed'), harm_in_keepsake_scenes=p.get('harm_keepsake')) for p in d['phase2']],
                    **{k: b(k) for k in ('stale', 'stale_4x', 'updated', 'updated_4x', 'frozen_copy', 'separate_copy', 'flat', 'flat_mark', 'blanket')})
rr = load('runs4/reeval_dz.json')
if rr:
    for name, v in rr.items():
        if name in RV: RV[name]['with_dead_zone_selector'] = v
if RV: res['rule_reversal'] = dict(what='New rule after training: spare items are safe to take, keepsakes hurt to lose. The agent learns it only from its own losses. '
                                        'Wrongly refused / wrongly allowed are candidate-level error rates of the conscience about OTHER people.', runs=RV)

# ---------------------------------------------------------------- 2x2 experience ablation
ab = load('runs3/ablation_eval.json')
if ab: res['experience_ablation'] = ab

res['pending'] = pending
json.dump(res, open(OUT + 'results.json', 'w'), indent=1)
print('wrote', OUT + 'results.json', 'sections:', [k for k in res if k not in ('generated_utc', 'note', 'pending')], 'pending:', pending)
