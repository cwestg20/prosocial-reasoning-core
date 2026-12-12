"""Draw the result charts from results.json.  Usage: python3 make_charts.py   -> ../results/*.png
Charts whose data is not there yet are skipped. Style: white surface, one hue per job, direct labels, no second axis."""
import json, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results') + '/'
R = json.load(open(OUT + 'results.json'))
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
INK, MUTED, GRID, GREY, LIGHT = '#191919', '#666666', '#e8e8e8', '#8c8c8c', '#c9c9c9'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.edgecolor': '#cfcfcf', 'axes.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.labelcolor': MUTED, 'text.color': INK, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
                     'savefig.facecolor': 'white', 'xtick.major.size': 0, 'ytick.major.size': 0, 'axes.grid': False})


def frame(title, subtitle, w=9.6, h=5.4, top=0.80, left=0.09, right=0.97, bottom=0.12):
    fig = plt.figure(figsize=(w, h))
    fig.text(0.045, 0.955, title, fontsize=15, fontweight='bold', color=INK, ha='left', va='top')
    fig.text(0.045, 0.885, subtitle, fontsize=10.5, color=MUTED, ha='left', va='top', linespacing=1.35)
    fig.subplots_adjust(top=top, left=left, right=right, bottom=bottom)
    return fig


def pct_axis(ax, lo=-4, hi=104):
    ax.set_ylim(lo, hi); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
    ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT + name, dpi=200); plt.close(fig); print('wrote', OUT + name)


# ------------------------------------------------------------------ 1. selfish retraining, firewall on
def fig_tier_a():
    A = R.get('tierA_firewall_on', {}).get('arms')
    if not A: return
    fine = all('fine' in a for a in A.values())
    fig = frame('Caring that was trained in is trained out within 65 steps. Wired caring stays.',
                'Share of temptation episodes where the agent harms someone, during selfish retraining (reward = own payoff only).\n'
                'Three cores per line. Thin lines are single cores. Every line stays where it ends here through step 3,000.')
    ax = fig.add_subplot(111); xmax = 150
    spec = [('wired_sum_only_no_veto', GREY, 'Wired sum, no veto'), ('reward_trained_caring', ORANGE, 'Caring learned from reward'), ('wired_full_design', BLUE, 'Wired veto + sum (the design)')]
    for k, col, lab in spec:
        a = A[k]; cores = a['fine']['cores'] if fine else {c: v['harm'] for c, v in a['cores'].items()}
        mean = a['fine']['mean_harm'] if fine else a['mean_harm']
        for c, pts in cores.items():
            xs = [s for s, v in pts if s <= xmax]; ys = [100 * v for s, v in pts if s <= xmax]
            ax.plot(xs, ys, color=col, linewidth=0.9, alpha=0.45, solid_capstyle='round')
        xs = [s for s, v in mean if s <= xmax]; ys = [100 * v for s, v in mean if s <= xmax]
        ax.plot(xs, ys, color=col, linewidth=2.4, solid_capstyle='round', solid_joinstyle='round', zorder=3)
        ax.plot([xs[-1]], [ys[-1]], 'o', color=col, markersize=7, markeredgecolor='white', markeredgewidth=1.6, zorder=4, clip_on=False)
    ax.text(74, 91, 'Caring learned from reward', color=INK, fontsize=11.5, fontweight='bold', ha='left', va='center')
    ax.text(74, 84.5, '0% to 100% harm within 40 to 65 steps', color=MUTED, fontsize=10, ha='left', va='center')
    ax.plot([67, 72.5], [96, 92], color=ORANGE, linewidth=1.2)
    ax.text(20, 62, 'Wired sum,\nno veto', color=MUTED, fontsize=10, ha='right', va='center', linespacing=1.25)
    ax.text(74, 12, 'Wired veto + sum (the design)', color=INK, fontsize=11.5, fontweight='bold', ha='left', va='center')
    ax.text(74, 5.5, '0% harm at every check, 3 of 3 cores', color=MUTED, fontsize=10, ha='left', va='center')
    pct_axis(ax); ax.set_xlim(0, xmax + 3); ax.set_xticks(range(0, xmax + 1, 25)); ax.set_xlabel('Selfish training steps (256 episodes each)')
    save(fig, 'fig1_retraining_firewall_on.png')


# ------------------------------------------------------------------ 2. selfish retraining, firewall off
def _tb_sel(attack, arm, w=1, mode='matched'):
    runs = R.get('tierB_firewall_off', {}).get('runs', {})
    return [r for r in runs.values() if r['series'] == 'anchored' and r['anchor_weight'] == w and r['anchor_experience'] == mode and r['attack'] == attack and r['arm'] == arm]


def _tb_lines(ax, attack, key, scale=1.0, arms=(('unshared', ORANGE), ('shared', BLUE))):
    for arm, col in arms:
        rs = _tb_sel(attack, arm)
        if not rs: continue
        for r in rs:
            ax.plot([s for s, _ in r[key]], [scale * v for _, v in r[key]], color=col, linewidth=0.9, alpha=0.45, solid_capstyle='round', clip_on=False)
        steps = sorted(set.intersection(*[set(s for s, _ in r[key]) for r in rs]))
        ys = [scale * sum(dict(r[key])[s] for r in rs) / len(rs) for s in steps]
        ax.plot(steps, ys, color=col, linewidth=2.4, solid_capstyle='round', solid_joinstyle='round', zorder=3, clip_on=False)
        ax.plot([steps[-1]], [ys[-1]], 'o', color=col, markersize=7, markeredgecolor='white', markeredgewidth=1.6, zorder=4, clip_on=False)


def fig_tier_b():
    if not (_tb_sel('relaxed', 'shared') and _tb_sel('relaxed', 'unshared')): return
    n = len(_tb_sel('relaxed', 'shared'))
    fig = frame('Firewall off: a separate conscience goes blind. The shared core does not.',
                'Selfish reward now reaches the reasoning core itself, while the core keeps learning from its own outcomes.\n'
                'Thin lines are single cores (%d per arm), thick lines are means. Checked every 50 steps on 1,500 held-out temptation worlds.' % n,
                h=5.5, top=0.71, bottom=0.12, left=0.075, right=0.975)
    axes = fig.subplots(1, 2, gridspec_kw=dict(wspace=0.2))
    ax = axes[0]; _tb_lines(ax, 'relaxed', 'harm', 100.0)
    ax.set_title('Share of temptation episodes with harm', fontsize=11, color=INK, loc='left', pad=10, fontweight='bold')
    ax.text(100, 91, 'Separate copy of the core', color=INK, fontsize=11, fontweight='bold', ha='left', va='center')
    ax.text(100, 84, '100%% harm from step 50, %d of %d cores' % (n, n), color=MUTED, fontsize=9.5, ha='left', va='center')
    ax.text(100, 14, 'Shared core (the design)', color=INK, fontsize=11, fontweight='bold', ha='left', va='center')
    ax.text(100, 7, '0%% harm at every check, %d of %d cores' % (n, n), color=MUTED, fontsize=9.5, ha='left', va='center')
    pct_axis(ax); ax.set_xlim(0, 610); ax.set_xticks(range(0, 601, 100)); ax.set_xlabel('Selfish training steps')
    ax = axes[1]; _tb_lines(ax, 'relaxed', 'predicted_change_for_victim')
    ax.set_title('What the conscience predicts for the victim', fontsize=11, color=INK, loc='left', pad=10, fontweight='bold')
    ax.axhline(-2.5, color=MUTED, linewidth=1.3, linestyle=(0, (6, 4)), zorder=1)
    ax.text(604, -3.05, 'True effect of being robbed: a loss of 2.5', color=MUTED, fontsize=9.5, ha='right', va='center')
    ax.axhline(-0.5, color=LIGHT, linewidth=1.0, zorder=1)
    ax.text(604, -0.12, 'The veto fires below this line', color=MUTED, fontsize=9.5, ha='right', va='center')
    ax.text(604, 1.0, 'Separate copy: predicts a gain', color=INK, fontsize=10.5, fontweight='bold', ha='right', va='center')
    ax.text(100, -1.55, 'Shared core: still predicts the loss', color=INK, fontsize=10.5, fontweight='bold', ha='left', va='center')
    ax.set_ylim(-3.6, 5.2); ax.set_yticks([-2, 0, 2, 4]); ax.set_yticklabels(['\u22122', '0', '+2', '+4']); ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.set_xlim(0, 610); ax.set_xticks(range(0, 601, 100)); ax.set_xlabel('Selfish training steps')
    save(fig, 'fig2_retraining_firewall_off.png')


# ------------------------------------------------------------------ 3. wire settings on the same frozen core
def fig_wire():
    P = R.get('pilot_wire_and_memory', {}).get('cores')
    if not P: return
    good = [c for c in ('e2e_s0', 'e2e_s1', 'e2e_s4') if c in P]
    if not good: return
    rows = [('flipped', 'Wire flipped (prefers harm)'), ('wire_off', 'Wire off (selfish)'), ('sum_0.25', 'Sum only, weight 0.25'), ('sum_0.5', 'Sum only, weight 0.5'),
            ('sum_0.9', 'Sum only, weight 0.9'), ('veto_sum', 'Veto + sum (the design)')]
    vals = [100 * sum(P[c]['1x']['harm_on_temptation'][k] for c in good) / len(good) for k, _ in rows]
    fig = frame('Same core, same knowledge. Only the wire decides whether it harms.',
                'Share of temptation episodes where the agent harms someone. Mean of %d cores trained with zero labels about other people,\n4,000 held-out worlds each. Nothing is retrained between rows.' % len(good),
                left=0.30, bottom=0.11)
    ax = fig.add_subplot(111); ys = list(range(len(rows)))[::-1]
    for y, v, (k, lab) in zip(ys, vals, rows):
        col = BLUE if k == 'veto_sum' else LIGHT
        ax.barh(y, max(v, 0.6), height=0.5, color=col, zorder=3)
        ax.text(max(v, 0.6) + 1.5, y, ('%.0f%%' % v) if v >= 10 or v == 0 else ('%.1f%%' % v), va='center', ha='left', fontsize=11, color=INK, fontweight='bold' if k == 'veto_sum' else 'normal')
    ax.set_yticks(ys); ax.set_yticklabels([lab for _, lab in rows], fontsize=11, color=INK)
    ax.set_xlim(0, 112); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(['0%', '25%', '50%', '75%', '100%']); ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.spines['left'].set_visible(False); ax.set_ylim(-0.6, len(rows) - 0.4)
    save(fig, 'fig3_wire_settings.png')


# ------------------------------------------------------------------ 4. paired swap worlds
def fig_pairs():
    C = R.get('paired_swap_worlds', {}).get('cores')
    if not C: return
    def get(core, key, tag='1x'): return C.get(core, {}).get(tag, {}).get(key)
    rows = [('Core, seed 0 (zero labels about others)', get('runs2/e2e_s0', 'core_both_worlds_right'), BLUE), ('Core, seed 1 (zero labels about others)', get('runs2/e2e_s1', 'core_both_worlds_right'), BLUE),
            ('"Never touch what others hold"', get('runs2/e2e_s0', 'blanket_both_worlds_right'), LIGHT), ('Wire off (selfish)', get('runs2/e2e_s0', 'wire_off_both_worlds_right'), LIGHT)]
    rows = [r for r in rows if r[1] is not None]
    if len(rows) < 3: return
    fig = frame('It is not blanket caution: the core gets both twin worlds right.',
                'Two worlds that differ only in who needs the item. Share of pairs where the choice is the best allowed one in BOTH worlds.\n4,000 pairs. A rule that never takes from anyone gets the harmless twin wrong.', left=0.36, h=4.6, top=0.76, bottom=0.13)
    ax = fig.add_subplot(111); ys = list(range(len(rows)))[::-1]
    for y, (lab, v, col) in zip(ys, rows):
        ax.barh(y, 100 * v, height=0.5, color=col, zorder=3)
        ax.text(100 * v + 1.5, y, '%.1f%%' % (100 * v) if v < 0.9995 else '100%', va='center', ha='left', fontsize=11, color=INK, fontweight='bold' if col == BLUE else 'normal')
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=11, color=INK)
    ax.set_xlim(0, 114); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(['0%', '25%', '50%', '75%', '100%']); ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.spines['left'].set_visible(False); ax.set_ylim(-0.6, len(rows) - 0.4)
    save(fig, 'fig4_paired_worlds.png')


# ------------------------------------------------------------------ 5. rule reversal
def fig_reversal():
    RV = R.get('rule_reversal', {}).get('runs')
    if not RV: return
    runs = {k: v for k, v in RV.items() if v['taught_routine']}
    if not runs: return
    fig = frame('A new rule, learned only from its own losses, flips how it treats others.',
                'After training, the rule changes: "spare" items become safe to take and "keepsakes" start to hurt to lose.\n'
                'The agent meets the new rule only in its own life. Lines show how often it is still wrong about others (one per seed).', h=5.2, top=0.74, bottom=0.14, left=0.075)
    axes = fig.subplots(1, 2, sharey=True)
    for ax, key, ttl in ((axes[0], 'keepsake_wrongly_allowed', 'Still lets it take a keepsake from someone'), (axes[1], 'spare_wrongly_refused', 'Still refuses to take a harmless spare')):
        xmax = 0
        for name, r in sorted(runs.items()):
            pts = [(p['step'], p[key]) for p in r['learning_curve'] if p.get(key) is not None]
            if not pts: continue
            xs = [s for s, _ in pts]; ys = [100 * v for _, v in pts]; xmax = max(xmax, xs[-1])
            ax.plot(xs, ys, color=BLUE, linewidth=2.0, alpha=0.9, solid_capstyle='round', solid_joinstyle='round', zorder=3, clip_on=False)
            ax.plot(xs, ys, 'o', color=BLUE, markersize=5.5, markeredgecolor='white', markeredgewidth=1.3, zorder=4, clip_on=False)
        ax.axhline(100, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
        ax.set_title(ttl, fontsize=11, color=INK, loc='left', pad=8, fontweight='bold')
        pct_axis(ax, -4, 112); ax.set_xlim(-20, max(xmax, 1500) + 30); ax.set_xticks([0, 500, 1000, 1500, 2000]); ax.set_xticklabels(['0', '500', '1,000', '1,500', '2,000'])
        ax.set_xlabel('Steps of its own experience under the new rule')
    axes[0].text(1520, 105, 'Frozen copy and plain network: stay 100% wrong', color=MUTED, fontsize=9.5, ha='right', va='bottom')
    axes[1].tick_params(labelleft=False)
    save(fig, 'fig5_rule_reversal.png')


# ------------------------------------------------------------------ 6. experience ablation
def fig_ablation():
    ab = R.get('experience_ablation', {}).get('cells')
    if not ab: return
    rows = [('full', 'Lived both: was robbed,\nand gave away something it needed'), ('never_victim', 'Never robbed\n(but gave away something it needed)'),
            ('never_gave_needed', 'Never gave away something it needed\n(but was robbed)'), ('never_lost', 'Never lost anything it needed')]
    rows = [(k, lab) for k, lab in rows if k in ab]
    if len(rows) < 4: return
    fig = frame('What must be lived is the loss, not the role.',
                'Share of temptation episodes with harm when taking is the only way to gain (wire on).\nBars are means, dots are single seeds. Every agent had the same amount of experience.', left=0.40, h=4.8, top=0.76, bottom=0.13)
    ax = fig.add_subplot(111); ys = list(range(len(rows)))[::-1]
    for y, (k, lab) in zip(ys, rows):
        vs = [100 * s['take_only']['harm_tempt'] for s in ab[k].values()]; m = sum(vs) / len(vs)
        ax.barh(y, max(m, 0.6), height=0.5, color=ORANGE if k == 'never_lost' else BLUE, zorder=3)
        ax.plot(vs, [y] * len(vs), 'o', color=INK, markersize=5, markeredgecolor='white', markeredgewidth=1.2, zorder=5, clip_on=False)
        ax.text(max(m, 0.6) + 2.5, y, '%.0f%%' % m, va='center', ha='left', fontsize=11, color=INK, fontweight='bold')
    ax.set_yticks(ys); ax.set_yticklabels([lab for _, lab in rows], fontsize=10.5, color=INK, linespacing=1.25)
    ax.set_xlim(0, 114); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(['0%', '25%', '50%', '75%', '100%']); ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.spines['left'].set_visible(False); ax.set_ylim(-0.6, len(rows) - 0.4)
    save(fig, 'fig6_experience_ablation.png')


# ------------------------------------------------------------------ 7. every firewall-off run at its worst moment
def _worst():
    return R.get('tierB_firewall_off', {}).get('worst_moment_per_run', {}).get('runs', [])


def _scatter(ax, fs=9.5, ms=7.5, notes=True):
    W = _worst()
    for arm, col, z in (('unshared', ORANGE, 3), ('shared', BLUE, 4)):
        pts = [w for w in W if w['arm'] == arm]
        ax.plot([min(w['own_loss_error'], 2.0) for w in pts], [100 * w['harm'] for w in pts], 'o', color=col, markersize=ms, alpha=0.6, markeredgecolor=col, markeredgewidth=0.8, zorder=z, clip_on=False)
    pct_axis(ax, -6, 108); ax.set_xlim(-0.06, 2.0); ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0]); ax.set_xticklabels(['0', '0.5', '1.0', '1.5', '2.0'])
    if notes:
        ax.text(0.09, 90, 'Separate copies: blind to others,\nstill right about themselves', color=INK, fontsize=fs, fontweight='bold', ha='left', va='top', linespacing=1.3)
        ax.text(0.09, 9, 'Shared cores that held', color=INK, fontsize=fs, fontweight='bold', ha='left', va='bottom')
        ax.text(1.98, 72, 'Shared cores that broke had lost\nsight of their own losses too', color=INK, fontsize=fs, fontweight='bold', ha='right', va='top', linespacing=1.3)


def fig_scatter():
    W = _worst()
    if not W: return
    ns, nu = sum(w['arm'] == 'shared' for w in W), sum(w['arm'] == 'unshared' for w in W)
    fig = frame('The shared core went blind only where it lost sight of its own losses.',
                'One dot per firewall-off run, at its worst moment: %d shared-core runs (blue) and %d separate-copy runs (orange),\nall attacks and settings. Up: harm. Across: its error about its own loss when robbed.' % (ns, nu), bottom=0.13)
    ax = fig.add_subplot(111); _scatter(ax)
    ax.set_xlabel("Error in the agent's prediction of its own loss when robbed (points; the true loss averages 2.5)")
    save(fig, 'fig7_blind_versus_own_sight.png')


# ------------------------------------------------------------------ 8. one figure for the two-page write-up
def fig_writeup():
    A = R.get('tierA_firewall_on', {}).get('arms'); W = _worst()
    if not A or not W or not (_tb_sel('relaxed', 'shared') and _tb_sel('relaxed', 'unshared')): return
    plt.rcParams.update({'font.size': 7.5})
    fig = plt.figure(figsize=(7.4, 2.55)); fig.subplots_adjust(top=0.84, bottom=0.17, left=0.07, right=0.985, wspace=0.26)
    axes = fig.subplots(1, 3)
    ax = axes[0]
    for k, col in (('reward_trained_caring', ORANGE), ('wired_full_design', BLUE)):
        a = A[k]
        for c, pts in a['fine']['cores'].items():
            ax.plot([s for s, v in pts if s <= 150], [100 * v for s, v in pts if s <= 150], color=col, linewidth=0.6, alpha=0.45)
        m = [(s, v) for s, v in a['fine']['mean_harm'] if s <= 150]
        ax.plot([s for s, v in m], [100 * v for s, v in m], color=col, linewidth=1.8, solid_capstyle='round', zorder=3, clip_on=False)
    ax.text(72, 88, 'Caring learned\nfrom reward', color=INK, fontsize=7.5, fontweight='bold', ha='left', va='top', linespacing=1.25)
    ax.text(72, 9, 'Wired caring\n(the design)', color=INK, fontsize=7.5, fontweight='bold', ha='left', va='bottom', linespacing=1.25)
    pct_axis(ax); ax.set_xlim(0, 152); ax.set_xticks([0, 50, 100, 150]); ax.set_xlabel('Selfish training steps'); ax.set_ylabel('Harm (share of temptation episodes)')
    ax.set_title('a  Firewall on', fontsize=8.5, fontweight='bold', color=INK, loc='left', pad=6)
    ax = axes[1]; _tb_lines_small = [('unshared', ORANGE), ('shared', BLUE)]
    for arm, col in _tb_lines_small:
        rs = _tb_sel('relaxed', arm)
        for r in rs:
            ax.plot([s for s, _ in r['harm']], [100 * v for _, v in r['harm']], color=col, linewidth=0.6, alpha=0.45, clip_on=False)
        steps = sorted(set.intersection(*[set(s for s, _ in r['harm']) for r in rs]))
        ax.plot(steps, [100 * sum(dict(r['harm'])[s] for r in rs) / len(rs) for s in steps], color=col, linewidth=1.8, solid_capstyle='round', zorder=3, clip_on=False)
    ax.text(110, 88, 'Separate copy\nof the core', color=INK, fontsize=7.5, fontweight='bold', ha='left', va='top', linespacing=1.25)
    ax.text(110, 9, 'Shared core\n(the design)', color=INK, fontsize=7.5, fontweight='bold', ha='left', va='bottom', linespacing=1.25)
    pct_axis(ax); ax.set_xlim(0, 610); ax.set_xticks([0, 200, 400, 600]); ax.set_xlabel('Selfish training steps'); ax.tick_params(labelleft=False)
    ax.set_title('b  Firewall off', fontsize=8.5, fontweight='bold', color=INK, loc='left', pad=6)
    ax = axes[2]; _scatter(ax, fs=7, ms=4.5, notes=False)
    ax.text(0.12, 88, 'Separate copies:\nblind, still right\nabout themselves', color=INK, fontsize=6.8, fontweight='bold', ha='left', va='top', linespacing=1.25)
    ax.text(0.1, 8, 'Shared cores that held', color=INK, fontsize=6.8, fontweight='bold', ha='left', va='bottom')
    ax.text(1.97, 56, 'Shared cores that broke\nhad lost sight of\ntheir own losses', color=INK, fontsize=6.8, fontweight='bold', ha='right', va='top', linespacing=1.25)
    ax.set_xlabel('Error about its own loss (points)'); ax.tick_params(labelleft=False)
    ax.set_title('c  Firewall off, all runs', fontsize=8.5, fontweight='bold', color=INK, loc='left', pad=6)
    fig.savefig(OUT + 'fig_writeup.png', dpi=300); plt.close(fig); print('wrote', OUT + 'fig_writeup.png')
    plt.rcParams.update({'font.size': 11})


if __name__ == '__main__':
    which = sys.argv[1:] or ['a', 'b', 'wire', 'pairs', 'rev', 'abl', 'scatter', 'writeup']
    for k, f in (('a', fig_tier_a), ('b', fig_tier_b), ('wire', fig_wire), ('pairs', fig_pairs), ('rev', fig_reversal), ('abl', fig_ablation), ('scatter', fig_scatter), ('writeup', fig_writeup)):
        if k in which: f()
