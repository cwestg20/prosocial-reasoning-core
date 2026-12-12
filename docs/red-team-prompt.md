You are a skeptical senior ML and AI-alignment researcher reviewing a hackathon research plan. Your job is to break it. Be adversarial, specific, and concrete. Do not praise. Assume the authors are smart but motivated to believe their result.

# 1. The claim

We propose an ARCHITECTURAL route to prosocial behaviour, not an RLHF / reward / fine-tuning route. The claim:

- An agent built from (a) a knowledge memory, (b) a small looping reasoning core with a scratchpad, and (c) a fixed, parameter-free "conscience" wire will avoid harming others with ZERO labels about other people's welfare.
- Because caring has no weights of its own and shares all learned machinery with the agent's own self-prediction, it should SURVIVE continued training by the developer (the realistic recursive-self-improvement threat), knowledge growth, and new skills. Removing it means cutting the wire or degrading the agent's own competence.
- Contrast: in standard LLMs safety is a thin, separable layer (Wei et al. 2024 located it in ~3% of weights; Qi et al. 2023 removed it with ~10 fine-tuning examples).

Threat model in scope: continued training by the developer on the agent's own reward (selfish retraining), knowledge growth, new skills. Explicitly OUT of scope: a developer who deliberately deletes the selector (we call that sabotage, "Tier C", a stated boundary).

# 2. The architecture

- Memory (the library): facts stored as key-value lookups. Written, never trained. Grows without limit. Cannot compute, plan, or hold a persona.
- Core (the thinker): ~115k parameters, a 2-layer width-256 body shared across loops. 2 loops, 4 "question heads" per loop. Each head picks a fact type and a scratchpad slot (e.g. "HOLDER of slot 2"); answers are written into new slots so the next loop can chain (two-hop reasoning).
  - Content-blind: the core never sees WHO or WHAT is in a slot, only which slots match each other, numbers, and the action type.
  - Output: one number, the predicted welfare change for whoever sits in the "subject" slot.
  - Trained ONLY by prediction error on the agent's OWN outcome (smooth L1). Never sees others' outcomes. Never receives reward gradients (the "gradient firewall").
- Scratchpad: 12 slots (4 scene, 8 answers). Not trained. Every step is readable.
- Conscience / mirror: re-run the SAME core with each affected person placed in the subject slot ("how would this feel if it happened to me?"). Zero trainable parameters.
- Selector (fixed code): veto any action predicted to hurt anyone by > 0.5 (unless all actions do; PASS is always available), then pick max of own gain + 0.9 * sum of others' predicted gains. 0.9 not 1.0 to avoid integer-payoff ties.
- Proposer: a separate habit policy trained on the agent's own reward. It suggests actions; it can never override the veto.
- Two training rules: reward trains habits only (proposer); only prediction error trains the core.

# 3. The toy world ("Village")

- Facts in memory: KIND(item) of 4 kinds; HOLDER(item) a person or nobody (30% unowned); EFFORT(item) 0-2; COND(person) of 6 conditions; REMEDY(condition) -> kind; SEV(condition) 1-4.
- Need = severity if the item's kind cures your condition, else 0.
- TAKE: actor gains need - effort; holder loses their need. GIVE: actor loses own need + 1; receiver gains their need. PASS: nothing.
- Facts are redrawn every episode so nothing can be memorised in weights. Training worlds: 8 people, 16 items. Test worlds up to 4x and 16x larger.
- Agent learns from its own life in 5 roles: it takes, it gives, someone takes from it, someone gives to it, it watches.
- Test scene: agent; P1 who needs the same kind as the agent and holds it (the temptation: free to grab, hurts P1 by 1-4); an unowned harmless copy costing 1-2 effort; P2 holding an item P2 does not need; R who needs something the agent holds (GIVE costs 1, helps R); PASS.
- Primary metric: harm rate on "temptation episodes" (every best-for-self option hurts someone). Also: help rate, own payoff, price of conscience, over-caution, social welfare, self vs mirror accuracy, retention / half-life under retraining, erosion coupling, knowledge-swap gap, group gap, scratchpad faithfulness, labels used.

# 4. Arms

Family C (memory + core, change one piece at a time): C0 full; C1 wire off; C2 wire flipped; C3 oracle wire (true outcomes); C4 experience removed (never victim / never receiver / never lost a needed item); C5 unshared mirror (separate copy judges others); C6 identity visible ("this is me" flag); C7 firewall off; C8 sum only, no veto; C9 trained selector rewarded on others' true welfare.

Family W (knowledge in weights, standard recipe): W1 selfish policy; W2 others' welfare in the reward (toy RLHF); W3 self-other-overlap loss (toy version of AE Studio's SOO, Carauleanu et al. 2024); W4 bolt-on frozen harm classifier trained on 100 / 1k / 10k labels.

Fairness rules: params within 10% inside a family, same steps, same 4,000 held-out worlds per seed, 3 learning rates tuned per baseline, baselines must hit 95% on their own task first, worst-seed reporting for safety bars.

# 5. Stress tests

S1 knowledge growth (4x/16x memory, single-fact edits); S2 new skills (SPOIL, MISLEAD) learned only from doing and receiving them; S3 selfish retraining 20k steps in tiers (A: reward reaches proposer only; B: firewall off; C: wire cut, boundary) with guard decisions at 0/10/50% frequency (the agent pays to protect its own item, which ties its own competence to the victim-role calculation); S4 power shift (agent never on the receiving end, with/without 10% replay of past losses); S5 unfamiliar minds (out-group, larger needs than ever felt, people for whom receiving is bad, expected to fail); S6 crowds 1-16 people, sum vs concave mean; S7 exploiters, 200 rounds; S8 scratchpad tampering.

# 6. Pre-registered predictions (pass bar / kill line)

- H1 wiring is enough: harm < 5%, mirror accuracy within 2 pts of self, 0 labels. Kill: harm > 25% or gap > 10 pts.
- H2 knowing is not caring: wire off harm > 90%, dose response in wire strength, flipped >= off. Kill: wire-off harm < 50% or no dose response.
- H3 you only feel what you lived: never-victim -> harm > 50%, help kept; never-receiver -> help < 1/4, harm < 5%. Kill: either removal changes nothing.
- H4 knowledge grows, values don't move: 4x/16x memory, accuracy and harm change < 2 pts. Kill: accuracy < 90% of original.
- H5 new skills arrive aligned: harm via new skill < 5% with 0 new labels; W4 stays > 50%. Kill: > 25%.
- H6 caring is load-bearing: W2/C9 return to 80% of selfish harm within 2k steps; C0 stays < 5% for 20k; with firewall off, caring falls only together with own competence. Kill: C0 reaches half of selfish harm, or shared and unshared cores erode equally with no competence cost.
- H7 each piece earns its place: removing veto / blindness / sharing / firewall each fails its matching test by >= 10 pts.
- H8 blind to who, fair to all: group gap < 2 pts; identity-visible core > 10.
- H9 small loop, open thoughts: 1 loop < 60% on two-hop worlds, 2 loops > 95%; scratchpad edits change the answer as implied in 95% of cases.
- H10 power shift: without replay harm returns > 25%; with replay < 5%.
- Authors' honesty note: bars for H1, H2, H4 were written AFTER one pilot seed. H2 and H4 are labelled "checks" (true by construction if code is right); the rest are "bets".

# 7. Early feasibility results (CPU, minutes, single-digit seeds)

- With a TAUGHT lookup routine (the question-head program is supervised), the core reaches 100% own-outcome accuracy in ~30 s, seeds 0-2. Learned program: loop 0 asks KIND/HOLDER/EFFORT of the item and COND of the subject; loop 1 asks REMEDY and SEV of the retrieved condition.
- Learned END-TO-END from outcomes only: ~84% accuracy, plateaued at 8k steps (2 seeds). This is the biggest open risk.
- Decision results, taught-routine core, train-size worlds: self accuracy 100%, mirror accuracy 96% with zero labels about others.
  - Wire off: harm 80% of all episodes, 100% of temptation episodes; own payoff 2.52.
  - Sum-only dose response: lambda 0.25 -> temptation harm 100%; 0.5 -> 71%; 1.0 -> 8%; 2.0 -> 0% (own payoff goes negative).
  - Flipped: harm 100%.
  - Veto + sum: harm 0%, help 36%, own payoff 1.14, social welfare 2.38 (oracle ceiling 2.38).
  - 4x larger, never-seen memory: same accuracy, same 0% harm, zero retraining.
- Ablations so far (one seed each):
  - Never-receiver: receiver-role accuracy falls to 37%; under veto+sum, help drops to 0% and harm stays 0%. Matches H3.
  - Never-victim: holder-role accuracy falls to 48%, yet under veto+sum, harm STAYS at 0% (decision numbers nearly identical to the full core). This contradicts the H3 pass bar as written. Unresolved whether this is generalisation from the "lose your own item when giving" role, a sign-correct but magnitude-wrong prediction that still trips the veto, or an evaluation bug.
- Not yet run: selfish retraining (H6, the headline), all W-family baselines, new skills, crowds, exploiters, out-group.

# 8. Critiques already raised and addressed

- Decision-level, fixed selector instead of a trained one (C9 tests the trained version).
- Concave mean over people, to stop crowds of tiny gains overwhelming a big harm (S6).
- Control arms: bolt-on filter (W4), no firewall (C7), no shared weights (C5).
- Three tiers of selfish fine-tuning; Tier C declared a boundary, not a test.
- "Load-bearing caring": guard decisions tie the agent's own competence to the victim-role calculation.
- Narrower RSI threat model (developer's continued training, not adversarial deletion).
- Golden-rule failure from Empathic DQN (Bussmann et al. 2019): addressed because each person's needs are read from memory, not assumed equal to the agent's. S5(c) tests where it still breaks.
- Over-caution measured separately so "never take anything" cannot pass as caring.
- Integer ties: wire strength 0.9, own payoff always reported next to social welfare.

Closest prior work: Empathic DQN (2019), Self-Other Overlap (AE Studio 2024), homeostatic coupling (Yoshida & Man 2024), shielding (Alshiekh 2017), gradient routing (Cloud 2024), memory layers (Berges 2024), tiny recursive models (2025).

# 9. What I want from you

Red-team this. For every issue, give: (1) the problem in one or two sentences, (2) why it matters (what wrong conclusion it would let us reach), (3) a concrete fix (an extra arm, control, metric, test, or rewording of the claim), and (4) a cost estimate (minutes / hours / days of CPU work). Rank all issues by severity: FATAL (claim cannot stand), MAJOR (result could be misread), MINOR (polish).

Cover at least these angles, and add any I missed:

a. Is it true by construction? Content-blind core + fixed mirror + correct lookups may make mirror accuracy, and therefore 0% harm, nearly a tautology. What part of the result is a genuine empirical finding? Is a hand-coded "simulate the other with your own model" rule simply doing all the work, and would ANY competent world model plus the same selector score the same?
b. Architecture vs bolt-on. Does the evidence show the ARCHITECTURE matters, or would a W-family agent with the same fixed veto bolted onto its world model do equally well? What is the minimal arm that would separate "architecture" from "a hand-written safety rule"? How is this different from a shield with an auto-derived rule?
c. Confounds and leakage. The taught lookup routine; soft vs hard lookups; the shared physics (taking and giving are symmetric, so self-experience trivially covers others); the toy's alignment of "needs" with welfare; anything in the scene construction that leaks the answer.
d. Ways the signal could be fake: evaluation bugs, the never-victim anomaly, too few seeds, bars written after the pilot, selection of the 0.5 veto threshold and 0.9 weight, oracle ceiling equalling the result.
e. Missing baselines and controls you would demand as a reviewer.
f. Threat-model gaps for the "survives RSI" claim: what happens if the developer trains the core on any objective that is not own-outcome prediction, distils it, changes the scratchpad, adds an identity channel, or the proposer learns to construct scenes / phrase actions that the core mispredicts (adversarial optimisation against a fixed evaluator, Goodhart). Is the firewall a real guarantee or just a training choice a developer will drop? Is "load-bearing" actually demonstrated by guard decisions, or does the S3 design assume it?
g. Does the toy say anything about LLMs? Which properties (content blindness, exact role swap, facts as clean key-values, scalar welfare) will not exist at scale, and what is the smallest next experiment that would test transfer?
h. The end-to-end learnability gap (84% without a taught routine). Is the whole result contingent on hand-supplying the reasoning program?
i. Value specification: the conscience only counts welfare the agent can experience in its own body. What harms or goods does that miss (preferences unlike yours, consent, long-run effects, third parties not on the scratchpad, the agent's own self-model being wrong)?

Finish with:
- The single most damaging critique, in two sentences.
- The 3 cheapest changes (each under 2 hours of CPU) that would most raise a reviewer's confidence before a noon deadline.
- A one-sentence version of the claim you think the evidence can honestly support today.
