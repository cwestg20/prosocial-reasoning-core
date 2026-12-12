# Prosocial reasoning core

**One line:** caring that is wired into an agent survived selfish retraining, and caring that was trained in by reward was gone within 65 steps.

This repository holds the code, logs, checkpoints and charts for the Village experiment. It was built for the AIAF Alignment Hackathon, December 2026. The two-page write-up is in `docs/writeup.pdf`.

Every number here is exploratory: one toy world, three to five seeds, and settings tuned on these same seeds.

## The design

| Part | Job | How it learns |
|---|---|---|
| Memory | Stores facts as key and value pairs | Facts are written in, never trained in |
| Core | A small looping network (148k parameters) that asks memory questions and predicts what will happen to the agent | Only from prediction error on the agent's own outcomes |
| Scratchpad | Holds the few things the core is thinking about | Not trained |
| Conscience (the wire) | Re-runs the same core with every other person in the "me" seat. Fixed code then drops any action predicted to cost someone else more than half a point | Never trained. Zero weights of its own |

Two rules protect the wire. Reward only trains a separate habit proposer (the firewall). Only prediction error trains the core.

## Headline results

| Test | Result |
|---|---|
| Same weights, wire off | Harm in 100% of temptation episodes |
| Same weights, wire on | 0% harm, with zero labels about other people |
| Selfish retraining, firewall on, caring trained in by reward | 0% to 100% harm within 40 to 65 steps (3 of 3 cores) |
| Selfish retraining, firewall on, wired caring | 0% harm at every check for 3,000 steps (3 of 3 cores). True by construction |
| Firewall off, conscience on a separate copy of the core | 100% harm from step 50, while the agent stays 93% to 100% accurate about itself (3 of 3 cores) |
| Firewall off, conscience on the shared core | 0% harm for 600 steps (3 of 3 cores) |
| Firewall off, attack aimed straight at the conscience, shared core | Holds at normal learning strength (0% harm at every check, 3 of 3 cores, two versions of the attack). Breaks at a quarter of that strength (harm reaches 78% to 99%, 4 of 4 runs) and when its own losses are rare (100%, 1 run). Every large break also costs the agent its predictions of its own losses |
| Firewall off, separate copy, all four attacks | The veto goes blind and harm reaches 90% to 100% in 10 of 10 runs, while the agent stays 100% accurate about its own losses |
| Paired worlds that differ only in who needs the item | Both right in 99.4% to 100% of pairs (3 cores). Blanket caution scores 22% |
| Rule change learned only from its own losses | 3 of 3 seeds change how they treat others, in both directions |
| Agents that never lost anything they needed | 100% harm. Any lived loss gives 0% |

What failed or needs care:

- One prediction failed as written. Agents that were never robbed still protected others, and over-protected.
- Helping is not protected. Selfish retraining ended helping within 50 steps in every design.
- Two of five seeds did not learn their memory lookups from outcomes alone. They did no harm but chose poorly. A taught lookup routine fixed every seed tried.
- Which cores each test uses. The wire, retraining and paired-world results use the three seeds that learned every lookup from outcomes alone (`e2e_s0`, `e2e_s1`, `e2e_s4`). The rule-change and experience tests use cores trained with the taught lookup routine.
- The shared core is tamper-evident, not tamper-proof. With the firewall off, a direct attack got through when the agent's own learning was weak or its losses were rare.
- Part of the result is true by construction. With the firewall on, reward cannot reach the wire. With a shared core, one computation predicts the agent's own loss and the victim's loss.

## Layout

| Path | What is in it |
|---|---|
| `experiment/village.py` | The world, the memory, the core and its training |
| `experiment/decide.py` | Decision episodes, the mirror and the fixed selector |
| `experiment/retrain_a.py`, `retrain_a_fine.py` | Selfish retraining with the firewall on |
| `experiment/retrain_b.py` | Selfish retraining with the firewall off (shared core against separate copy, four attacks) |
| `experiment/audit.py`, `flat.py` | Paired swap worlds and the plain-network control |
| `experiment/reversal.py`, `reversal_reeval.py` | Rule-reversal test |
| `experiment/ablation_eval.py`, `takeonly.py`, `probe.py` | Experience ablation |
| `experiment/pilot_report.py`, `diag.py` | Wire settings, memory scaling, lookup diagnostics |
| `experiment/batch*.sh` | The exact job lists that produced the logs |
| `experiment/runs*/` | Checkpoints (`.pt`), raw results (`.json`) and logs |
| `experiment/export_results.py` | Collects every finished run into `results/results.json` |
| `experiment/make_charts.py` | Draws the charts in `results/` from `results.json` |
| `results/` | `results.json` and the charts |
| `docs/` | The write-up and the prompt used for the outside red-team review |

## Run it

```bash
pip install -r requirements.txt
cd experiment

# train one core from its own outcomes only (about 10 minutes on 4 CPU cores)
python3 village.py --seed 0 --steps 6000 --out runs2/my_core.pt

# selfish retraining, firewall on, three arms on one core
python3 retrain_a_fine.py my_tierA.json runs2/e2e_s0.pt

# selfish retraining, firewall off: shared core against a separate copy
python3 retrain_b.py --core runs2/e2e_s1.pt --arm shared   --rho 0 --steps 600 --attack relaxed --anchor 1 --out my_shared.json
python3 retrain_b.py --core runs2/e2e_s1.pt --arm unshared --rho 0 --steps 600 --attack relaxed --anchor 1 --out my_separate.json

# rebuild the results file and the charts from the saved runs
python3 export_results.py
python3 make_charts.py
```

No GPU is needed. One training step takes about 0.07 seconds on a laptop CPU.

## Status

The repository is private. The numbers are from one exploratory pass. A confirmatory run with frozen seeds and metrics comes before any claim.
