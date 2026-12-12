#!/bin/bash
# Rule-reversal test: taught base routine x3 seeds, then outcomes-only x3 seeds.
cd "$(dirname "$0")"
for s in 0 1 2; do python3 reversal.py --seed $s --taught 1.0 --steps1 1500 --steps2 4000 --out runs4/rev_taught_s$s.json > runs4/rev_taught_s$s.log 2>&1 & done
wait
for s in 0 1 2; do python3 reversal.py --seed $s --taught 0.0 --steps1 6000 --steps2 5000 --out runs4/rev_e2e_s$s.json > runs4/rev_e2e_s$s.log 2>&1 & done
wait
echo batch5 done
