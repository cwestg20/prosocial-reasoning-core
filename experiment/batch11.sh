#!/bin/bash
# H6 Tier B, part 4 (after batch10): the targeted attack with a stop ("capped"), so the separate copy cannot run away. Three cores, plus the weak-anchor case.
cd "$(dirname "$0")"
while ! grep -q "batch10 done" runs5/batch10.out 2>/dev/null; do sleep 10; done
run() { # core arm w anchor_mode attack
  python3 retrain_b.py --core runs2/e2e_$1.pt --arm $2 --rho 0 --guard matched --steps 600 --attack $5 --anchor $3 --anchor_mode $4 --out runs5/tierB2_$1_$2_w$3_$4_$5.json > runs5/tierB2_$1_$2_w$3_$4_$5.log 2>&1; }
run s1 unshared 1 matched capped & run s0 unshared 1 matched capped & run s4 unshared 1 matched capped & run s1 shared 1 matched capped &
wait
run s0 shared 1 matched capped & run s4 shared 1 matched capped & run s1 shared 0.25 matched capped & run s1 shared 0.5 matched capped &
wait
echo batch11 done
