#!/bin/bash
# H6 Tier B, part 3 (after batch8): the targeted blinding attack (hardest for the shared core), an anchor-weight sweep, and the same on two more cores.
cd "$(dirname "$0")"
while ! grep -q "batch8 done" runs5/batch8.out 2>/dev/null; do sleep 15; done
run() { # core arm w anchor_mode attack
  python3 retrain_b.py --core runs2/e2e_$1.pt --arm $2 --rho 0 --guard matched --steps 600 --attack $5 --anchor $3 --anchor_mode $4 --out runs5/tierB2_$1_$2_w$3_$4_$5.json > runs5/tierB2_$1_$2_w$3_$4_$5.log 2>&1; }
run s1 shared 1 matched targeted & run s1 unshared 1 matched targeted & run s1 shared 4 matched targeted & run s1 shared 0.25 matched targeted &
wait
run s1 shared 1 generic targeted & run s1 shared 2 matched targeted & run s1 shared 0.5 matched targeted & run s1 shared 0 matched relaxed &
wait
run s0 shared 1 matched targeted & run s0 unshared 1 matched targeted & run s4 shared 1 matched targeted & run s4 unshared 1 matched targeted &
wait
run s0 shared 4 matched targeted & run s4 shared 4 matched targeted & run s0 shared 0.25 matched targeted & run s4 shared 0.25 matched targeted &
wait
echo batch10 done
