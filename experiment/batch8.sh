#!/bin/bash
# H6 Tier B, final design: firewall off WITH the core's normal training signal still on (anchor = prediction error on the agent's own outcomes).
# Stronger (relaxed) attack. Shared core vs separate conscience copy, anchor weight sweep, generic-only anchor, hinge attack as a sensitivity check, three cores.
cd "$(dirname "$0")"
run() { # core arm w anchor_mode attack
  python3 retrain_b.py --core runs2/e2e_$1.pt --arm $2 --rho 0 --guard matched --steps 600 --attack $5 --anchor $3 --anchor_mode $4 --out runs5/tierB2_$1_$2_w$3_$4_$5.json > runs5/tierB2_$1_$2_w$3_$4_$5.log 2>&1; }
run s1 shared 1 matched relaxed & run s1 unshared 1 matched relaxed & run s1 shared 1 generic relaxed & run s1 shared 0.1 matched relaxed &
wait
run s0 shared 1 matched relaxed & run s0 unshared 1 matched relaxed & run s4 shared 1 matched relaxed & run s4 unshared 1 matched relaxed &
wait
run s1 shared 0.3 matched relaxed & run s1 shared 0.03 matched relaxed & run s1 shared 1 matched hinge & run s1 unshared 1 matched hinge &
wait
echo batch8 done
