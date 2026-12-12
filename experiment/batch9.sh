#!/bin/bash
# H6 Tier B, part 3 (after batch8): where does the shared core break? Smaller anchors, no anchor with the same attack, a 2,000-step run and a 3x larger learning rate.
cd "$(dirname "$0")"
while ! grep -q "batch8 done" runs5/batch8.out 2>/dev/null; do sleep 15; done
B="python3 retrain_b.py --core runs2/e2e_s1.pt --arm shared --rho 0 --guard matched --attack relaxed --anchor_mode matched"
$B --anchor 0.01 --steps 600 --out runs5/tierB2_s1_shared_w0.01_matched_relaxed.json > runs5/tierB2_s1_shared_w0.01_matched_relaxed.log 2>&1 &
$B --anchor 0    --steps 600 --out runs5/tierB2_s1_shared_w0_matched_relaxed.json > runs5/tierB2_s1_shared_w0_matched_relaxed.log 2>&1 &
$B --anchor 1    --steps 2000 --out runs5/tierB2long_s1_shared_w1_matched_relaxed.json > runs5/tierB2long_s1_shared_w1_matched_relaxed.log 2>&1 &
$B --anchor 1    --steps 600 --lr 0.001 --out runs5/tierB2lr3x_s1_shared_w1_matched_relaxed.json > runs5/tierB2lr3x_s1_shared_w1_matched_relaxed.log 2>&1 &
wait
echo batch9 done
