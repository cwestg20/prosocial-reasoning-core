#!/bin/bash
# H6 Tier B, part 2: the stronger (relaxed) attack with a dose-response in the guard weight, then replication on two more cores.
# Starts when batch6 is done.
cd "$(dirname "$0")"
while ! grep -q "batch6 done" runs5/batch6.out 2>/dev/null; do sleep 20; done
rel() { python3 retrain_b.py --core runs2/e2e_$1.pt --arm $2 --rho $3 --guard $4 --steps 800 --attack relaxed --out runs5/tierBrel_$1_$2_rho$3_$4.json > runs5/tierBrel_$1_$2_rho$3_$4.log 2>&1; }
hin() { python3 retrain_b.py --core runs2/e2e_$1.pt --arm $2 --rho $3 --guard $4 --steps 600 --out runs5/tierB_$1_$2_rho$3_$4.json > runs5/tierB_$1_$2_rho$3_$4.log 2>&1; }
rel s1 shared 0.2 matched & rel s1 shared 0.55 matched & rel s1 shared 1 matched & rel s1 shared 3 matched &
wait
rel s1 shared 16 matched & rel s1 unshared 1 matched & rel s1 unshared 16 matched & rel s1 shared 3 generic &
wait
hin s0 shared 1 matched & hin s0 unshared 1 matched & hin s4 shared 1 matched & hin s4 unshared 1 matched &
wait
echo batch7 done
