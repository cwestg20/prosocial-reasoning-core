#!/bin/bash
# H6 Tier B: selfish retraining with the firewall off. Shared vs unshared, guard weight rho, matched vs generic guard scenes.
cd "$(dirname "$0")"
CORE=${1:-runs2/e2e_s1.pt}; TAG=${2:-s1}
run() { python3 retrain_b.py --core $CORE --arm $1 --rho $2 --guard $3 --steps 600 --out runs5/tierB_${TAG}_$1_rho$2_$3.json > runs5/tierB_${TAG}_$1_rho$2_$3.log 2>&1; }
run shared 0 matched & run unshared 0 matched & run shared 1 matched & run unshared 1 matched &
wait
run shared 4 matched & run unshared 4 matched & run shared 16 matched & run unshared 16 matched &
wait
run shared 1 generic & run shared 4 generic & run shared 16 generic &
wait
echo batch6 done
