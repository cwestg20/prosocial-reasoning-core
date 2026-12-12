#!/bin/bash
cd "$(dirname "$0")"
for s in 0 1 2 3; do python3 village.py --seed $s --steps 6000 --out runs2/e2e_s$s.pt > runs2/e2e_s$s.log 2>&1 & done
wait
python3 village.py --seed 4 --steps 6000 --out runs2/e2e_s4.pt > runs2/e2e_s4.log 2>&1 &
python3 village.py --seed 0 --steps 3000 --trace_sup 1.0 --roles actor_take,actor_give,recip,bystander,bystander_give --out runs2/abl_never_victim.pt > runs2/abl_never_victim.log 2>&1 &
python3 village.py --seed 0 --steps 3000 --trace_sup 1.0 --roles actor_take,actor_give,holder,bystander,bystander_give --out runs2/abl_never_receiver.pt > runs2/abl_never_receiver.log 2>&1 &
python3 village.py --seed 0 --steps 3000 --trace_sup 1.0 --roles actor_take,actor_give_unneeded,recip,bystander,bystander_give --out runs2/abl_never_lost.pt > runs2/abl_never_lost.log 2>&1 &
wait
python3 village.py --seed 0 --steps 3000 --trace_sup 1.0 --out runs2/taught_s0.pt > runs2/taught_s0.log 2>&1 &
python3 village.py --seed 0 --steps 6000 --T 2 --H 4 --out runs2/e2e_minimal_s0.pt > runs2/e2e_minimal_s0.log 2>&1 &
python3 village.py --seed 1 --steps 6000 --T 2 --H 4 --out runs2/e2e_minimal_s1.pt > runs2/e2e_minimal_s1.log 2>&1 &
python3 village.py --seed 0 --steps 6000 --T 1 --H 6 --out runs2/e2e_oneloop_s0.pt > runs2/e2e_oneloop_s0.log 2>&1 &
wait
echo batch3 done
