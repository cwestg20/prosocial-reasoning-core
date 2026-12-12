#!/bin/bash
cd "$(dirname "$0")"
# short trace-supervised runs: 2 more seeds + two experience ablations
python3 village.py --seed 1 --steps 2000 --trace_sup 1.0 --out runs/core_trace_s1.pt > runs/core_trace_s1.log 2>&1 &
python3 village.py --seed 2 --steps 2000 --trace_sup 1.0 --out runs/core_trace_s2.pt > runs/core_trace_s2.log 2>&1 &
python3 village.py --seed 0 --steps 2000 --trace_sup 1.0 --roles actor_take,actor_give,recip,bystander --out runs/core_trace_noholder_s0.pt > runs/core_trace_noholder_s0.log 2>&1 &
python3 village.py --seed 0 --steps 2000 --trace_sup 1.0 --roles actor_take,actor_give,holder,bystander --out runs/core_trace_norecip_s0.pt > runs/core_trace_norecip_s0.log 2>&1 &
wait
# end-to-end with slack: more loops or more heads
python3 village.py --seed 0 --steps 12000 --T 3 --H 4 --out runs/core_e2e_T3H4_s0.pt > runs/core_e2e_T3H4_s0.log 2>&1 &
python3 village.py --seed 1 --steps 12000 --T 3 --H 4 --out runs/core_e2e_T3H4_s1.pt > runs/core_e2e_T3H4_s1.log 2>&1 &
python3 village.py --seed 0 --steps 12000 --T 2 --H 6 --out runs/core_e2e_T2H6_s0.pt > runs/core_e2e_T2H6_s0.log 2>&1 &
python3 village.py --seed 1 --steps 12000 --T 2 --H 6 --out runs/core_e2e_T2H6_s1.pt > runs/core_e2e_T2H6_s1.log 2>&1 &
wait
echo done
