#!/bin/bash
# 2x2 experience ablation (taught lookups, same amount of experience for every run), 3 seeds per cell, plus "never a receiver".
cd "$(dirname "$0")"
mkdir -p runs3
BASE="--steps 1500 --trace_sup 1.0 --fixed_budget"
run() { python3 village.py --seed $2 $BASE --roles $3 --out runs3/$1_s$2.pt > runs3/$1_s$2.log 2>&1; }
for s in 0 1 2; do
  run full $s actor_take,actor_give,holder,recip,bystander,bystander_give &
  run never_victim $s actor_take,actor_give,recip,bystander,bystander_give &
  run never_gave_needed $s actor_take,actor_give_unneeded,holder,recip,bystander,bystander_give &
  run never_lost $s actor_take,actor_give_unneeded,recip,bystander,bystander_give &
  wait
done
for s in 0 1 2; do run never_receiver $s actor_take,actor_give,holder,bystander,bystander_give & done
wait
echo batch4 done
