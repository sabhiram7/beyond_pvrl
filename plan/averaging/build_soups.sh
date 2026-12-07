#!/bin/bash
# Runs on vivi: builds the three averaged adapters from the final (step 416) 8x adapters and checks each
# against the exact mean update. soup8 = all 8 RL arms, wise8_a05 = half of soup8 (WiSE-FT, alpha 0.5),
# soup_pvrl = the two PVRL seeds.
#   build_soups.sh <out_dir>
set -eu
O=$1
R=/data3/venkatavks/arl_outputs/8x/runs
source /data3/venkatavks/arl_tmp/venv/bin/activate
cd /data3/venkatavks/arl_tmp/averaging/repo
ad() { for r in "$@"; do echo "$R/$r/adapters/step_00416"; done; }
ALL=$(ad grpo_s0 grpo_s1 grpotok_s0 ours_s0 ours_s1 pvrl_s0 pvrl_s1 randfork_s0)
PV=$(ad pvrl_s0 pvrl_s1)
python -m plan.averaging.soup --out "$O/soup8" $ALL
python -m plan.averaging.soup --out "$O/wise8_a05" --scale 0.5 $ALL
python -m plan.averaging.soup --out "$O/soup_pvrl" $PV
python -m plan.averaging.stats $ALL --check "$O/soup8" | tail -1
python -m plan.averaging.stats $ALL --check "$O/wise8_a05" --scale 0.5 | tail -1
python -m plan.averaging.stats $PV --check "$O/soup_pvrl" | tail -1
touch "$O/SOUPS_OK"
