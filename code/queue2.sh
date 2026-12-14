#!/bin/bash
while pgrep -f chronos_baseline.py > /dev/null; do sleep 20; done
python3 pretrain_backbone.py > ../results/pretrain.log 2>&1
python3 context_v2.py --dataset d1namo > ../results/context_v2_d1namo.log 2>&1
