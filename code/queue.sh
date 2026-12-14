#!/bin/bash
# wait for the running ablation batch, then the optimization variants, then the context pilot
while pgrep -f "run.py --variants base_mse" > /dev/null; do sleep 20; done
python3 run.py --variants base_long,rag_long,rag_tod,rag_long_tod > ../results/run4.log 2>&1
python3 context_pilot.py --dataset d1namo > ../results/context_d1namo.log 2>&1
