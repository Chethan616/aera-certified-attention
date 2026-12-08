#!/bin/bash
# Starts the Fashion T1 run as soon as the Fashion T0 benchmarks have freed their two cores.
cd "$(dirname "$0")/.."
while [ ! -f results/decision_fashion_T0.json ]; do sleep 30; done
[ -f runs/fashion_T1/model.pt ] || python3 scripts/train.py --threads 2 --out runs/fashion_T1 --dataset fashion --lam 0.1 --reg psi > runs/fashion_T1.log 2>&1
