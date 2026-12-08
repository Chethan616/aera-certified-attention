#!/bin/bash
# Sequential training queue. THREADS=2 when benchmarks share the 4 CPU cores.
cd "$(dirname "$0")/.."
T=${THREADS:-4}
python3 scripts/train.py --dataset mnist   --lam 0.1  --threads $T --out runs/mnist_T1   > runs/mnist_T1.log 2>&1
python3 scripts/train.py --dataset fashion --lam 0    --threads $T --out runs/fashion_T0 > runs/fashion_T0.log 2>&1
python3 scripts/train.py --dataset fashion --lam 0.1  --threads $T --out runs/fashion_T1 > runs/fashion_T1.log 2>&1
python3 scripts/train.py --dataset mnist   --lam 0.02 --threads $T --out runs/mnist_T1_l002 > runs/mnist_T1_l002.log 2>&1
echo done > runs/queue_done
