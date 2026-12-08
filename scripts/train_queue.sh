#!/bin/bash
# Sequential training queue. THREADS=2 when benchmarks share the 4 CPU cores.
cd "$(dirname "$0")/.."
T=${THREADS:-4}
run() { [ -f runs/$1/model.pt ] || python3 scripts/train.py --threads $T --out runs/$1 "${@:2}" > runs/$1.log 2>&1; }
run mnist_T0   --dataset mnist   --lam 0
run mnist_T1   --dataset mnist   --lam 0.1 --reg psi
run mnist_T2   --dataset mnist   --lam 1   --reg coherence
run fashion_T0 --dataset fashion --lam 0
run fashion_T2 --dataset fashion --lam 1   --reg coherence
run fashion_T1 --dataset fashion --lam 0.1 --reg psi
echo done > runs/queue_done
