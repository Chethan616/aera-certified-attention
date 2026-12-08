#!/bin/bash
# Second training lane (Fashion-MNIST), run alongside the MNIST lane / benchmarks on 4 cores.
cd "$(dirname "$0")/.."
T=${THREADS:-2}
run() { [ -f runs/$1/model.pt ] || python3 scripts/train.py --threads $T --out runs/$1 "${@:2}" > runs/$1.log 2>&1; }
run fashion_T0 --dataset fashion --lam 0
run fashion_T2 --dataset fashion --lam 1   --reg coherence
run fashion_T1 --dataset fashion --lam 0.1 --reg psi
echo done > runs/queue_done
