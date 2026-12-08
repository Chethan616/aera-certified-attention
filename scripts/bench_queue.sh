#!/bin/bash
# Runs the per-model benchmarks as soon as each checkpoint exists (2 threads, alongside training).
cd "$(dirname "$0")"
T=${THREADS:-2}
wait_for() { while [ ! -f ../runs/$1/model.pt ]; do sleep 30; done; }
while pgrep -f "bench_attention.py --model mnist_T0" > /dev/null; do sleep 20; done
for M in mnist_T0 mnist_T1 fashion_T0 fashion_T1; do
  wait_for $M
  VAR=""; [ "$M" = "mnist_T0" ] && VAR="--variants"
  [ -f ../results/attention_$M.json ] || python3 bench_attention.py --model $M --images 128 --flip_images 1000 --threads $T > ../runs/bench_attention_$M.log 2>&1
  python3 bench_decision.py  --model $M --images 1000 --e4_images 400 --threads $T $VAR > ../runs/bench_decision_$M.log 2>&1
done
M=mnist_T1_l002; wait_for $M
python3 bench_attention.py --model $M --images 128 --threads $T --skip_e2 > ../runs/bench_attention_$M.log 2>&1
python3 bench_decision.py  --model $M --images 1000 --threads $T --policies global --skip_e4 > ../runs/bench_decision_$M.log 2>&1
echo done > ../runs/bench_done
