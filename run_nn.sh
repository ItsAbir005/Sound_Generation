#!/bin/bash
# Final settings: LSTM lr 2e-3, Transformer lr 3e-3 (chosen on validation data), 1500 max steps, 3 seeds.
cd /home/claude/bach
for seed in 0 1 2; do
  [ -f runs/lstm_s${seed}/results.json ] || python3 -W ignore train.py lstm --seed $seed --max_steps 1500 > runs/logs/runs_lstm_s${seed}.log 2>&1
  [ -f runs/transformer_s${seed}/results.json ] || python3 -W ignore train.py transformer --seed $seed --max_steps 1500 --lr 3e-3 > runs/logs/runs_transformer_s${seed}.log 2>&1
done
echo ALLDONE > runs_alldone.flag
