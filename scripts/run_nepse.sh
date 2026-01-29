#!/bin/bash

# NEPSE Stock Price Forecasting with Informer
# This script trains the Informer model on NEPSE data

# Model configuration
model_name=informer

# Data configuration
data=NEPSE
root_path=./data/
data_path=nepse_processed.csv
features=M  # M: multivariate predict multivariate, S: univariate, MS: multivariate predict univariate

# Forecasting task configuration
seq_len=60      # Input sequence length (60 days of history)
label_len=30    # Start token length
pred_len=7      # Prediction length (7 days ahead)

# Model parameters
d_model=512
n_heads=8
e_layers=2
d_layers=1
d_ff=2048
factor=5
dropout=0.05

# Training parameters
train_epochs=10
batch_size=32
learning_rate=0.0001
patience=3

# Other settings
attn=prob       # prob: ProbSparse attention, full: Full attention
freq=d          # d: daily frequency
des='NEPSE_forecast'
itr=1           # Number of experiments

echo "Training Informer on NEPSE data..."
echo "Sequence length: $seq_len, Prediction length: $pred_len"

python -u main_informer.py \
  --model $model_name \
  --data $data \
  --root_path $root_path \
  --data_path $data_path \
  --features $features \
  --seq_len $seq_len \
  --label_len $label_len \
  --pred_len $pred_len \
  --enc_in 5 \
  --dec_in 5 \
  --c_out 5 \
  --d_model $d_model \
  --n_heads $n_heads \
  --e_layers $e_layers \
  --d_layers $d_layers \
  --d_ff $d_ff \
  --factor $factor \
  --dropout $dropout \
  --attn $attn \
  --embed timeF \
  --freq $freq \
  --train_epochs $train_epochs \
  --batch_size $batch_size \
  --learning_rate $learning_rate \
  --patience $patience \
  --des $des \
  --itr $itr \
  --use_gpu \
  --gpu 0

echo "Training complete!"
