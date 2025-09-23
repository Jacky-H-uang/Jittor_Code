#!/bin/bash

DATASET_DIR="/data/ChestX-ray14/data_images_labels"
OUTPUT_DIR="output2"
MODEL_PATH="/data/hj_workspace/LDRNet/jittor/output/nihchest_2025-09-21_19-59-58/model_best.pkl"

CUDA_VISIBLE_DEVICES=1 python stage2.py \
  --dataset_dir "$DATASET_DIR" \
  --model_path "$MODEL_PATH" \
  --backbone densenet121 \
  --dataname nihchest \
  --batch_size 32 \
  --ts_bs 32 \
  --print_freq 100 \
  --output "$OUTPUT_DIR" \
  --epochs 30 \
  --lr 1e-4 \
  --optim AdamW \
  --pretrained  true\
  --num_class 14 \
  --img_size 512 \
  --weight_decay 1e-2 \
  --hidden_dim 1024 \
  --dim_feedforward 2048 \
  --nheads 4 \
  --virtual_size 10000 \
  --virtual_flag false \