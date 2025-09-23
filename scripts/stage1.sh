#!/bin/bash

DATASET_DIR="/data/ChestX-ray14/data_images_labels"
OUTPUT_DIR="output"


CUDA_VISIBLE_DEVICES=3 python stage1.py \
  --dataset_dir "$DATASET_DIR" \
  --backbone densenet121 \
  --dataname nihchest \
  --batch_size 28 \
  --ts_bs 28 \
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