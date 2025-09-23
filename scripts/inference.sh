#!/bin/bash

DATASET_DIR="/data/ChestX-ray14/data_images_labels"
OUTPUT_DIR="test"
MODEL_PATH="/data/hj_workspace/LDRNet/jittor/output2/nihchest_2025-09-23_09-40-24/model_best.pkl"

CUDA_VISIBLE_DEVICES=3 python inference.py \
  --dataset_dir "$DATASET_DIR" \
  --backbone densenet121 \
  --model_path "$MODEL_PATH" \
  --dataname nihchest \
  --batch_size 32 \
  --ts_bs 32 \
  --print_freq 100 \
  --output "$OUTPUT_DIR" \
  --pretrained  true\
  --num_class 14 \
  --img_size 512 \
  --hidden_dim 1024 \
  --dim_feedforward 2048 \
  --nheads 4 \