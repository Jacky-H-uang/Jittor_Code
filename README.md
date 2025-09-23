# Jittor implementation of LDRNet

## Requirements

jittor == 1.3.10.0

python == 3.11.5

numpy == 1.24.4

Scikit-learn == 1.6.1

### Dataset preparation

download the official NIH dataset in https://nihcc.app.box.com/v/ChestXray-NIHCC.

data partition file in ```dataset/split```

## Stage 1 Training
```
bash scripts/stage1.sh
```
![](/output/nihchest_2025-09-21_19-59-58/loss_curve.png)


## Stage 2 Training

```
bash scripts/stage2.sh
```

## Inference
```
bash scripts/inference.sh
```

## Experiments on NIH compare with pytorch version

|                | Atelectasis | Cardiomegaly | Effusion | Infiltration | Mass | Nodule | Pneumonia | Pneumothorax | Consolidation | Edema | Emphysema | Fibrosis | Pleural Thickening | Hernia | mAUC |
|----------------|-------------|--------------|----------|--------------|------|--------|-----------|--------------|---------------|-------|-----------|----------|--------------------|--------|------|
| Pytorch        |   0.830|      0.915        |    0.881      |        0.724      |   0.859   |    0.826    |     0.783      |        0.899      |        0.817       |   0.900    |     0.947      |    0.849      |          0.808           |   0.943     |  0.8560    |
| Jittor         |       0.841      |       0.912       |     0.889     |       0.719       |  0.868    |   0.825     |     0.786      |      0.889        |       0.818        |    0.904   |     0.943      |      0.851    |         0.798           |    0.943    |   0.8562   |
|