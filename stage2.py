import argparse
import os
import json
import sys
import random
import math
import jclip
import numpy as np
from datetime import datetime
from jittor import nn
import jittor as jt
from jittor import dataset
from jittor import lr_scheduler
from collections import OrderedDict

from models.text_embed import extract_text_fea_embed
from models.LDRNet import build_model

from utils.templates import CXR14_templates, CXR14_CLASS_NAMES
from utils.logger import setup_logger
from utils.sampling import calculate_sampling_probabilities
from utils.feature_rebalancing import generate_gaussian_models, virtual_representations_multilabel
from utils.metrics import AverageMeter, compute_AUCs, AverageMeterHMS, ProgressMeter
from utils.checkpoint import save_checkpoint

from cls_base.train2 import train2
from cls_base.validate2 import validate

from dataset.get_dataset import get_datasets



def clean_state_dict(state_dict):
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        if k[:7] == 'module.':
            k = k[7:]  # remove `module.`
        new_state_dict[k] = v
    return new_state_dict



jt.flags.use_cuda = 1 
os.environ["CUDA_VISIBLE_DEVICES"] = "1"


def get_args_parser():
    parser = argparse.ArgumentParser(description="LDRNet Training Stage-1")

    # Setup arguments
    parser.add_argument('--dataname', help='Dataset name', type=str, default='nihchest')
    parser.add_argument('--data_dir', help='Dataset directory', type=str, default='/data/ChestX-ray14/data_images_labels')
    parser.add_argument('--img-size', help='Image size', type=int, default=512)
    parser.add_argument('--output', metavar='DIR', help='Path to save logs and checkpoints', default='output2')
    parser.add_argument('--num_class', default=14, type=int, help='Number of classes')
    parser.add_argument('--pretrained', help='use pretrained model', default=True)
    parser.add_argument('--optim',default='AdamW', type=str, choices=['AdamW', 'Adam_twd'], help='Optimizer')
    parser.add_argument('-a', '--arch', metavar='ARCH', default='LDRNet')
    parser.add_argument('--dataset_dir', default='/data/ChestX-ray14/data_images_labels', type=str, help='path to dataset')
    parser.add_argument('--output_dir', default='output2', type=str, help='path to output')
    parser.add_argument('--CLASS_NAMES', default=CXR14_CLASS_NAMES)

    # Loss
    parser.add_argument('--eps', default=1e-5, type=float, help='Epsilon for loss')
    parser.add_argument('--gamma_pos', default=0, type=float, help='Gamma for positive class')
    parser.add_argument('--gamma_neg', default=2, type=float, help='Gamma for negative class')
    parser.add_argument('--loss_dev', default=-1, type=float, help='scale factor for loss')
    parser.add_argument('--loss_clip', default=0.0, type=float, help='clip value for loss')
    parser.add_argument('--workers', default=32, type=int, help='Number of workers for data loading')
    parser.add_argument('--epochs', default=80, type=int, help='Number of epochs')
    parser.add_argument('--val_interval', default=1, type=int, help='Validation interval')
    parser.add_argument('--start_epoch', default=0, type=int, help='Start epoch')
    parser.add_argument('--batch_size', default=32, type=int, help='Batch size')
    parser.add_argument('--ts_bs', default=32, type=int, help='Test batch size')
    parser.add_argument('--lr', default=1e-4, type=float, help='Learning rate')
    parser.add_argument('--weight_decay', default=1e-4, type=float, help='Weight decay')
    parser.add_argument('-p','--print_freq', default=10, type=int, help='Print frequency')
    parser.add_argument('--resume', default='', type=str, help='Path to resume from checkpoint')
    parser.add_argument('-e','--evaluate', action='store_true', help='Evaluate model on validation set')
    parser.add_argument('--ema_decay', default=0.9997, type=float, help='EMA decay rate')
    parser.add_argument('--ema_epoch', default=0, type=int, help='EMA start epoch')

    # distribution training
    parser.add_argument('--world_size', default=1, type=int, help='Number of GPUs')
    parser.add_argument('--rank', default=0, type=int, help='node rank for distributed trainin')
    parser.add_argument('--dist_url', default='tcp://127.0.0.1:3717', type=str, help='url used to set up distributed training')
    parser.add_argument('--seed', default=None, type=int, help='seed for initializing training. ')
    parser.add_argument('--local_rank', default=0, type=int, help='local rank for DistributedDataParallel')
    parser.add_argument('--gpu', default=1, help='device to use for training')
    parser.add_argument('--device', default=None, help='device to use for training')
    parser.add_argument('--dist_backend', default='nccl', type=str, help='distributed backend')

    # Model
    parser.add_argument('--hidden_dim', default=1024, type=int, help='hidden_dim')
    parser.add_argument('--backbone', default='densenet121', type=str, help='backbone')
    parser.add_argument('--position_embedding', default='sine', type=str, choices=['sine', 'learned'], help='Position embedding type')
    parser.add_argument('--dropout', default=0.1, type=float, help='Dropout rate')
    parser.add_argument('--dim_feedforward', default=2048, type=int, help='Feedforward dimension')
    parser.add_argument('--nheads', default=4, type=int, help='Number of attention heads')
    parser.add_argument('--dim_head', default=256, type=int, help='Dimension of each attention head')
    parser.add_argument('--depth', default=3, type=int, help='Number of transformer layers')
    parser.add_argument('--keep_input_proj', action='store_true', help="keep the input projection layer. Needed when the channel of image features is different from hidden_dim of Transformer layers.")
    parser.add_argument('--text_dim', default=512, type=int, help='text feature dimension from CLIP')


    # data aug
    parser.add_argument('--cutout', action='store_true', default=False, help='apply cutout')
    parser.add_argument('--n_holes', type=int, default=1, help='number of holes to cut out from image')              
    parser.add_argument('--length', type=int, default=-1, help='length of the holes. suggest to use default setting -1.')
    parser.add_argument('--cut_fact', type=float, default=0.5, help='mutual exclusion with length. ') 
    parser.add_argument('--orid_norm', action='store_true', default=False, help='using mean [0,0,0] and std [1,1,1] to normalize input images')
    parser.add_argument('--train_size', default=[512,512], type=int, help='Train image size')
    parser.add_argument('--train_resize_mode', default='RandomResizedCrop', type=str, help='Train image resize mode')
    parser.add_argument('--random_crop_pad', default=0, type=int, help='Random crop padding')    
    parser.add_argument('--random_crop_scale', default=(0.08,1.0), type=float, help='Random crop scale')    
    parser.add_argument('--random_crop_ratio', default=(3./4., 4./3.), type=float, help='Random crop ratio')
    parser.add_argument('--hflip', default=0.5, help='apply horizontal flip')
    parser.add_argument('--vflip', default=None, help='apply vertical flip')
    parser.add_argument('--auto_aug', default='rand-m9-mstd0.9', help='apply auto augment')
    parser.add_argument('--random_affine', default=False, help='apply random affine')
    parser.add_argument('--remode', default=0.2, help='resize mode')
    parser.add_argument('--recount', default=1, help='resize count')
    parser.add_argument('--interpolation', default='bicubic', help='interpolation mode')
    parser.add_argument('--mean', default=[0.485, 0.456, 0.406], help='mean for normalization')
    parser.add_argument('--std', default=[0.229, 0.224, 0.225], help='std for normalization')
    parser.add_argument('--test_size', default=[512,512], type=int, help='Test image size')
    parser.add_argument('--test_resize_mode', default='resize_shorter', type=str, help='Test image resize mode')    
    parser.add_argument('--center_crop_ptr', default=0.875, type=float, help='Center crop pointer')
    parser.add_argument('--ten_crop', action='store_true', default=False, help='apply ten crop')
    parser.add_argument('--multi_crop', action='store_true', default=False, help='apply multi crop')
    parser.add_argument('--n_grid', default=2, type=int, help='number of grid for multi crop')
    parser.add_argument('--img_size', help='Image size', type=int, default=512)


    # * training
    parser.add_argument('--amp', action='store_true', default=False, help='apply amp')
    parser.add_argument('--early_stop', action='store_true', default=False, help='apply early stop')
    parser.add_argument('--kill-stop', action='store_true', default=False, help='apply early stop')


    # stage2
    parser.add_argument('--model_path', default='/data/hj_workspace/LDRNet/jittor/output/nihchest_2025-09-21_19-59-58/model_best.pkl', type=str, help='Path to the pretrained model')
    parser.add_argument('--output_stage2', default='output2')
    parser.add_argument('--virtual_flag', default=False)
    parser.add_argument('--virtual_size', default=10000)

    args = parser.parse_args()

    return args


def inference(loader, backbone, text_fea):
    feature_vector = []
    labels_vector = []
    backbone.eval()
    for step, (x, y) in enumerate(loader):

        with jt.no_grad():
            activations, _ = backbone(x, text_fea)

        activations = activations.detach()

        feature_vector.extend(activations.cpu().detach().numpy())
        labels_vector.extend(y.numpy())

    feature_vector = np.array(feature_vector)
    labels_vector = np.array(labels_vector)

    return feature_vector, labels_vector


def get_features(backbone, train_loader, test_loader, text_fea):
    train_X, train_y = inference(train_loader, backbone, text_fea)
    test_X, test_y = inference(test_loader, backbone, text_fea)
    return train_X, train_y, test_X, test_y


class VirtualDataset(dataset.Dataset):
    def __init__(self, X, y, batch_size, shuffle=True):
        super().__init__()
        self.X = X.astype(np.float32) 
        self.y = y.astype(np.int32)
        self.total_len = len(X)
        self.set_attrs(batch_size=batch_size, shuffle=shuffle)

    def __getitem__(self, index):
        return jt.array(self.X[index]), jt.array(self.y[index])

    def __len__(self):
        return self.total_len


def create_data_loaders_from_arrays(X_train, y_train, X_test, y_test, batch_size):
    train_loader = VirtualDataset(X_train, y_train, batch_size=batch_size, shuffle=True)
    test_loader = VirtualDataset(X_test, y_test, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader



def main_work(args, logger):
    stage2_epochs = args.epochs
    
    # Loading Dataset
    train_loader, val_loader, test_loader = get_datasets(args)

    # Build Model
    jclip_model, preprocess = jclip.load("ViT-B/32")
    jclip_model.cuda()
    jclip_model.eval()
    text_templates = []
    text_templates1 = CXR14_templates
    for i in range(len(args.CLASS_NAMES)):
        tmp = text_templates1[0].format(args.CLASS_NAMES[i])
        text_templates.append(tmp)
    text_fea = extract_text_fea_embed(args, text_templates, jclip_model, num=1)[:,0,:]
    
    model = build_model(args)
    state_dict = jt.load(args.model_path)
    model.load_state_dict(clean_state_dict(state_dict['state_dict']))
    model = model.cuda()




    # 特征提取
    train_X, train_y, val_X, val_y = get_features(model, train_loader, test_loader, text_fea)
    if not args.virtual_flag:
        # 采样概率
        probs = calculate_sampling_probabilities(train_y)

        # 构建高斯分布
        gaussian_models = generate_gaussian_models(train_X , train_y)

        # 生成虚拟特征
        virtual_train_X , virtual_train_y = virtual_representations_multilabel(gaussian_models , probs, size = args.virtual_size)
        np.save("/data/hj_workspace/LDRNet/jittor/dataset/virtual_dataset/virtual_features.npy", virtual_train_X)
        np.save("/data/hj_workspace/LDRNet/jittor/dataset/virtual_dataset/virtual_labels.npy", virtual_train_y)
    else:
        virtual_train_X = np.load("/data/hj_workspace/LDRNet/jittor/dataset/virtual_dataset/virtual_features.npy")
        virtual_train_y = np.load("/data/hj_workspace/LDRNet/jittor/dataset/virtual_dataset/virtual_labels.npy")


    all_train_X = np.concatenate([train_X, virtual_train_X], axis=0)
    all_train_y = np.concatenate([train_y, virtual_train_y], axis=0)

    # 构建虚拟数据集
    arr_train_loader, arr_val_loader = create_data_loaders_from_arrays(all_train_X, all_train_y, val_X, val_y, args.batch_size)

    # Criterion, Optimizer and Scheduler
    criterion = nn.BCEWithLogitsLoss()

    for name, param in model.named_parameters():
        if "fc" not in name:
            param.requires_grad = False  # 冻结
        else:
            param.requires_grad = True   # 只训练 fc

    args.lr_mult = args.batch_size / 128
    if args.optim == 'AdamW':
        optimizer = nn.AdamW(
            model.parameters(), 
            args.lr_mult * args.lr,
            betas=(0.9, 0.999), eps=1e-08,
            weight_decay=args.weight_decay
        )
    else:
        raise NotImplementedError("Unknown optimizer: %s" % args.optim)    
    
    scheduler = lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer,
        T_max=args.epochs,
        eta_min=1e-6,
        last_epoch=-1
    )

    epoch_time = AverageMeterHMS('TT')
    eta = AverageMeterHMS('ETA', val_only=True)
    losses = AverageMeter('Loss', ':5.3f', val_only=True)
    mAUROCs = AverageMeter('mAUROC', ':5.5f', val_only=True)
    progress = ProgressMeter(args.epochs,[eta, epoch_time, losses, mAUROCs], prefix='=> Test Epoch: ')

    # FT Classifier
    best_epoch = -1
    best_mAUROCs = 0.
    regular_mAUROCs_list = []

    train_losses = []
    val_losses = []

    for epoch in range(stage2_epochs):
        train_loss = train2(arr_train_loader, model, criterion, optimizer, scheduler, epoch, args, logger)
        train_losses.append(train_loss)
        if epoch % args.val_interval == 0 :
            val_loss, mAUROCs, AUROCs = validate(arr_val_loader, model, criterion, args, logger, text_fea)

            val_losses.append(val_loss)

            regular_mAUROCs_list.append(mAUROCs)

            progress.display(epoch, logger)
            
            is_best = mAUROCs > best_mAUROCs
            if is_best:
                best_epoch = epoch
                state_dict = model.state_dict()
                best_mAUROCs = max(mAUROCs, best_mAUROCs)
            
                logger.info("{} | Set best mAUROCs {} in ep {}".format(epoch, best_mAUROCs, best_epoch))


                save_checkpoint({
                    'epoch': epoch + 1,
                    'arch': args.arch,
                    'state_dict': model.state_dict(),
                    'best_mAUROCs': best_mAUROCs,
                    'optimizer' : optimizer.state_dict(),
                }, is_best=is_best, filename=os.path.join(args.output_stage2, 'checkpoint_nan.pth.tar'))

    logger.info("Best mAUROCs:", best_mAUROCs)

    import matplotlib.pyplot as plt
    plt.figure()
    plt.plot(range(1, len(train_losses)+1), train_losses, label="Train Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Stage2 Loss Curve")
    plt.legend()
    plt.savefig(os.path.join(args.output_stage2, "loss_curve.png"))
    plt.close()

    return 0

def main():
    args = get_args_parser()

    # Logger Init
    time_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    args.output_stage2 = os.path.join(args.output_stage2, f"{args.dataname}_{time_str}")
    os.makedirs(args.output_stage2, exist_ok=True)
    logger = setup_logger(output=args.output_stage2, distributed_rank = 0, color=False, name='LDRNet')

    return main_work(args, logger)


if __name__ == '__main__' : 
    main()