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
from cls_base.inference import test


from dataset.get_dataset import get_datasets



def clean_state_dict(state_dict):
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        if k[:7] == 'module.':
            k = k[7:]  # remove `module.`
        new_state_dict[k] = v
    return new_state_dict



jt.flags.use_cuda = 1 


def get_args_parser():
    parser = argparse.ArgumentParser(description="LDRNet Training Stage-1")

    # Setup arguments
    parser.add_argument('--dataname', help='Dataset name', type=str, default='nihchest')
    parser.add_argument('--data_dir', help='Dataset directory', type=str, default='/data/ChestX-ray14/data_images_labels')
    parser.add_argument('--img-size', help='Image size', type=int, default=512)
    parser.add_argument('--output', metavar='DIR', help='Path to save logs and checkpoints', default='test')
    parser.add_argument('--num_class', default=14, type=int, help='Number of classes')
    parser.add_argument('--pretrained', help='use pretrained model', default=True)
    parser.add_argument('--optim',default='AdamW', type=str, choices=['AdamW', 'Adam_twd'], help='Optimizer')
    parser.add_argument('-a', '--arch', metavar='ARCH', default='LDRNet')
    parser.add_argument('--dataset_dir', default='/data/ChestX-ray14/data_images_labels', type=str, help='path to dataset')
    parser.add_argument('--output_dir', default='test', type=str, help='path to output')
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
    parser.add_argument('--model_path', default='/data/hj_workspace/LDRNet/jittor/output/nihchest_2025-09-09_18-27-07/model_best.pkl', type=str, help='Path to the pretrained model')
    parser.add_argument('--output_stage2', default='output2')
    parser.add_argument('--virtual_flag', default=True)

    # test
    parser.add_argument('--output_test', default='test')

    args = parser.parse_args()

    return args




def main_work(args, logger):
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


    mAUROCs, AUROCs = test(test_loader, model,  args, logger, text_fea)


    return 0

def main():
    args = get_args_parser()

    # Logger Init
    time_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    args.output_test = os.path.join(args.output_test, f"{args.dataname}_{time_str}")
    os.makedirs(args.output_test, exist_ok=True)
    logger = setup_logger(output=args.output_test, distributed_rank = 0, color=False, name='LDRNet')

    return main_work(args, logger)


if __name__ == '__main__' : 
    main()