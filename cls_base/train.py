import time
from utils.metrics import AverageMeter, ProgressMeter, AverageMeterHMS
import pickle
import numpy as np
import jittor as jt



def train(train_loader, model, ema_m, criterion, optimizer, scheduler, epoch, args, logger, text_fea):

    batch_time = AverageMeter('T', ':5.3f')
    data_time = AverageMeter('D', ':5.3f')
    speed_gpu = AverageMeter('S1', ':5.3f')
    lr = AverageMeter('LR', ':.3e', val_only=True)
    losses = AverageMeter('L', ':5.3f')

    progress = ProgressMeter(
        len(train_loader) // args.batch_size,
        [batch_time, data_time, speed_gpu, lr, losses],
        prefix="Epoch: [{}/{}]".format(epoch, args.epochs)
    )
    def get_learning_rate(optimizer):
      return optimizer.lr
    
    lr.update(get_learning_rate(optimizer))
    logger.info("Learning rate: {}".format(get_learning_rate(optimizer)))

    model.train()

    end = time.time()

    for i, (images, targets) in enumerate(train_loader):
        data_time.update(time.time() - end)
        
        batch_size = targets.size(0)
        
        hs, output = model(images, text_fea)

        loss = criterion(output, targets)

        if args.loss_dev > 0 :
            loss = loss * args.loss_dev
        
        losses.update(loss.item(), batch_size)

        # optimizer.zero_grad()
        optimizer.backward(loss)
        optimizer.step()
        scheduler.step()

        lr.update(get_learning_rate(optimizer))
        if epoch >= args.ema_epoch:
            ema_m.update(model)
        batch_time.update(time.time() - end)
        speed_gpu.update(images.size(0)/ batch_time.val)
        
        
        if i % args.print_freq == 0:
            progress.display(i, logger)

    return losses.avg