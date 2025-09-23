import time
from utils.metrics import AverageMeter, ProgressMeter, AverageMeterHMS
import pickle
import numpy as np




def train2(train_loader, model, criterion, optimizer, scheduler, epoch, args, logger):

    batch_time = AverageMeter('T', ':5.3f')
    data_time = AverageMeter('D', ':5.3f')
    speed_gpu = AverageMeter('S1', ':5.3f')
    losses = AverageMeter('L', ':5.3f')
    lr = AverageMeter('LR', ':.3e', val_only=True)

    progress = ProgressMeter(
        len(train_loader)// args.batch_size,
        [batch_time, data_time, speed_gpu, lr, losses],
        prefix="Epoch: [{}/{}]".format(epoch, args.epochs)
    )
    def get_learning_rate(optimizer):
        return optimizer.lr
    
    lr.update(get_learning_rate(optimizer))
    logger.info("Learning rate: {}".format(get_learning_rate(optimizer)))

    model.eval()
    model.fc.train()
    end = time.time()
    for i, (x, y) in enumerate(train_loader):
        data_time.update(time.time() - end)
        
        batch_size = y.size(0)

        y_hat = model.fc(x)

        loss = criterion(y_hat, y)

        if args.loss_dev > 0 :
            loss = loss * args.loss_dev
        
        # losses.update(loss.item(), images.size(0))
        losses.update(loss.item(), batch_size)

        optimizer.zero_grad()
        optimizer.backward(loss)
        optimizer.step()
        scheduler.step()

        lr.update(get_learning_rate(optimizer))

        batch_time.update(time.time() - end)
        speed_gpu.update(x.size(0)/ batch_time.val)
        
        
        if i % args.print_freq == 0:
            progress.display(i, logger)

    return losses.avg