import time
import numpy as np
import os
import jittor as jt
from jittor import nn


from utils.metrics import AverageMeter, ProgressMeter, compute_AUCs

CLASS_NAMES = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema','Effusion', 'Emphysema', 'Fibrosis', 'Hernia', 'Infiltration','Mass','Nodule', 'Pleural Thickening', 'Pneumonia','Pneumothorax']






def validate(val_loader, model, criterion, args, logger, text_fea):

    batch_time = AverageMeter('Time', ':5.3f')
    losses = AverageMeter('Loss', ':5.3f')

    progress = ProgressMeter(
        len(val_loader) // args.batch_size,
        [batch_time, losses],
        prefix='Test: ')

    # switch to evaluate mode
    saveflag = False
    model.eval()
    predictions = list()
    labels = list()
    with jt.no_grad():
        end = time.time()
        for i, (images, target) in enumerate(val_loader):
            batch_size = target.size(0)

            hs, output = model(images, text_fea)

            loss = criterion(output, target)

            if args.loss_dev > 0:
                loss *= args.loss_dev
            output_sm = jt.sigmoid(output)
            
            if jt.isnan(loss):
                saveflag = True
            predictions.append(output_sm)
            labels.append(target)
            
            # record loss
            # losses.update(loss.item(), images.size(0))
            losses.update(loss.item(), batch_size)

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if i % args.print_freq == 0:
                progress.display(i, logger)

        logger.info('=> synchronize...')

        loss_avg, = map(lambda x: x.avg,[losses])
        
        # import ipdb; ipdb.set_trace()
        # calculate mAUROCs
        predictions = jt.concat(predictions, dim=0).detach().float().cpu()
        labels = jt.concat(labels, dim=0).detach().long().cpu()

        

        print("Calculating AUROCs:")
        metric_func = compute_AUCs                
        AUROCs = metric_func(labels, predictions, args.num_class)
        mAUROCs = np.array(AUROCs).mean()

        logger.info("  mAUROCs: {}".format(mAUROCs))
        for i in range(len(AUROCs)):
            logger.info("{}: {}".format(args.CLASS_NAMES[i], AUROCs[i]))


    return loss_avg, mAUROCs, AUROCs