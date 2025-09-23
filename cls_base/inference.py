import time
import numpy as np
import os
import jittor as jt
from jittor import nn


from utils.metrics import AverageMeter, ProgressMeter, compute_AUCs

CLASS_NAMES = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema','Effusion', 'Emphysema', 'Fibrosis', 'Hernia', 'Infiltration','Mass','Nodule', 'Pleural Thickening', 'Pneumonia','Pneumothorax']






def test(test_loader, model, args, logger, text_fea):

    batch_time = AverageMeter('Time', ':5.3f')
    losses = AverageMeter('Loss', ':5.3f')

    progress = ProgressMeter(
        len(test_loader) // args.batch_size,
        [batch_time, losses],
        prefix='Test: ')

    # switch to evaluate mode
    saveflag = False
    model.eval()
    predictions = list()
    labels = list()
    with jt.no_grad():
        end = time.time()
        for i, (x, y) in enumerate(test_loader):

            _, y_hat = model(x, text_fea)

            output = jt.sigmoid(y_hat)

            predictions.append(output)
            labels.append(y)

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if i % args.print_freq == 0:
                progress.display(i, logger)

        logger.info('=> synchronize...')
        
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


    return mAUROCs, AUROCs