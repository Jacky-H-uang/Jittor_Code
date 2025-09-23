import os
import jittor as jt



def save_checkpoint(state, is_best, filename='checkpoint.pkl'):
    if is_best:
        jt.save(state, os.path.split(filename)[0] + '/model_best.pkl')