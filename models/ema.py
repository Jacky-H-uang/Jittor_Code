from copy import deepcopy
from jittor import nn
import jittor as jt

class ModelEma(nn.Module):
    def __init__(self, model, decay=0.9997, device=None):
        super(ModelEma, self).__init__()
        # make a copy of the model for accumulating moving average of weights
        self.module = deepcopy(model)
        self.module.eval()

        # import ipdb; ipdb.set_trace()

        self.decay = decay
        self.device = device  # perform ema on different device from model if set
        if self.device is not None:
            self.module.to(device=device)

    def _update(self, model, update_fn):
        with jt.no_grad():
            for ema_v, model_v in zip(self.module.state_dict().values(), model.state_dict().values()):
                if self.device is not None:
                    model_v = model_v.to(device=self.device)
                ema_v.assign(update_fn(ema_v, model_v))

    def update(self, model):
        decay_var = jt.Var(self.decay)
        one_minus_decay = jt.Var(1.0 - self.decay)
        self._update(model, update_fn=lambda e, m: decay_var * e + one_minus_decay * m)

    def set(self, model):
        self._update(model, update_fn=lambda e, m: m)