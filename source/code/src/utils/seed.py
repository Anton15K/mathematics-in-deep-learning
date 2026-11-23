import torch
import numpy as np
import random

def seed_all(seed_value):
    ## YOUR CODE HERE
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed_value)
    try:
        import torch_xla.core.xla_model as xla_model
    except ImportError:
        xla_model = None
    if xla_model is not None:
        xla_model.set_rng_state(seed_value)
    torch.backends.cudnn.deterministic = True
