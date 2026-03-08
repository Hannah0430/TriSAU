from SELFRec import SELFRec
from util.conf import ModelConf
import time
import random
import numpy as np
import torch
import os


def set_seed(seed):
    random.seed(seed)
    os.environ["PYTHONSEED"] = str(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


if __name__ == '__main__':
    model = 'TriSAU'
    set_seed(2024)
    s = time.time()
    conf = ModelConf(f'./conf/{model}.yaml')
    rec = SELFRec(conf)
    rec.execute()
    e = time.time()
    print(f"Running time: {e - s:.2f} s")
