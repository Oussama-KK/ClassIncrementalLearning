import random
import numpy as np
import torch
from torch.utils.data import DataLoader


def _seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def make_loader(dataset, batch_size=64, shuffle=False, num_workers=0, seed=42, batch_sampler=None):
    generator = torch.Generator().manual_seed(seed)
    kwargs = {"dataset": dataset, "num_workers": num_workers, "worker_init_fn": _seed_worker,
              "generator": generator, "pin_memory": torch.cuda.is_available()}
    if batch_sampler is not None:
        kwargs["batch_sampler"] = batch_sampler
    else:
        kwargs.update(batch_size=batch_size, shuffle=shuffle)
    return DataLoader(**kwargs)
