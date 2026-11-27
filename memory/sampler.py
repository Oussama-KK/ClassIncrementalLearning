import math
import random
from torch.utils.data import Sampler


class ReplayBatchSampler(Sampler[list[int]]):
    """Dataset ordered [new samples..., replay samples...]."""
    def __init__(self, num_new, num_old, batch_size=64, replay_fraction=0.5, seed=42):
        if num_new < 1 or num_old < 1:
            raise ValueError("ReplayBatchSampler requires nonempty new and replay pools")
        if not 0 < replay_fraction < 1 or batch_size < 2:
            raise ValueError("Replay fraction must be 0 < r < 1, batch_size >= 2")
        self.num_new, self.num_old = num_new, num_old
        self.new_per_batch = max(1, min(batch_size - 1, round(batch_size * (1 - replay_fraction))))
        self.old_per_batch = batch_size - self.new_per_batch
        self.seed, self.epoch = seed, 0
        self.last_draw_stats = {}

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return math.ceil(self.num_new / self.new_per_batch)

    def __iter__(self):
        rng = random.Random(self.seed + 1009 * self.epoch)
        new_indices = list(range(self.num_new))
        rng.shuffle(new_indices)
        replay_draws = []
        new_draws = []
        for start in range(0, self.num_new, self.new_per_batch):
            current = new_indices[start:start+self.new_per_batch]
            # Pad last short batch with randomly drawn new examples.
            current += rng.choices(range(self.num_new), k=self.new_per_batch-len(current))
            old = [self.num_new + rng.randrange(self.num_old) for _ in range(self.old_per_batch)]
            new_draws.extend(current)
            replay_draws.extend(old)
            batch = current + old
            rng.shuffle(batch)
            yield batch
        self.last_draw_stats = {"new_draws": len(new_draws), "replay_draws": len(replay_draws),
                                "distinct_replay": len(set(replay_draws)),
                                "repeated_replay": len(replay_draws)-len(set(replay_draws)),
                                "replay_fraction": len(replay_draws)/max(1,len(replay_draws)+len(new_draws))}
