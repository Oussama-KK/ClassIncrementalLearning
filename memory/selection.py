import random


def select_exemplars(samples, count: int, rng: random.Random):
    if count <= 0:
        return []
    if count >= len(samples):
        return list(samples)
    return rng.sample(list(samples), count)
