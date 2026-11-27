from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Task:
    index: int
    new_classes: tuple[int, ...]
    seen_classes: tuple[int, ...]

    @property
    def name(self):
        return f"t{self.index}"


class TaskStream:
    def __init__(self, num_classes=43, initial_classes=13, increment=5, class_order_seed=None):
        if not (0 < initial_classes <= num_classes and increment > 0):
            raise ValueError("Invalid class increment scheme")
        order = list(range(num_classes))
        if class_order_seed is not None:
            order = np.random.default_rng(class_order_seed).permutation(num_classes).tolist()
        self.class_order = tuple(order)
        self.label_to_index = {cls: i for i, cls in enumerate(order)}
        self.tasks = []
        start, stop = 0, initial_classes
        while start < num_classes:
            self.tasks.append(Task(len(self.tasks), tuple(order[start:stop]), tuple(order[:stop])))
            start = stop
            stop = min(start + increment, num_classes)
        if set(sum((list(t.new_classes) for t in self.tasks), [])) != set(range(num_classes)):
            raise AssertionError("Task partition failed")

    def __iter__(self):
        return iter(self.tasks)

    def __len__(self):
        return len(self.tasks)


def select_classes(samples, class_ids):
    ids = set(class_ids)
    return [(p, y) for p, y in samples if y in ids]
