from collections import defaultdict, Counter
import random
from .allocation import allocate_capacity
from .selection import select_exemplars


class ReplayBuffer:
    def __init__(self, capacity=430, seed=42):
        self.capacity = int(capacity)
        if self.capacity < 0:
            raise ValueError("Negative buffer capacity")
        self._rng = random.Random(seed)
        self._by_class: dict[int, list[tuple[str, int]]] = {}

    def samples(self):
        return [item for cls in sorted(self._by_class) for item in self._by_class[cls]]

    def __len__(self):
        return sum(len(v) for v in self._by_class.values())

    def counts(self):
        return dict(Counter(label for _, label in self.samples()))

    def update(self, current_task_samples, seen_classes):
        """Downsample existing memory and add new-task exemplars; never revisit old datasets."""
        new_by_class = defaultdict(list)
        for item in current_task_samples:
            new_by_class[item[1]].append(item)
        quotas = allocate_capacity(seen_classes, self.capacity)
        updated = {}
        for cls in seen_classes:
            source = self._by_class.get(cls, new_by_class.get(cls, []))
            # Only keep already stored historical samples, never look up other old images.
            updated[cls] = select_exemplars(source, quotas[cls], self._rng)
        self._by_class = updated
        if len(self) > self.capacity:
            raise AssertionError("Replay memory exceeded the capacity")

    def state_dict(self):
        return {"capacity": self.capacity, "by_class": self._by_class, "rng_state": self._rng.getstate()}

    def load_state_dict(self, state):
        if int(state["capacity"]) != self.capacity:
            raise ValueError("Memory capacity mismatch when restoring state")
        self._by_class = {int(k): list(v) for k,v in state["by_class"].items()}
        self._rng.setstate(state["rng_state"])
