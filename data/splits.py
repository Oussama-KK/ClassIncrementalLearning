import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np


def track_key(path: str, cls: int) -> tuple[int, str]:
    """GTSRB filenames: track identifier is first two underscore-separated groups."""
    parts = Path(path).stem.split("_")
    group = "_".join(parts[:2]) if len(parts) >= 3 else Path(path).stem
    return cls, group


def sample_signature(samples: list[tuple[str, int]]) -> str:
    h = hashlib.sha256()
    for path, label in samples:
        h.update(f"{label}|{Path(path).name}|{Path(path).parent.name}\n".encode())
    return h.hexdigest()


def create_group_split(samples, val_fraction: float = 0.15, seed: int = 2026):
    if not (0 < val_fraction < 1):
        raise ValueError("val_fraction must lie strictly between zero and one")
    groups = defaultdict(list)
    for index, (path, cls) in enumerate(samples):
        groups[track_key(path, int(cls))].append(index)
    per_class = defaultdict(list)
    for (cls, group), members in groups.items():
        per_class[cls].append((group, members))
    rng = np.random.default_rng(seed)
    train_indices, val_indices = [], []
    for cls, tracks in sorted(per_class.items()):
        if len(tracks) < 2:
            raise ValueError(f"Class {cls} has fewer than 2 independent tracks")
        indices = rng.permutation(len(tracks))
        desired = sum(len(x[1]) for x in tracks) * val_fraction
        # Greedily choose whole tracks, avoiding no-training or no-validation classes.
        picked = set()
        count = 0
        for idx in indices:
            if len(picked) >= len(tracks) - 1 or (count >= desired and picked):
                break
            picked.add(int(idx))
            count += len(tracks[int(idx)][1])
        for j, (_, members) in enumerate(tracks):
            (val_indices if j in picked else train_indices).extend(members)
    return sorted(train_indices), sorted(val_indices)


def load_or_create_split(samples, manifest_path, val_fraction=0.15, seed=2026):
    manifest_path = Path(manifest_path)
    signature = sample_signature(samples)
    if manifest_path.exists():
        content = json.loads(manifest_path.read_text(encoding="utf-8"))
        if content["signature"] != signature or content["seed"] != seed or content["fraction"] != val_fraction:
            raise RuntimeError("Saved train/validation manifest does not match dataset or parameters")
        train_ids, val_ids = content["train_indices"], content["val_indices"]
    else:
        train_ids, val_ids = create_group_split(samples, val_fraction, seed)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps({"signature": signature, "seed": seed,
            "fraction": val_fraction, "train_indices": train_ids, "val_indices": val_ids}, indent=2), encoding="utf-8")
    return [samples[i] for i in train_ids], [samples[i] for i in val_ids], signature
