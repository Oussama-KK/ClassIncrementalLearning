"""A stable run for each method and configuration, reusable after interruption."""
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import gettempdir

from filelock import FileLock, Timeout


@contextmanager
def experiment_directory(settings):
    configuration = asdict(settings)
    root = Path(configuration.pop("output_root"))
    configuration["data_root"] = str(Path(settings.data_root).resolve())
    key = sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()[:20]
    folder = root / settings.method / f"run_{key}_seed_{settings.seed}"
    # Local locking also works when the output filesystem is mounted Google Drive.
    lock_key = sha256(str(folder.resolve()).encode()).hexdigest()
    lock = FileLock(Path(gettempdir()) / f"cil-{lock_key}.lock")
    try:
        lock.acquire(timeout=0)
    except Timeout as error:
        raise RuntimeError(f"Another training process is already using {folder}") from error
    try:
        for name in ("checkpoints", "tasks", "plots", "logs"):
            (folder / name).mkdir(parents=True, exist_ok=True)
        yield folder
    finally:
        lock.release()
