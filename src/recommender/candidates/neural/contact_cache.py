"""Persistent, atomic per-day snapshots. Only plain JSON, IPC and numeric arrays."""

import io
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import polars as pl

from .catalog_training import Segment


def namespace(history, mode, sequential, als_gpu):
    info = history.stat()
    here = Path(__file__).parent
    key = [
        str(history.resolve()),
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
        mode,
        sequential,
        als_gpu,
        pl.__version__,
        np.__version__,
        1,
    ]
    digest = sha256(json.dumps(key).encode())
    for module in [
        "catalog_training",
        "contact_sasrec",
        "sequential_data",
        "../als",
        "../tiny_two_tower",
        "../baseline",
        "../multiseed",
        "../../validation",
    ]:
        digest.update((here / (module + ".py")).read_bytes())
    return digest.hexdigest()[:20]


def save_fold(path, fold):
    segments, groups = fold
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with tmp.open("wb") as stream:

            def write(data):
                stream.write(len(data).to_bytes(8, "little"))
                stream.write(data)

            write(json.dumps([len(segments), list(groups)]).encode())
            for group in groups.values():
                write(group.write_ipc(None).getvalue())
            for s in segments:
                write(
                    json.dumps(
                        [
                            s.request_ids.to_list(),
                            s.repeats,
                            s.excluded,
                            s.targets,
                            s.tokens is not None,
                        ],
                        allow_nan=False,
                    ).encode()
                )
                for array in (
                    s.query_inputs,
                    s.item_ids,
                    s.item_vectors,
                    s.item_features,
                    s.tokens,
                ):
                    if array is not None:
                        np.save(stream, array, allow_pickle=False)
            stream.write(b"END")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def load_fold(path):
    with path.open("rb") as stream:

        def read():
            length = int.from_bytes(stream.read(8), "little")
            return stream.read(length)

        n, keys = json.loads(read())
        groups = {k: pl.read_ipc(io.BytesIO(read())) for k in keys}
        segments = []
        for _ in range(n):
            ids, repeats, excluded, targets, sequential = json.loads(read())
            arrays = [np.load(stream, allow_pickle=False) for _ in range(4)]
            tokens = np.load(stream, allow_pickle=False) if sequential else None
            segments.append(
                Segment(
                    pl.Series("request_id", ids),
                    *arrays,
                    repeats,
                    excluded,
                    targets,
                    tokens,
                )
            )
        if stream.read(3) != b"END":
            raise ValueError(f"Incomplete fold cache: {path}")
        return segments, groups


def training_folds(days, prepare, prefetch):
    """Keep at most one future fold beside the one being trained."""
    if not prefetch:
        for day in days:
            yield day, prepare(day)
        return
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(prepare, days[0])
        for i, day in enumerate(days):
            fold = future.result()
            future = pool.submit(prepare, days[i + 1]) if i + 1 < len(days) else None
            yield day, fold
            del fold
