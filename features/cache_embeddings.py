"""Сохранить векторы BGE-M3 для уникальных текстов из train и test."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from features.semantic_features import encode_batches, cosine_scores

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / "data/bge_m3_vectors.sqlite3"
FORMAT = "bge-m3-cls-l2-max128-float32-v1"
DIM = 1024


def cached_vectors(connection, texts):
    for start in range(0, len(texts), 512):
        batch = texts[start:start + 512]
        placeholders = ",".join("?" for _ in batch)
        yield from connection.execute(
            f"SELECT text, vector FROM embeddings WHERE text IN ({placeholders})", tuple(batch)
        )


def score_from_cache(frame, path):
    unique = pd.Index(pd.concat([frame["query"], frame["title"]]).dropna().unique())
    vectors = np.empty((len(unique), DIM), dtype=np.float32)
    found = np.zeros(len(unique), dtype=bool)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        metadata = dict(connection.execute("SELECT key, value FROM metadata"))
        if metadata.get("format") != FORMAT:
            raise ValueError(f"Несовместимый формат кэша: {path}")
        for text, blob in cached_vectors(connection, unique):
            index = unique.get_loc(text)
            vectors[index] = np.frombuffer(blob, dtype="<f4")
            found[index] = True
    if not found.all():
        raise ValueError(f"В кэше отсутствуют {sum(~found):,} текстов. Продолжите cache_embeddings.py.")
    return cosine_scores(frame, unique, vectors)


def populate(paths, model, cache, threads):
    metadata = {"format": FORMAT, "model": str(model.resolve())}
    texts = set()
    for path in paths:
        for chunk in pd.read_csv(path, usecols=["query", "title"], chunksize=100_000):
            for column in ("query", "title"):
                texts.update(chunk[column].dropna().unique())
    total = len(texts)
    with closing(sqlite3.connect(cache)) as connection:
        connection.execute("PRAGMA page_size=16384")
        with connection:
            connection.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS embeddings (text TEXT PRIMARY KEY, vector BLOB NOT NULL)"
            )
            stored = dict(connection.execute("SELECT key, value FROM metadata"))
            if stored and stored != metadata:
                raise ValueError(f"Кэш создан для другой модели или формата: {cache}")
            connection.executemany("INSERT OR IGNORE INTO metadata VALUES (?, ?)", metadata.items())
        for (text,) in connection.execute("SELECT text FROM embeddings"):
            texts.discard(text)
        pending = sorted(texts, key=lambda text: (len(text), text))
        print(f"Всего {total:,} текстов. Готово {total - len(pending):,}, осталось {len(pending):,}.", flush=True)
        if pending:
            saved = 0
            rows = []
            for vectors in encode_batches(pending, model, threads, offline=True):
                if vectors.shape[1] != DIM:
                    raise ValueError("Для BGE-M3 ожидаются векторы размерности 1024.")
                start = saved + len(rows)
                rows.extend(zip(pending[start:start + len(vectors)],
                                (vector.astype("<f4", copy=False).tobytes() for vector in vectors)))
                if len(rows) >= 512 or start + len(vectors) == len(pending):
                    with connection:
                        connection.executemany("INSERT OR IGNORE INTO embeddings VALUES (?, ?)", rows)
                    saved += len(rows)
                    rows.clear()
                    if saved % 8192 == 0 or saved == len(pending):
                        print(f"Сохранено {total - len(pending) + saved:,} из {total:,}", flush=True)
        print(f"Кэш готов: {cache}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Каталог локальных весов BGE-M3")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("csv", nargs="*", type=Path, default=[ROOT / "data/train.csv", ROOT / "data/test.csv"])
    args = parser.parse_args()
    if not args.model.is_dir() or args.threads < 1:
        parser.error("Укажите существующий каталог модели и положительное число потоков.")
    populate(args.csv, args.model, args.cache, args.threads)


if __name__ == "__main__":
    main()
