"""Сходство запроса и заголовка по нормализованным векторам BGE-M3."""
import numpy as np
import pandas as pd


def encode_batches(texts, model_path, threads, offline=False):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(threads)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=offline)
    model = AutoModel.from_pretrained(model_path, local_files_only=offline).eval().to(device)
    if device == "mps":
        model.half()
    batch_size = 128 if device == "mps" else 32
    print(f"BGE-M3: {len(texts):,} текстов, {device}", flush=True)
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(texts[start:start + batch_size], return_tensors="pt",
                              padding=True, truncation=True, max_length=128).to(device)
            pooled = model(**batch).last_hidden_state[:, 0]
            yield torch.nn.functional.normalize(pooled.float()).cpu().numpy()


def semantic_score(frame, model_path, threads, offline=False):
    unique = pd.Index(pd.concat([frame["query"], frame["title"]]).dropna().unique())
    order = np.argsort(unique.str.len(), kind="stable")
    offset = 0
    for batch in encode_batches(unique[order].tolist(), model_path, threads, offline):
        if offset == 0:
            vectors = np.empty((len(unique), batch.shape[1]), dtype=np.float32)
        vectors[order[offset:offset + len(batch)]] = batch
        offset += len(batch)
    if not len(unique):
        return np.full(len(frame), np.nan)
    return cosine_scores(frame, unique, vectors)


def cosine_scores(frame, unique, vectors):
    q, t = unique.get_indexer(frame["query"]), unique.get_indexer(frame["title"])
    score = np.full(len(frame), np.nan)
    for start in range(0, len(frame), 2048):
        ids = np.arange(start, min(start + 2048, len(frame)))
        ids = ids[(q[ids] >= 0) & (t[ids] >= 0)]
        score[ids] = np.einsum("ij,ij->i", vectors[q[ids]], vectors[t[ids]])
    return score
