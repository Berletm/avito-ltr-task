"""E5 cosine similarity for search results, cached by text batch."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


def build_scores(source, cache):
    import torch
    from sentence_transformers import SentenceTransformer

    cache.mkdir(parents=True, exist_ok=True)
    local = cache.parent / "e5"
    model = SentenceTransformer(str(local), local_files_only=True) if (local / "model.safetensors").exists() else SentenceTransformer(
        "intfloat/multilingual-e5-small", revision=REVISION
    )
    model.max_seq_length = 96
    if model.device.type == "cuda":
        model.half()
    print("E5", model.device, flush=True)

    # Deduplicate across CSV chunks without keeping all embeddings in RAM.
    vocab = {"query": {}, "title": {}}
    codes = []
    with pd.read_csv(source, usecols=list(vocab), chunksize=100_000,
                     dtype="string", keep_default_na=False) as reader:
        for chunk in reader:
            pair = []
            for name, mapping in vocab.items():
                ids, strings = pd.factorize(chunk[name].str.strip())
                lookup = np.array([mapping.setdefault(s, len(mapping)) for s in strings], dtype="int32")
                pair.append(lookup[ids])
            codes.append(np.column_stack(pair))
    rows = np.concatenate(codes)
    vectors = {}
    for name, prefix in [('query', 'query: '), ('title', 'passage: ')]:
        texts = list(vocab.pop(name))
        print(name, len(texts), flush=True)
        for start in range(0, len(texts), 20000):
            batch = [prefix + s for s in texts[start:start + 20000]]
            key = hashlib.sha256(repr((REVISION, 96, batch)).encode()).hexdigest()
            path = cache / (key + ".npy")
            if not path.exists():
                vec = model.encode(batch, batch_size=64, normalize_embeddings=True,
                                   show_progress_bar=False).astype("float16")
                tmp = path.with_suffix(".tmp.npy")
                np.save(tmp, vec)
                tmp.replace(path)
            if start == 0:
                vectors[name] = np.memmap(cache / (source.name + name + ".bin"), mode="w+",
                                          dtype="float16", shape=(len(texts), 384))
            vectors[name][start:start + len(batch)] = np.load(path)
            print(name, min(start + len(batch), len(texts)), flush=True)
    scores = np.empty(len(rows), dtype="float32")
    for start in range(0, len(rows), 8192):
        q, t = rows[start:start + 8192].T
        a = vectors["query"][q].astype("float32")
        b = vectors["title"][t].astype("float32")
        scores[start:start + len(q)] = np.einsum("ij,ij->i", a, b) / (
            np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return scores


def load_scores(source):
    source = Path(source)
    cache = source.parent.parent / ".cache" / ("semantic96-" + REVISION)
    with source.open("rb") as stream:
        key = hashlib.file_digest(stream, "sha256").hexdigest()
    path = cache / (key + ".npy")
    if not path.exists():
        scores = build_scores(source, cache)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, scores)
        tmp.replace(path)
    return np.load(path, mmap_mode="r")
