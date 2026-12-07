"""Offline: embed every shelter descriptor once, the indexing step of RAG.

    uv run build_index.py                 # Vertex AI embeddings (needs gcloud credentials)
    EMBEDDER=spacy uv run build_index.py  # offline stand-in, for tests

A descriptor is breed + colors ("Labrador Retriever, Black and White"). Thousands of animals share a few
thousand descriptors, so we embed the distinct strings, not the animals: one batch call per 200 strings.
Writes data/descriptor_vectors_<embedder>.npz, which finder.VectorStore loads at startup.
Rerun after build_db.py refreshes the data.
"""
import sys
import time

import numpy as np

import finder


def main():
    embedder = finder.make_embedder(sys.argv[1] if len(sys.argv) > 1 else None)
    texts = sorted(set(finder.corpus().descriptor))
    t0 = time.perf_counter()
    vectors = embedder.embed(texts)
    path = finder.VECTORS_PATH.with_name(f"{finder.VECTORS_PATH.stem}_{embedder.name}.npz")
    np.savez_compressed(path, texts=np.array(texts), vectors=vectors, model=np.array(embedder.model_id()),
                        snapshot=np.array(finder.latest_intake_date().isoformat()))
    print(f"{len(texts):,} descriptors, {vectors.shape[1]} dims, {time.perf_counter() - t0:.1f}s -> {path}")


if __name__ == "__main__":
    main()
