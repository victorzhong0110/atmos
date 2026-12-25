"""Optional E02 baseline. Run from benchmarks: python embedding.py.
Install sentence-transformers and numpy first. Model download required once.
Projection is random and fixed, not a learned semantic-to-motion mapping.
"""
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from replay import TRACES, replay, metrics

def main():
    model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu")
    dim = model.get_sentence_embedding_dimension()
    rng = np.random.default_rng(42)
    projection = rng.normal(size=(dim, 8))
    projection /= np.linalg.norm(projection, axis=0)
    def encode(prefix):
        vector = model.encode(prefix, normalize_embeddings=True, show_progress_bar=False)
        return np.tanh(vector @ projection * np.sqrt(dim)).tolist()
    encode("warmup")
    results = []
    for i, trace in enumerate(TRACES):
        history, latency = replay(trace, encode)
        results.append({"trace": i, **metrics(history), "median_encode_ms": float(np.median(latency)), "p95_encode_ms": float(np.percentile(latency, 95))})
    print(json.dumps(results, indent=2))
if __name__ == "__main__":
    main()
