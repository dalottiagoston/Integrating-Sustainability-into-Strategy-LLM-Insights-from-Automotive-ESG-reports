import json
import numpy as np
from sentence_transformers import SentenceTransformer

class GlossaryHelper:
    def __init__(self, glossary_path, model_name="BAAI/bge-large-en-v1.5"):
        self.model = SentenceTransformer(model_name)
        with open(glossary_path, "r", encoding="utf-8") as f:
            self.entries = json.load(f)

        texts = [e["term"] + ": " + e["definition"] for e in self.entries]
        self.embeddings = self.model.encode(texts, normalize_embeddings=True)

    def find_relevant(self, query, top_k=5, threshold=0.35):
        q_emb = self.model.encode([query], normalize_embeddings=True)[0]
        sims = np.dot(self.embeddings, q_emb)

        idxs = sims.argsort()[::-1][:top_k]
        results = []
        for i in idxs:
            if sims[i] < threshold:
                continue
            results.append(self.entries[i])
        return results
