import json
from pathlib import Path

import numpy as np

STORE_FILE = Path(__file__).parent / "vector_store.json"


class VectorStore:
    def __init__(self):
        self.records = []      
        self.vectors = None    

    def add(self, records, vectors):
        self.records = records
        self.vectors = np.array(vectors, dtype=float)

    def save(self):
        data = [dict(r, embedding=list(v)) for r, v in zip(self.records, self.vectors)]
        STORE_FILE.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls):
        if not STORE_FILE.exists():
            raise SystemExit("Немає vector_store.json. Спершу запустіть task2_embeddings.py")
        data = json.loads(STORE_FILE.read_text(encoding="utf-8"))
        store = cls()
        store.add([{k: v for k, v in d.items() if k != "embedding"} for d in data],
                  [d["embedding"] for d in data])
        return store

    def search(self, query_vector, k=3):
        """Повертає k фрагментів, найбільш схожих на запит (за косинусною подібністю)."""
        q = np.array(query_vector, dtype=float)
        scores = self.vectors @ q / (np.linalg.norm(self.vectors, axis=1) * np.linalg.norm(q))
        best = np.argsort(scores)[::-1][:k]         
        return [dict(self.records[i], score=round(float(scores[i]), 3)) for i in best]
