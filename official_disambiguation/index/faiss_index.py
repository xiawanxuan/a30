import json
import os
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
from transformers import BertTokenizer

from ..model.bert_disambiguator import BertDisambiguator
from ..data.knowledge_base import KnowledgeBase
from ..config import config


class FaissIndex:
    def __init__(
        self,
        dimension: int = 768,
        index_type: str = "flat",
    ):
        self.dimension = dimension
        self.index_type = index_type
        self.index = None
        self.id_map: List[str] = []
        self._faiss = None

        self._import_faiss()

    def _import_faiss(self):
        try:
            import faiss
            self._faiss = faiss
        except ImportError:
            print("Warning: faiss not installed. Index operations will be unavailable.")
            print("Install with: pip install faiss-cpu or pip install faiss-gpu")

    def _check_faiss(self):
        if self._faiss is None:
            raise ImportError(
                "faiss is not installed. Please install it with: "
                "pip install faiss-cpu (CPU version) or pip install faiss-gpu (GPU version)"
            )

    def build_index(self, vectors: np.ndarray, ids: List[str]) -> None:
        self._check_faiss()

        if vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Vector dimension mismatch: expected {self.dimension}, got {vectors.shape[1]}"
            )

        vectors = vectors.astype(np.float32)

        if self.index_type == "flat":
            self.index = self._faiss.IndexFlatIP(self.dimension)
        elif self.index_type == "l2":
            self.index = self._faiss.IndexFlatL2(self.dimension)
        else:
            raise ValueError(f"Unsupported index type: {self.index_type}")

        if self.index_type == "flat":
            self._faiss.normalize_L2(vectors)

        self.index.add(vectors)
        self.id_map = ids

    def search(self, query_vectors: np.ndarray, k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        self._check_faiss()

        if self.index is None:
            raise RuntimeError("Index has not been built yet. Call build_index first.")

        query_vectors = query_vectors.astype(np.float32)

        if self.index_type == "flat":
            self._faiss.normalize_L2(query_vectors)

        scores, indices = self.index.search(query_vectors, min(k, len(self.id_map)))

        result_ids = np.array([
            [self.id_map[idx] if idx >= 0 and idx < len(self.id_map) else "" for idx in row]
            for row in indices
        ])

        return scores, result_ids

    def add(self, vectors: np.ndarray, ids: List[str]) -> None:
        self._check_faiss()

        if self.index is None:
            self.build_index(vectors, ids)
            return

        vectors = vectors.astype(np.float32)
        if self.index_type == "flat":
            self._faiss.normalize_L2(vectors)

        self.index.add(vectors)
        self.id_map.extend(ids)

    def save(self, index_path: str, id_map_path: str) -> None:
        self._check_faiss()

        if self.index is None:
            raise RuntimeError("Index has not been built yet.")

        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        os.makedirs(os.path.dirname(id_map_path), exist_ok=True)

        self._faiss.write_index(self.index, index_path)

        with open(id_map_path, "w", encoding="utf-8") as f:
            json.dump(self.id_map, f, ensure_ascii=False, indent=2)

    def load(self, index_path: str, id_map_path: str) -> None:
        self._check_faiss()

        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Index file not found: {index_path}")
        if not os.path.exists(id_map_path):
            raise FileNotFoundError(f"ID map file not found: {id_map_path}")

        self.index = self._faiss.read_index(index_path)

        with open(id_map_path, "r", encoding="utf-8") as f:
            self.id_map = json.load(f)

    def __len__(self) -> int:
        return len(self.id_map) if self.id_map else 0

    @classmethod
    def build_from_knowledge_base(
        cls,
        knowledge_base: KnowledgeBase,
        model: BertDisambiguator,
        tokenizer: BertTokenizer,
        device: Optional[str] = None,
        dimension: int = 768,
        index_type: str = "flat",
        max_seq_length: int = 256,
    ) -> "FaissIndex":
        faiss_index = cls(dimension=dimension, index_type=index_type)

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()

        all_vectors = []
        all_ids = []

        officials = knowledge_base.get_all_officials()

        with torch.no_grad():
            for official in officials:
                text = f"{official.get('name', '')} {official.get('description', '')} {official.get('dynasty', '')}"

                encoded = tokenizer(
                    text,
                    padding="max_length",
                    truncation=True,
                    max_length=max_seq_length,
                    return_tensors="pt",
                )

                input_ids = encoded["input_ids"].to(device)
                attention_mask = encoded["attention_mask"].to(device)
                token_type_ids = encoded["token_type_ids"].to(device)

                outputs = model.bert(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )

                pooled_output = outputs[1]
                vector = pooled_output.squeeze(0).cpu().numpy()

                all_vectors.append(vector)
                all_ids.append(official["id"])

        vectors_array = np.array(all_vectors).astype(np.float32)
        faiss_index.build_index(vectors_array, all_ids)

        return faiss_index
