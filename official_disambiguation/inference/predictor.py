import os
from typing import List, Dict, Optional, Tuple

import numpy as np
import torch
from transformers import BertTokenizer

from ..model.bert_disambiguator import BertDisambiguator
from ..data.knowledge_base import KnowledgeBase
from ..index.faiss_index import FaissIndex
from ..config import config


class DisambiguationPredictor:
    def __init__(
        self,
        model: BertDisambiguator,
        tokenizer: BertTokenizer,
        knowledge_base: KnowledgeBase,
        faiss_index: Optional[FaissIndex] = None,
        device: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
        top_k: Optional[int] = None,
        max_seq_length: Optional[int] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.kb = knowledge_base
        self.faiss_index = faiss_index

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.confidence_threshold = confidence_threshold or config.confidence_threshold
        self.top_k = top_k or config.top_k
        self.max_seq_length = max_seq_length or config.max_seq_length

        self.model.to(self.device)
        self.model.eval()

    def predict(
        self,
        sentence: str,
        mention: str,
        candidates: Optional[List[Dict]] = None,
        use_faiss: bool = False,
        top_k: Optional[int] = None,
    ) -> Dict:
        top_k = top_k or self.top_k

        if candidates is None:
            if use_faiss and self.faiss_index is not None:
                candidates = self._retrieve_candidates_faiss(sentence, mention, top_k)
            else:
                candidates = self.kb.get_candidates_by_mention(mention)

        if not candidates:
            return {
                "mention": mention,
                "sentence": sentence,
                "candidates": [],
                "predictions": [],
                "best_prediction": None,
                "num_candidates": 0,
            }

        results = self._score_candidates(sentence, mention, candidates)

        predictions = sorted(results, key=lambda x: x["score"], reverse=True)

        for i, pred in enumerate(predictions):
            pred["rank"] = i + 1
            pred["above_threshold"] = pred["confidence"] >= self.confidence_threshold

        best = predictions[0] if predictions else None

        return {
            "mention": mention,
            "sentence": sentence,
            "candidates": candidates,
            "predictions": predictions[:top_k],
            "best_prediction": best,
            "num_candidates": len(candidates),
            "confidence_threshold": self.confidence_threshold,
        }

    def _score_candidates(
        self,
        sentence: str,
        mention: str,
        candidates: List[Dict],
    ) -> List[Dict]:
        candidate_texts = []
        for cand in candidates:
            cand_text = f"{cand.get('name', '')} {cand.get('description', '')} {cand.get('dynasty', '')}"
            candidate_texts.append(cand_text)

        sentences = [sentence] * len(candidates)

        encoded = self.tokenizer(
            sentences,
            candidate_texts,
            padding="max_length",
            truncation="longest_first",
            max_length=self.max_seq_length,
            return_tensors="pt",
        )

        input_ids = encoded["input_ids"].unsqueeze(0).to(self.device)
        attention_mask = encoded["attention_mask"].unsqueeze(0).to(self.device)
        token_type_ids = encoded["token_type_ids"].unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )

        scores = outputs["scores"].squeeze(0).cpu().numpy()
        probs = outputs["probs"].squeeze(0).cpu().numpy()

        results = []
        for i, cand in enumerate(candidates):
            results.append({
                "id": cand["id"],
                "name": cand.get("name", ""),
                "description": cand.get("description", ""),
                "dynasty": cand.get("dynasty", ""),
                "score": float(scores[i]),
                "confidence": float(probs[i]),
            })

        return results

    def _retrieve_candidates_faiss(
        self,
        sentence: str,
        mention: str,
        top_k: int,
    ) -> List[Dict]:
        if self.faiss_index is None:
            raise ValueError("FAISS index is not available for retrieval")

        text = f"{mention} {sentence}"

        encoded = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="pt",
        )

        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        token_type_ids = encoded["token_type_ids"].to(self.device)

        with torch.no_grad():
            outputs = self.model.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            pooled_output = outputs[1]

        query_vector = pooled_output.cpu().numpy()

        scores, ids = self.faiss_index.search(query_vector, k=top_k)

        candidates = []
        for i, official_id in enumerate(ids[0]):
            if official_id:
                official = self.kb.get_official(official_id)
                if official:
                    official = dict(official)
                    official["faiss_score"] = float(scores[0][i])
                    candidates.append(official)

        return candidates

    def batch_predict(
        self,
        samples: List[Dict],
        use_faiss: bool = False,
        top_k: Optional[int] = None,
    ) -> List[Dict]:
        results = []
        for sample in samples:
            result = self.predict(
                sentence=sample["sentence"],
                mention=sample["mention"],
                candidates=sample.get("candidates"),
                use_faiss=use_faiss,
                top_k=top_k,
            )
            results.append(result)
        return results

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        knowledge_base_path: Optional[str] = None,
        knowledge_base: Optional[KnowledgeBase] = None,
        faiss_index_path: Optional[str] = None,
        faiss_id_map_path: Optional[str] = None,
        device: Optional[str] = None,
    ) -> "DisambiguationPredictor":
        tokenizer = BertTokenizer.from_pretrained(model_path)
        model = BertDisambiguator.from_pretrained(model_path)

        if knowledge_base is None:
            kb_path = knowledge_base_path or config.knowledge_base_path
            knowledge_base = KnowledgeBase(kb_path)

        faiss_index = None
        if faiss_index_path and os.path.exists(faiss_index_path):
            faiss_index = FaissIndex(dimension=config.faiss_dim, index_type=config.faiss_index_type)
            id_map_path = faiss_id_map_path or config.faiss_id_map_path
            faiss_index.load(faiss_index_path, id_map_path)

        return cls(
            model=model,
            tokenizer=tokenizer,
            knowledge_base=knowledge_base,
            faiss_index=faiss_index,
            device=device,
        )
