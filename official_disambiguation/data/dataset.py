import json
import os
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer

from .knowledge_base import KnowledgeBase


class DisambiguationDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        knowledge_base: KnowledgeBase,
        tokenizer: BertTokenizer,
        max_seq_length: int = 256,
        mode: str = "train",
    ):
        self.data_path = data_path
        self.kb = knowledge_base
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.mode = mode

        self.samples = self._load_data()

    def _load_data(self) -> List[Dict]:
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file not found: {self.data_path}")

        with open(self.data_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        samples = []
        for item in data:
            sentence = item["sentence"]
            mention = item["mention"]
            start_idx = item.get("start_idx")
            end_idx = item.get("end_idx")

            candidates = self.kb.get_candidates_by_mention(mention)

            if self.mode == "train":
                label_id = item.get("label_id")
                if label_id is None:
                    continue

                label_idx = None
                for i, cand in enumerate(candidates):
                    if cand["id"] == label_id:
                        label_idx = i
                        break

                if label_idx is None:
                    continue

                samples.append({
                    "sentence": sentence,
                    "mention": mention,
                    "start_idx": start_idx,
                    "end_idx": end_idx,
                    "candidates": candidates,
                    "label_idx": label_idx,
                    "label_id": label_id,
                })
            else:
                samples.append({
                    "sentence": sentence,
                    "mention": mention,
                    "start_idx": start_idx,
                    "end_idx": end_idx,
                    "candidates": candidates,
                    "label_id": item.get("label_id"),
                })

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        return self._process_sample(sample)

    def _process_sample(self, sample: Dict) -> Dict:
        sentence = sample["sentence"]
        mention = sample["mention"]
        candidates = sample["candidates"]

        all_texts = []
        for cand in candidates:
            cand_text = f"{cand.get('name', '')} {cand.get('description', '')}"
            all_texts.append(cand_text)

        encoded = self.tokenizer(
            [sentence] * len(candidates),
            all_texts,
            padding="max_length",
            truncation="longest_first",
            max_length=self.max_seq_length,
            return_tensors="pt",
        )

        result = {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "token_type_ids": encoded["token_type_ids"],
            "num_candidates": len(candidates),
            "candidate_ids": [c["id"] for c in candidates],
        }

        if self.mode == "train":
            result["label_idx"] = sample["label_idx"]
            result["label_id"] = sample["label_id"]
        else:
            if "label_id" in sample:
                result["label_id"] = sample["label_id"]

        return result


def collate_fn(batch: List[Dict]) -> Dict:
    max_candidates = max(item["num_candidates"] for item in batch)
    batch_size = len(batch)
    seq_len = batch[0]["input_ids"].size(1)

    input_ids = torch.zeros(batch_size, max_candidates, seq_len, dtype=torch.long)
    attention_mask = torch.zeros(batch_size, max_candidates, seq_len, dtype=torch.long)
    token_type_ids = torch.zeros(batch_size, max_candidates, seq_len, dtype=torch.long)
    candidate_mask = torch.zeros(batch_size, max_candidates, dtype=torch.float)

    all_candidate_ids = []
    all_label_ids = []
    all_label_idxs = []

    for i, item in enumerate(batch):
        num_cands = item["num_candidates"]

        input_ids[i, :num_cands] = item["input_ids"]
        attention_mask[i, :num_cands] = item["attention_mask"]
        token_type_ids[i, :num_cands] = item["token_type_ids"]
        candidate_mask[i, :num_cands] = 1.0

        all_candidate_ids.append(item["candidate_ids"])
        if "label_id" in item:
            all_label_ids.append(item["label_id"])
        if "label_idx" in item:
            all_label_idxs.append(item["label_idx"])

    result = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": token_type_ids,
        "candidate_mask": candidate_mask,
        "candidate_ids": all_candidate_ids,
    }

    if all_label_idxs:
        result["label_idx"] = torch.tensor(all_label_idxs, dtype=torch.long)
    if all_label_ids:
        result["label_id"] = all_label_ids

    return result
