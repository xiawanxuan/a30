import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import BertTokenizer, get_linear_schedule_with_warmup
from transformers import AdamW

from .bert_disambiguator import BertDisambiguator
from ..data.dataset import DisambiguationDataset, collate_fn
from ..data.knowledge_base import KnowledgeBase
from ..config import config


class Trainer:
    def __init__(
        self,
        model: BertDisambiguator,
        tokenizer: BertTokenizer,
        knowledge_base: KnowledgeBase,
        device: Optional[str] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.kb = knowledge_base
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def train(
        self,
        train_dataset: DisambiguationDataset,
        eval_dataset: Optional[DisambiguationDataset] = None,
        output_dir: Optional[str] = None,
        num_epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        learning_rate: Optional[float] = None,
        warmup_ratio: Optional[float] = None,
        weight_decay: Optional[float] = None,
        max_grad_norm: Optional[float] = None,
        save_best: bool = True,
    ) -> Dict:
        output_dir = output_dir or config.model_save_dir
        num_epochs = num_epochs or config.num_train_epochs
        batch_size = batch_size or config.train_batch_size
        learning_rate = learning_rate or config.learning_rate
        warmup_ratio = warmup_ratio or config.warmup_ratio
        weight_decay = weight_decay or config.weight_decay
        max_grad_norm = max_grad_norm or config.max_grad_norm

        os.makedirs(output_dir, exist_ok=True)

        train_dataloader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_fn,
        )

        total_steps = len(train_dataloader) * num_epochs
        warmup_steps = int(total_steps * warmup_ratio)

        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in self.model.named_parameters() if not any(nd in n for nd in no_decay)],
                "weight_decay": weight_decay,
            },
            {
                "params": [p for n, p in self.model.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]

        optimizer = AdamW(optimizer_grouped_parameters, lr=learning_rate)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        best_acc = 0.0
        training_stats = []

        for epoch in range(num_epochs):
            self.model.train()
            total_loss = 0.0
            num_batches = 0

            progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}")
            for batch in progress_bar:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                token_type_ids = batch["token_type_ids"].to(self.device)
                candidate_mask = batch["candidate_mask"].to(self.device)
                labels = batch["label_idx"].to(self.device)

                self.model.zero_grad()

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    candidate_mask=candidate_mask,
                    labels=labels,
                )

                loss = outputs["loss"]
                loss.backward()

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)

                optimizer.step()
                scheduler.step()

                total_loss += loss.item()
                num_batches += 1

                progress_bar.set_postfix({"loss": loss.item()})

            avg_loss = total_loss / num_batches

            eval_results = {}
            if eval_dataset is not None:
                eval_results = self.evaluate(eval_dataset, batch_size=config.eval_batch_size)

            epoch_stats = {
                "epoch": epoch + 1,
                "train_loss": avg_loss,
                **eval_results,
            }
            training_stats.append(epoch_stats)

            print(f"Epoch {epoch + 1}/{num_epochs} - Train Loss: {avg_loss:.4f}", end="")
            if eval_results:
                print(f" - Eval Acc: {eval_results.get('accuracy', 0):.4f}", end="")
            print()

            if save_best and eval_dataset is not None:
                current_acc = eval_results.get("accuracy", 0.0)
                if current_acc > best_acc:
                    best_acc = current_acc
                    self.save_model(output_dir)
                    print(f"  Best model saved with accuracy: {best_acc:.4f}")

        if not save_best or eval_dataset is None:
            self.save_model(output_dir)

        return {
            "best_accuracy": best_acc,
            "training_stats": training_stats,
        }

    def evaluate(
        self,
        eval_dataset: DisambiguationDataset,
        batch_size: Optional[int] = None,
    ) -> Dict:
        batch_size = batch_size or config.eval_batch_size

        eval_dataloader = DataLoader(
            eval_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_fn,
        )

        self.model.eval()

        total_correct = 0
        total_samples = 0
        all_confidences = []
        all_predictions = []
        all_labels = []

        with torch.no_grad():
            for batch in tqdm(eval_dataloader, desc="Evaluating"):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                token_type_ids = batch["token_type_ids"].to(self.device)
                candidate_mask = batch["candidate_mask"].to(self.device)
                labels = batch["label_idx"].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    candidate_mask=candidate_mask,
                )

                probs = outputs["probs"]
                predictions = torch.argmax(probs, dim=-1)
                confidences = torch.max(probs, dim=-1)[0]

                correct = (predictions == labels).sum().item()
                total_correct += correct
                total_samples += labels.size(0)

                all_predictions.extend(predictions.cpu().tolist())
                all_confidences.extend(confidences.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())

        accuracy = total_correct / total_samples if total_samples > 0 else 0.0
        avg_confidence = np.mean(all_confidences) if all_confidences else 0.0

        return {
            "accuracy": accuracy,
            "avg_confidence": avg_confidence,
            "total_samples": total_samples,
            "correct": total_correct,
        }

    def save_model(self, output_dir: str) -> None:
        os.makedirs(output_dir, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        knowledge_base: KnowledgeBase,
        device: Optional[str] = None,
    ) -> "Trainer":
        tokenizer = BertTokenizer.from_pretrained(model_path)
        model = BertDisambiguator.from_pretrained(model_path)
        return cls(model, tokenizer, knowledge_base, device=device)
