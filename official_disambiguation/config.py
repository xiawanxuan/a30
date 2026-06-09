import os
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Config:
    base_dir: str = os.path.dirname(os.path.abspath(__file__))

    bert_model_name: str = "bert-base-chinese"
    max_seq_length: int = 256
    hidden_size: int = 768

    train_batch_size: int = 16
    eval_batch_size: int = 32
    learning_rate: float = 2e-5
    num_train_epochs: int = 3
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    dropout_prob: float = 0.1
    margin: float = 0.5

    knowledge_base_path: str = os.path.join(base_dir, "data", "knowledge_base.json")
    train_data_path: str = os.path.join(base_dir, "data", "train_data.json")
    eval_data_path: str = os.path.join(base_dir, "data", "eval_data.json")

    model_save_dir: str = os.path.join(base_dir, "checkpoints")
    faiss_index_path: str = os.path.join(base_dir, "index", "faiss_index.bin")
    faiss_id_map_path: str = os.path.join(base_dir, "index", "id_map.json")

    faiss_index_type: str = "flat"
    faiss_dim: int = 768

    top_k: int = 5
    confidence_threshold: float = 0.5

    device: str = "cuda"
    seed: int = 42

    gradio_server_name: str = "0.0.0.0"
    gradio_server_port: int = 7860


config = Config()
