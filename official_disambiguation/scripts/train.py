import argparse
import os
import sys
import random
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import BertTokenizer
from official_disambiguation.config import config
from official_disambiguation.data.knowledge_base import KnowledgeBase
from official_disambiguation.data.dataset import DisambiguationDataset
from official_disambiguation.data.preprocess import generate_dummy_data
from official_disambiguation.model.bert_disambiguator import BertDisambiguator
from official_disambiguation.model.trainer import Trainer


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="Train the official title disambiguation model")
    parser.add_argument("--knowledge_base", type=str, default=config.knowledge_base_path, help="Path to knowledge base JSON")
    parser.add_argument("--train_data", type=str, default=config.train_data_path, help="Path to training data JSON")
    parser.add_argument("--eval_data", type=str, default=config.eval_data_path, help="Path to evaluation data JSON")
    parser.add_argument("--output_dir", type=str, default=config.model_save_dir, help="Directory to save model")
    parser.add_argument("--model_name", type=str, default=config.bert_model_name, help="BERT model name")
    parser.add_argument("--max_seq_length", type=int, default=config.max_seq_length, help="Max sequence length")
    parser.add_argument("--batch_size", type=int, default=config.train_batch_size, help="Training batch size")
    parser.add_argument("--eval_batch_size", type=int, default=config.eval_batch_size, help="Evaluation batch size")
    parser.add_argument("--learning_rate", type=float, default=config.learning_rate, help="Learning rate")
    parser.add_argument("--num_epochs", type=int, default=config.num_train_epochs, help="Number of training epochs")
    parser.add_argument("--seed", type=int, default=config.seed, help="Random seed")
    parser.add_argument("--use_dummy_data", action="store_true", help="Generate and use dummy data for testing")
    args = parser.parse_args()

    set_seed(args.seed)

    if args.use_dummy_data:
        data_dir = os.path.dirname(args.knowledge_base)
        generate_dummy_data(data_dir)
        print("Dummy data generated.")

    print("Loading knowledge base...")
    kb = KnowledgeBase(args.knowledge_base)
    print(f"Loaded {len(kb)} officials.")

    print("Loading tokenizer and model...")
    tokenizer = BertTokenizer.from_pretrained(args.model_name)
    model = BertDisambiguator.from_pretrained(args.model_name)

    print("Loading training dataset...")
    train_dataset = DisambiguationDataset(
        data_path=args.train_data,
        knowledge_base=kb,
        tokenizer=tokenizer,
        max_seq_length=args.max_seq_length,
        mode="train",
    )
    print(f"Train samples: {len(train_dataset)}")

    eval_dataset = None
    if os.path.exists(args.eval_data):
        print("Loading evaluation dataset...")
        eval_dataset = DisambiguationDataset(
            data_path=args.eval_data,
            knowledge_base=kb,
            tokenizer=tokenizer,
            max_seq_length=args.max_seq_length,
            mode="eval",
        )
        print(f"Eval samples: {len(eval_dataset)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    trainer = Trainer(model, tokenizer, kb, device=device)

    print("Starting training...")
    results = trainer.train(
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        output_dir=args.output_dir,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )

    print("\nTraining completed!")
    print(f"Best accuracy: {results['best_accuracy']:.4f}")
    print(f"Model saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
