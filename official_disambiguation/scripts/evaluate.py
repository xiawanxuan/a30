import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import BertTokenizer

from official_disambiguation.config import config
from official_disambiguation.data.knowledge_base import KnowledgeBase
from official_disambiguation.data.dataset import DisambiguationDataset
from official_disambiguation.model.bert_disambiguator import BertDisambiguator
from official_disambiguation.model.trainer import Trainer


def main():
    parser = argparse.ArgumentParser(description="Evaluate the official title disambiguation model")
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained model")
    parser.add_argument("--knowledge_base", type=str, default=config.knowledge_base_path, help="Path to knowledge base JSON")
    parser.add_argument("--eval_data", type=str, default=config.eval_data_path, help="Path to evaluation data JSON")
    parser.add_argument("--max_seq_length", type=int, default=config.max_seq_length, help="Max sequence length")
    parser.add_argument("--batch_size", type=int, default=config.eval_batch_size, help="Evaluation batch size")
    args = parser.parse_args()

    print("Loading knowledge base...")
    kb = KnowledgeBase(args.knowledge_base)
    print(f"Loaded {len(kb)} officials.")

    print("Loading model and tokenizer...")
    tokenizer = BertTokenizer.from_pretrained(args.model_path)
    model = BertDisambiguator.from_pretrained(args.model_path)

    print("Loading evaluation dataset...")
    eval_dataset = DisambiguationDataset(
        data_path=args.eval_data,
        knowledge_base=kb,
        tokenizer=tokenizer,
        max_seq_length=args.max_seq_length,
        mode="eval",
    )
    print(f"Eval samples: {len(eval_dataset)}")

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    trainer = Trainer(model, tokenizer, kb, device=device)

    print("Running evaluation...")
    results = trainer.evaluate(eval_dataset, batch_size=args.batch_size)

    print("\nEvaluation Results:")
    print(f"  Accuracy: {results['accuracy']:.4f}")
    print(f"  Average Confidence: {results['avg_confidence']:.4f}")
    print(f"  Total Samples: {results['total_samples']}")
    print(f"  Correct Predictions: {results['correct']}")


if __name__ == "__main__":
    main()
