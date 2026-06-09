import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import BertTokenizer

from official_disambiguation.config import config
from official_disambiguation.data.knowledge_base import KnowledgeBase
from official_disambiguation.data.preprocess import generate_dummy_data
from official_disambiguation.model.bert_disambiguator import BertDisambiguator
from official_disambiguation.index.faiss_index import FaissIndex


def main():
    parser = argparse.ArgumentParser(description="Build FAISS index for knowledge base")
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained model")
    parser.add_argument("--knowledge_base", type=str, default=config.knowledge_base_path, help="Path to knowledge base JSON")
    parser.add_argument("--index_path", type=str, default=config.faiss_index_path, help="Path to save FAISS index")
    parser.add_argument("--id_map_path", type=str, default=config.faiss_id_map_path, help="Path to save ID map")
    parser.add_argument("--index_type", type=str, default=config.faiss_index_type, help="FAISS index type (flat/l2)")
    parser.add_argument("--max_seq_length", type=int, default=config.max_seq_length, help="Max sequence length")
    parser.add_argument("--dimension", type=int, default=config.faiss_dim, help="Embedding dimension")
    parser.add_argument("--use_dummy_data", action="store_true", help="Generate dummy knowledge base first")
    args = parser.parse_args()

    if args.use_dummy_data:
        data_dir = os.path.dirname(args.knowledge_base)
        generate_dummy_data(data_dir)
        print("Dummy data generated.")

    print("Loading knowledge base...")
    kb = KnowledgeBase(args.knowledge_base)
    print(f"Loaded {len(kb)} officials.")

    print("Loading model and tokenizer...")
    tokenizer = BertTokenizer.from_pretrained(args.model_path)
    model = BertDisambiguator.from_pretrained(args.model_path)

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    print("Building FAISS index...")
    faiss_index = FaissIndex.build_from_knowledge_base(
        knowledge_base=kb,
        model=model,
        tokenizer=tokenizer,
        device=device,
        dimension=args.dimension,
        index_type=args.index_type,
        max_seq_length=args.max_seq_length,
    )

    print(f"Index built with {len(faiss_index)} vectors.")

    faiss_index.save(args.index_path, args.id_map_path)
    print(f"Index saved to: {args.index_path}")
    print(f"ID map saved to: {args.id_map_path}")


if __name__ == "__main__":
    main()
