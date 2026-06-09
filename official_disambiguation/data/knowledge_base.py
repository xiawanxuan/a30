import json
import os
from typing import Dict, List, Optional


class KnowledgeBase:
    def __init__(self, kb_path: Optional[str] = None):
        self.kb_path = kb_path
        self.officials: Dict[str, Dict] = {}
        self.alias_to_ids: Dict[str, List[str]] = {}

        if kb_path and os.path.exists(kb_path):
            self.load(kb_path)

    def load(self, kb_path: str) -> None:
        with open(kb_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for item in data:
            official_id = item["id"]
            self.officials[official_id] = item

            name = item.get("name", "")
            aliases = item.get("aliases", [])

            all_names = [name] + aliases
            for alias in all_names:
                if alias:
                    if alias not in self.alias_to_ids:
                        self.alias_to_ids[alias] = []
                    if official_id not in self.alias_to_ids[alias]:
                        self.alias_to_ids[alias].append(official_id)

    def save(self, kb_path: Optional[str] = None) -> None:
        save_path = kb_path or self.kb_path
        if not save_path:
            raise ValueError("No knowledge base path specified")

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(list(self.officials.values()), f, ensure_ascii=False, indent=2)

    def get_official(self, official_id: str) -> Optional[Dict]:
        return self.officials.get(official_id)

    def get_candidates_by_mention(self, mention: str) -> List[Dict]:
        candidate_ids = self.alias_to_ids.get(mention, [])
        return [self.officials[cid] for cid in candidate_ids]

    def get_all_officials(self) -> List[Dict]:
        return list(self.officials.values())

    def add_official(self, official: Dict) -> None:
        official_id = official["id"]
        self.officials[official_id] = official

        name = official.get("name", "")
        aliases = official.get("aliases", [])
        all_names = [name] + aliases

        for alias in all_names:
            if alias:
                if alias not in self.alias_to_ids:
                    self.alias_to_ids[alias] = []
                if official_id not in self.alias_to_ids[alias]:
                    self.alias_to_ids[alias].append(official_id)

    def __len__(self) -> int:
        return len(self.officials)

    def __contains__(self, official_id: str) -> bool:
        return official_id in self.officials
