import json
import os
import random
from typing import List, Dict

from .knowledge_base import KnowledgeBase


DUMMY_OFFICIALS = [
    {
        "id": "OFF001",
        "name": "丞相",
        "aliases": ["宰相", "相国", "丞相位"],
        "description": "中国古代最高行政长官，辅佐皇帝总理百政，为百官之长。",
        "dynasty": "通用",
        "rank": "正一品",
    },
    {
        "id": "OFF002",
        "name": "丞相",
        "aliases": ["左丞相", "右丞相"],
        "description": "汉代设置的丞相官职，分为左右丞相，共同辅佐皇帝处理政务。",
        "dynasty": "汉代",
        "rank": "正一品",
    },
    {
        "id": "OFF003",
        "name": "尚书令",
        "aliases": ["尚书", "中台"],
        "description": "尚书省的长官，负责执行国家政令，为宰相之一。",
        "dynasty": "唐代",
        "rank": "正二品",
    },
    {
        "id": "OFF004",
        "name": "中书令",
        "aliases": ["紫微令", "右相"],
        "description": "中书省的长官，负责起草皇帝诏令，为宰相之一。",
        "dynasty": "唐代",
        "rank": "正二品",
    },
    {
        "id": "OFF005",
        "name": "侍中",
        "aliases": ["门下侍中", "左相"],
        "description": "门下省的长官，负责审核诏令，为宰相之一。",
        "dynasty": "唐代",
        "rank": "正二品",
    },
    {
        "id": "OFF006",
        "name": "刺史",
        "aliases": ["州牧", "郡守"],
        "description": "州一级的最高行政长官，负责一州的民政、军事等事务。",
        "dynasty": "汉代",
        "rank": "从三品",
    },
    {
        "id": "OFF007",
        "name": "刺史",
        "aliases": ["刺使", "州刺史"],
        "description": "唐代州级行政长官，负责一州的行政事务。",
        "dynasty": "唐代",
        "rank": "正四品下",
    },
    {
        "id": "OFF008",
        "name": "太守",
        "aliases": ["郡守", "府尹"],
        "description": "郡一级的最高行政长官，负责一郡的政务。",
        "dynasty": "汉代",
        "rank": "从四品",
    },
    {
        "id": "OFF009",
        "name": "知府",
        "aliases": ["太守", "府尊"],
        "description": "府一级的最高行政长官，负责一府的民政、司法等事务。",
        "dynasty": "明清",
        "rank": "正四品",
    },
    {
        "id": "OFF010",
        "name": "知县",
        "aliases": ["县令", "县太爷"],
        "description": "县一级的最高行政长官，负责一县的所有政务。",
        "dynasty": "明清",
        "rank": "正七品",
    },
    {
        "id": "OFF011",
        "name": "太尉",
        "aliases": ["大司马", "上公"],
        "description": "全国最高军事长官，掌管天下兵马。",
        "dynasty": "秦汉",
        "rank": "正一品",
    },
    {
        "id": "OFF012",
        "name": "御史大夫",
        "aliases": ["大司空", "亚相"],
        "description": "最高监察长官，负责监察百官，为三公之一。",
        "dynasty": "秦汉",
        "rank": "从一品",
    },
    {
        "id": "OFF013",
        "name": "六部尚书",
        "aliases": ["尚书", "部堂"],
        "description": "六部的最高长官，分掌吏、户、礼、兵、刑、工六部事务。",
        "dynasty": "隋唐明清",
        "rank": "正二品",
    },
    {
        "id": "OFF014",
        "name": "侍郎",
        "aliases": ["少常伯", "贰卿"],
        "description": "六部的副长官，协助尚书处理部务。",
        "dynasty": "隋唐明清",
        "rank": "正三品",
    },
    {
        "id": "OFF015",
        "name": "郎中",
        "aliases": ["郎官", "大夫"],
        "description": "六部各司的长官，负责具体事务的执行。",
        "dynasty": "隋唐明清",
        "rank": "正五品",
    },
]

DUMMY_TRAIN_SAMPLES = [
    {
        "sentence": "诸葛亮在蜀国担任丞相，辅佐刘备建立蜀汉政权。",
        "mention": "丞相",
        "start_idx": 9,
        "end_idx": 11,
        "label_id": "OFF001",
    },
    {
        "sentence": "汉代的左右丞相制度在汉武帝时期得到了进一步完善。",
        "mention": "丞相",
        "start_idx": 4,
        "end_idx": 6,
        "label_id": "OFF002",
    },
    {
        "sentence": "唐太宗任命魏征为侍中，让他负责门下省的审核工作。",
        "mention": "侍中",
        "start_idx": 8,
        "end_idx": 10,
        "label_id": "OFF005",
    },
    {
        "sentence": "尚书令是唐代三省六部制中的重要官职。",
        "mention": "尚书令",
        "start_idx": 0,
        "end_idx": 3,
        "label_id": "OFF003",
    },
    {
        "sentence": "中书令负责起草皇帝的诏令，是唐代重要的中枢官职。",
        "mention": "中书令",
        "start_idx": 0,
        "end_idx": 3,
        "label_id": "OFF004",
    },
    {
        "sentence": "汉武帝时期，刺史负责监察地方官员的行为。",
        "mention": "刺史",
        "start_idx": 5,
        "end_idx": 7,
        "label_id": "OFF006",
    },
    {
        "sentence": "唐代的刺史是州级行政长官，管理一州的大小事务。",
        "mention": "刺史",
        "start_idx": 3,
        "end_idx": 5,
        "label_id": "OFF007",
    },
    {
        "sentence": "太守在汉代是郡的最高行政长官。",
        "mention": "太守",
        "start_idx": 0,
        "end_idx": 2,
        "label_id": "OFF008",
    },
    {
        "sentence": "明朝的知府负责管理一府的民政和司法事务。",
        "mention": "知府",
        "start_idx": 3,
        "end_idx": 5,
        "label_id": "OFF009",
    },
    {
        "sentence": "知县是县级行政长官，负责全县的治理工作。",
        "mention": "知县",
        "start_idx": 0,
        "end_idx": 2,
        "label_id": "OFF010",
    },
    {
        "sentence": "太尉是秦汉时期全国最高的军事长官。",
        "mention": "太尉",
        "start_idx": 0,
        "end_idx": 2,
        "label_id": "OFF011",
    },
    {
        "sentence": "御史大夫负责监察百官，是三公之一。",
        "mention": "御史大夫",
        "start_idx": 0,
        "end_idx": 4,
        "label_id": "OFF012",
    },
    {
        "sentence": "六部尚书是隋唐时期重要的中央官职。",
        "mention": "六部尚书",
        "start_idx": 0,
        "end_idx": 4,
        "label_id": "OFF013",
    },
    {
        "sentence": "侍郎是六部的副长官，协助尚书处理政务。",
        "mention": "侍郎",
        "start_idx": 0,
        "end_idx": 2,
        "label_id": "OFF014",
    },
    {
        "sentence": "郎中是六部各司的主官，负责具体行政事务。",
        "mention": "郎中",
        "start_idx": 0,
        "end_idx": 2,
        "label_id": "OFF015",
    },
]

DUMMY_EVAL_SAMPLES = [
    {
        "sentence": "这位丞相在朝廷中拥有很高的威望。",
        "mention": "丞相",
        "start_idx": 2,
        "end_idx": 4,
        "label_id": "OFF001",
    },
    {
        "sentence": "唐代的刺史制度对地方治理起到了重要作用。",
        "mention": "刺史",
        "start_idx": 3,
        "end_idx": 5,
        "label_id": "OFF007",
    },
    {
        "sentence": "作为知府，他必须公正廉洁地处理政务。",
        "mention": "知府",
        "start_idx": 2,
        "end_idx": 4,
        "label_id": "OFF009",
    },
]


def generate_dummy_data(output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)

    kb_path = os.path.join(output_dir, "knowledge_base.json")
    train_path = os.path.join(output_dir, "train_data.json")
    eval_path = os.path.join(output_dir, "eval_data.json")

    with open(kb_path, "w", encoding="utf-8") as f:
        json.dump(DUMMY_OFFICIALS, f, ensure_ascii=False, indent=2)

    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(DUMMY_TRAIN_SAMPLES, f, ensure_ascii=False, indent=2)

    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(DUMMY_EVAL_SAMPLES, f, ensure_ascii=False, indent=2)

    print(f"Knowledge base saved to: {kb_path}")
    print(f"Train data saved to: {train_path}")
    print(f"Eval data saved to: {eval_path}")
