# src/data.py
from typing import List, Dict, Optional, Iterable, Tuple
import json
import csv
import random
from pathlib import Path

try:
    from datasets import load_dataset as hf_load_dataset  # optional
    _HAS_HF = True
except Exception:
    _HAS_HF = False

from .utils import extract_gold_answer


def _read_jsonl(path: str) -> Iterable[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _read_csv(path: str, problem_col: str, solution_col: str) -> Iterable[Dict]:
    with open(path, newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            yield {"problem": row.get(problem_col, ""), "solution": row.get(solution_col, "")}


def load_from_jsonl(path: str, problem_key: str = "problem", solution_key: str = "solution",
                    keep_empty: bool = False) -> List[Dict]:
    ret = []
    for obj in _read_jsonl(path):
        problem = obj.get(problem_key, "").strip() if isinstance(obj.get(problem_key, ""), str) else ""
        solution = obj.get(solution_key, "").strip() if isinstance(obj.get(solution_key, ""), str) else ""
        if (not problem or not solution) and not keep_empty:
            continue
        ret.append({"problem": problem, "solution": solution})
    return ret


def load_from_csv(path: str, problem_col: str = "problem", solution_col: str = "solution",
                  keep_empty: bool = False) -> List[Dict]:
    ret = []
    for obj in _read_csv(path, problem_col, solution_col):
        problem = obj.get("problem", "").strip()
        solution = obj.get("solution", "").strip()
        if (not problem or not solution) and not keep_empty:
            continue
        ret.append({"problem": problem, "solution": solution})
    return ret


def load_hf_dataset(dataset_name_or_path: str, split: str = "train",
                    problem_key: str = "problem", solution_key: str = "solution",
                    keep_empty: bool = False, max_examples: Optional[int] = None) -> List[Dict]:
    if not _HAS_HF:
        raise RuntimeError("HuggingFace datasets library not available. Install `datasets` to use this.")
    ds = hf_load_dataset(dataset_name_or_path, split=split)
    ret = []
    for i, ex in enumerate(ds):
        problem = ex.get(problem_key, "") or ""
        solution = ex.get(solution_key, "") or ""
        problem = problem.strip() if isinstance(problem, str) else ""
        solution = solution.strip() if isinstance(solution, str) else ""
        if (not problem or not solution) and not keep_empty:
            continue
        ret.append({"problem": problem, "solution": solution})
        if max_examples and len(ret) >= max_examples:
            break
    return ret


def from_list(examples: List[Dict], problem_key: str = "problem", solution_key: str = "solution",
              keep_empty: bool = False) -> List[Dict]:
    ret = []
    for obj in examples:
        problem = obj.get(problem_key, "") or ""
        solution = obj.get(solution_key, "") or ""
        problem = problem.strip() if isinstance(problem, str) else ""
        solution = solution.strip() if isinstance(solution, str) else ""
        if (not problem or not solution) and not keep_empty:
            continue
        ret.append({"problem": problem, "solution": solution})
    return ret


def preprocess_dataset(dataset: List[Dict], add_gold: bool = True, drop_no_gold: bool = False) -> List[Dict]:
    """Run lightweight preprocessing on a dataset: extract normalized gold answers."""
    out = []
    for ex in dataset:
        problem = ex.get("problem", "").strip()
        solution = ex.get("solution", "")
        gold = extract_gold_answer(solution) if add_gold else None
        if drop_no_gold and gold is None:
            continue
        new = {"problem": problem, "solution": solution}
        if add_gold:
            new["gold"] = gold
        out.append(new)
    return out


def train_test_split(dataset: List[Dict], train_frac: float = 0.8, seed: Optional[int] = None) -> Tuple[List[Dict], List[Dict]]:
    if seed is not None:
        random.seed(seed)
    n = len(dataset)
    if n == 0:
        return [], []
    idxs = list(range(n))
    random.shuffle(idxs)
    split = int(train_frac * n)
    train = [dataset[i] for i in idxs[:split]]
    test = [dataset[i] for i in idxs[split:]]
    return train, test


def sample(dataset: List[Dict], n: int, seed: Optional[int] = None) -> List[Dict]:
    if seed is not None:
        random.seed(seed)
    return random.sample(dataset, min(n, len(dataset)))