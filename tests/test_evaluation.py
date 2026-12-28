import copy
from pathlib import Path

import numpy as np
import pytest

import evaluation.runner as runner_module
from evaluation.runner import EvaluationRunner
from run import load_config


@pytest.fixture
def config():
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/default.yaml")
    cfg["performance"]["n_jobs"] = 1
    return cfg


def corpus():
    meta = []
    for task in "abcde":
        meta.append({"metadata": {"source_path": f"data/orig_task{task}.txt", "task": task, "category": "orig"}})
        for k, category in enumerate(["non", "non", "non", "cut", "light", "heavy"]):
            meta.append({"metadata": {"source_path": f"data/g{k}_task{task}.txt", "task": task, "category": category}})
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(len(meta), 8))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    struct = rng.integers(0, 6, size=(len(meta), 12)).astype(np.uint64)
    return emb.astype(np.float32), struct, np.full(len(meta), 12), meta


def test_submitted_answers_never_cross_the_split(config):
    meta = corpus()[3]
    for seed in range(20):
        config["evaluation"]["pair_seed"] = seed
        runner = EvaluationRunner(config)
        pairs = runner._build_pairs(meta)
        mask = runner._validation_mask(pairs)
        train = {p.answer for p, m in zip(pairs, mask) if not m}
        val = {p.answer for p, m in zip(pairs, mask) if m}
        assert train and val and not train & val
        assert {p.label for p, m in zip(pairs, mask) if m} == {0, 1}


def test_every_original_answer_is_compared_with_its_own_source(config):
    meta = corpus()[3]
    config["evaluation"]["max_negative_pairs"] = 20
    pairs = EvaluationRunner(config)._build_pairs(meta)
    hard = {p.answer for p in pairs if p.label == 0 and p.kind == "same_task"}
    originals = {i for i, row in enumerate(meta) if row["metadata"]["category"] == "non"}
    assert hard == originals
    assert sum(p.label == 0 for p in pairs) == 20


def test_each_pair_is_scored_once_and_parallel_matches(config, monkeypatch):
    emb, struct, lengths, meta = corpus()
    calls = []
    real = runner_module.normalized_lcs_score
    monkeypatch.setattr(runner_module, "normalized_lcs_score", lambda *a, **k: calls.append(1) or real(*a, **k))
    report = EvaluationRunner(config).run(emb, struct, lengths, meta)
    assert len(calls) == report["pairs_total"]
    parallel = copy.deepcopy(config)
    parallel["performance"]["n_jobs"] = 2
    assert EvaluationRunner(parallel).run(emb, struct, lengths, meta) == report


def test_changing_validation_answers_cannot_move_the_threshold(config):
    emb, struct, lengths, meta = corpus()
    runner = EvaluationRunner(config)
    pairs = runner._build_pairs(meta)
    held_out = sorted({p.answer for p, m in zip(pairs, runner._validation_mask(pairs)) if m})
    before = runner.run(emb, struct, lengths, meta)
    changed_emb, changed_struct = emb.copy(), struct.copy()
    changed_emb[held_out] = -changed_emb[held_out]
    changed_struct[held_out] = 9
    after = runner.run(changed_emb, changed_struct, lengths, meta)
    for method in before["methods"]:
        assert before["methods"][method]["train_sweep"] == after["methods"][method]["train_sweep"]
    assert before["methods"]["lcs_only"]["validation"] != after["methods"]["lcs_only"]["validation"]


def test_unknown_method_and_tiny_corpus_fail_clearly(config):
    emb, struct, lengths, meta = corpus()
    config["evaluation"]["methods"] = ["magic"]
    with pytest.raises(ValueError, match="magic"):
        EvaluationRunner(config).run(emb, struct, lengths, meta)
    config["evaluation"]["methods"] = ["hybrid"]
    with pytest.raises(ValueError, match="at least two"):
        EvaluationRunner(config).run(emb, struct, lengths, meta[:5])
