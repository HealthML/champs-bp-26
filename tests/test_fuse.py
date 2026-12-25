"""The fuse network on made-up slides whose answer is known."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from bp26 import fuse, fuse_check  # noqa: E402

SMALL = {
    "width": 64, "heads": 2, "layers": 3, "dropout": 0.1, "patches": 40, "batch": 32,
    "epochs": 25, "patience": 25, "lr": 2e-3, "warmup": 20, "max_words": 6, "seeds": [1],
}  # fmt: skip


@pytest.fixture
def made_up(tmp_path, monkeypatch):
    """600 slides, 8 words. Every word has its own kind of patch, unrelated to its text vector."""
    for k, v in SMALL.items():
        monkeypatch.setitem(fuse.CFG, k, v)
    rng = np.random.default_rng(0)
    n, words, size = 600, 8, 40

    def unit(a):
        return a / np.linalg.norm(a, axis=-1, keepdims=True)

    vectors, looks = unit(rng.normal(size=(words, 768))), unit(rng.normal(size=(words, 768)))
    patches = unit(rng.normal(size=(n, size, 768)))
    ids, truth = np.zeros((n, 6), int), np.zeros((n, size), int)
    for i in range(n):
        some = rng.choice(words, rng.integers(1, 5), replace=False)
        ids[i, : len(some)] = some + 2
        for k, w in enumerate(some):
            at = slice(5 * k, 5 * k + 5)
            patches[i, at] = unit(2 * looks[w] + unit(rng.normal(size=(5, 768))))
            truth[i, at] = w + 2
    np.save(tmp_path / "patches.npy", patches.reshape(-1, 768).astype(np.float16))
    names = [f"w{i}" for i in range(words)]
    np.savez(tmp_path / "texts.npz", ids=ids, words=np.array(names), target=np.array(names),
             vectors=np.concatenate([np.zeros((2, 768)), vectors]))  # fmt: skip
    pd.DataFrame({
        "slide_id": range(n), "case_id": range(n), "stratum": np.arange(n) % 3,
        "split": np.array(["train"] * 8 + ["val", "test"])[np.arange(n) % 10],
        "label_steatosis": 1, "n": size, "first": np.arange(n) * size,
    }).to_csv(tmp_path / "slides.csv", index=False)  # fmt: skip
    return fuse.Data(folder=tmp_path), truth


def test_training_finds_the_patches_of_each_word_without_being_told(made_up):
    from sklearn.metrics import roc_auc_score

    data, truth = made_up
    net = fuse.fit(data, 1, log=lambda m: None)
    rows = np.flatnonzero(data.slides.split.eq("test"))
    wrong = data.others(rows, np.random.default_rng(0))[:, 0]
    x = data.bag(torch.tensor(rows), 40, torch.Generator().manual_seed(0))
    with torch.inference_mode():
        gap = net.match(data.ids[rows], x) > net.match(data.ids[wrong], x)
    assert gap.float().mean() > 0.9
    for in_report in (True, False):
        own, other = [], []
        for i in rows:
            ids = data.ids[i][data.ids[i] > 0]
            x = data.x[i * 40 : i * 40 + 40].float()
            for w in ids.tolist():
                heat = fuse_check.word_map([net], data, x, w, ids if in_report else None)[1]
                own.append(roc_auc_score(truth[i] == w, heat))
                other += [roc_auc_score(truth[i] == v, heat) for v in set(ids.tolist()) - {w}]
        assert np.mean(own) > 0.85 and np.mean(own) > np.mean(other) + 0.2


def test_hidden_words_leave_no_copy_and_only_targets_are_hidden():
    ids = torch.tensor([[2, 3, 2, 4, 0], [4, 4, 0, 0, 0]])
    target = torch.tensor([-1, -1, 0, 1, -1])  # word 4 is never guessed
    for seed in range(20):
        hidden, answer = fuse.hide(ids, target, torch.Generator().manual_seed(seed))
        assert (hidden[1] == ids[1]).all() and (answer[1] == -1).all()
        assert (hidden[0] == 1).any() and (hidden[0, 0] == 1) == (hidden[0, 2] == 1)
        assert ((answer >= 0) == (hidden == 1)).all()
        assert (target[ids][answer >= 0] == answer[answer >= 0]).all()


def test_one_word_is_hidden_without_its_report():
    ids, target = torch.tensor([[2, 3, 0], [4, 0, 0]]), torch.tensor([-1, -1, 0, 1, -1])
    got = {tuple(fuse.one_word(ids, target, torch.Generator().manual_seed(s))[1].tolist())
           for s in range(30)}  # fmt: skip
    assert got == {(0, -1), (1, -1)}


def test_split_keeps_cases_together_and_locked_cases_out_of_training():
    slides = pd.DataFrame({"case_id": np.arange(300) // 2})
    split = fuse.split_cases(slides, {0, 1, 2}, np.random.default_rng(0))
    assert split[:6].eq("test").all()
    assert split.groupby(slides.case_id).nunique().eq(1).all()
    assert split.value_counts().train > 200 and split.nunique() == 3


def test_wrong_reports_come_from_the_same_group_but_another_case(made_up):
    data, _ = made_up
    rows = np.arange(100)
    wrong = data.others(rows, np.random.default_rng(0), 3)
    s = data.slides
    for i, js in zip(rows, wrong, strict=True):
        assert (js >= 0).all() and len(set(js)) == 3
        assert (s.stratum[js] == s.stratum[i]).all() and (s.split[js] == s.split[i]).all()
        assert all(data.sets[j] != data.sets[i] for j in js)


def test_report_words_are_split_without_punctuation():
    assert fuse.split_words("Mild steatosis , ill-defined; 20% (focal)") == [
        "mild", "steatosis", "ill-defined", "focal"]  # fmt: skip
