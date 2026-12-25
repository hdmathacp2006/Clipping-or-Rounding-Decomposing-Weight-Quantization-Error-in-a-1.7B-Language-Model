"""The split run must cover every window once and merge to the numbers a single run would give."""
import math

import pytest

from src.gpu.evaluator import TokenWindow, WindowBuilder
from src.gpu.multi_gpu import merge_mode, saved_bytes, share_batches

WINDOWS = WindowBuilder(context=8, stride=4).build([list(range(n)) for n in (30, 5, 17, 8, 41)])


@pytest.mark.parametrize("parts", (1, 2, 3))
def test_every_window_goes_to_exactly_one_gpu_and_load_is_even(parts):
    shares = share_batches(WINDOWS, 2, parts)
    seen = [w.window_index for share in shares for batch in share for w in batch]
    assert sorted(seen) == [w.window_index for w in WINDOWS]
    load = [sum(len(w.token_ids) for batch in share for w in batch) for share in shares]
    assert max(load) - min(load) <= 2 * 8


def test_merged_score_matches_hand_values():
    windows = (TokenWindow(0, 0, (1, 2, 3), 1), TokenWindow(1, 1, (4, 5), 1))
    parts = [{"windows": {"1": [3.0, 9.0, 16.0, 0.5, 1]}, "elapsed_s": 2.0}, {"windows": {"0": [1.0, 16.0, 84.0, 0.1, 1]}, "elapsed_s": 5.0}]
    score = merge_mode(windows, parts, reference=False)
    assert score["total_tokens"] == 3 and score["total_nll"] == 4.0
    assert score["ppl"] == pytest.approx(math.exp(4 / 3))
    assert score["logits_l2"] == 5.0 and score["logits_relative_l2"] == 0.5 and score["logits_kl"] == pytest.approx(0.3)
    assert score["elapsed_s"] == 5.0  # both GPUs run at the same time
    assert score["doc_stats"] == [dict(doc_index=0, nll=1.0, tokens=2), dict(doc_index=1, nll=3.0, tokens=1)]


@pytest.mark.parametrize("found", ([["0"], ["0", "1"]], [["0"], []]))
def test_a_window_scored_twice_or_never_is_an_error(found):
    windows = (TokenWindow(0, 0, (1, 2, 3), 1), TokenWindow(1, 1, (4, 5), 1))
    with pytest.raises(ValueError):
        merge_mode(windows, [{"windows": {k: [1.0, 0, 0, 0, 1] for k in part}} for part in found], reference=True)


def test_counted_size_is_the_size_on_disk(tmp_path):
    torch = pytest.importorskip("torch")
    state = {"a": torch.ones(1000), "b": torch.ones(7, dtype=torch.float16)}
    torch.save(state, tmp_path / "archive.pt")
    assert abs(saved_bytes(state) - (tmp_path / "archive.pt").stat().st_size) < 512


def test_split_scorer_equals_the_single_gpu_evaluator():
    torch = pytest.importorskip("torch")
    from src.gpu.evaluator import ModelEvaluator, QwenModel, ReferenceCache
    from src.gpu.multi_gpu import ShareScorer

    class Body(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(64, 16)

        def forward(self, input_ids, use_cache):
            return type("Out", (), {"last_hidden_state": self.embed(input_ids).cumsum(1)})

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model, self.lm_head = Body(), torch.nn.Linear(16, 64, bias=False)

        def forward(self, input_ids, use_cache):
            return type("Out", (), {"logits": self.lm_head(self.model(input_ids, use_cache).last_hidden_state)})

    torch.manual_seed(0)
    qwen = QwenModel.__new__(QwenModel)
    qwen.device, qwen.model = "cpu", Tiny()
    single, scorers = ModelEvaluator(qwen, WINDOWS, ReferenceCache(), 2), [ShareScorer(qwen, 2) for _ in range(2)]
    shares = share_batches(WINDOWS, 2, 2)
    for reference in (True, False):
        expected = single.evaluate(reference=reference, batch_size=2)
        got = merge_mode(WINDOWS, [{"windows": s.score(share, reference=reference)} for s, share in zip(scorers, shares)], reference)
        for key in ("ppl", "total_nll", "logits_l2", "logits_relative_l2", "logits_kl", "logits_positions"):
            assert got[key] == pytest.approx(expected[key], rel=1e-5, abs=1e-9), key
        with torch.no_grad():
            qwen.model.lm_head.weight.mul_(1.1)
