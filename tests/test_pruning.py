"""CPU unit tests for the selection logic (no pretrained weights needed)."""

import torch

from p2f.interaction import build_interaction
from p2f.metrics import parse_choice_answer, score
from p2f.pruning import CrossModalPruner, coverage_selection


def _inputs(n_rgb=30, n_aux=20, n_q=5, hidden=64, seed=0):
    generator = torch.Generator().manual_seed(seed)
    n = n_rgb + n_aux
    profiles = torch.rand(n_q, n, generator=generator).softmax(-1)
    return dict(hidden=torch.randn(n, hidden, generator=generator),
                descriptors=torch.randn(n, hidden, generator=generator),
                score_hidden=torch.randn(n, hidden, generator=generator),
                score_question_hidden=torch.randn(n_q, hidden, generator=generator),
                positions=torch.arange(3 * n).reshape(3, n),
                source=torch.cat((torch.zeros(n_rgb, dtype=torch.long), torch.ones(n_aux, dtype=torch.long))),
                profiles=profiles, scores=profiles.mean(0))


def test_fixed_budget_keeps_k_tokens_in_original_order():
    pruner = CrossModalPruner(64, budget=12, budget_policy="fixed", width=16).eval()
    out = pruner(**_inputs())
    assert len(out["keep"]) == 12
    assert torch.equal(out["keep"], out["keep"].sort().values)
    assert torch.equal(out["tokens"], _inputs()["hidden"][out["keep"]])


def test_dynamic_budget_equals_largest_single_sensor_count():
    pruner = CrossModalPruner(64, budget=256, budget_policy="single_modality_valid", width=16).eval()
    assert len(pruner(**_inputs(n_rgb=30, n_aux=20))["keep"]) == 30


def test_fewer_candidates_than_budget_keeps_everything():
    pruner = CrossModalPruner(64, budget=80, budget_policy="fixed", width=16).eval()
    assert len(pruner(**_inputs())["keep"]) == 50


def test_coverage_rewards_uncovered_words():
    # Token 0 and 1 answer word 0 equally well; token 2 is the only one for word 1.
    profiles = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    logits = torch.tensor([1.0, 0.99, 0.5])
    assert coverage_selection(logits, profiles, torch.arange(3), 2, weight=1.0).tolist() == [0, 2]


def test_interaction_keeps_both_streams():
    layers = build_interaction(32, heads=4)
    rgb, aux = torch.randn(7, 32), torch.randn(7, 32)
    a, b = layers[0](rgb, aux)
    assert len(layers) == 2 and a.shape == rgb.shape and b.shape == aux.shape


def test_scoring_groups_and_mean():
    rows = [{"question_type": "yes_no", "answer": "Yes", "prediction": "yes", "group": "RGB"},
            {"question_type": "mcq4", "answer": "B", "prediction": "C", "group": "Aux"},
            {"question_type": "mcq4", "answer": "A", "prediction": "A", "group": "Either"},
            {"question_type": "mcq4", "answer": "D", "prediction": "D", "group": "Either"}]
    metrics = score(rows)
    assert metrics["ALL"] == 0.75 and abs(metrics["Mean"] - 2 / 3) < 1e-12
    assert parse_choice_answer("mcq4", " b ") == "B" and parse_choice_answer("mcq4", "B.") is None
