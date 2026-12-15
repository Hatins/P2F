"""Cross-modal pruning (paper Sec. 4.3).

Every valid visual candidate j (from either sensor) receives

    r_j = log a_j + r^g_j + w_f * r^f_j                     (Eq. 3, 4)
    s_j = r_j + lambda * log q_j

where a_j is the layer-4 question-to-visual attention prior, r^g / r^f are the
global / fine residuals of the Text Relevance Head and q_j is the Visual Quality
Head score.  K tokens are then selected greedily, rewarding question words that
are not yet covered (Eq. 5, 6).  The selected tokens keep their original states.
"""

import torch
from torch import nn
import torch.nn.functional as F


def _ranking(scores):
    return torch.argsort(scores, descending=True, stable=True)


class GlobalResidual(nn.Module):
    """r^g: each candidate against the mean question state, plus a sensor embedding."""

    def __init__(self, hidden_size, width):
        super().__init__()
        self.visual_norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.question_norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.visual_projection = nn.Linear(hidden_size, width, bias=False)
        self.question_projection = nn.Linear(hidden_size, width, bias=False)
        self.modality_embedding = nn.Embedding(2, width)
        self.output = nn.Linear(width, 1)

    def forward(self, visual, question, source):
        dtype = self.visual_projection.weight.dtype
        visual = self.visual_projection(self.visual_norm(visual.to(dtype)))
        question = self.question_projection(self.question_norm(question.to(dtype).mean(0)))
        joint = visual + question + self.modality_embedding(source.long())
        return self.output(F.gelu(joint)).squeeze(-1).float()


class VisualQualityHead(nn.Module):
    """q_j in (0, 1) from the pre-LLM token."""

    def __init__(self, hidden_size, width):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.projection = nn.Linear(hidden_size, width)
        self.output = nn.Linear(width, 1)

    def forward(self, descriptors):
        values = self.norm(descriptors.to(self.projection.weight.dtype))
        return self.output(F.gelu(self.projection(values))).squeeze(-1).float().sigmoid()


class FineResidual(nn.Module):
    """r^f: each candidate attends to the question words it matches (cosine softmax)."""

    def __init__(self, hidden_size, width, temperature):
        super().__init__()
        self.temperature = temperature
        self.visual_norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.question_norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.visual_projection = nn.Linear(hidden_size, width, bias=False)
        self.question_projection = nn.Linear(hidden_size, width, bias=False)
        self.output = nn.Linear(width, 1)

    def forward(self, visual, question):
        dtype = self.visual_projection.weight.dtype
        visual = self.visual_projection(self.visual_norm(visual.to(dtype)))
        question = self.question_projection(self.question_norm(question.to(dtype)))
        with torch.autocast(device_type=visual.device.type, enabled=False):
            logits = F.normalize(visual.float(), dim=-1) @ F.normalize(question.float(), dim=-1).T
            attention = (logits / self.temperature).softmax(-1)
            pooled = attention @ question.float()
        return self.output(F.gelu(visual + pooled.to(visual.dtype))).squeeze(-1).float()


def coverage_selection(logits, profiles, reference_ranking, count, weight):
    """Indices of ``count`` tokens, greedily rewarding newly covered question words (Eq. 5, 6)."""
    with torch.autocast(device_type=logits.device.type, enabled=False):
        response = profiles.float()
        response = response / response.sum(-1, keepdim=True).clamp_min(1e-12)
        response = response / response.amax(-1, keepdim=True).clamp_min(1e-12)
    covered = response.new_zeros(len(response))
    excluded = torch.zeros(len(logits), dtype=torch.bool, device=logits.device)
    selections = []
    for _ in range(count):
        gain = (response - covered[:, None]).clamp_min(0).mean(0)
        row = (logits.float() + weight * gain).masked_fill(excluded, -torch.inf)
        # Ties follow the reference ranking (stable order of the scores).
        selected = reference_ranking[row[reference_ranking].argmax()]
        selections.append(selected)
        covered = torch.maximum(covered, response[:, selected])
        excluded[selected] = True
    return torch.stack(selections)


class CrossModalPruner(nn.Module):
    """Text Relevance Head, Visual Quality Head and coverage-aware selection."""

    def __init__(self, hidden_size, budget=256, budget_policy="fixed", width=128,
                 quality_weight=.25, language_weight=1., coverage_weight=1., temperature=1.):
        super().__init__()
        if budget_policy not in {"fixed", "single_modality_valid"}:
            raise ValueError("budget_policy must be 'fixed' (K) or 'single_modality_valid' (K = N_i)")
        self.budget, self.budget_policy = budget, budget_policy
        self.quality_weight, self.language_weight = quality_weight, language_weight
        self.coverage_weight = coverage_weight
        self.relevance_global = GlobalResidual(hidden_size, width)
        self.quality_head = VisualQualityHead(hidden_size, width)
        self.relevance_fine = FineResidual(hidden_size, width, temperature)

    def forward(self, hidden, profiles, scores, descriptors, source, positions,
                score_hidden, score_question_hidden):
        """Select tokens of one sample.

        hidden: layer-4 outputs of the N valid visual candidates (both sensors)
        profiles: [question tokens, N] layer-4 attention; scores: prior a_j [N]
        descriptors: pre-LLM visual tokens; source: 0 = RGB, 1 = auxiliary
        score_hidden / score_question_hidden: states entering layer 4
        """
        counts = [int((source == modality).sum()) for modality in (0, 1)]
        budget = self.budget if self.budget_policy == "fixed" else max(counts)
        if self.budget_policy == "single_modality_valid" and budget > self.budget:
            raise ValueError("The valid single-sensor token count exceeds the configured ceiling")
        if len(hidden) < budget:
            keep = torch.arange(len(hidden), device=hidden.device)
        else:
            logits = scores.float().clamp_min(1e-8).log()
            logits = logits + self.relevance_global(score_hidden, score_question_hidden, source)
            logits = logits + self.language_weight * self.relevance_fine(score_hidden, score_question_hidden)
            logits = logits + self.quality_weight * self.quality_head(descriptors).clamp_min(1e-6).log()
            ranking = _ranking(scores)  # ties in s_j follow the attention prior
            ranking = ranking[_ranking(logits[ranking])]
            keep = coverage_selection(logits, profiles, ranking, budget, self.coverage_weight).sort().values
        return {"tokens": hidden[keep], "positions": positions[:, keep], "keep": keep}
