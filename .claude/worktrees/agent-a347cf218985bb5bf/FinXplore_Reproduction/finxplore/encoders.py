"""Coverage-aware event encoders for FinXplore policy networks."""

from __future__ import annotations

from typing import Sequence

import gymnasium as gym
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


_COLUMN_ALIASES = {
    "news_impact_score": ("candidate_news_impact_score", "candidate_effective_news_impact"),
    "confidence": ("candidate_confidence",),
    "ticker_relevance": ("candidate_ticker_relevance",),
    "no_news_mask": ("candidate_no_news_mask",),
    "evidence_quality": ("candidate_evidence_quality",),
    "effective_news_impact": ("candidate_effective_news_impact",),
    "missing_pattern_id": ("candidate_missing_pattern_id",),
    "confidence_bin": ("candidate_confidence_bin",),
    "relevance_bin": ("candidate_relevance_bin",),
    "days_since_last_news": ("candidate_days_since_last_news",),
    "days_since_last_news_bin": ("candidate_days_since_last_news_bin",),
}


def _column_index(llm_state_cols: Sequence[str], name: str) -> int | None:
    cols = list(llm_state_cols)
    if name in cols:
        return cols.index(name)
    for alias in _COLUMN_ALIASES.get(name, ()):
        if alias in cols:
            return cols.index(alias)
    return None


class CoverageAwareCandidateEventEncoder(BaseFeaturesExtractor):
    """SB3 feature extractor for coverage-aware LLM event states.

    The extractor intentionally avoids claiming a full PEPSY-style
    reconfiguration objective. It implements a smaller mechanism: evidence
    quality and missing-pattern embeddings gate event representations.

    ``aggregation="mean"`` creates a portfolio-level event summary, suitable
    for PPO. ``aggregation="flatten"`` preserves candidate identity, suitable
    for DQN because each extended asset maps to a distinct action index.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        *,
        llm_state_cols: Sequence[str],
        event_asset_count: int,
        pattern_embedding_dim: int = 8,
        event_hidden_dim: int = 32,
        output_dim: int = 256,
        aggregation: str = "flatten",
    ):
        super().__init__(observation_space, features_dim=int(output_dim))
        self.llm_state_cols = list(llm_state_cols)
        self.event_asset_count = int(event_asset_count)
        self.event_state_width = len(self.llm_state_cols)
        self.event_tail_dim = self.event_asset_count * self.event_state_width
        obs_dim = int(observation_space.shape[0])
        self.prefix_dim = max(0, obs_dim - self.event_tail_dim)
        self.output_dim = int(output_dim)
        if aggregation not in {"mean", "flatten"}:
            raise ValueError(f"Unsupported event aggregation: {aggregation!r}")
        self.aggregation = aggregation

        self.pattern_embedding = nn.Embedding(4, int(pattern_embedding_dim))
        numeric_dim = 4
        event_input_dim = numeric_dim + int(pattern_embedding_dim)
        self.event_mlp = nn.Sequential(
            nn.Linear(event_input_dim, int(event_hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(event_hidden_dim), int(event_hidden_dim)),
            nn.ReLU(),
        )
        self.gate_mlp = nn.Sequential(
            nn.Linear(1 + int(pattern_embedding_dim), int(event_hidden_dim)),
            nn.Sigmoid(),
        )
        if self.aggregation == "mean":
            event_output_dim = int(event_hidden_dim)
        else:
            event_output_dim = self.event_asset_count * int(event_hidden_dim)
        self.output_mlp = nn.Sequential(
            nn.Linear(self.prefix_dim + event_output_dim, int(output_dim)),
            nn.ReLU(),
        )

    def _column(self, event_matrix: torch.Tensor, name: str, default: float) -> torch.Tensor:
        index = _column_index(self.llm_state_cols, name)
        if index is None:
            return torch.full(
                event_matrix.shape[:2],
                float(default),
                dtype=event_matrix.dtype,
                device=event_matrix.device,
            )
        return event_matrix[:, :, index]

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        if self.event_asset_count <= 0 or self.event_state_width <= 0:
            empty_event = torch.zeros(
                (observations.shape[0], self.event_mlp[-2].out_features),
                dtype=observations.dtype,
                device=observations.device,
            )
            return self.output_mlp(torch.cat([observations, empty_event], dim=1))

        prefix = observations[:, : self.prefix_dim]
        event_tail = observations[:, self.prefix_dim :]
        event_matrix = event_tail.reshape(observations.shape[0], self.event_asset_count, self.event_state_width)

        score = self._column(event_matrix, "news_impact_score", 0.0)
        confidence = self._column(event_matrix, "confidence", 0.0).clamp(0.0, 1.0)
        relevance = self._column(event_matrix, "ticker_relevance", 0.0).clamp(0.0, 1.0)
        evidence_quality = self._column(event_matrix, "evidence_quality", 0.0).clamp(0.0, 1.0)
        pattern_id = self._column(event_matrix, "missing_pattern_id", 3.0).round().long().clamp(0, 3)

        pattern_embedding = self.pattern_embedding(pattern_id)
        numeric_event = torch.stack([score, confidence, relevance, evidence_quality], dim=-1)
        event_input = torch.cat([numeric_event, pattern_embedding], dim=-1)
        event_embedding = self.event_mlp(event_input)
        gate_input = torch.cat([evidence_quality.unsqueeze(-1), pattern_embedding], dim=-1)
        gated_event = self.gate_mlp(gate_input) * event_embedding
        if self.aggregation == "mean":
            event_view = gated_event.mean(dim=1)
        else:
            event_view = gated_event.reshape(observations.shape[0], -1)
        return self.output_mlp(torch.cat([prefix, event_view], dim=1))


# Backward-compatible alias for older configs/tests. The paper-facing name
# should use CoverageAwareCandidateEventEncoder.
CoverageReconfigurableEventExtractor = CoverageAwareCandidateEventEncoder


class ParameterMatchedMLPEventEncoder(BaseFeaturesExtractor):
    """Plain event-state MLP baseline with the same aggregation interface.

    This baseline is intentionally weaker in inductive bias: it consumes the
    configured event-state columns as numeric inputs and preserves candidate
    identity with ``aggregation="flatten"``, but it does not use missing-pattern
    embeddings or evidence-quality gates.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        *,
        llm_state_cols: Sequence[str],
        event_asset_count: int,
        event_hidden_dim: int = 32,
        output_dim: int = 256,
        aggregation: str = "flatten",
    ):
        super().__init__(observation_space, features_dim=int(output_dim))
        self.llm_state_cols = list(llm_state_cols)
        self.event_asset_count = int(event_asset_count)
        self.event_state_width = len(self.llm_state_cols)
        self.event_tail_dim = self.event_asset_count * self.event_state_width
        obs_dim = int(observation_space.shape[0])
        self.prefix_dim = max(0, obs_dim - self.event_tail_dim)
        self.output_dim = int(output_dim)
        if aggregation not in {"mean", "flatten"}:
            raise ValueError(f"Unsupported event aggregation: {aggregation!r}")
        self.aggregation = aggregation

        event_input_dim = max(1, self.event_state_width)
        self.event_mlp = nn.Sequential(
            nn.Linear(event_input_dim, int(event_hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(event_hidden_dim), int(event_hidden_dim)),
            nn.ReLU(),
        )
        if self.aggregation == "mean":
            event_output_dim = int(event_hidden_dim)
        else:
            event_output_dim = self.event_asset_count * int(event_hidden_dim)
        self.output_mlp = nn.Sequential(
            nn.Linear(self.prefix_dim + event_output_dim, int(output_dim)),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        if self.event_asset_count <= 0 or self.event_state_width <= 0:
            empty_event = torch.zeros(
                (observations.shape[0], self.event_mlp[-2].out_features),
                dtype=observations.dtype,
                device=observations.device,
            )
            return self.output_mlp(torch.cat([observations, empty_event], dim=1))

        prefix = observations[:, : self.prefix_dim]
        event_tail = observations[:, self.prefix_dim :]
        event_matrix = event_tail.reshape(observations.shape[0], self.event_asset_count, self.event_state_width)
        event_embedding = self.event_mlp(event_matrix)
        if self.aggregation == "mean":
            event_view = event_embedding.mean(dim=1)
        else:
            event_view = event_embedding.reshape(observations.shape[0], -1)
        return self.output_mlp(torch.cat([prefix, event_view], dim=1))


class CoverageFiLMCandidateEventEncoder(BaseFeaturesExtractor):
    """FiLM encoder that lets coverage patterns modulate event content.

    The content branch encodes what the news says. The coverage branch encodes
    whether the evidence is present, reliable, relevant, and recent. The final
    event representation is feature-wise modulated as
    ``film_event_emb = gamma * news_content_emb + beta``.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        *,
        llm_state_cols: Sequence[str],
        event_asset_count: int,
        pattern_embedding_dim: int = 8,
        event_hidden_dim: int = 32,
        output_dim: int = 256,
        aggregation: str = "flatten",
    ):
        super().__init__(observation_space, features_dim=int(output_dim))
        self.llm_state_cols = list(llm_state_cols)
        self.event_asset_count = int(event_asset_count)
        self.event_state_width = len(self.llm_state_cols)
        self.event_tail_dim = self.event_asset_count * self.event_state_width
        obs_dim = int(observation_space.shape[0])
        self.prefix_dim = max(0, obs_dim - self.event_tail_dim)
        self.event_hidden_dim = int(event_hidden_dim)
        if aggregation not in {"mean", "flatten"}:
            raise ValueError(f"Unsupported event aggregation: {aggregation!r}")
        self.aggregation = aggregation

        self.no_news_embedding = nn.Embedding(2, int(pattern_embedding_dim))
        self.confidence_embedding = nn.Embedding(3, int(pattern_embedding_dim))
        self.relevance_embedding = nn.Embedding(3, int(pattern_embedding_dim))
        self.days_since_embedding = nn.Embedding(4, int(pattern_embedding_dim))
        self.news_content_mlp = nn.Sequential(
            nn.Linear(5, self.event_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.event_hidden_dim, self.event_hidden_dim),
            nn.ReLU(),
        )
        self.film_mlp = nn.Sequential(
            nn.Linear(int(pattern_embedding_dim), self.event_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.event_hidden_dim, 2 * self.event_hidden_dim),
        )
        if self.aggregation == "mean":
            event_output_dim = self.event_hidden_dim
        else:
            event_output_dim = self.event_asset_count * self.event_hidden_dim
        self.output_mlp = nn.Sequential(
            nn.Linear(self.prefix_dim + event_output_dim, int(output_dim)),
            nn.ReLU(),
        )

    def _column(self, event_matrix: torch.Tensor, name: str, default: float) -> torch.Tensor:
        index = _column_index(self.llm_state_cols, name)
        if index is None:
            return torch.full(
                event_matrix.shape[:2],
                float(default),
                dtype=event_matrix.dtype,
                device=event_matrix.device,
            )
        return event_matrix[:, :, index]

    @staticmethod
    def _quality_bin(values: torch.Tensor) -> torch.Tensor:
        low = values < 0.4
        medium = (values >= 0.4) & (values < 0.7)
        return torch.where(low, torch.zeros_like(values), torch.where(medium, torch.ones_like(values), torch.full_like(values, 2.0)))

    @staticmethod
    def _days_since_bin(values: torch.Tensor) -> torch.Tensor:
        return torch.where(
            values <= 0,
            torch.zeros_like(values),
            torch.where(values <= 3, torch.ones_like(values), torch.where(values <= 10, torch.full_like(values, 2.0), torch.full_like(values, 3.0))),
        )

    def _coverage_pattern_embedding(self, event_matrix: torch.Tensor) -> torch.Tensor:
        no_news = self._column(event_matrix, "no_news_mask", 1.0).round().long().clamp(0, 1)
        confidence = self._column(event_matrix, "confidence", 0.0).clamp(0.0, 1.0)
        relevance = self._column(event_matrix, "ticker_relevance", 0.0).clamp(0.0, 1.0)
        days_since = self._column(event_matrix, "days_since_last_news", 11.0).clamp(min=0.0)
        confidence_bin = self._column(event_matrix, "confidence_bin", -1.0)
        relevance_bin = self._column(event_matrix, "relevance_bin", -1.0)
        days_since_bin = self._column(event_matrix, "days_since_last_news_bin", -1.0)
        confidence_bin = torch.where(confidence_bin < 0, self._quality_bin(confidence), confidence_bin)
        relevance_bin = torch.where(relevance_bin < 0, self._quality_bin(relevance), relevance_bin)
        days_since_bin = torch.where(days_since_bin < 0, self._days_since_bin(days_since), days_since_bin)
        confidence_bin = confidence_bin.round().long().clamp(0, 2)
        relevance_bin = relevance_bin.round().long().clamp(0, 2)
        days_since_bin = days_since_bin.round().long().clamp(0, 3)
        return (
            self.no_news_embedding(no_news)
            + self.confidence_embedding(confidence_bin)
            + self.relevance_embedding(relevance_bin)
            + self.days_since_embedding(days_since_bin)
        )

    def compute_film_components(self, event_matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        score = self._column(event_matrix, "news_impact_score", 0.0)
        confidence = self._column(event_matrix, "confidence", 0.0).clamp(0.0, 1.0)
        relevance = self._column(event_matrix, "ticker_relevance", 0.0).clamp(0.0, 1.0)
        no_news = self._column(event_matrix, "no_news_mask", 1.0).clamp(0.0, 1.0)
        valid_news = (1.0 - no_news).clamp(0.0, 1.0)
        evidence_quality = self._column(event_matrix, "evidence_quality", 0.0).clamp(0.0, 1.0)
        effective_news_impact = self._column(event_matrix, "effective_news_impact", 0.0)
        content_input = torch.stack(
            [
                score * valid_news,
                confidence * valid_news,
                relevance * valid_news,
                evidence_quality,
                effective_news_impact,
            ],
            dim=-1,
        )
        news_content_emb = self.news_content_mlp(content_input)
        pattern_embedding = self._coverage_pattern_embedding(event_matrix)
        raw_gamma, beta = self.film_mlp(pattern_embedding).chunk(2, dim=-1)
        gamma = 1.0 + torch.tanh(raw_gamma)
        film_event_emb = gamma * news_content_emb + beta
        return news_content_emb, gamma, beta, film_event_emb

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        if self.event_asset_count <= 0 or self.event_state_width <= 0:
            empty_event = torch.zeros(
                (observations.shape[0], self.event_hidden_dim),
                dtype=observations.dtype,
                device=observations.device,
            )
            return self.output_mlp(torch.cat([observations, empty_event], dim=1))

        prefix = observations[:, : self.prefix_dim]
        event_tail = observations[:, self.prefix_dim :]
        event_matrix = event_tail.reshape(observations.shape[0], self.event_asset_count, self.event_state_width)
        _, _, _, film_event = self.compute_film_components(event_matrix)
        if self.aggregation == "mean":
            event_view = film_event.mean(dim=1)
        else:
            event_view = film_event.reshape(observations.shape[0], -1)
        return self.output_mlp(torch.cat([prefix, event_view], dim=1))
