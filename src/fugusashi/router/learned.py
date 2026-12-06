"""
Learned router — ModernBERT classifier fine-tuned on (prompt, model) pairs.

One forward pass through ModernBERT → [CLS] → classifier head → softmax → best model.
Falls back to CostRouter if model not trained or confidence below threshold.
"""

from __future__ import annotations

import json
import os
import time

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from .interface import BaseRouter, RouterResult

BACKBONE = "answerdotai/ModernBERT-base"


class LearnedRouter(BaseRouter):
    """ModernBERT sequence classifier trained to pick the best model for a prompt."""

    name = "learned"

    def __init__(
        self,
        model_dir: str = ".fugusashi_data/router_model",
        fallback_strategy: str = "cost",
    ):
        self.model_dir = model_dir
        self.fallback_strategy = fallback_strategy
        self._model = None
        self._tokenizer = None
        self._model_names: list[str] = []
        self._aliases: dict[str, list[str]] = {}
        self._loaded = False

    @property
    def is_trained(self) -> bool:
        config_path = os.path.join(self.model_dir, "config.json")
        names_path = os.path.join(self.model_dir, "model_names.json")
        return os.path.exists(config_path) and os.path.exists(names_path)

    def _load(self):
        if self._loaded:
            return
        if not self.is_trained:
            return

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        config = AutoConfig.from_pretrained(self.model_dir)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_dir, config=config
        )
        self._model.eval()

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self._model.to(device)
        self._device = device

        with open(os.path.join(self.model_dir, "model_names.json")) as f:
            self._model_names = json.load(f)

        aliases_path = os.path.join(self.model_dir, "model_aliases.json")
        if os.path.exists(aliases_path):
            with open(aliases_path) as f:
                self._aliases = json.load(f)

        self._loaded = True

    def route(
        self,
        prompt: str,
        messages: list[dict[str, str]],
        available_models: dict[str, dict],
        threshold: float = 0.0,
    ) -> RouterResult:
        if not self.is_trained:
            return self._fallback(prompt, messages, available_models, threshold)

        self._load()

        start = time.perf_counter()
        inputs = self._tokenizer(
            prompt,
            truncation=True,
            max_length=128,
            padding="max_length",
            return_tensors="pt",
        ).to(self._device)

        with torch.no_grad():
            outputs = self._model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1)[0]

        confidence = float(probs.max().item())
        elapsed_ms = (time.perf_counter() - start) * 1000

        scores = {
            self._model_names[i]: float(probs[i].item())
            for i in range(len(self._model_names))
        }

        mapping = self._resolve_available(scores, available_models)
        filtered_scores = {
            mapping[m]: s for m, s in scores.items() if m in mapping
        }

        if not filtered_scores:
            return self._fallback(prompt, messages, available_models, threshold)

        if confidence < threshold:
            return self._fallback(prompt, messages, available_models, threshold)

        best_model = max(filtered_scores, key=filtered_scores.get)

        return RouterResult(
            model=best_model,
            confidence=min(confidence, 0.99),
            latency_ms=round(elapsed_ms, 2),
            strategy="learned",
            scores=filtered_scores,
            explanation=(
                f"ModernBERT classifier predicted {best_model} "
                f"(confidence: {confidence:.2f})"
            ),
            needs_escalation=False,
        )

    def _fallback(
        self,
        prompt: str,
        messages: list[dict[str, str]],
        available_models: dict[str, dict],
        threshold: float,
    ) -> RouterResult:
        from .strategies import CostRouter
        return CostRouter().route(prompt, messages, available_models, threshold)

    @staticmethod
    def _short_name(name: str) -> str:
        """Normalize a model identifier for alias matching.

        ``openai/gpt-oss-120b:free`` -> ``gpt-oss-120b``
        """
        return name.split("/")[-1].split(":")[0].strip().lower()

    def _resolve_available(
        self,
        scores: dict[str, float],
        available_models: dict[str, dict],
    ) -> dict[str, str]:
        """Map trained class names to the keys the caller actually serves.

        The classifier is trained on full OpenRouter IDs, while deployments
        often use short names (``gpt-oss-120b``) or aliases. Resolution is
        strict: exact ID, exact short name, or an alias declared in
        ``model_aliases.json``. We deliberately avoid fuzzy substring
        matching so that ``gpt-4o`` never silently maps to ``gpt-4o-mini``.
        """
        available = list(available_models)
        available_short = {key: self._short_name(key) for key in available}
        mapping: dict[str, str] = {}

        for name in scores:
            if name in available_models:
                mapping[name] = name
                continue
            short = self._short_name(name)
            exact = [key for key, value in available_short.items() if value == short]
            if exact:
                mapping[name] = exact[0]
                continue
            for alias in self._aliases.get(name, []):
                alias = alias.lower()
                matches = [key for key, value in available_short.items() if value == alias]
                if len(matches) == 1:
                    mapping[name] = matches[0]
                    break

        return mapping
