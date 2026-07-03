"""Qwen-AutoSparseLab: Experiment Agent powered by a Qwen-compatible API.

Uses the official DashScope/OpenAI-compatible Qwen endpoint by default for:
  - Diagnosis: read experiment logs, identify weak spots
  - Design: suggest next experiments within search space
  - Experiment: run experiments and collect results
  - Budget: prioritize which experiments to run
  - Report: generate summary report

Set QWEN_API_KEY or DASHSCOPE_API_KEY before enabling remote calls.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

LLM_URL = os.getenv(
    "QWEN_BASE_URL",
    "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
)
LLM_MODEL = os.getenv("QWEN_MODEL", "qwen-plus")
LLM_API_KEY = os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ExperimentLog:
    round: int
    task: str
    config: dict
    local_scores: dict
    runtime_seconds: float
    errors: list[str] = field(default_factory=list)


@dataclass
class DiagnosisResult:
    diagnosis: str
    weak_spots: list[str]
    suggested_features: list[str]
    suggested_params: dict
    priority: float  # 0-1


@dataclass
class ExperimentDesign:
    config: dict
    rationale: str
    expected_gain: float  # estimated improvement


# ---------------------------------------------------------------------------
# LLM caller
# ---------------------------------------------------------------------------

def _call_llm(system_prompt: str, user_prompt: str, temperature: float = 0.3,
              max_tokens: int = 2048) -> str:
    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    try:
        headers = {"Content-Type": "application/json"}
        if LLM_API_KEY:
            headers["Authorization"] = f"Bearer {LLM_API_KEY}"
        resp = requests.post(LLM_URL, headers=headers, json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"[[LLM_ERROR: {e}]]"


# ---------------------------------------------------------------------------
# Diagnosis
# ---------------------------------------------------------------------------

DIAGNOSIS_SYSTEM_PROMPT = """You are an AutoML experiment diagnosis agent. Given experiment logs:
1. Identify which task (classification or recommendation) underperforms more
2. For each task, identify the weakest area (feature type, model, cold-start, etc.)
3. Suggest concrete feature engineering or model changes
4. Estimate priority (0-1)

Respond ONLY in JSON format:
{
  "diagnosis": "one sentence summary",
  "weak_spots": ["spot1", "spot2"],
  "suggested_features": ["feature1", "feature2"],
  "suggested_params": {"param": "value"},
  "priority": 0.8
}"""


def diagnose(experiment_log: ExperimentLog, data_stats: dict | None = None) -> DiagnosisResult:
    user = json.dumps({
        "task": experiment_log.task,
        "config": experiment_log.config,
        "scores": experiment_log.local_scores,
        "errors": experiment_log.errors,
        "data_stats": data_stats or {},
    }, indent=2)
    text = _call_llm(DIAGNOSIS_SYSTEM_PROMPT, user, temperature=0.2)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Try to extract JSON from markdown
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if m:
            data = json.loads(m.group(1))
        else:
            data = {"diagnosis": text[:200], "weak_spots": [], "suggested_features": [], "suggested_params": {}, "priority": 0.5}
    return DiagnosisResult(
        diagnosis=data.get("diagnosis", ""),
        weak_spots=data.get("weak_spots", []),
        suggested_features=data.get("suggested_features", []),
        suggested_params=data.get("suggested_params", {}),
        priority=data.get("priority", 0.5),
    )


# ---------------------------------------------------------------------------
# Design
# ---------------------------------------------------------------------------

DESIGN_SYSTEM_PROMPT = """You are an experiment design agent. Given diagnosis results, suggest the next experiment config.

The search space for recommendation (task=A2):
  - last_weight: [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
  - seq_weight: [0.5, 1.0, 1.5, 2.0]
  - pop_weight: [0.2, 0.4, 0.6, 0.8, 1.0, 1.5]
  - user_group_weight: [0.1, 0.25, 0.5, 0.75, 1.0, 1.5]
  - signature_weight: [0.5, 1.0, 1.5, 2.0, 3.0]
  - seen_self_weight: [8.0, 12.0, 16.0, 20.0]
  - count_weight: [0.3, 0.5, 0.7, 1.0]
  - item_feature_weight: [0.0, 0.02, 0.05, 0.1]
  - diffusion_weight: [0.0, 0.1, 0.5, 1.0, 2.0]
  - use_cold_start_classifier: [true, false]
  - use_sequence_xgb: [true, false]

The search space for classification (task=A1):
  - lr_C: [0.25, 0.5, 1.0, 2.0, 4.0]
  - label_prop_alphas: [[0.75, 0.85], [0.85, 0.95], [0.9, 0.95, 0.99]]
  - xgb_n_estimators: [200, 300, 400, 500]
  - xgb_max_depth: [4, 5, 6, 8]
  - xgb_learning_rate: [0.02, 0.035, 0.05, 0.08]
  - ensemble_weight: [0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2]

Choose the MOST promising next config based on diagnosis.
Respond in JSON:
{
  "config": {task-specific key-value pairs},
  "rationale": "why this config is chosen",
  "expected_gain": 0.01
}"""


def design_experiment(diagnosis: DiagnosisResult, task: str) -> ExperimentDesign:
    user = json.dumps({"task": task, "diagnosis": diagnosis.__dict__}, indent=2)
    text = _call_llm(DESIGN_SYSTEM_PROMPT, user, temperature=0.3)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        data = json.loads(m.group(1)) if m else {"config": {}, "rationale": text[:200], "expected_gain": 0}
    return ExperimentDesign(
        config=data.get("config", {}),
        rationale=data.get("rationale", ""),
        expected_gain=data.get("expected_gain", 0),
    )


# ---------------------------------------------------------------------------
# Budget / selection: Thompson Sampling style
# ---------------------------------------------------------------------------

class BudgetController:
    """Manages limited submission budget (A/B feedback)."""

    def __init__(self, max_daily: int = 3, max_total: int = 30):
        self.max_daily = max_daily
        self.max_total = max_total
        self.submissions: list[dict] = []
        self.daily_count = 0
        self.last_reset_day = time.strftime("%Y-%m-%d")

    def can_submit(self) -> bool:
        now = time.strftime("%Y-%m-%d")
        if now != self.last_reset_day:
            self.daily_count = 0
            self.last_reset_day = now
        return (self.daily_count < self.max_daily and
                len(self.submissions) < self.max_total)

    def record_submission(self, config: dict, local_score: float,
                          public_score: float | None = None) -> None:
        self.submissions.append({
            "config": config,
            "local_score": local_score,
            "public_score": public_score,
            "time": time.time(),
        })
        self.daily_count += 1

    def select_experiment(self, candidates: list[ExperimentDesign]) -> ExperimentDesign | None:
        """Simple heuristic: pick highest expected gain if budget allows."""
        if not candidates:
            return None
        best = max(candidates, key=lambda c: c.expected_gain)
        # Add exploration bonus for under-explored configs
        return best


# ---------------------------------------------------------------------------
# Report generator
# ---------------------------------------------------------------------------

REPORT_SYSTEM_PROMPT = """You are an experiment report writer. Given experiment history:
1. Summarize what worked and what didn't
2. Identify the key factors for improvement
3. Suggest what to do next
4. Write in Chinese (technical terms can stay in English)

Output in JSON:
{
  "summary": "mandarin summary",
  "key_findings": ["finding1", "finding2"],
  "ablation": {"feature_A": "+0.02", "feature_B": "-0.01"},
  "next_steps": ["step1", "step2"]
}"""


def generate_report(history: list[ExperimentLog]) -> dict:
    user = json.dumps([{
        "round": h.round, "task": h.task,
        "config": h.config, "scores": h.local_scores
    } for h in history[-10:]], indent=2)
    text = _call_llm(REPORT_SYSTEM_PROMPT, user, temperature=0.4)

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        data = json.loads(m.group(1)) if m else {"summary": text[:500]}
    return data
