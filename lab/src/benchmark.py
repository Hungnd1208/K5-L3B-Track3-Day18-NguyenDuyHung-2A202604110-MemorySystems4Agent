from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm_fold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations dataset from disk."""

    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 1.0 if all expected substrings appear, 0.5 if partial, 0.0 otherwise."""

    if not expected:
        return 0.0
    ans_norm = _norm_fold(answer)
    matched = sum(1 for item in expected if _norm_fold(item) in ans_norm)
    if matched == len(expected):
        return 1.0
    if matched > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight offline quality heuristic in [0.0, 5.0].

    Formula:
    - Empty/whitespace answer -> 0.0
    - Coverage (0.0 - 3.5): 3.5 * (matched_expected / len(expected)) if expected else 0.0
    - Non-empty readability (0.25 - 0.5): 0.5 if len >= 4 chars else 0.25
    - Conciseness with factual hit (0.0 - 1.0): 1.0 if matched > 0 and len <= 600 chars, else 0.5 if matched > 0
    """

    clean = unicodedata.normalize("NFC", answer or "").strip()
    if not clean:
        return 0.0

    ans_norm = clean.casefold()
    matched = sum(1 for item in expected if _norm_fold(item) in ans_norm) if expected else 0

    coverage_score = 3.5 * (matched / len(expected)) if expected else 0.0
    non_empty_score = 0.5 if len(clean) >= 4 else 0.25
    if matched > 0:
        conciseness_score = 1.0 if len(clean) <= 600 else 0.5
    else:
        conciseness_score = 0.0

    total = coverage_score + non_empty_score + conciseness_score
    return round(min(5.0, max(0.0, total)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent across conversations using fresh threads for every recall question."""

    user_ids = list(dict.fromkeys(str(conv["user_id"]) for conv in conversations))
    initial_memory = sum(agent.memory_file_size(uid) for uid in user_ids)

    used_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        conv_id = str(conv.get("id", f"conv-{conv_idx}"))
        train_thread = f"{agent_name}:{conv_id}:train:{conv_idx}"
        used_threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, str(turn))

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{agent_name}:{conv_id}:recall:{conv_idx}:{q_idx}"
            used_threads.append(recall_thread)

            question = str(item["question"])
            expected = list(item.get("expected_contains", []))
            result = agent.reply(user_id, recall_thread, question)
            answer = str(result.get("response", ""))

            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(tid) for tid in used_threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(tid) for tid in used_threads)
    compactions = sum(agent.compaction_count(tid) for tid in used_threads)
    final_memory = sum(agent.memory_file_size(uid) for uid in user_ids)
    memory_growth_bytes = final_memory - initial_memory

    avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    avg_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=round(avg_recall, 4),
        response_quality=round(avg_quality, 2),
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows into a Markdown table with all six required columns."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.4f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table_data, headers=headers, tablefmt="github")


def _run_suite(suite_title: str, conversations: list[dict[str, Any]], base_config) -> str:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        base_state = tmp_root / "baseline"
        adv_state = tmp_root / "advanced"
        base_state.mkdir(parents=True, exist_ok=True)
        adv_state.mkdir(parents=True, exist_ok=True)
        base_cfg = replace(base_config, state_dir=base_state, live_mode=False)
        adv_cfg = replace(base_config, state_dir=adv_state, live_mode=False)

        baseline = BaselineAgent(base_cfg, force_offline=True)
        advanced = AdvancedAgent(adv_cfg, force_offline=True)

        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, base_cfg),
            run_agent_benchmark("Advanced", advanced, conversations, adv_cfg),
        ]
        return f"### {suite_title}\n\n{format_rows(rows)}"


def main() -> None:
    """Run both Standard and Long-Context Stress benchmark suites in clean isolated state."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard_conversations = load_conversations(root / "lab/raw-data/conversations.json")
    stress_conversations = load_conversations(root / "lab/raw-data/advanced_long_context.json")

    print(_run_suite("Standard Benchmark (conversations.json)", standard_conversations, config))
    print()
    print(_run_suite("Long-Context Stress Benchmark (advanced_long_context.json)", stress_conversations, config))


if __name__ == "__main__":
    main()
