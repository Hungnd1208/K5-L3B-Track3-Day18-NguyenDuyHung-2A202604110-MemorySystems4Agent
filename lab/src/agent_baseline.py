from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates, invoke_live_with_backoff
from model_provider import build_chat_model, input_tokens_from_usage, message_text, turn_messages
from vi_text import normalize_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


def _is_recall_prompt(message: str) -> bool:
    folded = normalize_text(message).casefold()
    if "?" in folded:
        return True
    cues = (
        "nhắc lại",
        "tên mình",
        "tên gì",
        "ở đâu",
        "làm nghề gì",
        "món ăn",
        "đồ uống",
        "nuôi con gì",
        "tóm tắt",
        "style trả lời",
        "bạn biết",
    )
    return any(cue in folded for cue in cues)


def _thread_facts(messages: list[dict[str, str]]) -> dict[str, str]:
    """Reconstruct facts mentioned within one thread only (never persisted)."""

    facts: dict[str, str] = {}
    for msg in messages:
        if msg.get("role") != "user":
            continue
        updates = extract_profile_updates(str(msg.get("content", "")))
        facts.update(updates)
    return facts


def _format_baseline_reply(messages: list[dict[str, str]], message: str) -> str:
    if not _is_recall_prompt(message):
        return "Đã ghi nhận thông tin trong phiên trò chuyện hiện tại."

    facts = _thread_facts(messages[:-1])  # Facts stated before the current turn in this thread.
    if not facts:
        return "Mình chưa có thông tin từ các lượt trước trong phiên hiện tại."

    folded = normalize_text(message).casefold()
    selected: list[str] = []
    field_queries = (
        ("name", ("tên", "ai")),
        ("location", ("ở đâu", "nơi ở", "sống")),
        ("profession", ("nghề", "làm gì", "công việc")),
        ("response_style", ("style", "kiểu trả lời", "trả lời")),
        ("interests", ("quan tâm", "kỹ thuật", "thích")),
        ("favorite_drink", ("đồ uống", "uống")),
        ("favorite_food", ("món ăn", "ăn")),
        ("pet", ("nuôi", "thú cưng", "con gì")),
    )
    for key, keywords in field_queries:
        if key in facts and any(kw in folded for kw in keywords):
            selected.append(f"{PROFILE_FIELDS[key]}: {facts[key]}")

    if not selected:
        selected = [f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in facts.items()]
    return "Trong phiên này: " + "; ".join(selected) + "."


class BaselineAgent:
    """Agent A: within-session memory only, isolated strictly per thread_id."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between live LangChain agent (if enabled) and deterministic offline path."""

        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session is not None else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session is not None else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        turn_prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += turn_prompt_tokens

        reply_text = _format_baseline_reply(session.messages, message)
        session.messages.append({"role": "assistant", "content": reply_text})

        session.token_usage += estimate_tokens(message) + estimate_tokens(reply_text)
        return {
            "response": reply_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        result = invoke_live_with_backoff(
            self.langchain_agent,
            {"messages": [{"role": "user", "content": message}]},
            config={"configurable": {"thread_id": thread_id}},
        )
        all_messages = result.get("messages", []) if isinstance(result, dict) else []
        generated = turn_messages(all_messages)
        reply_text = message_text(generated[-1]) if generated else ""
        if not reply_text and all_messages:
            reply_text = message_text(all_messages[-1])

        reported_prompt = input_tokens_from_usage(generated or all_messages)
        turn_prompt_tokens = (
            reported_prompt
            if reported_prompt is not None
            else sum(estimate_tokens(m["content"]) for m in session.messages)
        )
        session.prompt_tokens_processed += turn_prompt_tokens
        session.messages.append({"role": "assistant", "content": reply_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(reply_text)
        return {
            "response": reply_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "live",
        }

    def _maybe_build_langchain_agent(self):
        """Build optional live LangChain agent with within-thread InMemorySaver."""

        from langchain.agents import create_agent
        from langgraph.checkpoint.memory import InMemorySaver

        model = build_chat_model(self.config.model)
        checkpointer = InMemorySaver()
        return create_agent(
            model=model,
            tools=[],
            system_prompt=(
                "Bạn là trợ lý AI chỉ nhớ ngữ cảnh trong phiên trò chuyện hiện tại. "
                "Trả lời ngắn gọn, trung thực bằng tiếng Việt; nếu không có thông tin trong phiên này, hãy nói chưa biết."
            ),
            checkpointer=checkpointer,
        )
