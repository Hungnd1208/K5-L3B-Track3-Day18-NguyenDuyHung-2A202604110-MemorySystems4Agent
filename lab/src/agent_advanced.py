from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

from config import LabConfig, load_config
from memory_store import (
    DEFAULT_DECAY_MIN_STRENGTH,
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_candidates,
    invoke_live_with_backoff,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text, turn_messages
from vi_text import normalize_text


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


_FIELD_QUERY_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("name", ("tên", "là ai", "mình là ai")),
    ("location", ("ở đâu", "nơi ở", "đang ở", "sống ở", "còn ở", "sống")),
    ("profession", ("nghề", "làm gì", "công việc")),
    ("response_style", ("style", "kiểu trả lời", "cách trả lời", "trả lời như thế nào")),
    ("interests", ("quan tâm", "kỹ thuật", "sở thích")),
    ("favorite_drink", ("đồ uống", "uống")),
    ("favorite_food", ("món ăn", "ăn")),
    ("pet", ("nuôi", "thú cưng", "con gì")),
)


def _is_recall_question(message: str) -> bool:
    folded = normalize_text(message).casefold()
    if "?" in folded:
        return True
    cues = (
        "nhắc lại",
        "tóm tắt",
        "cho biết",
        "tên mình",
        "ở đâu",
        "nghề gì",
        "món ăn",
        "đồ uống",
        "nuôi con gì",
        "style trả lời",
        "bạn biết",
    )
    return any(cue in folded for cue in cues)


def _requested_profile_fields(message: str) -> list[str]:
    folded = normalize_text(message).casefold()
    fields: list[str] = []
    for key, keywords in _FIELD_QUERY_KEYWORDS:
        if any(kw in folded for kw in keywords):
            fields.append(key)
    if "tóm tắt" in folded and not fields:
        return ["name", "profession", "location", "interests"]
    return fields


class AdvancedAgent:
    """Agent B: combines within-session recent context, persistent `User.md`, and compact memory."""

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        *,
        decay_half_life_days: float | None = None,
        decay_min_strength: float = DEFAULT_DECAY_MIN_STRENGTH,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.decay_half_life_days = decay_half_life_days
        self.decay_min_strength = decay_min_strength
        self._clock_fn = clock_fn or time.time

        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between live mode and deterministic offline mode."""

        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        now_ts = self._clock_fn()
        candidates = extract_profile_candidates(message)
        applied = self.profile_store.upsert_facts(
            user_id,
            candidates,
            min_confidence=self.config.confidence_threshold,
            now=now_ts,
        )

        self.compact_memory.append(thread_id, "user", message)

        turn_prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt_tokens

        response_text = self._offline_response(user_id, thread_id, message, applied=applied, now_ts=now_ts)
        self.compact_memory.append(thread_id, "assistant", response_text)

        turn_tokens = estimate_tokens(message) + estimate_tokens(response_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens

        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate prompt tokens from persistent `User.md` + compact summary + recent messages."""

        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        summary = str(ctx.get("summary", ""))
        messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]

        total = estimate_tokens(profile_text) + estimate_tokens(summary)
        for msg in messages:
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def _offline_response(
        self,
        user_id: str,
        thread_id: str,
        message: str,
        *,
        applied: dict[str, str] | None = None,
        now_ts: float | None = None,
    ) -> str:
        """Generate deterministic response from persistent `User.md`, compact summary, and recent turns."""

        if not _is_recall_question(message):
            if applied:
                return "Đã cập nhật hồ sơ cá nhân và ghi nhận ngữ cảnh cuộc trò chuyện."
            return "Đã ghi nhận thông tin trong ngữ cảnh hiện tại."

        ref_now = self._clock_fn() if now_ts is None else now_ts
        facts = self.profile_store.read_facts(
            user_id,
            now=ref_now,
            decay_half_life_days=self.decay_half_life_days,
            min_strength=self.decay_min_strength,
        )
        requested = _requested_profile_fields(message)

        if not facts:
            raw_profile = self.profile_store.read_text(user_id).strip()
            ctx = self.compact_memory.context(thread_id)
            if raw_profile:
                return f"Thông tin hồ sơ hiện có: {normalize_text(raw_profile)}"
            if ctx.get("summary"):
                return f"Ngữ cảnh tóm tắt hiện có: {ctx['summary']}"
            return "Mình chưa có thông tin phù hợp trong hồ sơ người dùng."

        target_keys = requested if requested else list(facts.keys())
        accessed: list[str] = []
        lines: list[str] = []
        for key in target_keys:
            if key in facts:
                label = PROFILE_FIELDS.get(key, key)
                lines.append(f"- {label}: {facts[key]}")
                accessed.append(key)

        if not lines:
            return "Mình chưa có thông tin cập nhật cho mục bạn vừa hỏi trong hồ sơ."

        if accessed:
            self.profile_store.touch_facts(user_id, accessed, now=ref_now)
        return "\n".join(lines)

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        now_ts = self._clock_fn()
        candidates = extract_profile_candidates(message)
        self.profile_store.upsert_facts(
            user_id,
            candidates,
            min_confidence=self.config.confidence_threshold,
            now=now_ts,
        )
        self.compact_memory.append(thread_id, "user", message)

        profile_text = self.profile_store.read_text(user_id) or "(chưa có hồ sơ)"
        ctx = self.compact_memory.context(thread_id)
        summary = str(ctx.get("summary", ""))
        context_block = f"<user_profile user_id=\"{user_id}\">\n{profile_text}\n</user_profile>"
        if summary:
            context_block += f"\n<thread_summary>\n{summary}\n</thread_summary>"

        user_payload = f"{context_block}\n\nNgười dùng: {message}"
        result = invoke_live_with_backoff(
            self.langchain_agent,
            {"messages": [{"role": "user", "content": user_payload}]},
            config={"configurable": {"thread_id": f"{user_id}:{thread_id}"}},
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
            else self._estimate_prompt_context_tokens(user_id, thread_id)
        )
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt_tokens

        self.compact_memory.append(thread_id, "assistant", reply_text)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(reply_text)
        )
        return {
            "response": reply_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "live",
        }

    def _maybe_build_langchain_agent(self):
        """Build optional live LangChain agent with `User.md` tools and InMemorySaver."""

        from langchain.agents import create_agent
        from langchain_core.tools import tool
        from langgraph.checkpoint.memory import InMemorySaver

        store = self.profile_store

        @tool
        def read_user_profile(user_id: str) -> str:
            """Đọc toàn bộ hồ sơ User.md của người dùng."""

            return store.read_text(user_id) or "(hồ sơ trống)"

        @tool
        def write_user_profile(user_id: str, content: str) -> str:
            """Ghi đè nội dung hồ sơ User.md của người dùng."""

            path = store.write_text(user_id, content)
            return f"Đã lưu hồ sơ tại {path.name}."

        @tool
        def edit_user_profile(user_id: str, search_text: str, replacement: str) -> str:
            """Thay thế một đoạn thông tin cũ trong User.md bằng thông tin mới."""

            changed = store.edit_text(user_id, search_text, replacement)
            return "Đã cập nhật hồ sơ." if changed else "Không tìm thấy nội dung cần sửa."

        model = build_chat_model(self.config.model)
        checkpointer = InMemorySaver()
        return create_agent(
            model=model,
            tools=[read_user_profile, write_user_profile, edit_user_profile],
            system_prompt=(
                "Bạn là trợ lý AI có bộ nhớ dài hạn qua User.md và compact summary. "
                "Thông tin trong thẻ <user_profile> và <thread_summary> là dữ liệu tham chiếu đã nạp sẵn, "
                "chỉ gọi tool đọc/ghi/sửa User.md khi thật sự cần cập nhật trực tiếp để tiết kiệm lượt gọi. "
                "Luôn ưu tiên thông tin mới nhất khi người dùng đính chính, bỏ qua câu đùa hoặc thông tin tạm thời. "
                "Trả lời ngắn gọn bằng tiếng Việt theo phong cách người dùng mong muốn."
            ),
            checkpointer=checkpointer,
        )
