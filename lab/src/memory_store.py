from __future__ import annotations

import hashlib
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

DEFAULT_CONFIDENCE_THRESHOLD = 0.7
DEFAULT_DECAY_HALF_LIFE_DAYS = 30.0
DEFAULT_DECAY_MIN_STRENGTH = 0.25

_UNSAFE_USER_RE = re.compile(r"(?:\.\.|[/\\:\x00-\x1f])")
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")

_QUESTION_CUES = (
    "phải không",
    "đúng không",
    "tên gì",
    "ở đâu",
    "làm nghề gì",
    "làm gì",
    "nuôi con gì",
    "là gì",
    "như thế nào",
    "thế nào",
    "có biết",
    "nhắc lại giúp",
    "bạn có thể nhắc lại",
    "thử nhớ lại xem",
    "đâu mới là",
    "không nhỉ",
)
_INTERROGATIVE_CO_KHONG_RE = re.compile(r"\bcó\b[^.?!]{1,60}\bkhông\b", re.IGNORECASE)
_FUTURE_QUESTION_RE = re.compile(
    r"\b(?:lát nữa|sau đó|sau cuộc này|sang thread mới|có thể|sẽ còn|sẽ)\s+(?:mình\s+)?(?:sẽ\s+)?hỏi\b",
    re.IGNORECASE,
)

_JOKE_OR_NOISE_RE = re.compile(
    r"(?:câu đùa|đùa thôi|đùa với|chỉ là nơi\s+(?:đi\s+họp|mình vừa bay ra họp)|"
    r"không phải nơi ở hiện tại|không sống ở đó|ví dụ cũ|đừng lấy nó làm|"
    r"thông tin cũ|đừng nói\s+.+?\s+nữa)",
    re.IGNORECASE,
)
_LOW_CONFIDENCE_RE = re.compile(
    r"\b(?:có lẽ|hình như|chắc là|nghe nói|đang cân nhắc|tạm thời thử|biết đâu|có thể sẽ)\b",
    re.IGNORECASE,
)

_CORRECTION_CUES = (
    "đính chính",
    "không còn",
    "chuyển sang",
    "cập nhật từ",
    "thực ra",
    "hiện tại",
    "giờ mình",
    "lúc đầu mình nói",
)
_NEGATED_LOC_RE = re.compile(
    r"(?:không còn\s+(?:ở|sống ở)|không sống ở|chỉ là nơi|nhắc lại\s+\S+\s+như ví dụ|"
    r"trước đó có nhắc|từ\s+(?=[A-ZÀ-ỸĐ]))",
    re.IGNORECASE,
)

_NAME_PATTERNS = (
    re.compile(
        r"(?i:(?:mình|tôi|em|anh|chị)\s+tên\s+(?:là\s+)?)([A-ZÀ-ỸĐ][\wÀ-ỹĐ\-]+(?:\s+[A-ZÀ-ỸĐ][\wÀ-ỹĐ\-]+){0,3})",
    ),
    re.compile(
        r"(?i:tên\s+(?:của\s+)?(?:mình|tôi)\s+(?:là\s+)?)([A-ZÀ-ỸĐ][\wÀ-ỹĐ\-]+(?:\s+[A-ZÀ-ỸĐ][\wÀ-ỹĐ\-]+){0,3})",
    ),
    re.compile(
        r"(?:^|[:,]\s*)(?i:tên\s+(?:là\s+)?)([A-ZÀ-ỸĐ][\wÀ-ỹĐ\-]+(?:\s+[A-ZÀ-ỸĐ][\wÀ-ỹĐ\-]+){0,3})(?=[,.;!?]|$|\s+(?i:hiện|đang|ở|làm|nghề|và)\b)",
    ),
)

_PROFESSION_PATTERNS = (
    re.compile(
        r"nghề(?:\s+nghiệp)?(?:\s+hiện\s+tại)?(?:\s+của\s+(?:mình|tôi))?\s+(?:vẫn\s+)?là\s+([^,.;!?]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:giờ\s+)?chuyển\s+sang(?:\s+làm)?\s+([^,.;!?]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|\b(?:mình|tôi|em|anh|chị|và)\s+)(?:đang\s+|vẫn\s+)?làm\s+(?!việc\b|sạch\b|quen\b|gì\b|đúng\b|sai\b|thế\b)([^,.;!?]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|[:,]\s*)nghề\s+(?!nghiệp\b)([^,.;!?]+)",
        re.IGNORECASE,
    ),
)

_DRINK_PATTERN = re.compile(
    r"đồ uống yêu thích(?:\s+của\s+(?:mình|tôi))?\s*(?:là|:)\s*([^,.;!?]+)",
    re.IGNORECASE,
)
_DRINK_HABIT_PATTERN = re.compile(
    r"(?:vẫn|thường)\s+uống\s+([^,.;!?]+?)(?=\s+(?:như cũ|nhưng|mỗi ngày)\b|[,.;!?]|$)",
    re.IGNORECASE,
)
_FOOD_PATTERN = re.compile(
    r"món ăn yêu thích(?:\s+của\s+(?:mình|tôi))?\s*(?:là|:)\s*([^,.;!?]+)",
    re.IGNORECASE,
)
_FOOD_HABIT_PATTERN = re.compile(
    r"ăn\s+([^,.;!?]+?)\s+và\s+thấy\s+đúng\s+là\s+món\s+ruột",
    re.IGNORECASE,
)
_PET_SIMPLE_PATTERN = re.compile(
    r"nuôi\s+(?:một\s+)?(?:bé|con)?\s*([^,.;!?]+)",
    re.IGNORECASE,
)
_PET_DIRECT_PATTERN = re.compile(
    r"\b(?:con|bé)\s+((?:corgi|mèo|chó|poodle|husky|shiba)[^,.;!?]*?)(?=\s+(?:dạo này|hôm nay|chắc)\b|[,.;!?]|$)",
    re.IGNORECASE,
)

_DRINK_KEYWORDS = ("cà phê", "trà", "nước", "matcha", "latte", "sinh tố", "sữa")
_TECH_INTEREST_CUES = (
    "python",
    "ai",
    "mlops",
    "ml",
    "rag",
    "llm",
    "agent",
    "benchmark",
    "memory",
    "evaluation",
    "async",
    "pipeline",
    "rust",
    "data",
)

_FACT_LINE_RE = re.compile(
    r"^- \*\*(?P<label>.+?)\*\* \(`(?P<key>[a-z_]+)`\): (?P<value>.+?)"
    r"(?:\s*<!--\s*c=(?P<conf>[0-9.]+)\s+t=(?P<updated>[0-9.]+)\s+a=(?P<accessed>[0-9.]+)\s+h=(?P<hits>\d+)\s*-->)?$"
)


@dataclass(frozen=True)
class ProfileFactCandidate:
    """Structured fact extracted from user text with confidence and correction metadata."""

    field: str
    value: str
    confidence: float
    source_sentence: str = ""
    is_correction: bool = False


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized character length."""

    cleaned = normalize_text(text)
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / 4))


def compute_memory_strength(
    updated_at: float,
    last_accessed: float,
    access_count: int,
    now: float,
    half_life_days: float = DEFAULT_DECAY_HALF_LIFE_DAYS,
) -> float:
    """Compute controlled memory strength in [0, 1] combining time decay and access reinforcement."""

    if half_life_days <= 0:
        return 0.0
    anchor = max(updated_at, last_accessed)
    age_days = max(0.0, (now - anchor) / 86400.0)
    decay = 0.5 ** (age_days / half_life_days)
    reinforcement = 1.0 + 0.15 * min(max(0, access_count - 1), 5)
    return min(1.0, decay * reinforcement)


@dataclass
class UserProfileStore:
    """Persistent Markdown storage for per-user `User.md` profiles."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string.")
        raw = user_id.strip()
        if _UNSAFE_USER_RE.search(raw):
            raise ValueError(f"Unsafe user_id for profile path: {user_id!r}")
        slug = _SLUG_RE.sub("_", raw).strip("._-") or "user"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
        folder = f"{slug}_{digest}"
        root_resolved = self.root_dir.resolve()
        candidate = self.root_dir / folder / "User.md"
        if not candidate.resolve().is_relative_to(root_resolved):
            raise ValueError(f"Profile path escapes root_dir for user_id: {user_id!r}")
        return candidate

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if not current or search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        if updated == current:
            return False
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_fact_records(self, user_id: str) -> dict[str, dict[str, object]]:
        """Parse structured fact records and metadata from `User.md`."""

        content = self.read_text(user_id)
        if not content:
            return {}
        records: dict[str, dict[str, object]] = {}
        for line in content.splitlines():
            match = _FACT_LINE_RE.match(line.strip())
            if not match:
                continue
            key = match.group("key")
            value = match.group("value").strip()
            now_ts = time.time()
            conf = float(match.group("conf")) if match.group("conf") else 1.0
            updated = float(match.group("updated")) if match.group("updated") else now_ts
            accessed = float(match.group("accessed")) if match.group("accessed") else updated
            hits = int(match.group("hits")) if match.group("hits") else 1
            records[key] = {
                "value": value,
                "confidence": conf,
                "updated_at": updated,
                "last_accessed": accessed,
                "access_count": hits,
            }
        return records

    def read_facts(
        self,
        user_id: str,
        *,
        now: float | None = None,
        decay_half_life_days: float | None = None,
        min_strength: float = DEFAULT_DECAY_MIN_STRENGTH,
    ) -> dict[str, str]:
        """Return stored facts, optionally filtering out decayed entries."""

        records = self.read_fact_records(user_id)
        if not records:
            return {}
        if decay_half_life_days is None:
            return {k: str(rec["value"]) for k, rec in records.items()}
        ref_now = time.time() if now is None else now
        active: dict[str, str] = {}
        for key, rec in records.items():
            strength = compute_memory_strength(
                float(rec["updated_at"]),
                float(rec["last_accessed"]),
                int(rec["access_count"]),
                now=ref_now,
                half_life_days=decay_half_life_days,
            )
            if strength >= min_strength:
                active[key] = str(rec["value"])
        return active

    def upsert_facts(
        self,
        user_id: str,
        candidates: list[ProfileFactCandidate],
        *,
        min_confidence: float = DEFAULT_CONFIDENCE_THRESHOLD,
        now: float | None = None,
    ) -> dict[str, str]:
        """Persist candidates meeting `min_confidence` into `User.md`, handling merges and corrections."""

        filtered = [c for c in candidates if c.confidence >= min_confidence]
        if not filtered:
            return {}
        ref_now = time.time() if now is None else now
        records = self.read_fact_records(user_id)
        extra_notes = self._extract_non_fact_notes(self.read_text(user_id))
        applied: dict[str, str] = {}

        for cand in filtered:
            existing = records.get(cand.field)
            new_value = cand.value.strip()
            if not new_value:
                continue
            if existing and not cand.is_correction:
                old_value = str(existing["value"])
                if cand.field == "interests":
                    new_value = _merge_comma_items(old_value, new_value, max_items=8)
                elif cand.field == "response_style":
                    new_value = _merge_style_preference(old_value, new_value)
            prev_hits = int(existing["access_count"]) if existing else 0
            records[cand.field] = {
                "value": new_value,
                "confidence": cand.confidence,
                "updated_at": ref_now,
                "last_accessed": ref_now,
                "access_count": prev_hits + 1,
            }
            applied[cand.field] = new_value

        if applied:
            self.write_text(user_id, _render_user_markdown(user_id, records, extra_notes))
        return applied

    def touch_facts(self, user_id: str, fields: list[str], *, now: float | None = None) -> None:
        """Reinforce accessed facts by incrementing hit count and refreshing `last_accessed`."""

        records = self.read_fact_records(user_id)
        if not records:
            return
        ref_now = time.time() if now is None else now
        changed = False
        for key in fields:
            if key in records:
                records[key]["last_accessed"] = ref_now
                records[key]["access_count"] = int(records[key]["access_count"]) + 1
                changed = True
        if changed:
            extra_notes = self._extract_non_fact_notes(self.read_text(user_id))
            self.write_text(user_id, _render_user_markdown(user_id, records, extra_notes))

    def prune_decayed_facts(
        self,
        user_id: str,
        *,
        now: float | None = None,
        decay_half_life_days: float = DEFAULT_DECAY_HALF_LIFE_DAYS,
        min_strength: float = DEFAULT_DECAY_MIN_STRENGTH,
    ) -> list[str]:
        """Remove facts whose decayed strength dropped below `min_strength`."""

        records = self.read_fact_records(user_id)
        if not records:
            return []
        ref_now = time.time() if now is None else now
        removed: list[str] = []
        kept: dict[str, dict[str, object]] = {}
        for key, rec in records.items():
            strength = compute_memory_strength(
                float(rec["updated_at"]),
                float(rec["last_accessed"]),
                int(rec["access_count"]),
                now=ref_now,
                half_life_days=decay_half_life_days,
            )
            if strength < min_strength:
                removed.append(key)
            else:
                kept[key] = rec
        if removed:
            extra_notes = self._extract_non_fact_notes(self.read_text(user_id))
            content = _render_user_markdown(user_id, kept, extra_notes) if (kept or extra_notes) else ""
            self.write_text(user_id, content)
        return removed

    @staticmethod
    def _extract_non_fact_notes(content: str) -> list[str]:
        if not content:
            return []
        notes: list[str] = []
        for line in content.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("# User Profile:") or stripped == "## Profile":
                continue
            if _FACT_LINE_RE.match(stripped):
                continue
            notes.append(line)
        return notes


def _render_user_markdown(
    user_id: str,
    records: dict[str, dict[str, object]],
    extra_notes: list[str] | None = None,
) -> str:
    lines = [f"# User Profile: {user_id}", "", "## Profile", ""]
    ordered_keys = [k for k in PROFILE_FIELDS if k in records] + [k for k in records if k not in PROFILE_FIELDS]
    for key in ordered_keys:
        rec = records[key]
        label = PROFILE_FIELDS.get(key, key)
        meta = (
            f"<!-- c={float(rec['confidence']):.2f} "
            f"t={int(float(rec['updated_at']))} "
            f"a={int(float(rec['last_accessed']))} "
            f"h={int(rec['access_count'])} -->"
        )
        lines.append(f"- **{label}** (`{key}`): {rec['value']} {meta}")
    if extra_notes:
        lines.extend(["", *extra_notes])
    return "\n".join(lines).strip() + "\n"


def _merge_comma_items(existing: str, incoming: str, max_items: int = 8) -> str:
    seen: dict[str, str] = {}
    for chunk in [*re.split(r"[,;]", existing), *re.split(r"[,;]", incoming)]:
        item = normalize_text(chunk)
        if not item:
            continue
        folded = item.casefold()
        if folded not in seen:
            seen[folded] = item
    return ", ".join(list(seen.values())[:max_items])


def _merge_style_preference(existing: str, incoming: str) -> str:
    old_norm = normalize_text(existing)
    new_norm = normalize_text(incoming)
    if not old_norm:
        return new_norm
    if not new_norm or new_norm.casefold() in old_norm.casefold():
        return old_norm
    if old_norm.casefold() in new_norm.casefold():
        return new_norm
    parts = [old_norm]
    if "ngắn gọn" in old_norm.casefold() and "ngắn gọn" not in new_norm.casefold():
        parts.append(new_norm)
    elif "3 bullet" in new_norm.casefold() or "bullet" in new_norm.casefold():
        parts.append(new_norm)
    else:
        return new_norm
    merged = "; ".join(parts)
    return merged[:220]


def _is_question_sentence(sentence: str) -> bool:
    clean = normalize_text(sentence)
    if not clean:
        return True
    if clean.endswith("?"):
        return True
    folded = clean.casefold()
    if re.match(r"^(?:nhắc lại|tóm tắt|hãy nhắc|cho (?:mình |tôi )?hỏi|kể lại|liệt kê)\b", folded):
        return True
    if any(cue in folded for cue in _QUESTION_CUES):
        return True
    if _INTERROGATIVE_CO_KHONG_RE.search(folded):
        return True
    if _FUTURE_QUESTION_RE.search(folded):
        return True
    return False


def _split_contrast_clauses(sentence: str) -> list[str]:
    parts = re.split(
        r"\s*[,;]\s*|\s+(?=(?:nhưng|chứ không còn|chứ không phải|chứ không|tuy nhiên|dù trước đó)\b)",
        sentence,
        flags=re.IGNORECASE,
    )
    return [normalize_text(p) for p in parts if p and p.strip()]


def _clause_is_negated_or_noise(clause: str) -> bool:
    folded = clause.casefold()
    if _JOKE_OR_NOISE_RE.search(folded):
        return True
    if re.search(r"\b(?:không còn|không phải|không sống ở|trước đó có nhắc|lúc đầu mình nói)\b", folded):
        return True
    return False


def _clean_captured_phrase(text: str) -> str:
    phrase = normalize_text(text).strip(" .,:;\"'")
    phrase = re.sub(
        r"\s+(?:như cũ|cho\s+(?:startup|một nhóm|nhóm|bạn|team)\b.*|để\s+tiện\b.*|vài tháng\b.*|vì\s+.*|nữa nhé|nữa|nhé)$",
        "",
        phrase,
        flags=re.IGNORECASE,
    )
    return phrase.strip(" .,:;\"'")


def _extract_name_from_clause(clause: str) -> str | None:
    if re.search(r"\b(?:corgi|mèo|chó|bé|con)\b.*\btên\b", clause, re.IGNORECASE):
        return None
    for pattern in _NAME_PATTERNS:
        match = pattern.search(clause)
        if not match:
            continue
        raw = match.group(1)
        raw = re.split(r"\s+(?:và|nhưng|hiện|đang|ở|làm|nghề|chứ)\b", raw, maxsplit=1, flags=re.IGNORECASE)[0]
        cleaned = _clean_captured_phrase(raw)
        if cleaned and len(cleaned) <= 40:
            return cleaned
    return None


def _extract_location_from_sentence(sentence: str) -> tuple[str | None, bool]:
    folded = sentence.casefold()
    is_correction = any(cue in folded for cue in _CORRECTION_CUES)

    # Explicit "cập nhật từ X sang Y" or "từ X chuyển sang Y"
    transition = re.search(
        r"(?i:từ|cập nhật\s+từ)\s+([A-ZÀ-ỸĐ][\wÀ-ỹĐ.\s]{1,30}?)\s+(?i:(?:chuyển\s+)?sang\s+(?:sống\s+ở\s+|ở\s+)?)([A-ZÀ-ỸĐ][\wÀ-ỹĐ.\s]{1,30})",
        sentence,
    )
    if transition:
        locs = find_known_locations(transition.group(2))
        if locs:
            return locs[0][0], True

    clauses = _split_contrast_clauses(sentence)
    positive_locs: list[str] = []
    for clause in clauses:
        cfolded = clause.casefold()
        if re.search(r"chỉ là nơi|ví dụ cũ|đừng lấy nó làm|không sống ở|không phải nơi ở|không còn\s+(?:ở|sống)", cfolded):
            continue
        if re.search(r"\b(?:trước đó có nhắc|lúc đầu mình nói)\b", cfolded):
            continue
        has_residence_cue = bool(
            re.search(
                r"\b(?:đang ở|vẫn ở|vẫn sống ở|sống ở|hiện ở|chuyển sang sống ở|chuyển sang ở|làm việc ở|nơi ở hiện tại(?:\s+là)?|mình ở)\b",
                cfolded,
            )
        )
        if not has_residence_cue:
            continue
        locs = find_known_locations(clause)
        if locs:
            # Prefer the last mentioned known location in a positive clause unless preceded by negation.
            for loc_name, pos in reversed(locs):
                prefix = clause[:pos].casefold()
                if not _NEGATED_LOC_RE.search(prefix[-35:]):
                    positive_locs.append(loc_name)
                    break
        else:
            fallback = re.search(
                r"(?i:đang\s+sống\s+ở|sống\s+ở|đang\s+ở|hiện\s+ở|mình\s+ở|nơi\s+ở\s+hiện\s+tại\s+(?:là\s+)?)\s*([A-ZÀ-ỸĐ][\wÀ-ỹĐ\s.-]{1,35})",
                clause,
            )
            if fallback:
                candidate = _clean_captured_phrase(fallback.group(1))
                candidate = re.split(r"\s+(?:và|nhưng|chứ|để|vài)\b", candidate, maxsplit=1, flags=re.IGNORECASE)[0].strip()
                if candidate:
                    positive_locs.append(candidate)

    if positive_locs:
        return positive_locs[-1], is_correction
    return None, False


def _extract_profession_from_sentence(sentence: str) -> tuple[str | None, bool]:
    folded = sentence.casefold()
    is_correction = any(cue in folded for cue in ("không còn", "chuyển sang", "đính chính", "vẫn là", "hiện tại"))
    if re.search(r"\b(?:câu đùa|đùa với|đừng nói\s+.+?\s+nữa|thông tin cũ)\b", folded) and "vẫn là" not in folded and "hiện tại" not in folded:
        return None, False

    for clause in _split_contrast_clauses(sentence):
        cfolded = clause.casefold()
        if re.search(r"\b(?:câu đùa|đùa với|không còn làm|đừng nói|thông tin cũ)\b", cfolded):
            continue
        if re.match(r"^(?:nếu|nghĩa là)\b", cfolded):
            continue
        if re.search(r"\bchuyển sang\s+(?:sống\s+ở|ở)\b", cfolded):
            continue
        for pattern in _PROFESSION_PATTERNS:
            match = pattern.search(clause)
            if not match:
                continue
            raw = match.group(1)
            raw = re.split(r"\s+(?:và|chứ|nhưng|nếu|khi|vì)\b", raw, maxsplit=1, flags=re.IGNORECASE)[0]
            cleaned = _clean_captured_phrase(raw)
            if not cleaned or len(cleaned) > 60:
                continue
            if re.search(r"\b(?:câu đùa|đùa|ở|sống|đúng việc|của nó)\b", cleaned, re.IGNORECASE) or find_known_locations(cleaned):
                continue
            if re.search(r"^(?:nghiệp|của mình|của tôi|gì)\b", cleaned, re.IGNORECASE):
                continue
            if re.search(r"\b(?:bản đính chính|thông tin|câu chuyện)\b", cleaned, re.IGNORECASE):
                continue
            return cleaned, is_correction
    return None, False


def _extract_response_style(sentence: str) -> str | None:
    folded = sentence.casefold()
    if "style" not in folded and "trả lời" not in folded and "giải thích" not in folded and "bullet" not in folded:
        return None
    if re.search(r"\b(?:nhắc lại|hỏi lại|ví dụ cũ|kiểu lỗi|cân nhắc|ổn định gồm|nhớ luôn)\b", folded):
        return None
    if not re.search(r"\b(?:muốn|thích|hãy|nên|ưu tiên|đừng lan man|giữ nguyên)\b", folded):
        return None
    match = re.search(
        r"(?:style\s+trả\s+lời[^:]*:\s*|trả\s+lời\s+(?:theo\s+dạng\s+|thành\s+)?|giải\s+thích[^,]*,\s*(?:hãy\s+)?trả\s+lời\s+(?:thành\s+)?|câu\s+trả\s+lời\s+)(.+)$",
        sentence,
        re.IGNORECASE,
    )
    if match:
        style = _clean_captured_phrase(match.group(1))
    else:
        style = _clean_captured_phrase(sentence)
    style = re.sub(r"^(?:là|rằng|một|dạng)\s+", "", style, flags=re.IGNORECASE).strip()
    style_folded = style.casefold()
    style_cues = ("ngắn", "gọn", "bullet", "ví dụ", "trade-off", "cấu trúc", "rõ ý", "tự nhiên", "chi tiết", "lan man", "định lượng")
    if len(style) < 5 or not any(cue in style_folded for cue in style_cues):
        return None
    return style[:160]


def _extract_interests(sentence: str) -> str | None:
    folded = sentence.casefold()
    if not any(kw in folded for kw in _TECH_INTEREST_CUES):
        return None
    if not re.search(r"\b(?:thích|quan tâm|mối quan tâm|công việc mới vẫn liên quan)\b", folded):
        return None
    match = re.search(
        r"(?:quan tâm(?:\s+nhiều)?\s+(?:đến|tới)|mình\s+(?:vẫn\s+)?thích|liên quan(?:\s+nhiều)?\s+tới|dài hạn:\s*mình\s+thích)\s+([^.;!?]+)",
        sentence,
        re.IGNORECASE,
    )
    if not match:
        return None
    raw = match.group(1)
    # Split off trailing style/drink items if joined by "và".
    items: list[str] = []
    for part in re.split(r",|\bvà\b", raw, flags=re.IGNORECASE):
        item = _clean_captured_phrase(part)
        if not item:
            continue
        item_folded = item.casefold()
        if any(dk in item_folded for dk in _DRINK_KEYWORDS):
            continue
        if any(sw in item_folded for sw in ("cách giải thích", "cách trình bày", "trả lời", "ngắn gọn", "bullet")):
            continue
        if any(kw in item_folded for kw in _TECH_INTEREST_CUES):
            items.append(item)
    return ", ".join(items) if items else None


def _extract_drink(sentence: str) -> str | None:
    match = _DRINK_PATTERN.search(sentence)
    if match:
        val = _clean_captured_phrase(match.group(1))
        if val and not re.match(r"^(?:của\s|gì\b|và\s)", val, re.IGNORECASE):
            return val
    match = _DRINK_HABIT_PATTERN.search(sentence)
    if match:
        val = _clean_captured_phrase(match.group(1))
        if any(dk in val.casefold() for dk in _DRINK_KEYWORDS):
            return val
    # e.g., "Mình thích Python, AI ứng dụng và cà phê sữa đá."
    if re.search(r"\bthích\b", sentence, re.IGNORECASE):
        for part in re.split(r",|\bvà\b", sentence, flags=re.IGNORECASE):
            cleaned = _clean_captured_phrase(part)
            if any(dk in cleaned.casefold() for dk in _DRINK_KEYWORDS) and len(cleaned) <= 40:
                cleaned = re.sub(r"^(?:mình|tôi)\s+thích\s+", "", cleaned, flags=re.IGNORECASE).strip()
                if cleaned:
                    return cleaned
    return None


def _extract_food(sentence: str) -> str | None:
    for pattern in (_FOOD_PATTERN, _FOOD_HABIT_PATTERN):
        match = pattern.search(sentence)
        if match:
            val = _clean_captured_phrase(match.group(1))
            if val:
                return val
    return None


def _extract_pet(sentence: str) -> str | None:
    for pattern in (_PET_SIMPLE_PATTERN, _PET_DIRECT_PATTERN):
        match = pattern.search(sentence)
        if match:
            val = _clean_captured_phrase(match.group(1))
            if val and not re.search(r"\b(?:chắc vẫn|quá dễ thương)\b", val, re.IGNORECASE):
                return val
    return None


def _sentence_confidence(sentence: str, base: float = 0.92) -> float:
    folded = sentence.casefold()
    if _LOW_CONFIDENCE_RE.search(folded):
        return 0.45
    if "nhưng đó chỉ là câu đùa" in folded or "câu đùa" in folded:
        return 0.85
    return base


def extract_profile_candidates(message: str) -> list[ProfileFactCandidate]:
    """Extract structured profile candidates with confidence and correction flags."""

    if not message or not message.strip():
        return []

    candidates: list[ProfileFactCandidate] = []
    for sentence in split_sentences(message):
        if _is_question_sentence(sentence):
            continue
        conf = _sentence_confidence(sentence)

        # Evaluate each clause separately for name when multiple clauses exist.
        for clause in _split_contrast_clauses(sentence):
            if _clause_is_negated_or_noise(clause):
                continue
            name = _extract_name_from_clause(clause)
            if name:
                candidates.append(ProfileFactCandidate("name", name, conf, sentence))
                break

        location, loc_corr = _extract_location_from_sentence(sentence)
        if location:
            candidates.append(ProfileFactCandidate("location", location, conf, sentence, is_correction=loc_corr))

        profession, prof_corr = _extract_profession_from_sentence(sentence)
        if profession:
            candidates.append(ProfileFactCandidate("profession", profession, conf, sentence, is_correction=prof_corr))

        style = _extract_response_style(sentence)
        if style:
            candidates.append(ProfileFactCandidate("response_style", style, min(conf, 0.88), sentence))

        interests = _extract_interests(sentence)
        if interests:
            candidates.append(ProfileFactCandidate("interests", interests, min(conf, 0.86), sentence))

        drink = _extract_drink(sentence)
        if drink:
            candidates.append(ProfileFactCandidate("favorite_drink", drink, min(conf, 0.88), sentence))

        food = _extract_food(sentence)
        if food:
            candidates.append(ProfileFactCandidate("favorite_food", food, min(conf, 0.90), sentence))

        pet = _extract_pet(sentence)
        if pet:
            candidates.append(ProfileFactCandidate("pet", pet, min(conf, 0.90), sentence))

    # Keep the latest candidate per field within the same message.
    deduped: dict[str, ProfileFactCandidate] = {}
    for cand in candidates:
        deduped[cand.field] = cand
    return list(deduped.values())


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts meeting default confidence."""

    return {
        cand.field: cand.value
        for cand in extract_profile_candidates(message)
        if cand.confidence >= DEFAULT_CONFIDENCE_THRESHOLD
    }


def _deduplicate_text_chunks(text: str, max_chars: int = 160) -> str:
    """Compress repeated clauses inside a single verbose message."""

    sentences = split_sentences(text)
    seen: set[str] = set()
    kept: list[str] = []
    for sent in sentences:
        folded = sent.casefold()
        if folded in seen:
            continue
        seen.add(folded)
        kept.append(sent)
    joined = " ".join(kept) if kept else normalize_text(text)
    if len(joined) > max_chars:
        joined = joined[: max_chars - 3].rstrip() + "..."
    return joined


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a concise compact summary of older messages while preserving stable facts."""

    if not messages or max_items <= 0:
        return ""

    pinned_facts: list[str] = []
    seen_facts: set[str] = set()
    notes: list[str] = []
    seen_notes: set[str] = set()

    for msg in messages:
        role = str(msg.get("role", "user")).strip() or "user"
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue
        if role == "user":
            facts = extract_profile_updates(content)
            for key, val in facts.items():
                label = PROFILE_FIELDS.get(key, key)
                fact_line = f"[Fact] {label}: {val}"
                folded_fact = fact_line.casefold()
                if folded_fact not in seen_facts:
                    seen_facts.add(folded_fact)
                    pinned_facts.append(fact_line)

        compressed = _deduplicate_text_chunks(content)
        note_line = f"- {role}: {compressed}"
        folded_note = note_line.casefold()
        if folded_note not in seen_notes:
            seen_notes.add(folded_note)
            notes.append(note_line)

    selected = pinned_facts[:max_items]
    remaining_slots = max(0, max_items - len(selected))
    if remaining_slots > 0 and notes:
        selected.extend(notes[-remaining_slots:])
    return "\n".join(selected)


@dataclass
class CompactMemoryManager:
    """Compact memory manager that keeps recent messages and summarizes older context."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {"messages": [], "summary": "", "compactions": 0}
        return self.state[thread_id]

    def _context_tokens(self, thread_state: dict[str, object]) -> int:
        summary = str(thread_state.get("summary", ""))
        messages: list[dict[str, str]] = thread_state.get("messages", [])  # type: ignore[assignment]
        total = estimate_tokens(summary)
        for msg in messages:
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        if self._context_tokens(thread) <= self.threshold_tokens:
            return

        keep = max(0, self.keep_messages)
        if keep == 0:
            evicted = list(messages)
            recent: list[dict[str, str]] = []
        elif len(messages) > keep:
            evicted = messages[:-keep]
            recent = messages[-keep:]
        else:
            return

        if not evicted:
            return

        previous_summary = str(thread.get("summary", "")).strip()
        new_summary_part = summarize_messages(evicted, max_items=4)
        thread["summary"] = _merge_summaries(previous_summary, new_summary_part, max_items=6)
        thread["messages"] = recent
        thread["compactions"] = int(thread["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        thread = self.state[thread_id]
        messages = [dict(m) for m in thread["messages"]]  # type: ignore[index]
        return {
            "messages": messages,
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])


def _merge_summaries(previous_summary: str, new_summary: str, max_items: int = 6) -> str:
    """Merge existing summary with newly evicted summary while keeping pinned `[Fact]` lines."""

    pinned: dict[str, str] = {}
    notes: list[str] = []
    seen_notes: set[str] = set()

    for block in (previous_summary, new_summary):
        if not block:
            continue
        for raw_line in block.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("[Fact] "):
                label_key = line.split(":", 1)[0].casefold()
                pinned[label_key] = line
            else:
                folded = line.casefold()
                if folded not in seen_notes:
                    seen_notes.add(folded)
                    notes.append(line)

    result = list(pinned.values())[:max_items]
    remaining = max(0, max_items - len(result))
    if remaining > 0 and notes:
        result.extend(notes[-remaining:])
    return "\n".join(result)


class LiveRateLimiter:
    """Process-wide RPM pacer for optional live-mode LLM calls."""

    def __init__(
        self,
        clock_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self._clock_fn = clock_fn or time.monotonic
        self._sleep_fn = sleep_fn or time.sleep
        self._last_call_ts: float | None = None

    def wait_slot(self, min_interval_seconds: float | None = None) -> float:
        interval = (
            float(os.getenv("LIVE_MIN_INTERVAL_SECONDS", "6.5"))
            if min_interval_seconds is None
            else min_interval_seconds
        )
        slept = 0.0
        if interval > 0 and self._last_call_ts is not None:
            remaining = interval - (self._clock_fn() - self._last_call_ts)
            if remaining > 0:
                self._sleep_fn(remaining)
                slept = remaining
        self._last_call_ts = self._clock_fn()
        return slept

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            self._sleep_fn(seconds)
            self._last_call_ts = self._clock_fn()


_SHARED_LIVE_LIMITER = LiveRateLimiter()
_RATE_LIMIT_MARKERS = ("429", "rate limit", "rate_limit", "resource_exhausted", "resource exhausted", "too many requests")


def _extract_retry_seconds(error_text: str) -> float | None:
    match = re.search(r"retry(?:\s+in|\s+after|delay[\"':\s]+)\s*([0-9]+(?:\.[0-9]+)?)\s*s?", error_text, re.IGNORECASE)
    if match:
        return float(match.group(1))
    return None


def invoke_live_with_backoff(
    runnable: Any,
    payload: dict[str, Any],
    *,
    config: dict[str, Any] | None = None,
    limiter: LiveRateLimiter | None = None,
) -> Any:
    """Invoke a live LangChain runnable with per-minute pacing and 429 exponential backoff."""

    active_limiter = limiter or _SHARED_LIVE_LIMITER
    max_retries = max(0, int(os.getenv("LIVE_MAX_RETRIES", "3")))
    base_delay = max(1.0, float(os.getenv("LIVE_RETRY_BASE_SECONDS", "15.0")))

    for attempt in range(max_retries + 1):
        active_limiter.wait_slot()
        try:
            return runnable.invoke(payload, config=config)
        except Exception as exc:
            err_text = str(exc)
            folded = err_text.casefold()
            is_rate_limit = any(marker in folded for marker in _RATE_LIMIT_MARKERS)
            if not is_rate_limit or attempt >= max_retries:
                raise
            suggested = _extract_retry_seconds(err_text)
            delay = max(suggested + 1.0 if suggested is not None else 0.0, base_delay * (2**attempt))
            active_limiter.sleep(min(delay, 90.0))

