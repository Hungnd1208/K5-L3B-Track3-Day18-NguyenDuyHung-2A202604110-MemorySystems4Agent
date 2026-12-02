from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import (
    LiveRateLimiter,
    UserProfileStore,
    estimate_tokens,
    extract_profile_candidates,
    invoke_live_with_backoff,
)


def make_config(tmp_path: Path):
    """Build an isolated offline LabConfig inside `tmp_path` with a low compact threshold."""

    root = Path(__file__).resolve().parents[3]
    base_cfg = load_config(root)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base_cfg,
        state_dir=state_dir,
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` supports create, read, single-occurrence edit, and user isolation."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("student_a") == ""
    assert store.file_size("student_a") == 0

    written_path = store.write_text("student_a", "Nơi ở: Hà Nội. Dự án tại Hà Nội.")
    store.write_text("student_b", "Nơi ở: Cần Thơ.")

    assert written_path == store.path_for("student_a")
    assert store.edit_text("student_a", "Hà Nội", "Hải Phòng") is True
    assert store.read_text("student_a") == "Nơi ở: Hải Phòng. Dự án tại Hà Nội."
    assert store.edit_text("student_a", "không có trong file", "x") is False
    assert store.read_text("student_b") == "Nơi ở: Cần Thơ."
    assert store.file_size("student_a") == len("Nơi ở: Hải Phòng. Dự án tại Hà Nội.".encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while preserving recent turns and earlier facts."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("reader_01", "long_thread", "Mình tên là Minh Quân. Mình đang sống ở Quy Nhơn.")
    for idx in range(14):
        filler = f"Ghi chú kiến trúc hệ thống phần mềm dài tập trung vào bộ nhớ vòng lặp {idx}. " * 8
        agent.reply("reader_01", "long_thread", filler)

    ctx = agent.compact_memory.context("long_thread")
    assert agent.compaction_count("long_thread") >= 2
    assert len(ctx["messages"]) == cfg.compact_keep_messages
    assert ctx["summary"].strip() != ""
    assert "minh quân" in unicodedata.normalize("NFC", ctx["summary"]).casefold()


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify AdvancedAgent recalls across fresh threads and restarted instances while Baseline forgets."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    baseline.reply("user_x", "session_1", "Mình tên là Thảo Vy và mình sống ở Cần Thơ.")
    base_same = baseline.reply("user_x", "session_1", "Mình tên gì?")["response"].casefold()
    base_new = baseline.reply("user_x", "session_2", "Mình tên gì và ở đâu?")["response"].casefold()
    assert "thảo vy" in base_same
    assert "thảo vy" not in base_new and "cần thơ" not in base_new
    assert baseline.memory_file_size("user_x") == 0

    adv_1 = AdvancedAgent(cfg, force_offline=True)
    adv_1.reply("user_x", "session_1", "Mình tên là Thảo Vy. Mình đang sống ở Cần Thơ.")
    assert adv_1.memory_file_size("user_x") > 0

    adv_restarted = AdvancedAgent(cfg, force_offline=True)
    adv_new = adv_restarted.reply("user_x", "session_2", "Mình tên gì và hiện tại đang ở đâu?")["response"].casefold()
    assert "thảo vy" in adv_new and "cần thơ" in adv_new


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare cumulative prompt tokens of Baseline vs Advanced on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(25):
        turn = f"Bối cảnh nhật ký kỹ thuật dài về đánh giá agent và quản lý ngữ cảnh lần {idx}. " * 9
        baseline.reply("bench_user", "stress_thread", turn)
        advanced.reply("bench_user", "stress_thread", turn)

    assert advanced.compaction_count("stress_thread") > 0
    assert baseline.compaction_count("stress_thread") == 0
    assert 0 < advanced.prompt_token_usage("stress_thread") < baseline.prompt_token_usage("stress_thread")


def test_unseen_user_correction_noise_and_nfd_unicode(tmp_path: Path) -> None:
    """Non-dataset test: NFD Unicode input, multiple corrections, and noisy clauses."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    nfd_intro = unicodedata.normalize("NFD", "Mình tên là Bảo Trâm. Mình đang sống ở Hải Phòng. Mình làm data analyst.")
    agent.reply("bao_tram", "t1", nfd_intro)
    agent.reply("bao_tram", "t2", "Mình không còn ở Hải Phòng, giờ mình chuyển sang sống ở Vĩnh.")
    agent.reply("bao_tram", "t2", "Mình đính chính: nơi ở hiện tại là Đà Lạt chứ không phải Vinh.")
    agent.reply("bao_tram", "t2", "Tokyo chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("bao_tram", "t2", "Product owner chỉ là câu đùa, nghề nghiệp hiện tại vẫn là data analyst.")

    restarted = AdvancedAgent(cfg, force_offline=True)
    ans = restarted.reply("bao_tram", "t3", "Tên mình, nơi ở hiện tại và nghề nghiệp hiện tại là gì?")["response"]
    norm_ans = unicodedata.normalize("NFC", ans).casefold()

    assert "bảo trâm" in norm_ans
    assert "đà lạt" in norm_ans
    assert "data analyst" in norm_ans
    assert "hải phòng" not in norm_ans
    assert "tokyo" not in norm_ans
    assert "product owner" not in norm_ans


def test_bonus_confidence_threshold_ablation(tmp_path: Path) -> None:
    """Bonus B1: verify `confidence_threshold` blocks uncertain facts while preserving confident ones."""

    uncertain_msg = "Mình có lẽ sẽ chuyển sang sống ở Vũng Tàu."
    cands = extract_profile_candidates(uncertain_msg)
    assert cands and cands[0].confidence < 0.7

    strict_cfg = replace(make_config(tmp_path / "strict"), confidence_threshold=0.7)
    strict_agent = AdvancedAgent(strict_cfg, force_offline=True)
    strict_agent.reply("u_conf", "t1", "Mình đang sống ở Quy Nhơn.")
    strict_agent.reply("u_conf", "t1", uncertain_msg)
    strict_ans = strict_agent.reply("u_conf", "t2", "Hiện tại mình đang ở đâu?")["response"].casefold()
    assert "quy nhơn" in strict_ans and "vũng tàu" not in strict_ans

    permissive_cfg = replace(make_config(tmp_path / "permissive"), confidence_threshold=0.3)
    permissive_agent = AdvancedAgent(permissive_cfg, force_offline=True)
    permissive_agent.reply("u_conf", "t1", "Mình đang sống ở Quy Nhơn.")
    permissive_agent.reply("u_conf", "t1", uncertain_msg)
    perm_ans = permissive_agent.reply("u_conf", "t2", "Hiện tại mình đang ở đâu?")["response"].casefold()
    assert "vũng tàu" in perm_ans


def test_bonus_controlled_memory_decay_and_reinforcement(tmp_path: Path) -> None:
    """Bonus B2: deterministic time-based decay drops stale facts while reinforcing accessed ones."""

    day = 86400.0
    clock = [1_700_000_000.0]

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(
        cfg,
        force_offline=True,
        decay_half_life_days=30.0,
        decay_min_strength=0.25,
        clock_fn=lambda: clock[0],
    )

    agent.reply("u_decay", "t1", "Mình đang sống ở Huế. Đồ uống yêu thích là trà đào.")

    # Reinforce `location` at day 35 and day 65, leaving `favorite_drink` untouched.
    clock[0] += 35 * day
    assert "huế" in agent.reply("u_decay", "t2", "Hiện tại mình đang ở đâu?")["response"].casefold()
    clock[0] += 30 * day
    assert "huế" in agent.reply("u_decay", "t3", "Hiện tại mình đang ở đâu?")["response"].casefold()

    # At day 95, untouched `favorite_drink` (age 95d, hits=1 -> ~0.11 < 0.25) decays out,
    # whereas reinforced `location` (age 30d from last access, hits=3 -> ~0.65 >= 0.25) remains active.
    clock[0] += 30 * day
    ans = agent.reply("u_decay", "t4", "Mình đang ở đâu và đồ uống yêu thích là gì?")["response"].casefold()
    assert "huế" in ans
    assert "trà đào" not in ans

    pruned = agent.profile_store.prune_decayed_facts("u_decay", now=clock[0], decay_half_life_days=30.0, min_strength=0.25)
    assert pruned == ["favorite_drink"]


def test_bonus_live_mode_routing_with_stub_agent(tmp_path: Path, monkeypatch) -> None:
    """Bonus B3: verify live-mode routing uses LangChain message/usage helpers when enabled."""

    class FakeAIMessage:
        type = "ai"
        content = "Live response: Bạn tên là Minh Anh."
        usage_metadata = {"input_tokens": 42, "output_tokens": 9}

    class FakeHumanMessage:
        type = "human"
        def __init__(self, content: str) -> None:
            self.content = content

    class FakeRunnable:
        def __init__(self) -> None:
            self.invocations = []

        def invoke(self, payload, config=None):
            self.invocations.append((payload, config))
            return {"messages": [FakeHumanMessage("Mình tên gì?"), FakeAIMessage()]}

    fake_base = FakeRunnable()
    fake_adv = FakeRunnable()
    monkeypatch.setenv("LIVE_MIN_INTERVAL_SECONDS", "0")
    monkeypatch.setattr(BaselineAgent, "_maybe_build_langchain_agent", lambda self: fake_base)
    monkeypatch.setattr(AdvancedAgent, "_maybe_build_langchain_agent", lambda self: fake_adv)

    live_cfg = replace(make_config(tmp_path), live_mode=True)
    base = BaselineAgent(live_cfg, force_offline=False)
    adv = AdvancedAgent(live_cfg, force_offline=False)

    base_res = base.reply("u1", "th1", "Mình tên gì?")
    adv_res = adv.reply("u1", "th2", "Mình tên gì?")

    assert base_res["mode"] == "live" and base_res["prompt_tokens"] == 42
    assert adv_res["mode"] == "live" and adv_res["prompt_tokens"] == 42
    assert base.prompt_token_usage("th1") == 42
    assert adv.prompt_token_usage("th2") == 42
    assert adv.token_usage("th2") == estimate_tokens("Mình tên gì?") + estimate_tokens(FakeAIMessage.content)
    assert len(fake_base.invocations) == 1 and len(fake_adv.invocations) == 1


def test_bonus_live_rate_limiter_pacing_and_retry(monkeypatch) -> None:
    """Bonus B3: verify RPM pacing and exponential backoff retry on 429 errors."""

    clock = [100.0]
    sleeps: list[float] = []

    def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        clock[0] += sec

    limiter = LiveRateLimiter(clock_fn=lambda: clock[0], sleep_fn=fake_sleep)
    monkeypatch.setenv("LIVE_MIN_INTERVAL_SECONDS", "6.5")
    monkeypatch.setenv("LIVE_MAX_RETRIES", "2")
    monkeypatch.setenv("LIVE_RETRY_BASE_SECONDS", "15")

    class FlakyRunnable:
        def __init__(self) -> None:
            self.calls = 0

        def invoke(self, payload, config=None):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED: please retry in 12s")
            return {"ok": True}

    runnable = FlakyRunnable()
    res = invoke_live_with_backoff(runnable, {"messages": []}, limiter=limiter)
    assert res == {"ok": True}
    assert runnable.calls == 2
    assert sleeps and sleeps[0] >= 15.0
