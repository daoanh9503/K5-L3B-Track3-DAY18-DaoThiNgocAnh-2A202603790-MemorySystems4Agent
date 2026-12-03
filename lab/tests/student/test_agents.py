from __future__ import annotations

import dataclasses
import unicodedata
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens, extract_profile_updates, merge_profile_value


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def ask(agent, user_id: str, thread_id: str, message: str) -> str:
    result = agent.reply(user_id, thread_id, message)
    assert isinstance(result, dict) and isinstance(result.get("response"), str)
    return norm(result["response"])


def make_config(tmp_path: Path):
    """Config cô lập cho test: state riêng trong tmp_path, ngưỡng compact nhỏ để compact xảy ra nhanh."""

    base = load_config(tmp_path)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return dataclasses.replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """User.md: tạo/đọc/sửa trực tiếp, agent tự ghi fact, correction thay fact cũ, đọc lại sau restart."""

    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)
    store = agent.profile_store

    # CRUD trực tiếp: file nằm trong thư mục profile của state, mỗi user một file.
    path = store.write_text("lan", "# Hồ sơ\n- ghi chú: Cần Thơ và Cần Thơ\n")
    assert Path(path).resolve().is_relative_to((config.state_dir / "profiles").resolve())
    assert store.read_text("lan").endswith("Cần Thơ và Cần Thơ\n")
    assert store.edit_text("lan", "Cần Thơ", "Đà Lạt") is True
    assert "Đà Lạt và Cần Thơ" in store.read_text("lan")  # chỉ thay đúng một lần
    assert store.edit_text("lan", "không có trong file", "x") is False
    assert store.path_for("lan") != store.path_for("khoa")

    # Agent ghi fact vào User.md của đúng user.
    ask(agent, "khoa", "learn", "Mình tên là Minh Khoa. Mình đang sống ở Cần Thơ.")
    profile = norm(store.read_text("khoa"))
    assert "minh khoa" in profile and "cần thơ" in profile
    assert "minh khoa" not in norm(store.read_text("lan"))

    # Correction: fact mới thay fact cũ ngay trong file, không để hai giá trị cùng tồn tại.
    ask(agent, "khoa", "learn", "Mình không còn ở Cần Thơ nữa, giờ mình chuyển sang sống ở Đà Lạt.")
    profile = norm(store.read_text("khoa"))
    assert "đà lạt" in profile and "cần thơ" not in profile

    # Persistent: instance mới đọc lại đúng nội dung từ đĩa.
    restarted = AdvancedAgent(config, force_offline=True)
    assert restarted.profile_facts("khoa").get("location") == "Đà Lạt"
    assert restarted.memory_file_size("khoa") == len(store.read_text("khoa").encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    """Thread dài vượt ngưỡng → compact; giữ đúng recent messages, summary giữ fact cũ, thread khác không bị ảnh hưởng."""

    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)

    # Thread ngắn dưới ngưỡng: không compact.
    ask(agent, "an", "short", "Xin chào")
    assert agent.compaction_count("short") == 0

    ask(agent, "an", "long", "Mình tên là Ngọc An.")
    filler = "Mình đang đọc tài liệu dài về kiến trúc hệ thống phân tán và cách đo độ trễ. " * 4
    for idx in range(8):
        ask(agent, "an", "long", f"{filler}{idx}")

    ctx = agent.compact_memory.context("long")
    assert agent.compaction_count("long") >= 2
    assert ctx["compactions"] == agent.compaction_count("long")
    # Recent messages giữ nguyên văn, đúng số lượng keep_messages.
    assert len(ctx["messages"]) <= config.compact_keep_messages
    assert ctx["messages"][-1]["role"] == "assistant"
    # Summary có nội dung, ngắn hơn lịch sử bị thay và vẫn giữ fact nói từ đầu thread.
    assert ctx["summary"].strip()
    assert "ngọc an" in norm(ctx["summary"])
    assert estimate_tokens(ctx["summary"]) < 8 * estimate_tokens(filler)
    # Counter tách theo thread.
    assert agent.compaction_count("short") == 0
    assert agent.compaction_count("never-used") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced nhớ qua thread + instance mới; Baseline chỉ nhớ trong thread đang dùng."""

    config = make_config(tmp_path)
    learn = "Mình tên là Hoài Thu. Mình đang sống ở Cần Thơ. Món ăn yêu thích là bún riêu."
    question = "Nhắc lại giúp mình: tên, nơi ở hiện tại và món ăn yêu thích của mình."

    advanced = AdvancedAgent(config, force_offline=True)
    ask(advanced, "thu", "session-1", learn)
    restarted = AdvancedAgent(config, force_offline=True)  # mô phỏng phiên mới (RAM trống)
    answer = ask(restarted, "thu", "session-2", question)
    assert "hoài thu" in answer and "cần thơ" in answer and "bún riêu" in answer

    baseline = BaselineAgent(config, force_offline=True)
    ask(baseline, "thu", "session-1", learn)
    same_thread = ask(baseline, "thu", "session-1", "Mình tên gì?")
    assert "hoài thu" in same_thread
    fresh = ask(baseline, "thu", "session-2", question)
    assert "hoài thu" not in fresh and "cần thơ" not in fresh and "bún riêu" not in fresh
    assert baseline.memory_file_size("thu") == 0

    # Ca ngoài dataset: correction + nhiễu (đi công tác, câu đùa, câu hỏi) không ghi đè fact thật.
    ask(restarted, "thu", "session-3", "Mình làm data scientist.")
    ask(restarted, "thu", "session-3", "Singapore chỉ là nơi mình đi công tác tuần trước.")
    ask(restarted, "thu", "session-3", "Giáo viên chỉ là câu đùa thôi, nghề của mình vẫn là data scientist.")
    ask(restarted, "thu", "session-3", "Mình có sống ở Singapore không?")
    answer = ask(AdvancedAgent(config, force_offline=True), "thu", "session-4",
                 "Hiện tại mình đang ở đâu và làm nghề gì?")
    assert "cần thơ" in answer and "data scientist" in answer
    assert "singapore" not in answer and "giáo viên" not in answer


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Thread dài: Advanced (compact) xử lý ít prompt token hơn Baseline mà vẫn giữ fact."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    first = "Mình tên là Quốc Bảo và mình đang sống ở Hải Phòng."
    baseline.reply("bao", "long", first)
    advanced.reply("bao", "long", first)
    for idx in range(30):
        text = ("Bản tin kỹ thuật dài về pipeline dữ liệu, giám sát và chi phí hạ tầng. " * 6) + str(idx)
        baseline.reply("bao", "long", text)
        advanced.reply("bao", "long", text)

    base_prompt = baseline.prompt_token_usage("long")
    adv_prompt = advanced.prompt_token_usage("long")
    assert advanced.compaction_count("long") > 0
    assert baseline.compaction_count("long") == 0
    assert 0 < adv_prompt < base_prompt
    assert adv_prompt < 0.5 * base_prompt  # giảm rõ rệt, không chỉ chênh vài token

    # "Agent tokens only" dùng chung estimator nên hai agent chỉ khác nhau ở phần response.
    assert advanced.token_usage("long") > 0 and baseline.token_usage("long") > 0

    # Giảm prompt nhưng không đánh mất fact: phiên mới vẫn nhớ.
    answer = ask(advanced, "bao", "fresh", "Mình tên gì và đang ở đâu?")
    assert "quốc bảo" in answer and "hải phòng" in answer


def test_extraction_edge_cases_outside_dataset() -> None:
    """Ca ngoài dataset cho các lỗi đã từng gặp khi chạy benchmark."""

    # "cách"/"các" không được hiểu là món "cá".
    assert "favorite_food" not in extract_profile_updates("Mình thích cách giải thích có so sánh trade-off.")
    # "yêu cầu" không phải "yêu ...".
    assert "interests" not in extract_profile_updates("Sau buổi học mình sẽ yêu cầu các bạn viết về memory decay.")
    # Đính chính "A chứ không còn B": giữ A, bỏ B.
    facts = extract_profile_updates("Giờ mình đang ở Vũng Tàu chứ không còn ở Biên Hòa nữa.")
    assert facts.get("location") == "Vũng Tàu"
    # Đổi nghề "chuyển sang X engineer" không bị hiểu là chuyển nhà.
    facts = extract_profile_updates("Mình không còn làm frontend nữa, giờ chuyển sang MLOps engineer.")
    assert facts.get("profession") == "MLOps engineer" and "location" not in facts
    # Câu hỏi không thành fact.
    assert extract_profile_updates("Mình đang ở Vũng Tàu phải không?") == {}

    # Style là preference tích luỹ: câu "giữ trả lời gọn" bổ sung, không xoá "ngắn gọn" đã biết...
    merged = merge_profile_value("response_style", "ngắn gọn", "gọn có bullet", "hãy trả lời gọn có bullet")
    assert "ngắn gọn" in merged and "gọn có bullet" in merged
    # ...nhưng khi user đính chính thì thay hẳn; field thường (nơi ở) luôn thay.
    assert merge_profile_value("response_style", "ngắn gọn", "chi tiết", "Mình không muốn ngắn gọn nữa") == "chi tiết"
    assert merge_profile_value("location", "Huế", "Đà Nẵng", "Mình ở Đà Nẵng") == "Đà Nẵng"
