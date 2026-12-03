from __future__ import annotations

import dataclasses
import json
import re
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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


# ---------------------------------------------------------------------------
# Dataset loading (chấp nhận nhiều dạng schema JSON)
# ---------------------------------------------------------------------------

_TURN_KEYS = ("turns", "messages", "dialogue", "dialog", "conversation", "history", "user_turns")
_SESSION_KEYS = ("sessions", "threads")
_QUESTION_KEYS = ("recall_questions", "questions", "recall", "probes", "tests", "checks", "queries", "eval")
_QUESTION_TEXT_KEYS = ("question", "q", "prompt", "query", "message", "content", "text")
_EXPECTED_KEYS = (
    "expected_contains", "expected", "expected_facts", "expected_keywords", "expected_answer", "expected_answers",
    "answers", "answer", "must_include", "keywords", "facts",
)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _turn_text(turn: Any) -> str | None:
    """Lấy nội dung tin nhắn *của user* từ một turn (str hoặc dict)."""

    if isinstance(turn, str):
        return turn.strip() or None
    if not isinstance(turn, dict):
        return None
    role = str(turn.get("role", turn.get("speaker", "user"))).lower()
    if role not in {"user", "human", "khach", "khách", "u"}:
        return None
    for key in ("content", "text", "message", "user", "utterance", "value"):
        if isinstance(turn.get(key), str) and turn[key].strip():
            return turn[key].strip()
    return None


def _normalize_question(item: Any) -> dict[str, Any] | None:
    if isinstance(item, str):
        return {"question": item, "expected": []}
    if not isinstance(item, dict):
        return None
    question = next((item[k] for k in _QUESTION_TEXT_KEYS if isinstance(item.get(k), str)), None)
    if not question:
        return None
    expected: list[str] = []
    for key in _EXPECTED_KEYS:
        if key in item and item[key] not in (None, ""):
            expected = [str(x) for x in _as_list(item[key]) if str(x).strip()]
            break
    return {"question": question, "expected": expected}


def _normalize_conversation(raw: dict[str, Any], index: int) -> dict[str, Any]:
    conv_id = str(raw.get("id") or raw.get("conversation_id") or raw.get("name") or f"conv-{index}")
    user_id = str(raw.get("user_id") or raw.get("user") or f"user-{conv_id}")

    sessions: list[dict[str, Any]] = []
    session_raw = next((raw[k] for k in _SESSION_KEYS if isinstance(raw.get(k), list)), None)
    if session_raw is not None:
        for s_idx, session in enumerate(session_raw):
            if isinstance(session, dict):
                turns_raw = next((session[k] for k in _TURN_KEYS if isinstance(session.get(k), list)), [])
                thread_id = str(session.get("thread_id") or f"{conv_id}-s{s_idx}")
            else:
                turns_raw, thread_id = _as_list(session), f"{conv_id}-s{s_idx}"
            turns = [t for t in (_turn_text(x) for x in turns_raw) if t]
            sessions.append({"thread_id": thread_id, "turns": turns})
    else:
        turns_raw = next((raw[k] for k in _TURN_KEYS if isinstance(raw.get(k), list)), [])
        turns = [t for t in (_turn_text(x) for x in turns_raw) if t]
        sessions.append({"thread_id": str(raw.get("thread_id") or f"{conv_id}-main"), "turns": turns})

    questions_raw = next((raw[k] for k in _QUESTION_KEYS if isinstance(raw.get(k), (list, dict, str))), [])
    if isinstance(questions_raw, dict):  # dạng {"câu hỏi": ["đáp án", ...]}
        questions_raw = [{"question": q, "expected": a} for q, a in questions_raw.items()]
    questions = [q for q in (_normalize_question(x) for x in _as_list(questions_raw)) if q]

    return {"id": conv_id, "user_id": user_id, "sessions": sessions, "questions": questions}


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc file JSON hội thoại và chuẩn hoá về dạng:

    `{"id", "user_id", "sessions": [{"thread_id", "turns": [str]}], "questions": [{"question", "expected": [str]}]}`
    """

    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        for key in ("conversations", "data", "items", "dialogues", "scenarios"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            data = [data]
    if not isinstance(data, list):
        raise ValueError(f"Không đọc được danh sách hội thoại từ {path}")
    return [_normalize_conversation(item, i) for i, item in enumerate(data) if isinstance(item, dict)]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", str(text or ""))
    folded = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    folded = folded.replace("đ", "d").replace("Đ", "D").lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", folded)).strip()


def _fact_found(answer_folded: str, fact: str) -> bool:
    # Cho phép đáp án thay thế: "Sài Gòn|TP.HCM|Hồ Chí Minh"
    for alternative in str(fact).split("|"):
        needle = _fold(alternative)
        if needle and re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", answer_folded):
            return True
    return False


def _match_ratio(answer: str, expected: list[str]) -> float:
    if not expected:
        return 1.0
    folded = _fold(answer)
    return sum(_fact_found(folded, fact) for fact in expected) / len(expected)


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu có đủ mọi fact mong đợi, 0.5 nếu có một phần, 0 nếu không có fact nào.

    Theo hợp đồng: expected rỗng = 0 (không có gì để kiểm chứng thì không cho điểm recall).
    """

    if not expected:
        return 0.0
    ratio = _match_ratio(answer, expected)
    if ratio >= 1.0:
        return 1.0
    return 0.5 if ratio > 0 else 0.0


_UNKNOWN_RE = re.compile(r"\b(?:chua (?:co|biet)|khong (?:biet|nho|ro)|chua duoc nhac)\b")


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Điểm chất lượng heuristic cho offline mode, thang 0–5 (không phải đánh giá ngữ nghĩa).

    quality = 3 × coverage + 1 × honesty + 1 × concise
    - coverage: tỉ lệ fact mong đợi xuất hiện trong câu trả lời (0..1).
    - honesty: 1 nếu không "nói chưa biết" khi lẽ ra phải nhớ (hoặc vẫn nêu được fact); 0 nếu
      trả lời "chưa biết" mà không có fact nào. Khi expected rỗng: 1.
    - concise: 1 nếu 10–400 ký tự, 0.5 nếu ≤ 800 ký tự, 0 nếu dài hơn.
    Câu trả lời rỗng = 0.
    """

    text = str(answer or "").strip()
    if not text:
        return 0.0
    folded = _fold(text)
    coverage = _match_ratio(text, expected) if expected else 0.0
    if 10 <= len(text) <= 400:
        concise = 1.0
    elif len(text) <= 800:
        concise = 0.5
    else:
        concise = 0.0
    says_unknown = bool(_UNKNOWN_RE.search(folded))
    honesty = 1.0 if (not expected or not says_unknown or coverage > 0) else 0.0
    score = 3.0 * coverage + honesty + concise
    return round(max(0.0, min(5.0, score)), 4)


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent trên toàn bộ hội thoại.

    1. Với mỗi hội thoại: đưa các turn vào thread của nó, rồi hỏi ngay các câu recall.
    2–3. Cộng `agent tokens only` và `prompt tokens processed` của mọi thread đã dùng.
    4. MỖI câu recall chạy trên một thread mới tinh (đo cross-session recall); token của các
       thread này cũng được cộng vào tổng.
    5. Lấy trung bình recall và quality trên tất cả câu hỏi.
    6. Ghi lại mức tăng kích thước file memory và tổng số lần compaction.
    """

    threads_used: list[str] = []
    users_seen: dict[str, int] = {}
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    # Chấp nhận cả conversation thô (schema dataset: `turns` + `recall_questions`) lẫn đã chuẩn hoá.
    conversations = [
        conv if "sessions" in conv and "questions" in conv else _normalize_conversation(conv, idx)
        for idx, conv in enumerate(conversations)
    ]

    for conv in conversations:
        user_id = conv["user_id"]
        if user_id not in users_seen:
            users_seen[user_id] = agent.memory_file_size(user_id)

        for session in conv["sessions"]:
            thread_id = f"{agent_name}:{session['thread_id']}"
            threads_used.append(thread_id)
            for turn in session["turns"]:
                agent.reply(user_id, thread_id, turn)

        for q_idx, item in enumerate(conv["questions"]):
            recall_thread = f"{agent_name}:{conv['id']}:recall-{q_idx}"
            threads_used.append(recall_thread)
            result = agent.reply(user_id, recall_thread, item["question"])
            answer = str(result.get("response", "")) if isinstance(result, dict) else str(result)
            recall_scores.append(recall_points(answer, item["expected"]))
            quality_scores.append(heuristic_quality(answer, item["expected"]))

    unique_threads = list(dict.fromkeys(threads_used))
    agent_tokens = sum(int(agent.token_usage(t)) for t in unique_threads)
    prompt_tokens = sum(int(agent.prompt_token_usage(t)) for t in unique_threads)
    compactions = sum(int(agent.compaction_count(t)) for t in unique_threads)
    memory_growth = sum(
        max(0, int(agent.memory_file_size(user_id)) - before) for user_id, before in users_seen.items()
    )

    def _avg(values: list[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens,
        prompt_tokens_processed=prompt_tokens,
        recall_score=_avg(recall_scores),
        response_quality=_avg(quality_scores),
        memory_growth_bytes=memory_growth,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    body = [
        [
            row.agent_name,
            f"{row.agent_tokens_only:,}",
            f"{row.prompt_tokens_processed:,}",
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}",
            f"{row.memory_growth_bytes:,}",
            str(row.compactions),
        ]
        for row in rows
    ]
    widths = [max(len(h), *(len(r[i]) for r in body)) if body else len(h) for i, h in enumerate(headers)]

    def _line(cells: list[str]) -> str:
        return "| " + " | ".join(
            cell.ljust(widths[i]) if i == 0 else cell.rjust(widths[i]) for i, cell in enumerate(cells)
        ) + " |"

    separator = "| " + " | ".join(
        "-" * widths[i] if i == 0 else "-" * (widths[i] - 1) + ":" for i in range(len(headers))
    ) + " |"
    return "\n".join([_line(headers), separator, *(_line(r) for r in body)])


def _run_suite(title: str, dataset_path: Path, base_config) -> list[BenchmarkRow]:
    print(f"\n## {title}")
    print(f"Dataset: `{dataset_path}`")
    if not dataset_path.exists():
        print(f"(Bỏ qua: không tìm thấy {dataset_path})")
        return []
    conversations = load_conversations(dataset_path)
    n_turns = sum(len(s["turns"]) for c in conversations for s in c["sessions"])
    n_questions = sum(len(c["questions"]) for c in conversations)
    print(f"{len(conversations)} hội thoại, {n_turns} turn, {n_questions} câu hỏi recall\n")

    rows: list[BenchmarkRow] = []
    for name, agent_cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        # Mỗi agent / mỗi suite có state_dir riêng → không rò memory giữa các lần chạy.
        with tempfile.TemporaryDirectory(prefix=f"bench-{name.lower()}-") as tmp:
            suite_config = dataclasses.replace(base_config, state_dir=Path(tmp))
            agent = agent_cls(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))

    print(format_rows(rows))
    return rows


def main() -> None:
    """Chạy 2 bộ benchmark (standard + long-context stress) cho Baseline và Advanced."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    data_dir = root / "lab" / "raw-data"

    print("# Memory Agent Benchmark (offline)")
    _run_suite("Standard benchmark", data_dir / "conversations.json", config)
    _run_suite("Long-context stress benchmark", data_dir / "advanced_long_context.json", config)


if __name__ == "__main__":
    main()