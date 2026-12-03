from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens
from model_provider import build_chat_model

try:  # dùng lại bộ tách fact của CP1 (nếu có) để trả lời recall *trong cùng thread*
    from memory_store import PROFILE_FIELDS, extract_profile_updates
except ImportError:  # pragma: no cover - fallback khi memory_store chưa có các hàm này
    PROFILE_FIELDS = {}
    extract_profile_updates = None


DEFAULT_SYSTEM_PROMPT = (
    "Bạn là trợ lý hữu ích, trả lời bằng tiếng Việt, ngắn gọn và chính xác. "
    "Chỉ dựa vào nội dung trong cuộc hội thoại hiện tại; nếu không biết thông tin về người dùng "
    "thì nói thẳng là chưa biết."
)

# Câu hỏi recall → field trong PROFILE_FIELDS (so khớp trên chuỗi đã bỏ dấu, chữ thường).
_RECALL_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("pet", ("thu cung", "nuoi con", "nuoi gi", "con gi", "pet")),
    ("favorite_drink", ("do uong", "thuc uong", "uong gi", "thich uong")),
    ("favorite_food", ("mon an", "mon gi", "an gi", "thich an", "mon tu", "mon yeu thich")),
    ("response_style", ("style", "phong cach", "cach tra loi", "kieu tra loi", "tra loi the nao", "tra loi nhu the nao")),
    ("interests", ("quan tam", "moi quan tam", "tim hieu", "so thich ky thuat", "linh vuc")),
    ("profession", ("nghe", "lam gi", "cong viec", "lam nghe")),
    ("location", ("o dau", "song o", "noi o", "thanh pho nao", "dang o")),
    ("name", ("ten gi", "ten la gi", "ten toi", "ten minh", "ten em", "toi la ai", "minh la ai")),
)

_QUESTION_HINT_RE = re.compile(
    r"\b(?:gi|dau|nao|ai|khong|chua|sao|bao nhieu|the nao|nhu the nao|nho)\b", re.IGNORECASE
)


def _fold(text: str) -> str:
    """Bỏ dấu + chữ thường để so khớp từ khoá ổn định."""

    decomposed = unicodedata.normalize("NFD", text or "")
    folded = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return folded.replace("đ", "d").replace("Đ", "D").lower()


def _content_to_text(content: Any) -> str:
    """LangChain message content có thể là str hoặc list content-block."""

    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content or "")


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A — baseline.

    - Chỉ có memory trong phiên (theo `thread_id`): toàn bộ lịch sử thread được gửi lại mỗi lượt.
    - Không có `User.md` persistent, không compact.
    - Sang thread mới thì quên hết fact dài hạn.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.last_error: str | None = None

        self.langchain_agent = None
        if not force_offline and getattr(self.config, "live_mode", False):
            try:
                self.langchain_agent = self._maybe_build_langchain_agent()
            except Exception as exc:  # thiếu thư viện / API key → chạy offline
                self.last_error = f"{type(exc).__name__}: {exc}"
                self.langchain_agent = None

    # ------------------------------------------------------------------ public

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về `{"response": str, ...}` kèm số token của lượt này.

        Baseline cố ý *không* dùng `user_id` để nhớ gì: memory chỉ gắn với `thread_id`.
        """

        if self.langchain_agent is not None:
            try:
                return self._reply_live(thread_id, message)
            except Exception as exc:  # lỗi mạng / provider → fallback offline, không làm hỏng benchmark
                self.last_error = f"{type(exc).__name__}: {exc}"
                result = self._reply_offline(thread_id, message)
                result["mode"] = "offline-fallback"
                return result
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def reset_thread(self, thread_id: str) -> None:
        """Tiện ích cho test: xoá state của một thread."""

        self.sessions.pop(thread_id, None)

    # ----------------------------------------------------------------- helpers

    def _session(self, thread_id: str) -> SessionState:
        session = self.sessions.get(thread_id)
        if session is None:
            session = SessionState()
            self.sessions[thread_id] = session
        return session

    def _system_prompt(self) -> str:
        return getattr(self.config, "system_prompt", None) or DEFAULT_SYSTEM_PROMPT

    def _history_tokens(self, session: SessionState) -> int:
        """Số token prompt baseline phải xử lý: system prompt + toàn bộ lịch sử thread."""

        return estimate_tokens(self._system_prompt()) + sum(
            estimate_tokens(m["content"]) for m in session.messages
        )

    def _account(
        self,
        session: SessionState,
        response: str,
        mode: str,
        prompt_tokens: int,
        completion_tokens: int,
        user_tokens: int,
    ) -> dict[str, Any]:
        session.messages.append({"role": "assistant", "content": response})
        # Prompt tokens processed: toàn bộ context thực sự gửi đi ở lượt này.
        session.prompt_tokens_processed += prompt_tokens
        # Agent tokens only: chỉ user + assistant của lượt, không cộng lịch sử lặp lại.
        session.token_usage += user_tokens + completion_tokens
        return {
            "response": response,
            "mode": mode,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "thread_tokens": session.token_usage,
            "history_messages": len(session.messages),
            "compactions": 0,
        }

    # ----------------------------------------------------------------- offline

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Hành vi offline tất định.

        - Lưu tin nhắn user vào session của thread.
        - Nếu là câu hỏi recall → tra fact từ các tin *trong cùng thread*; không có thì nói chưa biết.
        - Nếu là câu khẳng định có fact → xác nhận đã ghi nhận (chỉ trong phiên này).
        - Cập nhật token: prompt = system + toàn bộ lịch sử (đặc trưng của baseline).
        """

        session = self._session(thread_id)
        session.messages.append({"role": "user", "content": message})
        prompt_tokens = self._history_tokens(session)

        response = self._offline_response(session, message)
        completion_tokens = estimate_tokens(response)
        return self._account(
            session, response, "offline", prompt_tokens, completion_tokens, estimate_tokens(message)
        )

    def _offline_response(self, session: SessionState, message: str) -> str:
        folded = _fold(message).strip()
        recall_fields = self._recall_fields(folded)

        if recall_fields:
            known = self._facts_in_session(session, exclude_last=True)
            answers, missing = [], []
            for key in recall_fields:
                label = PROFILE_FIELDS.get(key, key)
                if key in known:
                    answers.append(f"{label}: {known[key]}")
                else:
                    missing.append(label.lower())
            parts = []
            if answers:
                parts.append("Theo những gì bạn đã nói trong cuộc trò chuyện này — " + "; ".join(answers) + ".")
            if missing:
                parts.append(
                    "Mình chưa biết " + ", ".join(missing)
                    + " của bạn vì thông tin đó chưa được nhắc trong cuộc trò chuyện này."
                )
            return " ".join(parts)

        new_facts = extract_profile_updates(message) if extract_profile_updates else {}
        if new_facts:
            noted = "; ".join(f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in new_facts.items())
            return f"Đã ghi nhận ({noted}). Mình sẽ nhớ trong cuộc trò chuyện này."

        if self._looks_like_question(message, folded):
            return "Câu hỏi hay! (Baseline offline) Mình chỉ dựa vào nội dung trong cuộc trò chuyện hiện tại để trả lời."
        return "Mình đã nhận được tin nhắn của bạn."

    @staticmethod
    def _looks_like_question(message: str, folded: str) -> bool:
        return message.strip().endswith("?") or bool(_QUESTION_HINT_RE.search(folded))

    def _recall_fields(self, folded: str) -> list[str]:
        if not (folded.endswith("?") or _QUESTION_HINT_RE.search(folded)):
            return []
        fields = [key for key, keywords in _RECALL_KEYWORDS if any(k in folded for k in keywords)]
        # "nghề" cũng khớp với "nghe" (nghe nhạc) sau khi bỏ dấu → chỉ giữ khi có ngữ cảnh rõ.
        if "profession" in fields and not re.search(r"\b(?:nghe nghiep|nghe gi|lam gi|cong viec|lam nghe)\b", folded):
            fields.remove("profession")
        ordered = [key for key in PROFILE_FIELDS if key in fields] if PROFILE_FIELDS else fields
        return ordered

    @staticmethod
    def _facts_in_session(session: SessionState, exclude_last: bool = False) -> dict[str, str]:
        if extract_profile_updates is None:
            return {}
        messages = session.messages[:-1] if exclude_last else session.messages
        facts: dict[str, str] = {}
        for m in messages:
            if m["role"] == "user":
                facts.update(extract_profile_updates(m["content"]))
        return facts

    # -------------------------------------------------------------------- live

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self._session(thread_id)
        session.messages.append({"role": "user", "content": message})
        estimated_prompt = self._history_tokens(session)

        result = self.langchain_agent.invoke(
            {"messages": [{"role": "user", "content": message}]},
            config={"configurable": {"thread_id": thread_id}},
        )
        messages = result.get("messages", []) if isinstance(result, dict) else []
        last = messages[-1] if messages else None
        response = _content_to_text(getattr(last, "content", "")) if last is not None else ""

        usage = getattr(last, "usage_metadata", None) or {}
        prompt_tokens = int(usage.get("input_tokens") or estimated_prompt)
        completion_tokens = int(usage.get("output_tokens") or estimate_tokens(response))
        # Agent tokens only dùng cùng estimator với offline để hai chế độ so sánh được.
        return self._account(
            session, response, "live", prompt_tokens, estimate_tokens(response), estimate_tokens(message)
        )

    def _maybe_build_langchain_agent(self):
        """Bonus live mode: `create_agent` + `InMemorySaver` (memory chỉ theo thread_id).

        `InMemorySaver` giữ lịch sử theo `thread_id` trong RAM → đúng tính chất baseline:
        thread mới = không nhớ gì, và không ghi `User.md`.
        """

        from langchain.agents import create_agent
        from langgraph.checkpoint.memory import InMemorySaver

        model = build_chat_model(self.config.model)
        return create_agent(
            model=model,
            tools=[],
            system_prompt=self._system_prompt(),
            checkpointer=InMemorySaver(),
        )