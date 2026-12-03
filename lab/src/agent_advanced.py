from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
    merge_profile_value,
)
from model_provider import build_chat_model

try:
    from memory_store import PROFILE_FIELDS
except ImportError:  # pragma: no cover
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


DEFAULT_SYSTEM_PROMPT = (
    "Bạn là trợ lý cá nhân có trí nhớ dài hạn, trả lời bằng tiếng Việt. "
    "Hồ sơ người dùng (User.md) được đưa vào bên dưới; hãy dùng nó để cá nhân hoá câu trả lời "
    "và tôn trọng style trả lời người dùng mong muốn. Khi người dùng nói thông tin ổn định mới "
    "hoặc đính chính thông tin cũ, hãy cập nhật User.md bằng tool. Không lưu câu đùa, giả định "
    "hay thông tin về người khác. Nếu không biết thì nói là chưa biết, không bịa."
)

MAX_NOTES = 10  # giới hạn số ghi chú tự do trong User.md để file không phình mãi
# Câu ra lệnh/nhờ trợ lý ("Bạn nhớ giúp mình...", "hãy...") hoặc kế hoạch tạm thời không phải fact về user.
_NOT_A_NOTE_RE = re.compile(
    r"\b(?:bạn|hãy|nhé|giúp mình|giúp tôi|lát nữa|sau đó|mai mình|tối nay|hôm nay|chiều nay|sáng nay)\b",
    re.IGNORECASE,
)

_RECALL_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("name", ("ten", "ten gi", "ten la gi", "ten minh", "ten toi", "ten em", "ten cua", "minh la ai",
              "toi la ai")),
    ("location", ("o dau", "song o", "noi o", "thanh pho nao", "dang o", "tinh nao", "cho o",
                  "dang song", "noi minh song", "noi toi song", "song tai", "con o")),
    ("profession", ("nghe nghiep", "nghe gi", "lam nghe", "lam gi", "cong viec", "lam viec gi",
                    "nghe hien tai", "nghe moi", "nghe cua minh", "nghe cua toi")),
    ("response_style", ("style", "phong cach", "cach tra loi", "kieu tra loi", "tra loi the nao",
                        "tra loi nhu the nao", "tra loi ra sao")),
    ("interests", ("quan tam", "tim hieu", "so thich ky thuat", "linh vuc", "chu de")),
    ("favorite_drink", ("do uong", "thuc uong", "uong gi", "thich uong", "nuoc gi")),
    ("favorite_food", ("mon an", "mon gi", "an gi", "thich an", "mon tu", "mon yeu thich", "do an")),
    ("pet", ("thu cung", "nuoi con", "nuoi gi", "con gi", "pet", "con meo", "con cho")),
)

_QUESTION_RE = re.compile(
    r"\b(?:gi|dau|nao|ai|khong|chua|sao|bao nhieu|the nao|nhu the nao|ra sao)\b\s*\??\s*$"
    r"|\b(?:la gi|o dau|ten gi|nghe gi|lam gi|con gi|mon gi|uong gi|an gi)\b",
    re.IGNORECASE,
)
_RECALL_COMMAND_RE = re.compile(
    r"\b(?:nhac lai|nho lai|nhac minh|nhac toi|cho (?:minh|toi|em) biet|ban (?:co |con )?nho|"
    r"ban (?:co )?biet|con nho|liet ke|tom tat)\b",
    re.IGNORECASE,
)
_ABOUT_ME_RE = re.compile(r"\b(?:ve|cua)\s+(?:minh|toi|em|to)\b", re.IGNORECASE)
_SELF_RE = re.compile(r"\b(?:tôi|mình|tớ|em)\b", re.IGNORECASE)
_STOPWORDS = {
    "minh", "toi", "em", "to", "ban", "la", "gi", "co", "khong", "nhi", "vay", "the", "nao", "cua",
    "ve", "va", "thi", "nhac", "lai", "nho", "biet", "cho", "dang", "hien", "tai", "bay", "gio", "da",
    "nhung", "mot", "nhe", "a", "o", "dau", "con", "nay", "do", "duoc", "rat", "lam", "hay",
    "thich", "yeu", "nen", "hoi", "minh", "voi", "cung", "nhat", "qua", "roi",
}


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text or "")
    folded = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return folded.replace("đ", "d").replace("Đ", "D").lower()


def _keywords(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", _fold(text)) if len(w) > 1 and w not in _STOPWORDS}


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b if isinstance(b, str) else str(b.get("text", ""))
            for b in content
            if isinstance(b, str) or (isinstance(b, dict) and b.get("type") == "text")
        )
    return str(content or "")


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B / Advanced Agent.

    Ba lớp memory:
    1. within-session memory — `CompactMemoryManager` giữ các tin gần nhất của thread
    2. persistent `User.md` — `UserProfileStore`, sống qua mọi thread của cùng user
    3. compact memory — tin cũ được gom thành summary khi thread vượt ngưỡng token
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.last_error: str | None = None
        self._current_user_id: str | None = None

        self.langchain_agent = None
        if not force_offline and getattr(self.config, "live_mode", False):
            try:
                self.langchain_agent = self._maybe_build_langchain_agent()
            except Exception as exc:  # thiếu thư viện / API key → offline
                self.last_error = f"{type(exc).__name__}: {exc}"
                self.langchain_agent = None

    # ------------------------------------------------------------------ public

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None:
            try:
                return self._reply_live(user_id, thread_id, message)
            except Exception as exc:  # lỗi provider → fallback offline, benchmark vẫn chạy
                self.last_error = f"{type(exc).__name__}: {exc}"
                result = self._reply_offline(user_id, thread_id, message)
                result["mode"] = "offline-fallback"
                return result
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def profile_facts(self, user_id: str) -> dict[str, str]:
        """Đọc fact có cấu trúc từ User.md (key → value)."""

        if hasattr(self.profile_store, "facts"):
            return self.profile_store.facts(user_id)
        facts: dict[str, str] = {}
        for line in self.profile_store.read_text(user_id).splitlines():
            match = re.match(r"^- ([a-z_]+)(?: \([^)]*\))?: (.*)$", line.strip())
            if match:
                facts[match.group(1)] = match.group(2).strip()
        return facts

    # ----------------------------------------------------------- memory helpers

    def _system_prompt(self) -> str:
        return getattr(self.config, "system_prompt", None) or DEFAULT_SYSTEM_PROMPT

    def _persist_facts(self, user_id: str, facts: dict[str, str], message: str = "") -> list[str]:
        if not facts:
            return []
        current = self.profile_facts(user_id)
        facts = {key: merge_profile_value(key, current.get(key), value, message) for key, value in facts.items()}
        if hasattr(self.profile_store, "apply_updates"):
            return self.profile_store.apply_updates(user_id, facts)
        # Fallback nếu UserProfileStore không có helper: tự sửa/ghi dòng fact.
        changed = []
        content = self.profile_store.read_text(user_id)
        for key, value in facts.items():
            line = f"- {key} ({PROFILE_FIELDS.get(key, key)}): {value}"
            match = re.search(rf"^- {re.escape(key)}(?: \([^)]*\))?: .*$", content, flags=re.MULTILINE)
            if match:
                if match.group(0) != line:
                    content = content.replace(match.group(0), line, 1)
                    changed.append(key)
            else:
                content = content.rstrip("\n") + "\n" + line + "\n"
                changed.append(key)
        if changed:
            self.profile_store.write_text(user_id, content)
        return changed

    def _notes(self, user_id: str) -> list[str]:
        lines = self.profile_store.read_text(user_id).splitlines()
        notes, in_notes = [], False
        for line in lines:
            if line.strip().startswith("## "):
                in_notes = line.strip().lower() == "## notes"
                continue
            if in_notes and line.strip().startswith("- "):
                notes.append(line.strip()[2:])
        return notes

    def _maybe_add_note(self, user_id: str, message: str, facts: dict[str, str]) -> bool:
        """Lưu câu khẳng định về bản thân mà chưa tách được thành field (hướng 'ghi chú').

        Chỉ lưu câu ngắn, có ngôi thứ nhất, không phải câu hỏi; giữ tối đa MAX_NOTES ghi chú.
        """

        if facts or not _SELF_RE.search(message):
            return False
        text = re.sub(r"\s+", " ", message).strip()
        if not text or len(text) > 200 or text.endswith("?") or self._is_question(_fold(text)):
            return False
        if _NOT_A_NOTE_RE.search(text):
            return False
        if extract_profile_updates(text) == {} and re.search(
            r"chỉ là\s+(?:câu\s+)?đùa|đùa thôi|giả sử|ví dụ|nếu", text, re.IGNORECASE
        ):
            return False
        notes = self._notes(user_id)
        if text in notes:
            return False
        notes = (notes + [text])[-MAX_NOTES:]

        content = self.profile_store.read_text(user_id)
        lines = content.splitlines()
        start = next((i for i, l in enumerate(lines) if l.strip().lower() == "## notes"), None)
        if start is None:
            lines += ["", "## Notes"]
            start = len(lines) - 1
        end = start + 1
        while end < len(lines) and not lines[end].strip().startswith("## "):
            end += 1
        lines[start + 1:end] = [f"- {n}" for n in notes] + ([""] if end < len(lines) else [])
        self.profile_store.write_text(user_id, "\n".join(lines).rstrip("\n") + "\n")
        return True

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Context mang vào một lượt = system prompt + User.md + summary + các tin còn giữ."""

        ctx = self.compact_memory.context(thread_id)
        messages = ctx.get("messages", [])
        return (
            estimate_tokens(self._system_prompt())
            + estimate_tokens(self.profile_store.read_text(user_id))
            + estimate_tokens(str(ctx.get("summary", "") or ""))
            + sum(estimate_tokens(str(m.get("content", ""))) for m in messages)  # type: ignore[union-attr]
        )

    def _account(self, thread_id: str, prompt_tokens: int, user_tokens: int, response_tokens: int) -> None:
        # Prompt tokens processed: system + User.md + summary + recent (gồm user hiện tại) của lượt.
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        # Agent tokens only: chỉ user + assistant của lượt, không cộng phần context lặp lại.
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + user_tokens + response_tokens

    def _result(self, user_id: str, thread_id: str, response: str, mode: str,
                prompt_tokens: int, completion_tokens: int, updated: list[str]) -> dict[str, Any]:
        return {
            "response": response,
            "mode": mode,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "thread_tokens": self.token_usage(thread_id),
            "compactions": self.compaction_count(thread_id),
            "memory_updates": updated,
            "memory_file_size": self.memory_file_size(user_id),
        }

    # ------------------------------------------------------------------ recall

    def _is_recall_request(self, message: str) -> bool:
        """Tin nhắn chủ yếu là yêu cầu nhắc lại (không trích fact từ nó).

        Chỉ áp dụng cho tin ngắn (≤ 2 câu, ≤ 200 ký tự): một đoạn kể dài có lẫn câu
        "bạn nhớ giúp mình..." vẫn chứa fact thật cần lưu.
        """

        text = message.strip()
        if len(text) > 200 or len(re.findall(r"[.!?…](?:\s|$)", text)) > 2:
            return False
        return bool(self._recall_fields(message))

    @staticmethod
    def _is_question(folded: str) -> bool:
        return folded.rstrip().endswith("?") or bool(_QUESTION_RE.search(folded))

    def _recall_fields(self, message: str) -> list[str]:
        folded = _fold(message).strip()
        if not (self._is_question(folded) or _RECALL_COMMAND_RE.search(folded)):
            return []
        # So khớp trọn cụm từ (word boundary) để "con o" không khớp "con ong", "ten" không khớp "tenis".
        fields = [
            key for key, kws in _RECALL_KEYWORDS
            if any(re.search(rf"(?<!\w){re.escape(k)}(?!\w)", folded) for k in kws)
        ]
        # "làm gì" trong câu hỏi chung ("nên làm gì?") không phải hỏi nghề → cần ngữ cảnh bản thân.
        if "profession" in fields and not re.search(
            r"\b(?:nghe nghiep|nghe gi|lam nghe|cong viec|nghe hien tai|nghe moi|nghe cua (?:minh|toi))\b"
            r"|\b(?:minh|toi|em)\s+(?:\w+\s+){0,2}lam gi\b",
            folded,
        ):
            fields.remove("profession")
        if not fields and _RECALL_COMMAND_RE.search(folded) and _ABOUT_ME_RE.search(folded):
            return list(PROFILE_FIELDS)  # "Bạn nhớ gì về mình?" → toàn bộ hồ sơ
        return fields

    def _known_facts(self, user_id: str, thread_id: str) -> dict[str, str]:
        """Gộp fact: compact summary của thread < User.md (User.md là nguồn chuẩn, mới nhất)."""

        ctx = self.compact_memory.context(thread_id)
        facts = dict(ctx.get("facts", {}) or {})  # type: ignore[arg-type]
        facts.update(self.profile_facts(user_id))
        return facts

    def _search_memory(
        self, user_id: str, thread_id: str, message: str, keywords: set[str] | None = None, min_score: int = 1
    ) -> str | None:
        """Recall dạng 'ghi chú': tìm câu trong Notes / summary / tin gần đây trùng từ khoá nhất."""

        query = keywords if keywords is not None else _keywords(message)
        if not query:
            return None
        ctx = self.compact_memory.context(thread_id)
        candidates = list(self._notes(user_id))
        candidates += [
            str(m.get("content", ""))
            for m in ctx.get("messages", [])[:-1]  # type: ignore[index]
            if m.get("role") == "user"  # type: ignore[union-attr]
        ]
        summary = str(ctx.get("summary", "") or "")
        candidates += [line[2:].split(": ", 1)[-1] for line in summary.splitlines() if line.startswith("- user: ")]

        best, best_score = None, 0
        for text in candidates:
            folded = _fold(text)
            if not text or self._is_question(folded) or _RECALL_COMMAND_RE.search(folded):
                continue
            score = len(query & _keywords(text))
            if score > best_score:
                best, best_score = text, score
        return best.strip().rstrip(".") if best and best_score >= min_score else None

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        recall_fields = self._recall_fields(message)
        if recall_fields:
            known = self._known_facts(user_id, thread_id)
            if not any(known.get(k) for k in recall_fields) and len(recall_fields) != len(PROFILE_FIELDS):
                # Hồ sơ chưa có field được hỏi (vd: "chạy bộ ở đâu?") → thử ghi chú khớp từ khoá ngoài field.
                field_words = {
                    w for key, kws in _RECALL_KEYWORDS if key in recall_fields for kw in kws for w in kw.split()
                }
                extra = _keywords(message) - field_words
                note = self._search_memory(user_id, thread_id, message, keywords=extra, min_score=2) if extra else None
                if note:
                    return f"Mình nhớ bạn từng nói: \"{note}\"."
            answers = [f"{PROFILE_FIELDS[k]}: {known[k]}" for k in recall_fields if known.get(k)]
            missing = [PROFILE_FIELDS[k].lower() for k in recall_fields if not known.get(k)]
            if answers and len(recall_fields) == len(PROFILE_FIELDS):
                return "Những gì mình nhớ về bạn — " + "; ".join(answers) + "."
            parts = []
            if answers:
                parts.append("Theo trí nhớ của mình — " + "; ".join(answers) + ".")
            if missing and len(recall_fields) != len(PROFILE_FIELDS):
                parts.append("Mình chưa có thông tin về " + ", ".join(missing) + " của bạn.")
            if not answers:
                note = self._search_memory(user_id, thread_id, message, min_score=2)
                if note:
                    parts.append(f"Mình nhớ bạn từng nói: \"{note}\".")
            return " ".join(parts) or "Mình chưa có thông tin này về bạn."

        folded = _fold(message)
        updates = extract_profile_updates(message)
        if updates:
            noted = "; ".join(f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in updates.items())
            return f"Đã cập nhật vào hồ sơ của bạn ({noted}). Mình sẽ nhớ cả ở các cuộc trò chuyện sau."

        if self._is_question(folded) or _RECALL_COMMAND_RE.search(folded):
            note = self._search_memory(user_id, thread_id, message)
            if note:
                return f"Mình nhớ bạn từng nói: \"{note}\"."
            style = self.profile_facts(user_id).get("response_style")
            suffix = f" (sẽ trả lời theo style bạn thích: {style})" if style else ""
            return "Mình đã ghi nhận câu hỏi" + suffix + "."
        return "Mình đã nhận được tin nhắn của bạn."

    # ----------------------------------------------------------------- offline

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # 1–2. Tách fact ổn định (bỏ qua câu hỏi recall) và lưu vào User.md.
        is_recall = self._is_recall_request(message)
        facts = {} if is_recall else extract_profile_updates(message)
        updated = self._persist_facts(user_id, facts, message)
        if not is_recall and self._maybe_add_note(user_id, message, facts):
            updated.append("notes")

        # 3. Đưa tin nhắn vào compact memory (có thể kích hoạt compaction).
        self.compact_memory.append(thread_id, "user", message)

        # 4. Ước lượng context thực sự mang vào lượt này.
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 5. Sinh câu trả lời dựa trên memory đã lưu.
        response = self._offline_response(user_id, thread_id, message)

        # 6. Lưu câu trả lời + cập nhật bộ đếm token.
        self.compact_memory.append(thread_id, "assistant", response)
        completion_tokens = estimate_tokens(response)
        self._account(thread_id, prompt_tokens, estimate_tokens(message), completion_tokens)
        return self._result(user_id, thread_id, response, "offline", prompt_tokens, completion_tokens, updated)

    # -------------------------------------------------------------------- live

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        self._current_user_id = user_id
        # Lớp an toàn: vẫn tách + lưu fact tất định, kể cả khi model quên gọi tool.
        is_recall = self._is_recall_request(message)
        facts = {} if is_recall else extract_profile_updates(message)
        updated = self._persist_facts(user_id, facts, message)

        self.compact_memory.append(thread_id, "user", message)
        estimated_prompt = self._estimate_prompt_context_tokens(user_id, thread_id)

        context = AgentContext(user_id=user_id, memory_path=str(self.profile_store.path_for(user_id)))
        result = self.langchain_agent.invoke(
            {"messages": [{"role": "user", "content": message}]},
            config={"configurable": {"thread_id": thread_id}},
            context=context,
        )
        messages = result.get("messages", []) if isinstance(result, dict) else []
        last = messages[-1] if messages else None
        response = _content_to_text(getattr(last, "content", "")) if last is not None else ""

        usage = getattr(last, "usage_metadata", None) or {}
        prompt_tokens = int(usage.get("input_tokens") or estimated_prompt)
        completion_tokens = int(usage.get("output_tokens") or estimate_tokens(response))

        self.compact_memory.append(thread_id, "assistant", response)
        self._account(thread_id, prompt_tokens, estimate_tokens(message), estimate_tokens(response))
        return self._result(user_id, thread_id, response, "live", prompt_tokens, completion_tokens, updated)

    def _maybe_build_langchain_agent(self):
        """Bonus live mode: tools đọc/ghi User.md + dynamic prompt + summarization middleware."""

        from langchain.agents import create_agent
        from langchain.agents.middleware import ModelRequest, SummarizationMiddleware, dynamic_prompt
        from langchain.tools import tool
        from langgraph.checkpoint.memory import InMemorySaver

        agent_self = self
        model = build_chat_model(self.config.model)

        def _uid() -> str:
            if not agent_self._current_user_id:
                raise RuntimeError("Chưa có user_id cho lượt hiện tại")
            return agent_self._current_user_id

        @tool
        def read_user_memory() -> str:
            """Đọc toàn bộ nội dung User.md (hồ sơ dài hạn) của người dùng hiện tại."""
            return agent_self.profile_store.read_text(_uid())

        @tool
        def update_user_fact(key: str, value: str) -> str:
            """Ghi hoặc ghi đè một fact ổn định vào User.md.

            key phải là một trong: name, location, profession, response_style, interests,
            favorite_drink, favorite_food, pet. Dùng khi người dùng nói thông tin mới hoặc đính chính.
            """
            if key not in PROFILE_FIELDS:
                return f"key không hợp lệ. Chọn một trong: {', '.join(PROFILE_FIELDS)}"
            changed = agent_self._persist_facts(_uid(), {key: value})
            return "Đã cập nhật." if changed else "Không có thay đổi."

        @tool
        def edit_user_memory(search_text: str, replacement: str) -> str:
            """Thay một đoạn văn bản trong User.md (thay lần xuất hiện đầu tiên)."""
            ok = agent_self.profile_store.edit_text(_uid(), search_text, replacement)
            return "Đã sửa." if ok else "Không tìm thấy đoạn cần sửa."

        @dynamic_prompt
        def inject_profile(request: ModelRequest) -> str:
            ctx = getattr(getattr(request, "runtime", None), "context", None)
            user_id = getattr(ctx, "user_id", None) or _uid()
            profile = agent_self.profile_store.read_text(user_id)
            return f"{agent_self._system_prompt()}\n\n<User.md>\n{profile}\n</User.md>"

        threshold = int(self.config.compact_threshold_tokens)
        keep = int(self.config.compact_keep_messages)
        try:  # API langchain >= 1.0
            summarizer = SummarizationMiddleware(model=model, trigger=("tokens", threshold), keep=("messages", keep))
        except TypeError:  # API cũ hơn
            summarizer = SummarizationMiddleware(
                model=model, max_tokens_before_summary=threshold, messages_to_keep=keep
            )

        return create_agent(
            model=model,
            tools=[read_user_memory, update_user_fact, edit_user_memory],
            middleware=[inject_profile, summarizer],
            checkpointer=InMemorySaver(),
            context_schema=AgentContext,
        )