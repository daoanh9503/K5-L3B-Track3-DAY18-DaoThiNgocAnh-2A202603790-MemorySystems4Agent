# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Đào Thị Ngọc Anh
- MSSV: 2A202603790
- Repo: https://github.com/daoanh9503/K5-L3B-Track3-DAY18-DaoThiNgocAnh-2A202603790-MemorySystems4Agent
- Commit code đã chạy: `<điền hash sau khi commit>`; log trong `lab/results/` được sinh từ đúng bản code này.
- Môi trường: Windows 11 Pro (10.0.26300), Python 3.13.13, pytest 8.4.2, chạy offline hoàn toàn (không API key).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py                      # FROZEN OK: 39/39
python lab/tools/test_lab.py lab/tests/autograder -q  # 27 passed  -> lab/results/pytest-core.txt
python lab/tools/test_lab.py lab/tests/student -q     # 5 passed   -> lab/results/pytest-student.txt
python lab/src/benchmark.py                           # 2 bảng     -> lab/results/benchmark.txt
python lab/tools/test_lab.py -q                       # 52 passed (toàn bộ)
```

## Thiết kế CP1–CP3

**Ba lớp memory của Advanced** (`AdvancedAgent` trong `lab/src/agent_advanced.py`):

1. *Short-term / within-thread*: `CompactMemoryManager` lưu message theo `thread_id`; mỗi thread có `messages`, `summary`, `compactions` riêng.
2. *Persistent `User.md`*: `UserProfileStore` lưu mỗi user một file `<state>/profiles/<slug>/User.md`, sống qua mọi thread và mọi instance mới.
3. *Compact memory*: khi `estimate_tokens(summary) + Σ estimate_tokens(message)` vượt `threshold_tokens`, phần cũ (trừ `keep_messages` tin gần nhất) được gộp vào summary.

**Estimator** (`estimate_tokens`): `ceil(len(text.strip()) / 4)`, chuỗi rỗng/chỉ khoảng trắng = 0. Cả Baseline, Advanced, compact manager và benchmark dùng chung đúng hàm này.

**Định dạng `User.md`**: Markdown, mục `## Facts` gồm các dòng `- key (Nhãn): value` theo `PROFILE_FIELDS` (tên, nơi ở, nghề, style, mối quan tâm, đồ uống, món ăn, thú cưng); mục `## Notes` giữ tối đa 10 câu tự kể về bản thân mà chưa tách được thành field. `upsert_fact` sửa đúng dòng của key, nên correction thay giá trị cũ thay vì thêm dòng mới. Ghi file kiểu atomic (file tạm + `os.replace`).

**Trích fact** (`extract_profile_updates`): tách câu → tách mệnh đề (dấu phẩy, “nhưng”, “chứ không”, “giờ/hiện tại…”) rồi xử lý từng mệnh đề:

- Câu hỏi (`?`, “là gì”, “ở đâu”, “phải không”…) bị bỏ.
- Mệnh đề phủ định/quá khứ (“không còn”, “trước đây”, “lúc đầu”…) bị bỏ; mệnh đề đính chính phía sau (“giờ chuyển sang sống ở Huế”) được giữ và ghi đè.
- Nhiễu (“chỉ là câu đùa”, “chỉ là nơi đi họp”, “đi công tác”, “giả sử”, người khác như “đồng nghiệp/bạn tôi”) bị bỏ, đồng thời huỷ fact của mệnh đề trước nếu nó nhắc lại giá trị đó.
- Field thường (tên, nơi ở, nghề…) luôn thay giá trị cũ. `response_style` và `interests` là preference tích luỹ (`merge_profile_value`): bổ sung ý mới, bỏ trùng, giữ tối đa 3 ý; nếu câu có dấu hiệu đính chính (“không muốn”, “thay vì”, “đổi sang”…) thì thay toàn bộ.

**Tách user/thread và bảo vệ đường dẫn**: `_slugify` bỏ dấu, chỉ giữ `[a-z0-9_-]`, và thêm 8 ký tự SHA-1 khi slug khác ID gốc, nên `../../outside` hay `C:/outside` không thoát được `root_dir` và hai ID khác nhau không dùng chung file. Baseline không dùng `user_id` để nhớ gì, chỉ dùng `thread_id`, và không tạo `User.md`.

**Luồng một lượt Advanced** (`_reply_offline`): trích fact (bỏ qua nếu tin là câu hỏi recall ngắn) → cập nhật `User.md` → append user vào compact memory → đo prompt = system + `User.md` + summary + recent (gồm tin hiện tại) → sinh response từ hồ sơ → append assistant → cộng counter.

## Hai bảng benchmark CP4

Nguồn: `lab/results/benchmark.txt` (chạy `python lab/src/benchmark.py`).

**Standard** (10 hội thoại, 101 lượt, 14 câu recall):

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| -------- | ----------------: | ----------------------: | -------------------: | ---------------: | --------------------: | ----------: |
| Baseline |             3,616 |                  21,370 |                 0.00 |             1.29 |                     0 |           0 |
| Advanced |             3,553 |                  54,603 |                 1.00 |             5.00 |                 1,419 |           0 |

**Long-context stress** (1 hội thoại, 16 lượt, 3 câu recall):

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| -------- | ----------------: | ----------------------: | -------------------: | ---------------: | --------------------: | ----------: |
| Baseline |             3,023 |                  25,900 |                 0.00 |             1.67 |                     0 |           0 |
| Advanced |             3,143 |                  11,849 |                 1.00 |             5.00 |                   507 |          18 |

**Định nghĩa chỉ số** (`lab/src/benchmark.py`):

- *Agent tokens only* = Σ `estimate_tokens(user) + estimate_tokens(response)` của mọi lượt, gồm cả lượt recall; không cộng phần lịch sử gửi lại.
- *Prompt tokens processed* = Σ context thực sự đưa vào từng lượt. Với Baseline là system + toàn bộ lịch sử thread. Với Advanced là system + `User.md` + summary + recent messages. Tin hiện tại được tính đúng một lần.
- *Cross-session recall*: so khớp sau chuẩn hoá Unicode, bỏ dấu và `casefold`, khớp trọn từ. Đủ mọi chuỗi kỳ vọng = 1, một phần = 0.5, không có = 0, `expected` rỗng = 0. Điểm cuối là trung bình trên các câu.
- *Response quality* (heuristic 0–5, **không phải đánh giá ngữ nghĩa**): `quality = 3 × coverage + 1 × honesty + 1 × concise`. Trong đó coverage là tỉ lệ fact kỳ vọng xuất hiện; honesty = 0 nếu trả lời “chưa biết” trong khi không nêu được fact nào, ngược lại = 1; concise = 1 nếu dài 10–400 ký tự, 0.5 nếu ≤ 800 ký tự, 0 nếu dài hơn. Câu rỗng = 0.
- *Memory growth* = Σ kích thước `User.md` của mọi user trong suite sau trừ trước; Baseline = 0.
- *Compactions* = Σ số lần compact ở mọi thread của suite, gồm cả thread recall.

**Giao thức**: mỗi suite và mỗi agent dùng một `TemporaryDirectory` riêng làm `state_dir`, tự xoá khi xong. Cả hai agent nhận cùng conversations theo cùng thứ tự. Mỗi conversation được nạp vào training thread riêng; ngay sau đó, mỗi câu recall dùng một thread mới chưa có message. Hồ sơ được giữ giữa các conversation trong cùng suite. Agent chỉ nhận chuỗi câu hỏi; `expected_contains` chỉ dùng trong hàm chấm.

**Đối chiếu hai lần chạy**: chạy benchmark hai lần liên tiếp rồi `diff` hai output, kết quả trùng từng byte. Offline là tất định và không bị rò state giữa các lần chạy.

## Phân tích và test CP5

**Recall qua instance mới.** Baseline có recall 0.00 ở cả hai suite vì mỗi câu recall chạy trên thread mới mà nó chỉ có lịch sử theo thread. Advanced đạt 1.00 vì fact nằm trên đĩa trong `User.md`, không nằm trong RAM. Test `test_advanced_recalls_after_instance_restart` và test cá nhân `test_cross_session_recall` tạo instance mới rồi vẫn trả lời đúng.

**Vì sao Advanced tốn prompt hơn ở hội thoại ngắn (Standard: 54,603 so với 21,370, gấp khoảng 2.6 lần).** Có ba nguyên nhân:

1. Mỗi lượt Advanced mang theo toàn bộ `User.md`, cuối suite khoảng 1.4 KB, tức vài trăm token/lượt × 115 lượt.
2. System prompt dài hơn (103 token so với 48).
3. Mỗi conversation chỉ khoảng 10 lượt ngắn nên context không bao giờ vượt ngưỡng 600 token, compactions = 0, và compact không có dịp tiết kiệm gì.

Đây là chi phí cố định để đổi lấy recall chéo phiên. *Agent tokens only* của hai agent gần bằng nhau vì user message giống nhau, chỉ response khác.

**Compact ở thread dài (Stress: 11,849 so với 25,900, giảm khoảng 54%).** Baseline gửi lại toàn bộ lịch sử nên prompt tăng gần bậc hai theo số lượt. Advanced compact 18 lần. Cuối chuỗi, summary chỉ khoảng 230 token (một dòng hồ sơ + 6 ghi chú gần nhất) thay cho khoảng 2,300 token văn bản user gốc, cộng 4 recent messages. Summary kế thừa fact của summary trước (test `test_repeated_compaction_preserves_earlier_stable_fact`).

**Memory growth.** `User.md` tăng 1,419 byte ở Standard (8 fact + ghi chú) và 507 byte ở Stress. File được giới hạn vì mỗi field chỉ có một dòng (correction sửa tại chỗ), style/interests giữ tối đa 3 ý, và Notes giữ tối đa 10 câu. Đổi lại, mỗi byte trong hồ sơ bị tính vào prompt ở *mọi* lượt sau, nên đây là chi phí thật chứ không chỉ là dung lượng đĩa.

**Rủi ro và giới hạn của heuristic:**

- *Fact sai vẫn lọt*: ví dụ “Khi giải thích kỹ thuật, hãy trả lời…” làm `interests` có thêm ý “kỹ thuật”; ở Stress, style có ý thừa “có phần định lượng kiểu thế này”. Regex tiếng Việt không hiểu ngữ nghĩa.
- *Summary có thể giữ fact cũ*: ghi chú diễn biến trong summary có thể chứa câu trả lời cũ (ví dụ một câu assistant còn nói “Huế” trước khi user đính chính sang Đà Nẵng). Agent luôn ưu tiên `User.md` khi trả lời nên recall không sai, nhưng nếu nạp summary thô vào một LLM thật thì có nguy cơ mâu thuẫn.
- *Summary mất chi tiết*: chỉ giữ câu đầu của 6 tin gần nhất. Chi tiết tin tức ở giữa chuỗi bị mất, có chủ đích để giảm token.
- *Recall so khớp chuỗi*: câu trả lời liệt kê cả giá trị cũ lẫn mới vẫn có thể đạt điểm. Vì vậy test correction kiểm tra thêm giá trị *không được* xuất hiện. Quality 5.00 chỉ có nghĩa là đủ chuỗi, ngắn và không nói “chưa biết”, không có nghĩa câu trả lời tự nhiên.
- *Nguy cơ overfit*: các heuristic được tinh chỉnh khi đọc lỗi trên dataset. Để kiểm tra, test cá nhân dùng tên, thành phố và nghề không có trong dataset (Hoài Thu/Cần Thơ/bún riêu, Singapore đi công tác, data scientist, Vũng Tàu/Biên Hòa…).

**Bốn test cá nhân + một ca ngoài dataset** (`lab/tests/student/test_agents.py`, log `lab/results/pytest-student.txt`, 5 passed):

1. `test_user_markdown_read_write_edit`: kiểm tra CRUD trực tiếp (edit chỉ thay một lần, không thấy chuỗi thì trả False), file nằm trong `state/profiles`, agent ghi fact đúng user, correction Cần Thơ → Đà Lạt xoá hẳn giá trị cũ khỏi file, và instance mới đọc lại đúng.
2. `test_compact_trigger`: thread ngắn không compact; thread dài compact ≥ 2 lần, giữ ≤ `keep_messages` tin recent, summary khác rỗng, ngắn hơn lịch sử bị thay và còn chứa tên nói ở lượt đầu; counter tách theo thread.
3. `test_cross_session_recall`: Advanced nhớ tên, nơi ở, món ăn qua instance + thread mới. Baseline nhớ trong cùng thread nhưng quên ở thread mới và không có file. Thêm ca correction/nhiễu ngoài dataset: “Singapore chỉ là nơi đi công tác” và “Giáo viên chỉ là câu đùa” không ghi đè fact thật.
4. `test_compact_reduces_prompt_load_on_long_thread`: 31 lượt dài; Advanced có compaction > 0, prompt < 50% Baseline, và sau đó vẫn nhớ tên/nơi ở ở thread mới.
5. `test_extraction_edge_cases_outside_dataset`: hồi quy cho các lỗi đã sửa (mục dưới) và cho quy tắc tích luỹ/đính chính style.

Đã kiểm tra test bắt được hành vi sai bằng mutation thủ công: gỡ riêng bản sửa “chứ không” hoặc bản sửa so khớp trọn từ thì test 5 fail; gắn lại thì pass.

**Lỗi đã tìm được và cách sửa.** Lần chạy đầu, autograder fail 5 test và Advanced chỉ đạt recall 0.54/0.50. Mình in từng câu recall cùng hồ sơ để dò, và tìm ra các lỗi sau:

- `token_usage` cộng cả prompt, trái với định nghĩa “agent tokens only”. Đã sửa thành chỉ user + response ở cả hai agent.
- `recall_points` cho 1 điểm khi `expected` rỗng (hợp đồng yêu cầu 0). `heuristic_quality` dùng thang 0–1 (hợp đồng yêu cầu 0–5). Runner chưa nhận conversation dạng thô (`turns` ở top-level).
- `_has_hint(at_start)` dùng `startswith`, nên “cách giải thích…” và “các câu trả lời…” bị nhận là món “cá”. Đã sửa sang so khớp trọn từ.
- “yêu cầu các bạn…” bị bắt như “yêu …” thành `interests`.
- Không tách mệnh đề ở “chứ không”, nên câu đính chính “giờ mình ở Huế chứ không còn ở Đà Nẵng” bị loại cả câu vì chứa phủ định.
- Thiếu hint “MLOps”, nên “chuyển sang MLOps engineer” bị hiểu là chuyển nhà (location = “MLOps”).
- Một đoạn kể dài có câu “Mình muốn bạn nhớ…” bị coi là câu hỏi recall và bỏ qua toàn bộ việc trích fact. Đã sửa: chỉ bỏ qua với tin ngắn (≤ 2 câu, ≤ 200 ký tự).
- Câu “hãy giữ câu trả lời gọn” ghi đè style “ngắn gọn” trước đó. Đã chuyển style/interests sang tích luỹ.
- Recall không nhận “tên,” / “nghề hiện tại” / “còn ở Huế không”; nhánh tìm ghi chú lấn át fact đã có trong hồ sơ. Đã sửa: ưu tiên fact, chỉ tìm ghi chú khi hồ sơ không có field được hỏi.

Bằng chứng kiểm lại: autograder 27/27 (`pytest-core.txt`), test cá nhân 5/5, recall Advanced 1.00 ở cả hai suite, và hai lần benchmark trùng nhau.

## Bonus và tự đánh giá

Bonus: **không thực hiện** phần có thể chấm. Code có khung live mode (`_maybe_build_langchain_agent`, có tool đọc/ghi `User.md`) nhưng chưa chạy với provider thật, chưa có log hay so sánh offline/live. `confidence_threshold` và memory decay chưa cài đặt.

| Mã | Tiêu chí | Tối đa | Tự chấm | Ghi chú |
|---|---|---:|---:|---|
| C1 | Estimator | 5 | 5 | Test cp1 pass, dùng chung mọi nơi |
| C2 | CRUD + đường dẫn | 10 | 10 | Atomic write, slug + hash chống thoát root |
| C3 | Compact | 15 | 14 | Hoạt động, giảm 54% ở stress; summary còn giữ câu assistant cũ |
| C4 | Baseline + counter | 10 | 10 | |
| C5 | Persistent recall | 15 | 15 | Recall 1.00 qua instance mới |
| C6 | Correction/nhiễu/tách user | 10 | 9 | Đúng trên dataset + ca ngoài dataset; vẫn có fact thừa nhỏ trong style/interests |
| C7 | Định nghĩa chỉ số | 10 | 10 | Công thức quality ghi ở trên |
| C8 | Giao thức benchmark | 10 | 10 | State tạm, thread recall mới, lặp lại được |
| C9 | Test cá nhân | 5 | 5 | 4 test + 1 hồi quy, đã thử mutation |
| C10 | Báo cáo + bằng chứng | 10 | 9 | Cần điền hash commit |
| | **Tổng** | **100** | **97** | Bonus: 0/10 |

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI**: Claude Code (Anthropic) hỗ trợ chạy autograder và đọc lỗi, viết script chẩn đoán in từng câu recall, sửa các lỗi liệt kê ở trên, viết test cá nhân và soạn bản nháp báo cáo này. Mình tự kiểm chứng bằng cách chạy lại toàn bộ test, chạy benchmark hai lần và đọc lại từng thay đổi trong `git diff`.
- **Tài liệu**: đề bài trong repo (`docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`, `docs/student_guide.md`) và ví dụ tham khảo trong `docs/references/examples/` (LangGraph/Mem0, chỉ để đọc ý tưởng).
- **Khó khăn**: (1) Regex tiếng Việt rất dễ khớp nhầm do từ ngắn và đa nghĩa (“cá”/“cách”, “nghề”/“nghe” sau khi bỏ dấu, “yêu”/“yêu cầu”). (2) Phân biệt đính chính với nhiễu: “giờ chuyển sang…” là fact mới, nhưng “hay là chuyển sang product manager… chỉ là câu đùa” thì không. (3) Cân bằng prompt load: thêm Notes giúp recall “ghi chú” nhưng làm `User.md` phình, mà mọi byte bị tính vào prompt mỗi lượt. Vì vậy mình giới hạn 10 ghi chú và bỏ các câu ra lệnh cho trợ lý.
