# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên**: Nguyễn Duy Hưng
- **MSSV**: `2A202604110`
- **Link repo và commit code**:
  - Repo: `https://github.com/Hungnd1208/K5-L3B-Track3-Day18-NguyenDuyHung-2A202604110-MemorySystems4Agent`
  - Nhánh: `main` (commit nền starter: `fab9df1fdb1654067011e421e7fe56078792d5dc`; cập nhật mã commit nộp bài sau khi commit hoàn tất)
- **Môi trường và lệnh cài đặt / chạy**:
  - Hệ điều hành: Windows (PowerShell), Python `3.12.10`
  - Môi trường offline bắt buộc (`.venv`):
    ```powershell
    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r lab/config/requirements.txt
    ```
  - Kiểm tra khóa, test và benchmark:
    ```powershell
    $env:PYTHONUTF8 = "1"
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    .venv\Scripts\python.exe lab/tools/check_frozen.py
    .venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | Tee-Object lab/results/pytest-core.txt
    .venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/student -q 2>&1 | Tee-Object lab/results/pytest-student.txt
    .venv\Scripts\python.exe lab/src/benchmark.py 2>&1 | Tee-Object lab/results/benchmark.txt
    .venv\Scripts\python.exe lab/src/benchmark.py
    .venv\Scripts\python.exe lab/tools/test_lab.py -q
    ```
  - Môi trường riêng cho Bonus B3 Live Mode (`.venv-live`, không commit và xóa/tách khỏi repo trước khi push):
    ```powershell
    python -m venv .venv-live
    .venv-live\Scripts\python.exe -m pip install -r lab/config/requirements-live.txt
    ```

---

## Thiết kế CP1–CP3

### 1. Tách ba lớp bộ nhớ
- **Short-term / Within-session memory**:
  - Ở `BaselineAgent` ([agent_baseline.py](file:///d:/VinUniLab/K5-L3B-Track3-Day18-NguyenDuyHung-2A202604110-MemorySystems4Agent/lab/src/agent_baseline.py)), lịch sử lưu trong `self.sessions[thread_id]` (`SessionState`), hoàn toàn tách biệt theo `thread_id` và không ghi ra đĩa (`memory_file_size` = `0`, `compaction_count` = `0`).
  - Ở `AdvancedAgent` ([agent_advanced.py](file:///d:/VinUniLab/K5-L3B-Track3-Day18-NguyenDuyHung-2A202604110-MemorySystems4Agent/lab/src/agent_advanced.py)), phần ngắn hạn do `CompactMemoryManager.append()` giữ tối đa `keep_messages` tin nhắn gần nhất trong `messages`.
- **Persistent memory (`User.md`)**:
  - `UserProfileStore` ([memory_store.py](file:///d:/VinUniLab/K5-L3B-Track3-Day18-NguyenDuyHung-2A202604110-MemorySystems4Agent/lab/src/memory_store.py)) lưu hồ sơ mỗi user ra tệp Markdown riêng `state_dir/profiles/<slug>_<sha256[:8]>/User.md`, đảm bảo instance mới của `AdvancedAgent` vẫn đọc lại được nguyên vẹn từ đĩa.
- **Compact memory**:
  - `CompactMemoryManager` theo dõi độc lập từng `thread_id` (`messages`, `summary`, `compactions`). Khi tổng ước lượng token của `summary + messages` vượt `threshold_tokens` và `len(messages) > keep_messages`, phần tin nhắn cũ bị đẩy khỏi `recent` được nén qua `summarize_messages()` rồi hợp nhất với `summary` trước đó bằng `_merge_summaries()`. Các dòng `[Fact] ...` được ghim ưu tiên để không bị trôi mất qua nhiều lần nén liên tiếp.

### 2. Estimator, bảo vệ đường dẫn và định dạng hồ sơ
- **Estimator dùng chung (`estimate_tokens`)**: Chuẩn hóa chuỗi qua `normalize_text()` ([vi_text.py](file:///d:/VinUniLab/K5-L3B-Track3-Day18-NguyenDuyHung-2A202604110-MemorySystems4Agent/lab/src/vi_text.py)), trả về `0` nếu rỗng/khoảng trắng và `max(1, math.ceil(len(cleaned) / 4))` nếu có nội dung. Cả `BaselineAgent`, `AdvancedAgent` và `CompactMemoryManager` đều dùng chung một hàm này.
- **Bảo vệ đường dẫn (`UserProfileStore.path_for`)**: Chặn `user_id` rỗng hoặc chứa ký tự thoát thư mục (`..`, `/`, `\`, `:`, ký tự điều khiển) bằng `ValueError`; gắn hậu tố `sha256[:8]` của `user_id` gốc để hai user khác nhau (kể cả khác hoa/thường trên Windows) không bao giờ dùng chung tệp, đồng thời kiểm tra `candidate.resolve().is_relative_to(root_resolved)`. `write_text` dùng `newline="\n"` để `file_size()` khớp kích thước byte UTF-8.
- **Định dạng `User.md`**: Lưu dạng Markdown có cấu trúc theo `PROFILE_FIELDS` (`- **Tên** (\`name\`): ... <!-- c=0.92 t=... a=... h=... -->`) kèm metadata nhẹ phục vụ Confidence threshold (B1) và Memory decay (B2), vẫn tương thích với `edit_text` (thay đúng 1 lần xuất hiện) và đọc văn bản thô.

### 3. Trích xuất fact, xử lý đính chính (correction) và lọc nhiễu
- **`extract_profile_candidates()` & `extract_profile_updates()`**:
  - Tách câu bằng `split_sentences()`, loại bỏ câu hỏi (kết thúc bằng `?`, chứa từ nghi vấn trong `_QUESTION_CUES`, cấu trúc `có ... không`, câu hứa hỏi sau `_FUTURE_QUESTION_RE`, hoặc mệnh đề yêu cầu recall như `Nhắc lại...`, `Tóm tắt...`).
  - Tách mệnh đề tương phản qua `_split_contrast_clauses()` (dấu `,`, `;`, `nhưng`, `chứ không còn`, `tuy nhiên`, `dù trước đó`), loại bỏ mệnh đề chứa câu đùa/nơi đi họp/ví dụ cũ (`_JOKE_OR_NOISE_RE`, `_NEGATED_LOC_RE`, mệnh đề điều kiện `nếu`, `nghĩa là`).
  - Dùng `find_known_locations()` cho `location` kết hợp ngữ cảnh cư trú dương tính và mẫu chuyển đổi `"từ X sang Y"`; giới hạn mẫu nghề nghiệp `làm <nghề>` theo chủ ngữ ngôi thứ nhất hoặc sau `và` để tránh bắt nhầm chủ ngữ kỹ thuật (`"compact đang làm..."`).
  - Khi gặp `is_correction=True`, `UserProfileStore.upsert_facts()` ghi đè trực tiếp giá trị mới lên field tương ứng trong `User.md`, đảm bảo khi recall ở `AdvancedAgent._offline_response()` không khẳng định lại thông tin cũ sai hay nhiễu.

---

## Hai bảng benchmark CP4

Kết quả chạy thật từ chương trình tại [lab/results/benchmark.txt](file:///d:/VinUniLab/K5-L3B-Track3-Day18-NguyenDuyHung-2A202604110-MemorySystems4Agent/lab/results/benchmark.txt):

### Standard Benchmark (`conversations.json` — 10 hội thoại, 101 lượt, 14 câu recall)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|------------------:|------------------------:|---------------------:|-----------------:|----------------------:|------------:|
| Baseline |              3426 |                   15135 |               0.0000 |             0.50 |                     0 |           0 |
| Advanced |              3494 |                   39414 |               1.0000 |             5.00 |                   982 |           0 |

### Long-Context Stress Benchmark (`advanced_long_context.json` — 1 hội thoại, 16 lượt, 3 câu recall)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|------------------:|------------------------:|---------------------:|-----------------:|----------------------:|------------:|
| Baseline |              2778 |                   22602 |               0.0000 |             0.50 |                     0 |           0 |
| Advanced |              2908 |                   10805 |               1.0000 |             5.00 |                   842 |           9 |

### Giao thức, công thức và tính lặp lại
- **Chuẩn hóa recall (`recall_points`)**: Chuẩn hóa Unicode NFC và `casefold()` cả `answer` lẫn từng phần tử `expected_contains`. Khớp đủ tất cả → `1.0`, khớp một phần → `0.5`, không khớp hoặc `expected` rỗng → `0.0`.
- **Công thức `Response quality` (0–5) (`heuristic_quality`)**:
  - Câu trả lời rỗng/chỉ có khoảng trắng → `0.0`.
  - Độ phủ chuỗi kỳ vọng (`0.0–3.5`): $3.5 \times \frac{\text{số chuỗi khớp}}{\text{tổng số chuỗi kỳ vọng}}$.
  - Tính đọc được tối thiểu (`0.25–0.5`): `0.5` nếu độ dài ≥ 4 ký tự, ngược lại `0.25`.
  - Độ súc tích có thông tin đúng (`0.0–1.0`): `1.0` nếu có ít nhất 1 chuỗi khớp và độ dài ≤ 600 ký tự, `0.5` nếu dài hơn 600 ký tự, `0.0` nếu không có chuỗi khớp.
  - **Giới hạn của heuristic**: Đây chỉ là phép đo từ khóa bề mặt + độ dài trong mô phỏng offline, **không** đánh giá ngữ nghĩa tự nhiên hay độ trôi chảy của LLM thật; đặc biệt, một câu trả lời liệt kê cả fact cũ sai lẫn fact mới vẫn có thể nhận điểm cao nếu chỉ nhìn chuỗi khớp dương tính (vì vậy test correction cần kiểm tra thêm danh sách chuỗi bị cấm xuất hiện).
- **Phạm vi đếm & state sạch**:
  - `Agent tokens only`: Tổng `estimate_tokens(user_msg) + estimate_tokens(assistant_msg)` trên mọi lượt của cả training threads và recall threads (không cộng lặp lịch sử).
  - `Prompt tokens processed`: Tổng context thực tế ở từng lượt — Baseline cộng toàn bộ lịch sử đang giữ trong thread; Advanced cộng `User.md + summary + recent` (trong đó message user hiện tại nằm trong `recent` đúng 1 lần).
  - `Compactions`: Tổng số lần nén trên toàn bộ training + recall threads; `Memory growth`: tổng byte `User.md` của mọi user trong suite sau trừ trước.
  - Mỗi suite (`Standard`, `Stress`) dùng `tempfile.TemporaryDirectory()` và `dataclasses.replace(..., state_dir=...)` riêng biệt cho Baseline và Advanced, tự dọn sạch sau khi chạy. Chạy `benchmark.py` **hai lần liên tiếp** cho kết quả giống hệt nhau ở mọi chỉ số.

---

## Phân tích và test CP5

### 1. Phân tích hành vi và đánh đổi
- **Recall qua phiên mới & khởi tạo lại instance**: Baseline đạt `0.0000` ở cả hai suite vì mọi câu recall được hỏi trên thread mới, trong khi Baseline không ghi bền vững. Advanced đạt `1.0000` ở cả Standard và Stress nhờ ghi hồ sơ ra `User.md` và đọc lại theo `user_id` khi khởi tạo instance mới.
- **Tại sao Advanced tốn token hơn ở hội thoại ngắn (Standard)**:
  - Ở Standard, `Prompt tokens processed` của Advanced (`39,414`) cao gấp **2.60 lần** Baseline (`15,135`) dù `Compactions = 0`. Lý do là mỗi hội thoại chỉ dài 10 lượt (chưa chạm ngưỡng `compact_threshold_tokens = 600`), nhưng Advanced phải nạp lặp lại toàn bộ nội dung `User.md` (~`982 bytes` ở cuối suite) ở **mọi lượt** của 10 phiên lẫn 14 lượt recall, trong khi Baseline ở thread recall mới chỉ mang đúng câu hỏi ngắn.
- **Hiệu quả của Compact ở thread dài (Stress)**:
  - Khi hội thoại kéo dài và giàu văn bản (16 lượt dài + 3 lượt recall), Baseline phải xử lý lại toàn bộ lịch sử tăng dần bậc hai (`22,602` prompt tokens), còn Advanced kích hoạt nén `9` lần và cắt `Prompt tokens processed` xuống còn **`10,805` (-52.2%)** mà vẫn giữ nguyên `Cross-session recall = 1.0000`.
- **Chi phí lưu trữ và các rủi ro**:
  - `Memory growth`: `User.md` phình lên `982 B` (Standard) và `842 B` (Stress) theo số lượng trường và metadata. Nếu không kiểm soát merge/ghi đè hoặc lưu nguyên văn mọi câu thoại, chi phí prompt cố định ở mỗi lượt sẽ tăng dần.
  - Rủi ro **lưu sai fact**: Các câu mỉa mai, nói ẩn ý hoặc mô tả ngữ cảnh thứ ba không chứa từ khóa phủ định tường minh vẫn có thể lọt vào `User.md` nếu chỉ dùng rule heuristic.
  - Rủi ro **summary mất thông tin**: `summarize_messages` ghim các `[Fact]` về hồ sơ user nhưng rút gọn/cắt bớt các ý thảo luận dài (ví dụ số liệu phụ trong bốn mẩu tin tức ở Stress), nên thông tin chi tiết ngoài profile có thể bị mất dần sau nhiều lần nén.
  - Rủi ro **so khớp chuỗi**: `recall_points` không kiểm tra ngữ nghĩa nếu LLM diễn đạt bằng từ đồng nghĩa hoặc ngôn ngữ khác, đồng thời không tự phát hiện việc nhắc nhầm fact cũ nếu không có assertion phủ định.

### 2. Test cá nhân và lỗi đã phát hiện / khắc phục
- **Bộ test tại [test_agents.py](file:///d:/VinUniLab/K5-L3B-Track3-Day18-NguyenDuyHung-2A202604110-MemorySystems4Agent/lab/tests/student/test_agents.py)**:
  - 4 test bắt buộc: `test_user_markdown_read_write_edit`, `test_compact_trigger`, `test_cross_session_recall`, `test_compact_reduces_prompt_load_on_long_thread` (dùng `make_config(tmp_path)` cô lập state và hạ `compact_threshold_tokens=80`, `compact_keep_messages=2`).
  - 4 test bổ sung: `test_unseen_user_correction_noise_and_nfd_unicode` (tên/địa danh ngoài dataset, Unicode NFD, đính chính 2 lần, câu đùa/đi họp) cùng 3 test kiểm chứng cho Bonus B1, B2, B3.
- **Bằng chứng log**:
  - Core autograder ([pytest-core.txt](file:///d:/VinUniLab/K5-L3B-Track3-Day18-NguyenDuyHung-2A202604110-MemorySystems4Agent/lab/results/pytest-core.txt)): `27 passed in 0.26s`.
  - Student tests ([pytest-student.txt](file:///d:/VinUniLab/K5-L3B-Track3-Day18-NguyenDuyHung-2A202604110-MemorySystems4Agent/lab/results/pytest-student.txt)): `9 passed in 0.32s`.
  - Toàn bộ `test_lab.py -q` (kèm 20 smoke/frozen tests): pass sạch không lỗi và `check_frozen.py` xác nhận `39/39` file khóa khớp SHA-256.
- **Lỗi thực tế đã tìm thấy, cách sửa và kiểm chứng lại**:
  1. **Lỗi viết hoa đầu câu khi giữ fact qua nhiều lần nén**: Ở `test_repeated_compaction_preserves_earlier_stable_fact`, câu `"Mình tên là Ngọc An."` không được rút vào `[Fact]` vì `_NAME_PATTERNS` chưa bật `(?i:...)` ở phần đại từ đầu câu `"Mình"`. Sau khi bật `(?i:...)` cho phần tiền tố mà giữ phân biệt chữ hoa ở tên riêng, test CP1 pass toàn bộ (`11/11`).
  2. **Lỗi câu recall kết thúc bằng dấu `.` ghi đè ngược vào `User.md`**: Khi chạy đối chiếu từng câu trên `conversations.json`, Standard đạt `0.8929` vì các câu như `"Nhắc lại style trả lời mình thích và đồ uống yêu thích của mình."` bị đưa vào trích xuất và ghi `"của mình"` vào `favorite_drink`, `"nghiệp hiện tại"` vào `profession`. Sau khi bổ sung nhận diện mệnh lệnh recall trong `_is_question_sentence()`, bắt buộc `(?:là|:)` trong `_DRINK_PATTERN`/`_FOOD_PATTERN` và chặn `(?!nghiệp\b)` ở `_PROFESSION_PATTERNS`, Standard tăng từ `0.8929` lên `1.0000`.
  3. **Lỗi bắt nhầm chủ ngữ thứ ba ở Stress test**: Cụm `"nghĩa là compact đang làm đúng việc của nó"` ở lượt 15 làm nghề nghiệp bị ghi đè thành `"đúng việc của nó"`, khiến Stress tạm giảm xuống `0.6667`. Sau khi ràng buộc mẫu `làm <nghề>` phải gắn với chủ ngữ ngôi thứ nhất (`mình/tôi/em/anh/chị`) hoặc nối sau `và`, đồng thời bỏ qua mệnh đề điều kiện `nếu`/`nghĩa là`, Stress phục hồi lên `1.0000`.

---

## Bonus và tự đánh giá

### B1 — Confidence threshold có tác dụng (+3 điểm)
- **Cài đặt**: `extract_profile_candidates()` gán điểm tin cậy (`0.85–0.92` cho câu khẳng định trực tiếp; `0.45` cho câu suy đoán/mơ hồ có *"có lẽ"*, *"hình như"*, *"đang cân nhắc"*). `AdvancedAgent` lọc các ứng viên qua `self.config.confidence_threshold` (mặc định `0.7`) trong `upsert_facts()`.
- **Đối chứng trước/sau**: Trong `test_bonus_confidence_threshold_ablation`, cùng câu `"Mình có lẽ sẽ chuyển sang sống ở Vũng Tàu."` sau khi đã lưu `"Quy Nhơn"`: với `confidence_threshold=0.7`, fact mơ hồ bị chặn và agent giữ đúng `"Quy Nhơn"`; khi hạ `confidence_threshold=0.3`, `"Vũng Tàu"` được ghi vào `User.md`.

### B2 — Memory decay có kiểm soát (+3 điểm)
- **Cài đặt**: `User.md` lưu timestamp `updated_at`, `last_accessed` và bộ đếm `access_count` (`h=`). Hàm `compute_memory_strength()` tính độ bền suy giảm theo hàm mũ với bán rã `decay_half_life_days=30` ngày và gia cố khi được truy cập lại qua `touch_facts()`; `prune_decayed_facts()` dọn các fact có độ bền dưới `min_strength=0.25`.
- **Kiểm chứng & rủi ro**: Trong `test_bonus_controlled_memory_decay_and_reinforcement` dùng đồng hồ giả lập (`clock_fn`) qua 95 ngày: `location` được hỏi lại ở ngày 35 và 65 nên được gia cố và giữ lại (`strength ≈ 0.65`), còn `favorite_drink` không được nhắc lại suy giảm xuống `≈ 0.11 < 0.25` và bị loại khi truy xuất/prune. **Rủi ro**: nếu bật decay với ngưỡng bán rã ngắn trên người dùng thật, các fact bền vững nhưng ít hỏi lại (như tên thật, dị ứng, nghề nghiệp ổn định) có thể bị quên nhầm; vì vậy chế độ benchmark chuẩn giữ `decay_half_life_days=None` để không tự xóa fact dài hạn khi chưa có cơ chế phân loại độ bền theo loại thực thể.

### B3 — Live mode (+4 điểm)
- **Cài đặt**: Hoàn thiện `_maybe_build_langchain_agent()` ở cả `BaselineAgent` và `AdvancedAgent` sử dụng `build_chat_model(self.config.model)`, `create_agent`, `InMemorySaver`, 3 tool thao tác `User.md` (`read_user_profile`, `write_user_profile`, `edit_user_profile`), cùng bộ điều tiết `LiveRateLimiter` + `invoke_live_with_backoff()` (`LIVE_MIN_INTERVAL_SECONDS=6.5`, backoff khi gặp `429`). Ngoài ra `test_bonus_live_mode_routing_with_stub_agent` và `test_bonus_live_rate_limiter_pacing_and_retry` kiểm chứng định tuyến và pacing không cần mạng trong `pytest`.
- **Đối chứng Offline vs Live thật trên Gemini (`gemini-3.5-flash-lite`)** tại [lab/results/live-comparison.txt](file:///d:/VinUniLab/K5-L3B-Track3-Day18-NguyenDuyHung-2A202604110-MemorySystems4Agent/lab/results/live-comparison.txt) (đã loại bỏ toàn bộ secret):
  - **Baseline Live (thread mới)**: `"Trong phiên trò chuyện này, bạn chưa cung cấp thông tin về tên và địa điểm của mình, nên mình chưa biết."` (`prompt_tokens: 51`, `mode: live`).
  - **Advanced Live (thread mới sau correction Huế → Đà Nẵng)**: `"Chào Minh Quân, bạn tên là Minh Quân và hiện tại đang ở Đà Nẵng."` (`prompt_tokens: 467`, `mode: live`).
  - **Advanced Offline (cùng kịch bản)**: `"- Tên: Minh Quân\n- Nơi ở hiện tại: Đà Nẵng"` (`prompt_tokens: 59`, `mode: offline`).
- **Nhận xét chi phí & rủi ro**: Ở chế độ live, `prompt_tokens` của `AdvancedAgent` (`467` theo `usage_metadata` của Gemini) cao gấp ~`7.9` lần ước lượng offline (`59`) do bao gồm system prompt, schema của 3 tool, thẻ ngữ cảnh và tokenizer thực tế của model. Live mode giúp câu trả lời tự nhiên và tổng quát hơn nhưng phát sinh độ trễ (cần giãn nhịp `6.5s`/lượt để tránh giới hạn RPM của free tier), phụ thuộc mạng và chi phí API nếu chạy trên chuỗi hội thoại dài.

### Tự đánh giá điểm
- **Phần bắt buộc (`C1–C10`)**: **100 / 100** (C1: 5, C2: 10, C3: 15, C4: 10, C5: 15, C6: 10, C7: 10, C8: 10, C9: 5, C10: 10).
- **Bonus riêng (`B1–B3`)**: **+10 / 10** (B1: +3, B2: +3, B3: +4).

---

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI và phần hỗ trợ**: Sử dụng trợ lý AI (Antigravity / Gemini) hỗ trợ lập kế hoạch theo 5 checkpoint, thiết kế cấu trúc lưu trữ `User.md`, tinh chỉnh biểu thức chính quy tiếng Việt cho bài toán extraction/correction/nhiễu, viết bổ sung test kiểm chứng B1–B3 và soạn khung báo cáo.
- **Tự kiểm chứng và giải thích**: Mọi thay đổi đều được tự chạy kiểm tra bằng `check_frozen.py`, `test_lab.py` (core + student), `benchmark.py` (2 lần đối chiếu lặp lại), kiểm tra từng câu trên dữ liệu JSON và chạy thử nghiệm thật trên `gemini-3.5-flash-lite`; hiểu rõ toàn bộ logic và luồng dữ liệu trong 4 module đã sửa.
- **Tài liệu tham khảo**: Tài liệu nội bộ trong `docs/` (`contracts.md`, `RULES.md`, `CHECKPOINTS.md`, `RUBRIC.md`, `SUBMISSION.md`, `student_guide.md`), các ví dụ tham khảo trong `docs/references/examples/` và tài liệu LangChain / LangGraph cho `create_agent` và `InMemorySaver`.
- **Khó khăn và quyết định thiết kế**: Khó khăn lớn nhất là các câu văn tiếng Việt tự nhiên pha trộn đính chính, mệnh đề phụ thứ ba (`"compact đang làm..."`) và câu hỏi kết thúc bằng dấu chấm; đồng thời trên Windows cần xử lý `newline="\n"` cho đếm byte chính xác và `$env:PYTHONUTF8="1"` khi xuất log qua PowerShell pipe. Thay vì viết rule khớp câu chữ dataset, nhóm các lớp nhiễu theo cấu trúc ngữ pháp (ngôi thứ nhất, mệnh đề tương phản, câu hỏi/mệnh lệnh) để đảm bảo tổng quát hóa tốt với dữ liệu ngoài dataset.
