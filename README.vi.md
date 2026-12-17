# Local OpenAI LLM cho Home Assistant

**[🇺🇸 English](README.md) | 🇻🇳 Tiếng Việt**

Repository này là một bản fork đặc biệt từ dự án gốc [Local OpenAI LLM](https://github.com/skye-harris/hass_local_openai_llm) của [@skye-harris](https://github.com/skye-harris). Nó duy trì các tính năng cốt lõi đồng thời thêm các cải tiến mạnh mẽ được thiết kế riêng để chạy các mô hình Google Gemini hoàn toàn miễn phí thông qua [Gemini-FastAPI](https://github.com/luuquangvu/ha-addons).

---

## Tính năng nổi bật

- **Mở rộng khả năng nhận biết ngữ cảnh**: Được tối ưu hóa để tận dụng tối đa khả năng xử lý ngữ cảnh dài của mô hình và tối đa hóa hiệu quả lưu bộ nhớ đệm ngữ cảnh (context caching), đảm bảo agent duy trì trí nhớ nhất quán trong suốt các cuộc hội thoại kéo dài.
- **Làm chủ đa phương thức (Multimodal Mastery)**: Gửi văn bản, hình ảnh, âm thanh, video và tệp PDF trực tiếp đến Google Gemini để phân tích và suy luận nâng cao.
- **Hoàn toàn miễn phí & Không cần API Key**: Truy cập các mô hình Google Gemini mạnh mẽ miễn phí như một giải pháp thay thế OpenAI. Không yêu cầu dự án Google Cloud hay API key chính thức (được hỗ trợ bởi [Gemini-FastAPI](https://github.com/luuquangvu/ha-addons)).
- **Tích hợp Home Assistant gốc**: Tích hợp sâu với **Assist**, hỗ trợ gọi công cụ (tool calling/intent handling), đầu vào hình ảnh cho các tác vụ AI và tùy chỉnh nhiệt độ (temperature).
- **Kiểm soát Prompt thủ công**: Toàn quyền kiểm soát các hướng dẫn hệ thống (system instructions) với hỗ trợ Jinja2 template để định hình phản hồi và tính cách của AI một cách chính xác.
- **Tạo hình ảnh**: Tích hợp hỗ trợ tạo hình ảnh thông qua các hành động AI Task (`ai_task.generate_image`).
- **Đầu ra sẵn sàng cho thông báo**: Tích hợp sẵn tính năng loại bỏ emoji, dọn dẹp ký tự nhấn mạnh Markdown và loại bỏ LaTeX để đảm bảo các thông báo qua TTS (chuyển văn bản thành giọng nói) rõ ràng và chất lượng cao.

---

## Điều kiện tiên quyết

- **Home Assistant 2026.11 trở lên** (đã tích hợp sẵn Marketplace; không cần cài đặt HACS riêng). Nếu bạn vẫn đang dùng Home Assistant 2026.10.x trở về trước, cần cài đặt [HACS](https://hacs.xyz/) cho tùy chọn cài đặt phiên bản cũ.
- **Gemini-FastAPI Server**: [Tải tại đây](https://github.com/luuquangvu/ha-addons) (khuyên dùng để truy cập Gemini mượt mà nhất).
- **Thông tin đăng nhập Gemini**: Toàn bộ giá trị raw của header `Cookie` từ một phiên Gemini Web đã đăng nhập (yêu cầu bởi instance Gemini-FastAPI của bạn). Giá trị phải có `__Secure-1PSID`; transport trực tiếp cũng cần `__Secure-1PSIDTS`, `SAPISID` / `__Secure-1PAPISID` và phần còn lại của bộ cookie đã đăng nhập để ký request và cho BotGuard.

---

## Cài đặt

### Lựa chọn 1: Marketplace (Khuyên dùng)

> [!NOTE]
> Marketplace được tích hợp sẵn trong Home Assistant 2026.11.0 trở lên. Không cần cài đặt HACS riêng.
>
> Bản fork này **không có sẵn** trong danh mục Marketplace, vì vậy bạn cần thêm từ liên kết bên dưới hoặc dùng **Add from link** trong Marketplace.

[![Mở Local OpenAI LLM trong Marketplace](https://my.home-assistant.io/badges/marketplace_repository.svg)](https://my.home-assistant.io/redirect/marketplace_repository/?owner=luuquangvu&repository=hass_local_openai_llm&category=integration)

1. Nhấp vào liên kết bên trên để thêm repository tự động, hoặc trong Home Assistant vào **Cài đặt** > **Marketplace**, chọn **Add from link** rồi dán `https://github.com/luuquangvu/hass_local_openai_llm`.
2. Chọn **Local OpenAI LLM** từ repository vừa thêm.
3. Nhấp **Cài đặt (Install)** và xác nhận cài đặt.
4. Tiện ích được kích hoạt ngay; không cần khởi động lại Home Assistant trên phiên bản 2026.11.0 trở lên.

### Lựa chọn 2: HACS (Phiên bản cũ)

> [!NOTE]
> Chỉ sử dụng cách này nếu bạn vẫn đang dùng Home Assistant 2026.10.x trở về trước. Từ phiên bản 2026.11.0, HACS đã được thay thế bằng Marketplace tích hợp sẵn; trên các phiên bản này, liên kết bên dưới sẽ mở Marketplace.
>
> Bản fork này **không có trong danh mục HACS mặc định**, vì vậy bạn phải thêm nó làm **Custom Repository** trước.

[![Thêm Local OpenAI LLM vào HACS](https://my.home-assistant.io/badges/hacs_repository.svg)](https://my.home-assistant.io/redirect/hacs_repository/?owner=luuquangvu&repository=hass_local_openai_llm&category=integration)

1. Đảm bảo [HACS](https://hacs.xyz/) đã được cài đặt.
2. Mở **HACS**, chọn **Integrations**, mở menu ba chấm và chọn **Custom repositories**.
3. Thêm `https://github.com/luuquangvu/hass_local_openai_llm` với loại **Integration** rồi nhấp **Add**.
4. Tìm kiếm **Local OpenAI LLM** và nhấp **Download**.
5. Khởi động lại Home Assistant.

### Lựa chọn 3: Cài đặt thủ công

1. Tải repository này dưới dạng tệp ZIP hoặc clone bằng Git.
2. Sao chép thư mục `custom_components/local_openai` vào thư mục `custom_components/` của Home Assistant.
3. Khởi động lại Home Assistant.

---

## Cấu hình

1. Đi tới **Settings** → **Devices & Services**.
2. Nhấn **Add Integration** và tìm kiếm **Local OpenAI LLM**.
3. Cung cấp thông tin chi tiết về máy chủ của bạn:
   - **Server Name**: Tên thân thiện (ví dụ: `Gemini AI`).
   - **Server URL**: Endpoint đầy đủ (ví dụ: `http://127.0.0.1:8000/v1`). **Lưu ý:** Phải bao gồm hậu tố `/v1`.
   - **API Key**: Không bắt buộc (sử dụng API key nếu đã cấu hình trong máy chủ Gemini-FastAPI của bạn, ví dụ trong tab **Cấu hình** của Home Assistant App hoặc tệp `config.yaml` khi chạy độc lập).
4. Làm theo trình hướng dẫn để tạo **Conversation Agents** hoặc **AI Tasks**.

> **Lưu ý:** Gemini-FastAPI tự khám phá mô hình từ từng tài khoản đã cấu hình và hiển thị tại `GET /v1/models`; hãy chọn tên mô hình từ danh sách đó. Tên mô hình do Google quyết định và thay đổi khi có mô hình mới, nên tránh hardcode tên mô hình cũ. Nếu máy chủ khác không hỗ trợ liệt kê mô hình, bạn vẫn có thể nhập tên mô hình tùy chỉnh trong bộ chọn mô hình khi cấu hình conversation agent hoặc AI task.

---

## Lời cảm ơn

- Dựa trên dự án tuyệt vời [Local OpenAI LLM](https://github.com/skye-harris/hass_local_openai_llm) của [@skye-harris](https://github.com/skye-harris).
- Được hỗ trợ bởi [Gemini-FastAPI](https://github.com/luuquangvu/Gemini-FastAPI) (bản fork của [Nativu5/Gemini-FastAPI](https://github.com/Nativu5/Gemini-FastAPI), phân phối qua [luuquangvu/ha-addons](https://github.com/luuquangvu/ha-addons)) và [HanaokaYuzu/Gemini-API](https://github.com/HanaokaYuzu/Gemini-API) cùng bản fork [luuquangvu/Gemini-API](https://github.com/luuquangvu/Gemini-API).
