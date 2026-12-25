# Standalone AI Bridges (Python 3.12)

مجموعة كوبريات HTTP مستقلة بالكامل تعمل مباشرة بـ Python 3.12، **بدون أي اعتماد على OpenCode** (لا إضافات، لا سيرفر OpenCode، ولا ملفات إعداد خاصة به).

A collection of standalone HTTP bridges that run directly on Python 3.12 with **ZERO dependency on OpenCode** (no plugins, no OpenCode server, and no OpenCode configuration).

---

## بالعربية (Arabic)

### 1) المكونات المرفوعة في المستودع (Bundled Layout)

- `shared_bridge_core/`: مكتبة بايثون مشتركة بين كوبريَي Shelby وDoko. توفر خادم FastAPI/OpenAI متوافق، بث SSE، إدارة الإعدادات مع إعادة التحميل الحي (Hot Reload)، وسياسات إعادة المحاولة والمرونة. لا يحتوي مجلدها على `requirements.txt` مستقل؛ متطلباته (`fastapi`، `uvicorn`، `requests`...) مثبّتة ضمن متطلبات الكوبريات التي تستخدمه.
- `port-8026-shelby/`: كوبري Shelby (الافتراضي `127.0.0.1:8026`، الموديل المعرّض `gpt-5-3-high`). ملفات التشغيل: `start.py` و`start.bat` و`shelby_bridge.py` والمزوّد `shelby_chat.py`.
- `port-8027-doko/`: كوبري Doko (الافتراضي `127.0.0.1:8027`) للدردشة وتوليد الصور وتقييمها، عبر `doko_bridge.py` و`doko_chat.py` و`start.py` / `start.bat`.
- `port-8029-proxy-gateway/`: بوابة الوكلاء ProxyWhirl (الافتراضية `127.0.0.1:8029`) لإدارة مجموعة البروكسيات، الكشف عن الصحة، وفواصل الدائرة (Circuit Breakers) عبر `proxywhirl_gateway.py` و`start.py` / `start.bat`.
- `port-8030-astra-proxy/`: بروكسي LiteLLM الخاص بـ Astra (الافتراضي `127.0.0.1:8030`) مع تخصيصات `custom_handler.py` و`config.yaml` و`start.py` / `start.bat`.
- `story-scripts/`: خط إنتاج القصص المصورة (سكربتات، مخططات JSON Schema، قوالب، واختبارات `pytest` داخل `story-scripts/tests/`). يعمل بشكل مستقل كأدوات واختبارات بايثون.

### 2) تثبيت المتطلبات وتشغيل كل كوبري مباشرة (Zero OpenCode Dependency)

يفضّل استخدام بيئة افتراضية واحدة على Python 3.12 أو بيئات منفصلة لكل خدمة:

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate

py -3.12 -m pip install -r port-8026-shelby/requirements.txt
py -3.12 -m pip install -r port-8027-doko/requirements.txt
py -3.12 -m pip install -r port-8029-proxy-gateway/requirements.txt
py -3.12 -m pip install -r port-8030-astra-proxy/requirements.txt
py -3.12 -m pip install -r story-scripts/requirements.txt
```

لتشغيل أي خدمة، نفّذ من جذر المشروع (أو داخل مجلد الخدمة) — كل خدمة تعمل كسيرفر HTTP عادي ومستقل:

1. **Shelby (منفذ 8026 افتراضياً):**
   - ببايثون: `py -3.12 port-8026-shelby/start.py`
   - على Windows: `port-8026-shelby\start.bat`
   - اختياري مع تخصيص المنفذ والعنوان: `py -3.12 port-8026-shelby/start.py --host 127.0.0.1 --port 8026`
   - ملف الإعداد الافتراضي: `port-8026-shelby/shelby_config.json` (أو أي مسار عبر متغير البيئة `SHELBY_CONFIG_FILE`).

2. **Doko (منفذ 8027 افتراضياً):**
   - ببايثون: `py -3.12 port-8027-doko/start.py`
   - على Windows: `port-8027-doko\start.bat`
   - اختياري: `py -3.12 port-8027-doko/start.py --host 127.0.0.1 --port 8027`
   - ملف الإعداد الافتراضي: `port-8027-doko/doko_config.json` (أو أي مسار عبر متغير البيئة `DOKO_CONFIG_FILE`).

3. **ProxyWhirl Gateway (منفذ 8029 افتراضياً):**
   - ببايثون: `py -3.12 port-8029-proxy-gateway/start.py`
   - على Windows: `port-8029-proxy-gateway\start.bat`
   - اختياري: `py -3.12 port-8029-proxy-gateway/start.py --host 127.0.0.1 --port 8029`
   - مجلد الحالة والـ PID والكاش الافتراضي هو `port-8029-proxy-gateway/state/` ويمكن تغييره عبر `PROXYWHIRL_STATE_DIR`.

4. **Astra LiteLLM Proxy (منفذ 8030 افتراضياً):**
   - ببايثون: `py -3.12 port-8030-astra-proxy/start.py`
   - على Windows: `port-8030-astra-proxy\start.bat`
   - اختياري: `py -3.12 port-8030-astra-proxy/start.py --host 127.0.0.1 --port 8030` (أو عبر `ASTRA_PORT`).
   - يفترض اتصاله بالبوابة على `http://127.0.0.1:8029` افتراضياً؛ لتغييرها اضبط متغير البيئة `PROXY_GATEWAY_URL` (مثلاً `http://127.0.0.1:18029`).

ملاحظات التشغيل:
- لا تمرّر الخيار `--replace` إلا إذا كنت تقصد عمداً إيقاف نسخة قديمة تعمل على نفس المنفذ واستبدالها.
- أهم نقاط الفحص HTTP للكوبريات الأربعة: `/health` لكل من `8026` و`8027` و`8029`، و`/health/liveliness` و`/v1/models` لبروكسي `8030` (يتطلب الهيدر `Authorization: Bearer litellm-8030-guest` حسب إعدادات العميل).

### 3) إعداد بيانات اعتماد Shelby على جهاز آخر (بدون تسريب أي أسرار)

بيانات الاعتماد محفوظة محلياً فقط، وجميع الملفات الحساسة مستثناة من Git داخل `.gitignore` (`shelby_secrets.local.json` و`shelby_config.json` و`doko_config.json` و`.env`).

1. **الطريقة الأولى — ملف الأسرار المحلي (يُوصى به على Windows):**
   - انسخ `port-8026-shelby/shelby_secrets.example.json` إلى نفس المجلد باسم `shelby_secrets.local.json`:
     ```powershell
     Copy-Item port-8026-shelby\shelby_secrets.example.json port-8026-shelby\shelby_secrets.local.json
     ```
   - افتح `port-8026-shelby/shelby_secrets.local.json` واملأ القيمتين:
     - `play_integrity_token`: قيمة Play Integrity token.
     - `cookies`: نص الكوكيز الخاص بالجلسة.
   - عند تشغيل `shelby_chat.py` يقرأ هذا الملف تلقائياً ويحقن القيم في البيئة عند غياب متغيرات البيئة.

2. **الطريقة الثانية — متغيرات البيئة (لها أولوية على الملف):**
   - اضبط المتغيرين قبل تشغيل `start.py` (في نفس الجلسة أو كمتغيرات نظام):
     ```powershell
     $env:SHELBY_PLAY_INTEGRITY_TOKEN = "<your_play_integrity_token>"
     $env:SHELBY_COOKIES = "<your_cookies_string>"
     py -3.12 port-8026-shelby/start.py
     ```

3. **ملف إعدادات الكوبري المحلي (`shelby_config.json`):**
   - يمكنك نسخ `port-8026-shelby/shelby_config.example.json` إلى `port-8026-shelby/shelby_config.json` وتعديل المنفذ أو البروكسي محلياً. هذا الملف مستثنى من Git أيضاً.

**ممنوع نسخ `shelby_secrets.local.json` أو أي توكن/كوكيز داخل الملفات المثال `*.example.json` أو رفعها إلى Git.** ويمكنك التأكد بـ `git status --ignored` أن ملفات الأسرار معلّمة بـ `!!` (Ignored).

### 4) تشغيل اختبارات الوحدة (Unit Tests) لكل موديول

- **Shelby (`port-8026-shelby`):**
  - `py -3.12 -m pytest port-8026-shelby -v`
  - يغطي `test_shelby_vision_bridge.py` منطق معالجة مدخلات الصور في الكوبري دون الحاجة لشبكة خارجية.

- **Doko (`port-8027-doko`):**
  - `py -3.12 -m pytest port-8027-doko -v`
  - يشمل اختبارات الحُرّاس والـ backoff، مدخلات الصور، الحكم البصري، وحزمة v2.

- **ProxyWhirl Gateway (`port-8029-proxy-gateway`):**
  - `py -3.12 -m pytest port-8029-proxy-gateway/tests -v`

- **Astra Proxy (`port-8030-astra-proxy`):**
  - `py -3.12 -m pytest port-8030-astra-proxy/tests -v`
  - الملف `live_acceptance_8030.py` سكربت قبول حي لبيئة مشغّلة وليس اختبار وحدة تلقائي التشغيل.

- **Story Scripts (`story-scripts`):**
  - من داخل المجلد: `cd story-scripts` ثم `py -3.12 -m pytest tests -v`
  - **اختبارات الـ core الأساسية** تعمل مباشرة بمجرد تثبيت متطلبات `story-scripts/requirements.txt` غير المعلّقة (`pytest` و`pillow` و`jsonschema`).
  - **اختبارات PDF / QR / Playwright** (المحددة بتعليق اختياري داخل `story-scripts/requirements.txt`: `test_t03a` و`t30` و`t31` و`t32` و`t41`) تتطلب فك تعليق أو تثبيت الاعتمادات الاختيارية:
    - `py -3.12 -m pip install "pymupdf>=1.24.0" "qrcode>=7.4.2" "playwright>=1.42.0"`
    - `py -3.12 -m playwright install chromium` (لاختبارات المتصفح)
  - لتشغيل اختبارات الـ core فقط دون الاعتمادات الاختيارية:
    ```bash
    py -3.12 -m pytest story-scripts/tests -v ^
      --ignore=story-scripts/tests/test_t03a_playwright.py ^
      --ignore=story-scripts/tests/test_t30_compose_pdf.py ^
      --ignore=story-scripts/tests/test_t31_bilingual.py ^
      --ignore=story-scripts/tests/test_t32_back_cover_qr.py ^
      --ignore=story-scripts/tests/test_t41_production_metrics.py
    ```
    (في PowerShell استخدم سطراً واحداً أو backtick `` ` `` بدلاً من `^`.)

### 5) اختبار الإقلاع الشامل الآمن (`smoke_test_all.py`)

```bash
py -3.12 smoke_test_all.py
```

- يشغّل الكوبريات الأربعة مؤقتاً على منافذ معزولة (`18026`, `18027`, `18029`, `18030`) باستخدام `tempfile.TemporaryDirectory()` للإعدادات وحالة البوابة، و**لا يستخدم `--replace` إطلاقاً**.
- يفحص `http://127.0.0.1:18026/health` و`http://127.0.0.1:18027/health` و`http://127.0.0.1:18029/health` و`http://127.0.0.1:18030/health/liveliness` و`http://127.0.0.1:18030/v1/models` لمدة تصل إلى 45 ثانية، ويطلب استجابة HTTP `200` من جميعها.
- عند الانتهاء (حتى عند الفشل) يقتل **أشجار العمليات الفرعية التي أنشأها فقط** عبر `taskkill /F /T /PID` على Windows، ولا يلمس منافذ الإنتاج الحية `8026/8027/8029/8030` نهائياً.
- يطبع ملخص JSON بصيغة `{"all_passed": true, "checks": {...}}` (مع أطراف سجلات stdout/stderr لأي خدمة فشلت) ويخرج بالكود `0` عند النجاح الكامل أو `1` عند أي فشل.

---

## English

### 1) What Is Bundled

- `shared_bridge_core/`: Shared Python library used by the Shelby and Doko bridges. Provides the FastAPI/OpenAI-compatible server, SSE streaming, hot-reload configuration management, and retry/resilience helpers. It has no separate `requirements.txt`; its dependencies (`fastapi`, `uvicorn`, `requests`, etc.) are installed via the bridge modules that import it.
- `port-8026-shelby/`: Shelby bridge (default `127.0.0.1:8026`, exposed model `gpt-5-3-high`). Launchers: `start.py`, `start.bat`; bridge & provider: `shelby_bridge.py`, `shelby_chat.py`.
- `port-8027-doko/`: Doko bridge (default `127.0.0.1:8027`) for chat, image generation, and visual judging via `doko_bridge.py`, `doko_chat.py`, `start.py`, and `start.bat`.
- `port-8029-proxy-gateway/`: ProxyWhirl proxy gateway (default `127.0.0.1:8029`) handling proxy pools, health checks, and circuit breakers via `proxywhirl_gateway.py`, `start.py`, and `start.bat`.
- `port-8030-astra-proxy/`: Astra LiteLLM proxy (default `127.0.0.1:8030`) with custom handlers (`custom_handler.py`) and `config.yaml`, launched by `start.py` or `start.bat`.
- `story-scripts/`: Illustrated story pipeline (scripts, JSON schemas, templates, and `pytest` suite under `story-scripts/tests/`). Runs independently as Python tooling and tests.

### 2) Install Dependencies & Run Each Standalone HTTP Bridge Directly

Use Python 3.12 (a virtual environment is recommended):

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate

py -3.12 -m pip install -r port-8026-shelby/requirements.txt
py -3.12 -m pip install -r port-8027-doko/requirements.txt
py -3.12 -m pip install -r port-8029-proxy-gateway/requirements.txt
py -3.12 -m pip install -r port-8030-astra-proxy/requirements.txt
py -3.12 -m pip install -r story-scripts/requirements.txt
```

Run any service directly from the repository root (or inside its own directory). Every bridge is an independent HTTP server with **ZERO dependency on OpenCode**:

1. **Shelby (default port 8026):**
   - Python: `py -3.12 port-8026-shelby/start.py`
   - Windows batch: `port-8026-shelby\start.bat`
   - Custom bind: `py -3.12 port-8026-shelby/start.py --host 127.0.0.1 --port 8026`
   - Config file: `port-8026-shelby/shelby_config.json` (override path with `SHELBY_CONFIG_FILE`).

2. **Doko (default port 8027):**
   - Python: `py -3.12 port-8027-doko/start.py`
   - Windows batch: `port-8027-doko\start.bat`
   - Custom bind: `py -3.12 port-8027-doko/start.py --host 127.0.0.1 --port 8027`
   - Config file: `port-8027-doko/doko_config.json` (override path with `DOKO_CONFIG_FILE`).

3. **ProxyWhirl Gateway (default port 8029):**
   - Python: `py -3.12 port-8029-proxy-gateway/start.py`
   - Windows batch: `port-8029-proxy-gateway\start.bat`
   - Custom bind: `py -3.12 port-8029-proxy-gateway/start.py --host 127.0.0.1 --port 8029`
   - State/PID/cache directory defaults to `port-8029-proxy-gateway/state/` and can be relocated with `PROXYWHIRL_STATE_DIR`.

4. **Astra LiteLLM Proxy (default port 8030):**
   - Python: `py -3.12 port-8030-astra-proxy/start.py`
   - Windows batch: `port-8030-astra-proxy\start.bat`
   - Custom bind: `py -3.12 port-8030-astra-proxy/start.py --host 127.0.0.1 --port 8030` (or set `ASTRA_PORT`).
   - Points to the gateway at `http://127.0.0.1:8029` by default; override with `PROXY_GATEWAY_URL` (e.g. `http://127.0.0.1:18029`).

Notes:
- Only pass `--replace` when you deliberately want to terminate and replace an existing process on that same port.
- Key HTTP health/discovery endpoints: `/health` on `8026`, `8027`, and `8029`; `/health/liveliness` and `/v1/models` on `8030` (pass `Authorization: Bearer litellm-8030-guest` when calling `/v1/models`).

### 3) Configuring Shelby Credentials on Another PC (Never Commit Secrets)

Secrets are strictly local-only. `.gitignore` already excludes `shelby_secrets.local.json`, `shelby_config.json`, `doko_config.json`, and `.env` files.

1. **Option A — Local secrets file (recommended on Windows):**
   - Copy the example template:
     ```powershell
     Copy-Item port-8026-shelby\shelby_secrets.example.json port-8026-shelby\shelby_secrets.local.json
     ```
   - Edit `port-8026-shelby/shelby_secrets.local.json` and fill in:
     - `play_integrity_token`: your Play Integrity token.
     - `cookies`: your session cookies string.
   - `shelby_chat.py` automatically loads this file and injects non-empty values into its environment when the corresponding env vars are unset.

2. **Option B — Environment variables (take precedence over the file):**
   ```powershell
   $env:SHELBY_PLAY_INTEGRITY_TOKEN = "<your_play_integrity_token>"
   $env:SHELBY_COOKIES = "<your_cookies_string>"
   py -3.12 port-8026-shelby/start.py
   ```

3. **Optional local bridge config (`shelby_config.json`):**
   - Copy `port-8026-shelby/shelby_config.example.json` to `port-8026-shelby/shelby_config.json` to adjust port/proxy settings locally. It is also gitignored.

**Never paste real tokens/cookies into `*.example.json` and never commit `shelby_secrets.local.json`.** Verify with `git status --ignored` that your secrets file shows up as ignored (`!!`).

### 4) Running Unit Tests Per Module

- **Shelby:** `py -3.12 -m pytest port-8026-shelby -v`
- **Doko:** `py -3.12 -m pytest port-8027-doko -v`
- **ProxyWhirl Gateway:** `py -3.12 -m pytest port-8029-proxy-gateway/tests -v`
- **Astra Proxy:** `py -3.12 -m pytest port-8030-astra-proxy/tests -v` (`live_acceptance_8030.py` is a manual live script, not auto-collected).
- **Story Scripts:**
  - Run `cd story-scripts` then `py -3.12 -m pytest tests -v`.
  - **Core tests** run directly with only the uncommented dependencies in `story-scripts/requirements.txt` (`pytest`, `pillow`, `jsonschema`).
  - **PDF / QR / Playwright tests** (for `t03a` / `t30` / `t31` / `t32` / `t41`, listed in the commented optional section of `story-scripts/requirements.txt`) need the optional packages installed first:
    - `py -3.12 -m pip install "pymupdf>=1.24.0" "qrcode>=7.4.2" "playwright>=1.42.0"`
    - `py -3.12 -m playwright install chromium` (for browser-based rendering tests)
  - To run only the core suite without optional dependencies:
    ```bash
    py -3.12 -m pytest story-scripts/tests -v ^
      --ignore=story-scripts/tests/test_t03a_playwright.py ^
      --ignore=story-scripts/tests/test_t30_compose_pdf.py ^
      --ignore=story-scripts/tests/test_t31_bilingual.py ^
      --ignore=story-scripts/tests/test_t32_back_cover_qr.py ^
      --ignore=story-scripts/tests/test_t41_production_metrics.py
    ```
    (In PowerShell use a single line or backtick `` ` `` instead of `^`.)

### 5) Isolated Smoke Test (`smoke_test_all.py`)

```bash
py -3.12 smoke_test_all.py
```

- Launches all 4 standalone servers on isolated ports `18026`, `18027`, `18029`, and `18030` with `tempfile.TemporaryDirectory()` holding `shelby_cfg.json`, `doko_cfg.json`, and `gw_state/`. It **never passes `--replace`** and **never touches production ports `8026/8027/8029/8030`**.
- Polls for up to 45 seconds (tolerating transient connection errors) and requires HTTP `200` from all 5 endpoints:
  - `http://127.0.0.1:18026/health`
  - `http://127.0.0.1:18027/health`
  - `http://127.0.0.1:18029/health`
  - `http://127.0.0.1:18030/health/liveliness`
  - `http://127.0.0.1:18030/v1/models` (with `Authorization: Bearer litellm-8030-guest`)
- In `finally:`, kills **only the spawned child process trees** (`taskkill /F /T /PID <pid>` on Windows; `terminate()`/`kill()` elsewhere).
- Prints `{"all_passed": true, "checks": {...}}` (including stdout/stderr tails for any failing server) and exits `0` on full pass or `1` otherwise.
