# Проверка энергосберегающих рекомендаций LLM

Стенд моделирует синтетический бак горячей воды. Он проверяет, выдерживает ли предложенное моделью расписание ограничения по температуре и мощности и сколько электроэнергии при этом расходуется.

## Открыть стенд в браузере

Установите Docker с Compose и выполните из корня репозитория.

```bash
docker compose up -d --build --wait
```

Откройте [127.0.0.1:8000](http://127.0.0.1:8000). Выберите «Базовые стратегии» или «С имитацией ответов», затем нажмите «Начать расчёт». Можно посмотреть графики температуры и расхода энергии и скачать результаты в CSV. Для обоих режимов ключ API не нужен.

Если порт занят, запустите `STAND_PORT=8001 docker compose up -d --build --wait` и откройте [127.0.0.1:8001](http://127.0.0.1:8001). Команда `docker compose down` остановит стенд и сохранит историю веб-прогонов.

## Повторить эксперименты из статьи

Генерация ответов настоящих моделей запускается из терминала. Установите Python 3.11+ и `uv`, затем выполните из корня репозитория.

```bash
uv sync --locked --group reports
```

Обе серии используют [12 проверочных сценариев](data/synthetic/nominal-v1.json) и три повтора на сценарий и режим. TH — опорный термостат (ОТ в статье), RULE — детерминированное правило (ДП). Они рассчитываются автоматически в каждом прогоне. Команды создают новые ответы. Результаты могут различаться между запусками, особенно если провайдер обновил модель.

### Настроить модель и ключ

Для облачных запусков из статьи нужен ключ [VseGPT](https://vsegpt.ru/) и системный `curl`. Создайте в корне репозитория файл `.env` со строкой ниже и подставьте свой ключ.

```dotenv
API_KEY=ваш_ключ
```

В TOML поле `api_key_env = "API_KEY"` задаёт имя переменной, а `uv run --env-file .env` передаёт её приложению. Облачные запросы платные. Чтобы сначала проверить подключение на одном отладочном сценарии, выполните:

```bash
uv run --locked --env-file .env energy-llm-lab run-llm \
  --llm-config configs/llm-vsegpt-gpt-5.4-mini-test.toml \
  --split dev --scenario-id nominal-v1-two-peaks-dev-01 \
  --method L0 --response-retries 0
```

Для другого OpenAI-совместимого сервиса скопируйте [один из профилей](configs/llm-vsegpt-gpt-5.4-mini-test.toml) и укажите в копии `base_url` (HTTPS-адрес API, обычно с окончанием `/v1`), `model_id` и `api_key_env`. Используйте имя переменной из вашего `.env`. Подберите лимит токенов и формат ответа. Если провайдер не поддерживает принудительный JSON-режим, уберите поле `response_format`. Для встроенного HTTP-клиента задайте `transport = "httpx"`. Передайте путь к копии через `--llm-config`.

### Основная серия L0, L1, L1R и L2

L0 получает описание задачи, L1 — ещё уравнение и ограничения. L1R и L2 допускают до двух исправлений, причём L2 получает результаты пробной симуляции.

Для Qwen запустите `llama-server` из llama.cpp b12604 с [весами Qwen2.5‑1.5B‑Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9). Ревизия и SHA-256 весов сохранены в [профиле Qwen](configs/llm-qwen2.5-1.5b-test.toml). В отдельном терминале укажите путь к скачанному GGUF.

```bash
llama-server --model /путь/к/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --alias qwen2.5-1.5b-instruct-q4_k_m --host 127.0.0.1 --port 8081 \
  --ctx-size 65536 --parallel 8 --threads 4 --n-gpu-layers 0
```

Запустите сравнение на Qwen, DeepSeek V4 Flash 0731 и GPT‑5.4 Mini. Можно выполнить только команду для нужной модели. Каждая команда сохраняет путь к каталогу запуска в переменной и выводит его. В основной серии повторные запросы из-за формата ответа отключены.

```bash
qwen_run=$(uv run --locked energy-llm-lab run-llm --split test \
  --llm-config configs/llm-qwen2.5-1.5b-test.toml --response-retries 0) &&
  printf '%s\n' "$qwen_run"

deepseek_run=$(uv run --locked --env-file .env energy-llm-lab run-llm --split test \
  --llm-config configs/llm-vsegpt-deepseek-v4-flash-0731-retry.toml --response-retries 0) &&
  printf '%s\n' "$deepseek_run"

gpt_run=$(uv run --locked --env-file .env energy-llm-lab run-llm --split test \
  --llm-config configs/llm-vsegpt-gpt-5.4-mini-test.toml --response-retries 0) &&
  printf '%s\n' "$gpt_run"
```

### Серия L2 и L3

В L3 модель дополнительно видит расписания TH и RULE и результаты их расчёта. Для DeepSeek и GPT‑5.4 Mini используйте те же профили, сменив режимы и лимит повторных запросов при ошибке формата.

```bash
deepseek_l23=$(uv run --locked --env-file .env energy-llm-lab run-llm --split test \
  --llm-config configs/llm-vsegpt-deepseek-v4-flash-0731-retry.toml \
  --method L2 --method L3 --response-retries 5) &&
  printf '%s\n' "$deepseek_l23"

gpt_l23=$(uv run --locked --env-file .env energy-llm-lab run-llm --split test \
  --llm-config configs/llm-vsegpt-gpt-5.4-mini-test.toml \
  --method L2 --method L3 --response-retries 5) &&
  printf '%s\n' "$gpt_l23"
```

Для GPT‑6 Luna и Claude Haiku 5.5 используйте скрипт расширения серии на Linux или macOS. В [TOML серии](configs/vsegpt-expansion.toml) также перечислены диагностическая Gemini и резервная GLM. Для повторения только сравнительной таблицы по двум дополнительным моделям оставьте в копии TOML блоки GPT‑6 Luna и Claude Haiku 5.5 и передайте её обеим командам через `--study путь/к/копии.toml`. Сначала выполните предварительный расчёт. Бюджет в TOML проверяется по оценке расходов перед запуском очередной модели.

```bash
uv run --locked python scripts/run_vsegpt_expansion.py --dry-run
uv run --locked --env-file .env python scripts/run_vsegpt_expansion.py
```

Вторая команда отправляет платные запросы и записывает запуски и отчёт в `results/vsegpt-expansion/`. Если нужно добавить туда результаты DeepSeek и GPT‑5.4 Mini, внесите пути из переменных `deepseek_l23` и `gpt_l23` в список `reference_runs` в копии TOML перед запуском серии.

### Получить таблицы и графики

Для одного запуска передайте один каталог, для сравнения моделей — несколько каталогов одной серии. Например, после всех трёх запусков основной серии выполните:

```bash
uv run --offline --locked --group reports energy-llm-lab report --plots \
  --output results/article-main-report "$qwen_run" "$deepseek_run" "$gpt_run"
```

В отчёте `nominal_summary.csv` содержит результаты в исходных условиях, `robustness_summary.csv` — проверку при 16 сочетаниях возмущений, `paired_comparisons.csv` — парные сравнения. Графики сохраняются в PNG и SVG. Для пересчёта отдельного прогона из сохранённых расписаний выполните `uv run --offline --locked energy-llm-lab evaluate "$qwen_run"`. Обе команды работают без запросов к моделям.

---

Код распространяется по [лицензии MIT](LICENSE). Шрифт JetBrains Mono — по [SIL Open Font License](src/energy_llm_lab/web_assets/JetBrainsMono-OFL.txt).
