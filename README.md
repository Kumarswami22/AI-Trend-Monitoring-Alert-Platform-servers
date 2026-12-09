# AI Trend Monitor

A multi-agent pipeline that gathers the past week's AI trends (news, GitHub repos,
papers, benchmarks and startups), has an open-source LLM summarise them, and emails a
polished HTML newsletter ("AI Weekly") to subscribers stored in a database.

- **Grounded:** the LLM writes only prose. Every title, link and number comes from the
  collected data, and a quality check rejects invented numbers, links or rank changes.
- **Resilient:** a failing source never breaks a run. If the LLM is down, the email falls
  back to source excerpts.
- **Idempotent:** each delivery is recorded as it happens, so a crashed run resumes and
  never emails anyone twice.

## How it works

```mermaid
flowchart LR
    A[load_context] -->|generate| N[collect_news] & G[collect_github] & P[collect_papers] & B[collect_benchmarks] & S[collect_startups]
    A -->|resume| SEND
    A -->|already sent| X([end])
    N & G & P & B & S --> R[dedupe_and_rank]
    R --> SUM[summarizer] --> ED[editor] --> REN[render_email] --> QC{quality_check}
    QC -->|flagged items, max 2 retries| SUM
    QC -->|still failing| FB[apply_fallback] --> REN
    QC -->|fatal| FAIL([fail_run])
    QC -->|pass| FIN[finalize_content]
    FIN -->|--dry-run| PREV([out/preview.html])
    FIN --> SEND[send_emails] --> DONE([end])
```

| Stage | What it does |
| --- | --- |
| `load_context` | Picks the time window and run key, and resumes or skips a run that already exists. |
| collectors (×5, in parallel) | RSS feeds, Hacker News, Hugging Face (papers and trending models), arXiv, the GitHub search API and trending page, TechCrunch, Product Hunt. Each one is rate-limited and retried. |
| `dedupe_and_rank` | De-duplicates across sections by canonical URL, then near-duplicates by title (embeddings or Jaccard). Scores each item as popularity × 0.55 + recency × 0.30 + relevance × 0.15 and keeps the top 3 per section. |
| `summarizer` | One structured-output (JSON-schema) LLM call per section, giving a `summary` and a `why_it_matters` for each item. |
| `editor` | Writes the intro and the "Top 3 this week", one pick from each of three different sections. The first pick becomes the subject line. |
| `quality_check` | Checks that every link comes from the data, that numbers in the prose exist in the source, that "why it matters" isn't generic filler, and that no rank change is invented. Flagged items are re-summarised with feedback. |
| `send_emails` | Personalised greeting, signed unsubscribe link, one row per recipient in `email_deliveries`. |

## Modes

| | `APP_MODE=testing` (default) | `APP_MODE=production` |
| --- | --- | --- |
| Recipients | `TEST_RECIPIENTS` / `RECEIVER_EMAIL` only | All active users |
| Window | Always the last 7 days | From the last sent issue (first run: 7 days, cap 14) |
| Run key | `test-YYYYMMDDHHMM` (a new issue every run) | ISO week, e.g. `2026-W50` (one issue per week) |
| Subject | `[TEST] AI Weekly: …` plus a banner | `AI Weekly: <top headline> \| Week of <date>` |
| Schedule | Every 30 minutes | Sundays 09:00 UTC |

Test runs never move the production window.

## Quick start (local)

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"                           # add ,embeddings for semantic de-dup
cp .env.example .env                              # set SMTP + TEST_RECIPIENTS

ollama pull qwen2.5:3b                            # needs Ollama >= 0.5 (JSON-schema output)
ai-trend-monitor init-db
ai-trend-monitor run --dry-run                    # writes out/preview.html, sends nothing
ai-trend-monitor run                              # sends (testing mode: to TEST_RECIPIENTS)
```

### CLI

```bash
ai-trend-monitor add-user --email ravi@example.com --name "Ravi Kumar"
ai-trend-monitor list-users [--active-only]
ai-trend-monitor deactivate-user --email ravi@example.com
ai-trend-monitor runs                             # recent newsletter runs
ai-trend-monitor collect --only github --days 7   # collectors only, writes JSON
ai-trend-monitor schedule --run-now               # local scheduler (APScheduler)
ai-trend-monitor seed                             # two demo users
```

## Scheduling

**GitHub Actions** (`.github/workflows/newsletter.yml`): runs on cron and can also be
started manually (*Run workflow*, with `dry_run` / `mode` inputs). Each run installs Ollama,
pulls the model (cached between runs), runs the pipeline, and uploads the preview as an
artifact.

| Repository secret | Purpose |
| --- | --- |
| `SENDER_EMAIL`, `SENDER_APP_PASSWORD` | SMTP login and From address (Gmail: an App Password) |
| `RECEIVER_EMAIL` or `TEST_RECIPIENTS` | Who receives test issues |
| `UNSUBSCRIBE_SECRET` | HMAC key for unsubscribe links (recommended) |
| `DATABASE_URL` | Persistent Postgres for production (optional; SQLite is cached between runs otherwise) |

Repository variables: `APP_MODE` (`testing` or `production`) and `OLLAMA_MODEL`
(default `qwen2.5:3b`, which takes about 5–8 minutes on a hosted runner).

**Going to production:** change the workflow cron to `0 9 * * 0`, set the variable
`APP_MODE=production`, add subscribers with `add-user`, and use a persistent
`DATABASE_URL`, because the Actions cache can be evicted.

**Windows, in the background:** `powershell -ExecutionPolicy Bypass -File
scripts\windows\install_task.ps1` registers an "AI Trend Monitor" scheduled task. It starts
the scheduler at logon (no console window), sends one issue straight away, and logs to
`data\scheduler.log`. Remove it with `-Uninstall`. The PC must be on and awake.

**Local fallback:** `python -m app.scheduler` (or `docker compose up -d`) runs on
`TEST_SCHEDULE_CRON` or `SCHEDULE_CRON` with no overlapping runs and with missed runs
coalesced.

## Docker

```bash
docker compose up -d --build                      # Ollama + model pull + scheduler
docker compose run --rm app python -m app.main --dry-run
docker compose --profile postgres up -d           # optional Postgres
```

## Development

```bash
pytest                       # ~200 tests, no network (respx + fake LLM / sender)
ruff check . && ruff format --check .
mypy app tests               # strict
pre-commit install
```

Project layout:

```
app/
  collectors/   one Collector per section; HttpClient with retries + per-host rate limits
  agents/       LangGraph state, nodes, ranking, prompts/, anti-hallucination guards
  llm/          LLMClient interface + Ollama implementation (swappable)
  email/        Jinja2 templates, SMTP / Resend / SendGrid senders, unsubscribe tokens
  db/           SQLAlchemy models, repositories, Alembic migrations
  main.py       one pipeline run      scheduler.py  local cron      cli.py  admin CLI
```

### Swapping the LLM

Implement `app.llm.base.LLMClient.generate(system=, prompt=, schema=, temperature=)` so it
returns a validated Pydantic object, then register it in `app/llm/__init__.py:build_llm`.
