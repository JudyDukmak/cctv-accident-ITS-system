# Local services

This project uses three local services on Windows: PostgreSQL in Docker, the event API, and Ollama. Run the
commands from the repository root (`cctv-accident-ITS-system\`) in PowerShell unless a step says otherwise.

| Service | What it is | Port | Needed for |
|---|---|---|---|
| PostgreSQL + pgvector | Docker container `accident-events-postgres` (image `pgvector/pgvector:pg16`) | 5432 | events tables, `procedure_chunks` |
| Event API | FastAPI app `src.event_service.api:app` (uvicorn), venv `.venv-event-service` | 8000 | `/health`, `/events`, `/procedures/search` |
| Ollama | local LLM server (`qwen3:4b` for the assistant) | 11434 | the incident-report assistant only |

The order is: Docker/PostgreSQL first, then the API. Ollama is independent, and only the assistant needs it.
The connection string is `DATABASE_URL` in `.env`. Never commit `.env`.

---

## 1. Docker Desktop and PostgreSQL

**Start:**

```powershell
# 1. Docker Desktop (skip if it is already running)
Start-Process "C:\Program Files\Docker\Docker\Docker Desktop.exe"
docker info            # repeat until it answers without an error (about 30-60 s)

# 2. The database container (it has no restart policy, so it must be started by hand after every reboot)
docker start accident-events-postgres
docker exec accident-events-postgres pg_isready -U accident_app
```

**Check:**

```powershell
docker ps --filter name=accident-events-postgres --format "{{.Names}} {{.Status}} {{.Ports}}"
docker exec accident-events-postgres pg_isready -U accident_app   # "accepting connections"
```

**Stop:**

```powershell
docker stop accident-events-postgres      # the data stays in the container
```

Do **not** run `docker rm` on this container. It holds the events and the procedure library.

---

## 2. Event API (FastAPI, port 8000)

- Venv: `.venv-event-service`
- Working directory: the repository root. The module path `src.event_service.api` is relative to it.
- PostgreSQL must already be running.

**Start** (in its own terminal; it stays in the foreground):

```powershell
.venv-event-service\Scripts\python.exe -m uvicorn src.event_service.api:app --port 8000
```

The first `/procedures/search` call loads the embedder and reranker, which takes about 15–20 s. Later calls take
about 3.5 s, mostly in the CPU reranker.

**Check:**

```powershell
curl.exe -s http://localhost:8000/health        # {"api":"ok","database":"ok","events":401}
curl.exe -s "http://localhost:8000/procedures/search?q=secondary+crash&k=3"
```

The interactive API docs are at http://localhost:8000/docs.

**Stop:**
- In the terminal that runs it: `Ctrl+C`.
- If it runs in the background:

```powershell
# find the process listening on 8000, then stop it
Get-NetTCPConnection -LocalPort 8000 -State Listen | Select-Object OwningProcess
Stop-Process -Id <OwningProcess> -Confirm:$false
```

**Before measuring latency, restart the API (stop, then start) and send 2 warm-up queries.** A long-running API
process was the cause of the slow searches (14.3 s instead of about 3.4 s); see
`corpus/WEEK12_CORPUS_V02_REPORT.md` section 11.6.

---

## 3. Ollama (port 11434)

- Installed at `%LOCALAPPDATA%\Programs\Ollama\`. No project venv is needed.
- The assistant connects to it through `langchain_ollama` from `.venv-event-service`.

**Start** (either one):

```powershell
& "$env:LOCALAPPDATA\Programs\Ollama\ollama app.exe"     # tray app; starts the server
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" serve   # server only, in the foreground
```

**Check:**

```powershell
curl.exe -s http://localhost:11434/api/tags      # installed models (qwen3:4b should be listed)
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" ps   # models loaded in memory right now
```

**Stop:**

```powershell
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" stop qwen3:4b   # unload the model only (frees GPU memory)
Stop-Process -Name "ollama app","ollama" -Confirm:$false        # stop the server (and the tray app)
```

To stop it from the tray instead, right-click the Ollama icon and choose **Quit Ollama**.

---

## Quick status of everything

```powershell
docker ps --filter name=accident-events-postgres --format "{{.Names}} {{.Status}}"
curl.exe -s -m 3 http://localhost:8000/health
curl.exe -s -m 3 http://localhost:11434/api/tags
```
