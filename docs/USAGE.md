# nabu — Usage Manual

Full command reference. For what nabu is and why, see the
[README](../README.md).

`nabu` is the binary. Every command accepts a global `--home PATH`
(default `~/.nabu`; override also via `NABU_HOME`).

## Storage

Default home:

```shell
~/.nabu
```

Override per command:

```shell
nabu --home PATH <command>
```

Raw session files are canonical:

```text
raw/{tool}/{tool}_{sanitized_session_id}.jsonl
```

A raw stream sealed by `nabu reclaim --seal-raw` keeps the same name as its
identity, and stores its bytes in three files next to it:

```text
raw/{tool}/{base}.raw.json          manifest: generation N and the sealed length
raw/{tool}/{base}.gN.jsonl.zst      bytes [0, sealed length): zstd seekable format
raw/{tool}/{base}.gN.tail.jsonl     the bytes after them, plain JSONL; appends go here
```

Raw offsets stay offsets into the uncompressed stream. `zstd -dc
{base}.gN.jsonl.zst` followed by the tail file gives the original JSONL;
`nabu export` reads it for you. `nabu raw unseal` writes a plain
`{base}.jsonl` back.

The SQLite index is derived and can be rebuilt from raw files.
`index/`, `spool/`, and `models/` are derived/cache state. `raw/` plus
`blobs/sha256/` are the canonical full-fidelity history store.

## Commands

Every command accepts the global `--home PATH` (default `~/.nabu`, also
settable via `NABU_HOME`). It is omitted from each flag table below.

`--since` / `--before` accept a relative duration (`Nd`, `Nh`, `Nm`, `Ns` — for
example `7d`, `24h`), a `YYYY-MM-DD` date (interpreted as UTC midnight), or an
RFC3339 timestamp.

The `<TOOL>` argument and `--tool` option are `codex`, `claude`, `opencode`, or `pi`.
Where an enum also accepts `all` it is noted in the relevant table.

### `nabu init` — create the storage layout

Initialize the store directory tree under the home path. Idempotent; safe to
re-run.

```shell
nabu init [--home PATH]
```

No flags beyond `--home`.

```shell
nabu init
nabu --home /tmp/nabu-test init
```

### `nabu wizard` — guided first-run and management front end

```shell
nabu wizard [--home PATH]
```

No flags beyond `--home`.

```shell
nabu wizard
```

`wizard` is an interactive front end over the explicit commands below; it adds
no capability of its own. It detects which agents you have, previews each change,
asks before every mutation, and routes every config write through the same
`install`/`mcp install`/`backfill` functions (diff preview → consent →
timestamped backup). The explicit commands remain fully supported — the wizard
just sequences them.

First run, on full consent, reaches the same end state as:

```shell
nabu init
nabu install all
nabu backfill --tool all
nabu index --once          # imported events are not searchable until indexed
nabu mcp install all
```

After importing history the wizard builds the lexical index automatically, so
search works immediately. Semantic embedding stays opt-in (it is the slow path);
run a later `nabu index --once` to embed once the model is installed.

Properties:

- **Consent-gated.** Nothing is created, installed, or changed without an
  explicit confirm at that step. Declining a step leaves it unchanged and
  continues.
- **Idempotent.** Re-running on a configured machine reports current state and
  offers repair/uninstall via *Manage integrations* — it never duplicates an
  install. User settings in `config.toml` are preserved.
- **TTY-only.** In a pipe, hook, or CI context the wizard refuses with a
  non-zero exit and prints the explicit commands above; it never prompt-blocks
  automation.
- **Redaction stays opt-in.** *Settings* is a read-only inspector that reports
  effective settings and how to change each; it never enables redaction.
- **One screen at a time.** The wizard redraws a single frame per screen — a
  constant header (brand, live capture status, store path) above the menu or the
  current action — rather than accumulating a scrollback log. Each menu choice
  opens its own screen and returns to the same menu on `↵`.

*Get started* runs four consented steps — *Storage*, *Capture* (per-tool hooks),
*Backfill*, *Connect* (MCP) — and closes with a summary of what is configured and
the next command to run. Each step states the file it will change and routes the
write through the install/backfill/MCP functions; the full diff stays one explicit
command away (`nabu install <tool> --dry-run`).

Top menu: *Get started*, *Manage integrations*, *Backfill history*, *Settings*,
*Health check*, *Connect agents (MCP)*, *Quit* — each maps to the corresponding
explicit command.

### `nabu ingest` — write events into the store

Two subcommands: `hook` (read one event payload from stdin) and `file` (read a
file of native records). This is the low-level path that capture adapters and
backfill use internally; you rarely call it by hand.

#### `nabu ingest hook` — ingest one live hook payload from stdin

```shell
nabu ingest hook --tool codex|claude|opencode
```

| Flag | Description | Default |
| --- | --- | --- |
| `--tool <TOOL>` | Source tool: `codex`, `claude`, `opencode`, or `pi`. Required. | — |

```shell
echo "$HOOK_JSON" | nabu ingest hook --tool claude
```

Successful hook ingestion writes no output. Hook stdout is reserved for agent
control and context messages. Capture errors are written to stderr.

#### `nabu ingest file` — ingest a file of native records

```shell
nabu ingest file --tool codex|claude|opencode --source <SOURCE> --path PATH
```

| Flag | Description | Default |
| --- | --- | --- |
| `--tool <TOOL>` | Source tool: `codex`, `claude`, `opencode`, or `pi`. Required. | — |
| `--source <SOURCE>` | Record format: `backfill`, `exec_json`, `app_server`, `event_stream`, `transcript_tail`. Required. | — |
| `--path <PATH>` | File to read. Required. | — |

Codex exact streaming ingestion:

```shell
codex exec --json "..." > codex-run.jsonl
nabu ingest file --tool codex --source exec_json --path codex-run.jsonl
nabu ingest file --tool codex --source app_server --path app-server-notifications.jsonl
```

`exec_json` and `app_server` preserve native stream records as raw payloads. `item/agentMessage/delta` records are stored as `assistant.delta` in source order; `turn.completed` usage objects remain available in raw export and search.

#### `nabu ingest codex-rollout` — import new lines of one Codex rollout

```shell
nabu ingest codex-rollout --path ROLLOUT_PATH --thread-id THREAD_ID
```

| Flag | Description | Default |
| --- | --- | --- |
| `--path <PATH>` | Absolute path of `rollout-<timestamp>-<thread id>.jsonl`. Required. | — |
| `--thread-id <ID>` | Thread id the file name must carry. Required. | — |

Codex `Stop` and `SubagentStop` hooks run this command in a detached process. It reads only the lines that no earlier pass or `backfill` read, appends them, and indexes them. Run it by hand to repair one session. A path whose file name does not carry the thread id is refused with a non-zero exit.

### `nabu index` — build the derived index from raw files

```shell
nabu index --once [--no-embed] [--json-progress]
nabu index --watch [--no-embed] [--json-progress]
```

| Flag | Description | Default |
| --- | --- | --- |
| `--once` | Run a single index pass over changed raw files, then exit. | — |
| `--watch` | Watch raw files and index continuously. | — |
| `--no-embed` | Build lexical FTS/index state only; write no vector embeddings. | off |
| `--json-progress` | Emit newline-delimited JSON progress events on stderr instead of human text. | off |

```shell
nabu index --once
nabu index --once --no-embed
nabu index --watch --json-progress
```

Indexing records derived checkpoints for canonical raw JSONL files. A repeated
`index --once` skips unchanged raw files by source identity, size, and mtime.
A raw file that grew resumes after its last indexed line: the checkpoint
records where that line starts, its line number, and its hash, and the pass
reads only that line and the byte before it to confirm them. A checkpoint
without the line position (written before 0.1.20), or a line that no longer
matches, makes the pass read the lines from the top up to the checkpoint
offset instead. A file with another identity, a shorter file, or a line
boundary that moved is indexed again from the top. Every re-read stays
idempotent through `dedupe_key`. Explicit `index --once` also runs a memory-folder sync before
scanning raw files; `index --watch` ticks do not (use `nabu memory sync` or a
fresh `--once` to refresh captures).

Long-running index commands write progress to stderr. When semantic mode is built
and the local model is present, the embedding pass first emits an
`embed.index` / `embedding_plan` event with the unembedded-unit count and
one-time local CPU cost. It then emits `loading_model` and `embedding` phases,
including embedded/total units, units/sec, ETA, intra-op thread count, batch
size, and write chunk size. Add `--json-progress` for newline-delimited JSON
progress events suitable for agents and scripts.

Use `--no-embed` to build lexical FTS/index state only. In a semantic build this
still materializes derived vector units, but writes zero vector embeddings and
leaves semantic search unavailable until a later default index pass embeds the
pending units.

### `nabu backfill` — import native history the upstream agent still holds

```shell
nabu backfill --tool codex|claude|opencode|all [--since DATE_OR_DURATION] [--path PATH] [--dry-run] [--json-progress]
```

| Flag | Description | Default |
| --- | --- | --- |
| `--tool <TOOL>` | `codex`, `claude`, `opencode`, `pi`, or `all`. Required. | — |
| `--since <SINCE>` | Only import sessions at or after this duration/date/timestamp. | all |
| `--path <PATH>` | Read from this path instead of the native local roots. | native roots |
| `--dry-run` | Print per-session coverage; append no raw events and write no checkpoints. | off |
| `--json-progress` | Switch stderr progress to newline-delimited JSON. | off |

```shell
nabu backfill --tool all
nabu backfill --tool claude --since 30d
nabu backfill --tool codex --dry-run
```

Without `--path`, backfill scans native local roots: `$CODEX_HOME/sessions`, `$CODEX_HOME/archived_sessions`, `$CLAUDE_CONFIG_DIR/projects` or `~/.claude/projects`, `~/.local/share/opencode/`, and `$PI_AGENT_DIR/sessions` or `~/.pi/agent/sessions` (pi).

Pi session files (`~/.pi/agent/sessions/--<cwd>--/<timestamp>_<uuid>.jsonl`) are
imported with full tree fidelity: every entry of the file is kept in file
order, including abandoned branches, with `parentId`/entry `id` preserved on
each event payload and the full original entry under `payload.pi_entry`.
Messages expand into canonical events (user/assistant/toolResult,
toolCall blocks into `tool.call` events, `bashExecution` into a call/result
pair), compactions become a single `compaction.after` (the `retainedTail`
checkpoint is kept in the payload, not re-expanded), and metadata entries
(`model_change`, `thinking_level_change`, `session_info`, `label`,
`branch_summary`) map to `session.resumed`. Extension-private `custom`
entries are skipped; `custom_message` entries import as `user.message`.
Re-backfilling the same files appends nothing (content-addressed dedupe).

OpenCode server reconciliation is disabled unless `NABU_OPENCODE_URL` or `[opencode] server_url = "..."` in `config.toml` is set. When configured, backfill discovers local OpenCode session ids and fetches `GET /session/:id/message`. Fetched server messages are appended directly to canonical raw session files; nabu does not keep a second copy of the API response in spool storage.

If the configured OpenCode server is unreachable or returns a non-2xx response, nabu writes a warning to stderr, skips that session's server reconciliation, and continues. With no URL configured, no OpenCode network request is made.

Use `--dry-run` to print per-session `on_disk`, `captured`, `missing`, `partial`, and `would_import` coverage without appending raw events or writing checkpoint rows.

Backfill and backfill dry-run stream progress to stderr and reserve stdout for the final report, so agent callers can parse stdout without losing progress visibility. `--json-progress` switches stderr progress to newline-delimited JSON.

### `nabu search` — query indexed history

```shell
nabu search QUERY [OPTIONS]
```

| Flag | Description | Default |
| --- | --- | --- |
| `<QUERY>` | Search text. Required positional argument. | — |
| `--tool <TOOL>` | Restrict to `codex`, `claude`, `opencode`, or `pi`. | all |
| `--session <SESSION>` | Restrict to a session id. | all |
| `--cwd <CWD>` | Restrict to a working directory. | all |
| `--since <SINCE>` | Restrict to events at or after this duration/date/timestamp. | all |
| `--type <CANONICAL_TYPE>` | Restrict to a canonical event type. | all |
| `--file <FILE>` | Restrict to events mentioning a file path. | all |
| `--command <COMMAND>` | Restrict to events mentioning a command. | all |
| `--ref <REF>` | Restrict to events whose extracted provenance refs match, e.g. `--ref '#54'` (a PR reference) or `--ref <commit-sha-prefix>`. | all |
| `--mode <MODE>` | `auto`, `lexical`, or `hybrid`. | `auto` |
| `--corroborate` | Annotate hits with read-only local git existence checks. | off |
| `--expand-concepts` | OR-expand query terms with curated concept synonyms (`bug`~`error`/`failure`, `perf`~`latency`). | off |
| `--limit <LIMIT>` | Maximum hits to return. | `10` |
| `--offset <OFFSET>` | Skip this many hits (paging). | `0` |
| `--full` | Restore full event payloads (otherwise `payload` is `null`). | off |
| `--include-deltas` | Include `assistant.delta` events. | off |
| `--no-dedupe` | Do not collapse duplicate hits. | off |
| `--max-snippet-chars <N>` | Cap snippet length. | `240` |
| `--format <FORMAT>` | `human`, `json`, or `markdown`. | `human` |

```shell
nabu search "retry backoff"
nabu search "auth bug" --tool claude --since 7d --limit 20
nabu search "deploy script" --format json --full
```

Search is citation-first by default: JSON keeps the stable `payload` key but sets it to `null`. Use `--full` to restore payloads, `--offset` to page, and `show --around-line` or `get_event` to drill into a hit.

`--mode auto` is the default. In the default build, `auto` applies lexical BM25 because the semantic backend is not compiled. `--mode lexical` always uses BM25 and never loads a model. `--mode hybrid` requires a compatible semantic build, local model cache, and vector index; otherwise it fails with `SEMANTIC_UNAVAILABLE` instead of silently falling back.

Use `--corroborate` to annotate results with local git existence checks for mentioned commits, branches, and files. The check is read-only, never fetches, never calls a forge API, and never changes ranking or filtering. PR references such as `#123` or `/pull/123` are reported as `unresolved` with `reason=needs_network` because resolving them requires network access.

`--expand-concepts` widens lexical recall without the semantic backend. Each query term is OR-combined with a curated set of near-synonyms (for example `bug`~`error`/`failure`/`fault`/`defect`, `perf`~`performance`/`latency`/`throughput`), so a concept query retrieves documents that record the concept under a different word. Expansion is opt-in and additive: the original terms keep their place, BM25 still ranks literal-term hits above synonym-only ones, and the curated map relates only engineering-domain near-synonyms. It applies to the lexical match in both `lexical` and `hybrid` modes; the vector half of `hybrid` already handles concepts through the embedding. It is a recall aid, not a substitute for the embedding model — it has no notion of context and only relates words present in the curated map.

### `nabu embed` — manage the local semantic model

Three subcommands: `status`, `download`, `prune`.

#### `nabu embed status` — report model presence and footprint

```shell
nabu embed status
```

No flags beyond `--home`.

#### `nabu embed download` — fetch the embedding model

```shell
nabu embed download [--model MODEL] --yes [--json-progress]
```

| Flag | Description | Default |
| --- | --- | --- |
| `--model <MODEL>` | Model id to fetch. | `embeddinggemma-300m-q4` |
| `--yes` | Confirm after the disclosure. Required to proceed. | off |
| `--json-progress` | Emit newline-delimited JSON progress on stderr. | off |

#### `nabu embed prune` — delete the downloaded model

```shell
nabu embed prune --yes [--json-progress]
```

| Flag | Description | Default |
| --- | --- | --- |
| `--yes` | Confirm deletion. Required to proceed. | off |
| `--json-progress` | Emit newline-delimited JSON progress on stderr. | off |

```shell
nabu embed status
nabu embed download --yes
nabu embed prune --yes
```

The model is never downloaded by search, index, capture, doctor, export, or MCP reads. Acquisition is explicit and stores model files under `models/`. Before fetching, `embed download` prints the model id, source repository, Gemma Terms summary, and measured current local footprint; `--yes` is required after that disclosure. The M5 model is Google EmbeddingGemma 300M Q4 via fastembed/ONNX, truncated to 256 dimensions; note the model license separately from crate licenses and expect roughly a few hundred MB of local model cache. Index-time embedding configures ONNX Runtime intra-op threads from the detected physical core count, capped by available parallelism; set `NABU_SEMANTIC_INTRA_THREADS=N` only when you need to cap or benchmark CPU use.

Semantic indexing stores compact derived vector-unit text rows keyed by content
hash so embedding can resume without rehydrating each unit from raw JSONL. These
rows live inside the derived SQLite index, are safe to delete, and are rebuilt
from canonical raw files.

### `nabu show` — print a normalized session view

```shell
nabu show TOOL SESSION_ID [OPTIONS]
```

| Flag | Description | Default |
| --- | --- | --- |
| `<TOOL>` | `codex`, `claude`, `opencode`, or `pi`. Required positional. | — |
| `<SESSION_ID>` | Session id. Required positional. | — |
| `--limit-events <N>` | Maximum events to print. | `100` |
| `--after-raw-line <N>` | Start after this raw line number. | start |
| `--around-line <N>` | Center the window on this raw line. | — |
| `--before <N>` | Lines of context before `--around-line`. | `5` |
| `--after <N>` | Lines of context after `--around-line`. | `5` |
| `--type <CANONICAL_TYPE>` | Restrict to a canonical event type. | all |
| `--include-deltas` | Include `assistant.delta` events. | off |
| `--corroborate` | Annotate with read-only local git existence checks. | off |
| `--format <FORMAT>` | `human`, `json`, or `markdown`. | `human` |

```shell
nabu show claude 019a4b44-cc3b-7c51-8944-a7d7ebb9e6fe
nabu show codex SESSION_ID --around-line 420 --before 10 --after 10
```

Session views hide `assistant.delta` by default. Use `--include-deltas` for the full normalized stream; `export` always preserves full raw fidelity.

### `nabu memory` — capture and read the tools' own memory folders

Three subcommands: `list`, `show`, `sync`.

Each tool keeps long-term memory files in its own folders: claude
`projects/<id>/memory/` (per project), codex `memories/` (global). opencode has
no native memory folder. `nabu memory sync` captures those files into the raw
store as `memory.file` events; `nabu index --once` syncs them too, so the
wizard flow reaches the same state. `index --watch` does **not** re-walk memory
folders on every tick — use `nabu memory sync` or a fresh `--once` to refresh
captures. Nested files keep a root-relative name (`sub/deep.md`). Captures are
content-addressed: an unchanged file never appends a duplicate, and editing a
file appends its new version (append-only, like sessions). Binary and files
larger than 1 MiB are skipped. Captured memory is searchable through
`nabu search` (`--type memory.file`) and the MCP `search_history` surfaces,
with the same raw-line citations as sessions. Memory lives in reserved
pseudo-sessions (`memory:{project}` for claude, `memory:global` for codex)
that do not appear in `list_sessions`.

#### `nabu memory list` — list captured memory files

```shell
nabu memory list [--tool codex|claude|opencode] [--limit N] [--json]
```

| Flag | Description | Default |
| --- | --- | --- |
| `--tool <TOOL>` | Restrict to one tool. | all |
| `--limit <N>` | Maximum files. | `50` |
| `--json` | Emit structured JSON. | off |

```shell
nabu memory list
nabu memory list --tool claude --json
```

Each entry carries tool, project (claude), name, size, modified/captured
timestamps, and the raw citation of the latest captured version. Files deleted
from the tool's folders stay listed: the capture is durable history, not a
mirror. List and show responses always include an `advisory` that captured
memory is a point-in-time snapshot and can be stale — treat it as historical
context, not ground truth.

#### `nabu memory show` — read one captured memory file

```shell
nabu memory show TOOL NAME [--project PROJECT] [--redact] [--format human|json|markdown]
```

| Flag | Description | Default |
| --- | --- | --- |
| `<TOOL>` | `codex`, `claude`, `opencode`, or `pi`. Required positional. | — |
| `<NAME>` | Memory file path relative to the tool's memory root, e.g. `MEMORY.md` or `sub/deep.md`. Required positional. | — |
| `--project <PROJECT>` | Claude project slug (the `projects/<id>` folder name). Required for claude, whose memory is per-project; omit for codex/opencode. | — |
| `--redact` | Apply secret-pattern redaction to the content. | off |
| `--format <FORMAT>` | `human`, `json`, or `markdown`. | `human` |

```shell
nabu memory show claude MEMORY.md --project=-Users-...-project
nabu memory show codex prefs.md --redact
```

Content is hydrated from the canonical raw store, so a file deleted from the
tool's folder remains readable.

#### `nabu memory sync` — capture the tools' current memory folders

```shell
nabu memory sync [--tool codex|claude|opencode|all]
```

| Flag | Description | Default |
| --- | --- | --- |
| `--tool <TOOL>` | `codex`, `claude`, `opencode`, `pi`, or `all`. | `all` |

```shell
nabu memory sync
nabu memory sync --tool codex
```

Appends new/edited memory files and reports discovered vs. appended counts.
Unchanged files dedupe to zero appends. Captures are searchable and readable
after the next `nabu index --once` (or immediately, since `index --once` runs
the sync itself).

### `nabu sessions` — list captured sessions

```shell
nabu sessions [--tool codex|claude|opencode|pi] [--limit N] [--json]
```

| Flag | Description | Default |
| --- | --- | --- |
| `--tool <TOOL>` | Restrict to one tool. | all |
| `--limit <N>` | Maximum sessions. | `20` |
| `--json` | Emit structured JSON. | off |

```shell
nabu sessions
nabu sessions --tool pi --json
```

One line per session (tool, session id, event count, timestamps, raw file) in
human format; `--json` emits the same `SessionSummary` objects the MCP
`list_sessions` tool returns. Memory pseudo-sessions are excluded.

### `nabu tail` — read a session's raw JSONL

```shell
nabu tail TOOL SESSION_ID [--follow]
```

| Flag | Description | Default |
| --- | --- | --- |
| `<TOOL>` | `codex`, `claude`, `opencode`, or `pi`. Required positional. | — |
| `<SESSION_ID>` | Session id. Required positional. | — |
| `--follow` | Stream new raw events as they are appended. | off |

```shell
nabu tail claude SESSION_ID
nabu tail codex SESSION_ID --follow
```

### `nabu export` — emit a session at full fidelity

```shell
nabu export TOOL SESSION_ID --format jsonl|markdown [--redact]
```

| Flag | Description | Default |
| --- | --- | --- |
| `<TOOL>` | `codex`, `claude`, `opencode`, or `pi`. Required positional. | — |
| `<SESSION_ID>` | Session id. Required positional. | — |
| `--format <FORMAT>` | `jsonl` or `markdown`. Required. | — |
| `--redact` | Apply redaction for shareable output. | off |

```shell
nabu export claude SESSION_ID --format markdown
nabu export codex SESSION_ID --format jsonl --redact > session.jsonl
```

### `nabu doctor` — report capture and store health

```shell
nabu doctor [--tool codex|claude|opencode|all] [--deep] [--json]
```

| Flag | Description | Default |
| --- | --- | --- |
| `--tool <TOOL>` | `codex`, `claude`, `opencode`, `pi`, or `all`. | `all` |
| `--deep` | Run full SQLite integrity and counts (slower). | off |
| `--json` | Emit machine-readable JSON. | off |

```shell
nabu doctor
nabu doctor --tool claude --deep
nabu doctor --json
```

`doctor --json` includes `storage_footprint` so users can see local raw, index, vector, spool, blob, model, canonical, derived, and total byte usage. It also includes `capture` and `capture_freshness`. For Codex, this compares native session IDs in `$CODEX_HOME/sessions` and `$CODEX_HOME/archived_sessions` with non-empty canonical files in `raw/codex`. A missing raw session sets `capture.ok=false` and `capture_freshness.codex.stale=true`.

Doctor is fast by default and reports `integrity=structural` — an O(1) check that the index opens and its core tables are present, independent of database size. Use `--deep` for full SQLite `integrity_check` (scans the whole index) and counts.

### `nabu install` / `nabu uninstall` — manage live capture hooks

```shell
nabu install codex|claude|opencode|all [--dry-run]
nabu uninstall codex|claude|opencode|all [--dry-run]
```

| Flag | Description | Default |
| --- | --- | --- |
| `<TOOL>` | `codex`, `claude`, `opencode`, `pi`, or `all`. Required positional. | — |
| `--dry-run` | Print the diff that would be applied; write nothing. | off |

```shell
nabu install all --dry-run
nabu install claude
nabu uninstall codex
```

After `nabu install codex`, run `/hooks` in Codex. Review and trust the nabu hooks. Repeat this step after a hook definition changes.

#### pi: live capture extension

`nabu install pi` writes the nabu capture extension to
`~/.pi/agent/extensions/nabu.ts` (or `$PI_AGENT_DIR/extensions/nabu.ts`).
While you run pi, the extension shells out to `nabu ingest hook --tool pi` on
`session_start`, `message_end`, and `session_compact` only, appending the same
canonical events the backfill imports — with matching source event ids, so a
later `nabu backfill --tool pi` of the same session appends nothing. It is
fail-open: any capture error is logged to stderr and never breaks pi.

```shell
nabu install pi      # write/upgrade the extension file (idempotent)
nabu uninstall pi    # remove only a nabu-marked extension (backed up first)
nabu doctor          # pi block shows extension_installed and the path
```

Re-run `nabu install pi` to upgrade the extension (each install writes the
latest template). `uninstall` refuses a foreign file at the target path;
`install` refuses to overwrite one. The extension runs with full user
permissions (pi security model). Restart pi / start a new session to load it.

Extension environment:

- `NABU_BIN` — override the `nabu` binary path (default `nabu`)
- `NABU_HOME` — override the store (default `~/.nabu`)
- `PI_AGENT_DIR` — override the pi agent config root (default `~/.pi/agent`)

There is no `nabu mcp install pi`: pi has no MCP client. Instead the
extension registers in-agent history tools via `pi.registerTool()`:

| Tool | What it does |
| --- | --- |
| `nabu_search_history` | Citation-first search across all tools (memory hits carry `canonical_type=memory.file`; treat memory as stale context) |
| `nabu_list_sessions` | Recent sessions with triage metadata |
| `nabu_get_session` | Page of events from one session (`after_raw_line` pages forward) |
| `nabu_list_memories` | Captured memory files, newest first |
| `nabu_get_memory` | One memory file at full content (`redact` masks secrets; claude requires `project`) |
| `nabu_get_event` | One event by `raw_line` citation from a search hit |

Each tool shells out to the nabu CLI (`NABU_BIN` override, `NABU_HOME` honored),
returns JSON text with citations, caps output at 256 KiB, and times out after
30 s — errors come back as text, never thrown into pi. `nabu install pi` is
idempotent and always writes the latest extension (capture + tools).

### `nabu purge` — delete history by session, date, or everything

```shell
nabu purge --session TOOL:SESSION_ID
nabu purge --before DATE_OR_DURATION
nabu purge --all [--keep-model] [--keep-config] [--dry-run] [--yes]
```

Exactly one of `--session`, `--before`, or `--all` is required.

| Flag | Description | Default |
| --- | --- | --- |
| `--session <TOOL:SESSION_ID>` | Delete one session, e.g. `claude:SESSION_ID`. | — |
| `--before <DATE_OR_DURATION>` | Delete sessions older than this duration/date/timestamp. | — |
| `--all` | Uninstall all hooks and delete the store. Previews and asks for confirmation first. | — |
| `--keep-model` | With `--all`: keep the downloaded embedding model under `models/`. | off |
| `--keep-config` | With `--all`: keep `config.toml` (your settings). | off |
| `--dry-run` | With `--all`: print the full preview and exit without deleting. | off |
| `--yes` | With `--all`: skip the typed confirmation (required in non-interactive use). | off |

```shell
nabu purge --session claude:019a4b44-cc3b-7c51-8944-a7d7ebb9e6fe
nabu purge --before 90d
nabu purge --all --dry-run
nabu purge --all --keep-model --yes
```

`purge --all` is the inverse of install + init. It uninstalls the hooks from each tool's own config (via the contracted uninstall path) and deletes the store under the home. Behavior:

- Prints a full preview first — hooks to remove, every store artifact with its size, and which entries are kept — then requires a typed `purge` confirmation. `--dry-run` prints the preview and exits without deleting; `--yes` skips the prompt (required in non-interactive contexts, where it otherwise refuses and exits non-zero).
- Removes only the closed set of nabu artifacts (`raw`, `index`, `spool`, `checkpoints`, `blobs`, `logs`, `backups`, `models`, `config.toml`). The home directory itself and any non-nabu files inside it are left in place and reported as untouched.
- `--keep-model` preserves the downloaded embedding model under `models/`; `--keep-config` preserves `config.toml` (your settings).
- `raw/` is flagged irreversible: it is the authoritative capture, and any session the native tool store no longer holds cannot be recovered after removal. All other artifacts are derived and rebuildable from `raw/`.
- The installed `nabu` binary is not removed; it lives outside the store.
- Refuses to run against the filesystem root, `$HOME`, or any directory that carries no nabu marker (`config.toml`/`index`/`raw`), so a mistyped `--home` errors instead of deleting.

`purge --session` and `purge --before` delete index rows, but SQLite keeps the freed pages inside `index/harness.db` for later writes. Run `nabu reclaim` to return them to the disk.

### `nabu reclaim` — return free index space to the disk

```shell
nabu reclaim [--json] [--seal-raw]
```

| Flag | Description | Default |
| --- | --- | --- |
| `--json` | Print the report as JSON. | off |
| `--seal-raw` | Also compress the complete 1 MiB frames of every raw stream. | off |

Rewrites `index/harness.db` without its free pages. Steps, in order:

1. Takes the index lock (`index/.index.lock`) and holds it until the end. It waits for a running index pass; hook-triggered index passes skip while it runs and catch up on the next hook. Live hook capture does not use the index, so no event is lost.
2. Opens the index, which applies pending schema migrations.
3. With `--seal-raw`: seals every raw stream (see below). Each stream needs free space of its current file sizes first, else reclaim stops with an error that states both numbers, before that stream changes.
4. Compacts the dedupe sidecars in `spool/dedupe`: each raw file's sidecar is rewritten at the bucket count that fits its size (1 to 256 files), under that raw file's lock; a stale sidecar is rebuilt from raw; sidecars whose raw file is gone and version 1 `.keys`/`.offsets` files are deleted.
5. Renders Claude `PostToolBatch` events indexed by versions before 0.1.14 again from their calls: a call whose output its own `PostToolUse` event already holds keeps only its tool name in the batch row. Runs in transactions of 1,000 events; an interrupted run continues with the rest on the next run.
6. In a build without the `semantic` feature, deletes the rows of `vector_units` and `vector_unit_texts`. These tables stage text for embeddings, and only a semantic build reads them. A semantic build keeps them.
7. When the volume of `index/` has free space of twice the live database size at this point, runs the FTS5 `optimize` command and then `VACUUM`. `optimize` merges every FTS segment into one: once any index pass added a segment, it writes the whole FTS index through the write-ahead log. `VACUUM` writes a temporary copy and a write-ahead log of the database size; a full disk would also stop raw capture. With less space, neither runs and the report states both numbers; the freed pages stay in the file for later writes, and a later `nabu reclaim` with more free space runs both. Then a truncating WAL checkpoint.

The report states the database size before and after, what happened to the vector staging rows, the batch events rendered again, and the sidecar counts with the `spool/dedupe` disk use before and after. Raw files, blobs, and checkpoints are not touched. `reclaim` can run again at any time; on a database without free pages it only rewrites the file.

With `--seal-raw` (step 3), every raw stream is sealed under its raw file lock; each stream first needs free space of its current file sizes, because its new generation is complete before the old files are deleted: its complete frames (whole lines, each frame ending at the first line end at or after 1 MiB) move into `{base}.gN.jsonl.zst`, and the rest stays in the plain tail that hooks append to. Each new generation is verified by decompressing its new frames before its manifest is renamed into place; the files of the previous generation are deleted after. A Claude session of 2.1 GB sealed to 240 MB. The first index pass after a seal reads the stream once from the start (its identity changed) and indexes nothing new.

A nabu version before 0.1.15 cannot read sealed streams: it would start a new plain file for the session. Run `nabu raw unseal` before you go back to one. Back up `raw/` before the first seal: for a session the upstream tool no longer keeps, it is the only copy.

### `nabu raw unseal` — write sealed raw streams back to plain JSONL

```shell
nabu raw unseal [--session TOOL:SESSION_ID] [--json]
```

Writes each sealed stream, or the one session, back to `{base}.jsonl` under its raw file lock, then deletes the manifest and the sealed files. The plain file is written in full before the manifest is removed. Needs free disk space for the uncompressed size of one stream at a time. A plain `{base}.jsonl` next to a sealed stream that holds other bytes (for example lines an older nabu appended) stops the command for that stream with an error; nothing is overwritten.

### `nabu bench` — micro-benchmark ingest and search

Two subcommands: `ingest` and `search`.

#### `nabu bench ingest`

```shell
nabu bench ingest --events PATH [--seed-events N] [--iterations N] [--json-progress]
```

| Flag | Description | Default |
| --- | --- | --- |
| `--events <EVENTS>` | Event fixture file to ingest. Required. | — |
| `--seed-events <N>` | Pre-seed the store with this many events before timing. | `0` |
| `--iterations <N>` | Timed iterations. | `1000` |
| `--json-progress` | Emit newline-delimited JSON progress on stderr. | off |

#### `nabu bench search`

```shell
nabu bench search --query TEXT [--iterations N] [--limit N] [--json-progress]
```

| Flag | Description | Default |
| --- | --- | --- |
| `--query <QUERY>` | Search text to benchmark. Required. | — |
| `--iterations <N>` | Timed iterations. | `100` |
| `--limit <N>` | Hits per query. | `10` |
| `--json-progress` | Emit newline-delimited JSON progress on stderr. | off |

```shell
nabu bench ingest --events fixtures/bench/events.jsonl
nabu bench ingest --events fixtures/bench/events.jsonl --seed-events 10000 --iterations 1000 --json-progress
nabu bench search --query "fixture marker" --home fixtures/acceptance-home --iterations 100 --limit 10
```

## Gotchas

### Backfill only recovers history the upstream agent still keeps

`backfill` reads each tool's native session store. It cannot recover sessions the upstream agent has already deleted. Capture must be installed before the upstream retention window expires; a session that predates capture *and* its agent's retention window is unrecoverable from both the native store and nabu.

Claude Code prunes its own transcripts under `~/.claude/projects/` on startup using `cleanupPeriodDays` (default 30 days; unset means 30). On 2026-06-18 a store with `cleanupPeriodDays` unset retained no transcript older than 2026-05-19 — a rolling 30-day window. A session older than that window that was never captured live leaves nothing on disk for `backfill` to import. To retain native history beyond the capture-install date, raise `cleanupPeriodDays` in `~/.claude/settings.json`.

Codex (`$CODEX_HOME/sessions`, `archived_sessions`) and OpenCode apply their own retention. The rule is the same: install capture early rather than relying on `backfill` to reach back past an agent's cleanup window.

## MCP

The `nabu mcp` command group has four subcommands: `serve`, `install`,
`uninstall`, `validate`.

### `nabu mcp serve` — run the MCP server

MVP MCP transport is stdio only.

```shell
nabu mcp serve --transport stdio
```

| Flag | Description | Default |
| --- | --- | --- |
| `--transport <TRANSPORT>` | Transport to serve. Only `stdio` is supported. Required. | — |

MCP read tools `search_history`, `get_session`, `get_event`, and
`recall_answer` accept `corroborate=true` for the same local read-only git
annotations as CLI `--corroborate`. This is not a separate MCP tool and does not
fetch PR or forge state.

### `nabu mcp install` / `nabu mcp uninstall` — manage MCP client entries

```shell
nabu mcp install codex|claude|opencode|all [--dry-run]
nabu mcp uninstall codex|claude|opencode|all [--dry-run]
```

| Flag | Description | Default |
| --- | --- | --- |
| `<TOOL>` | `codex`, `claude`, `opencode`, `pi`, or `all`. Required positional. | — |
| `--dry-run` | Print the diff that would be applied; write nothing. | off |

```shell
nabu mcp install all --dry-run
nabu mcp install claude
nabu mcp uninstall codex
```

### `nabu mcp validate` — probe MCP client wiring

```shell
nabu mcp validate codex|claude|opencode|all [--json]
```

| Flag | Description | Default |
| --- | --- | --- |
| `<TOOL>` | `codex`, `claude`, `opencode`, `pi`, or `all`. Required positional. | — |
| `--json` | Emit machine-readable JSON. | off |

```shell
nabu mcp validate all --json
```

`mcp validate` is read-only. It reports upstream client probe evidence, whether the `nabu` MCP entry is installed, and an in-process fixture MCP handshake/query result.

MVP MCP tools:

- `search_history`
- `list_sessions`
- `list_memories`
- `get_session`
- `get_memory`
- `export_session`
- `get_event`
- `history_doctor`
- `recall_answer`

`search_history` is citation-first and payload-light by default. MCP callers that need prior payload behavior must pass `include_payload=true`; use `offset` for paging and `get_session` with `around_raw_line` for context windows. `mode` accepts `auto`, `lexical`, or `hybrid` with the same fallback/error behavior as CLI search.

`search_history`, `list_sessions`, and `recall_answer` search across codex, claude, and opencode in a single call by default. Pass `tool="all"` for the explicit, discoverable cross-tool form, or a specific tool name to narrow; omitting `tool` is equivalent to `"all"`. Each hit carries its own `tool` plus `raw_file`/`raw_line`/`raw_offset`/`session_id`, so a cross-tool response stays attributable per hit. The single-session surfaces (`get_session`, `export_session`, `get_event`) require a concrete `tool` and reject `"all"`.

`recall_answer` runs search, pulls bounded `get_session` context windows around top hits, dedupes overlapping context, and returns cited material. It does not generate prose, call an LLM, mutate history, or make network requests.

Captured memory files (claude `projects/<id>/memory/`, codex `memories/`) are
indexed like sessions: `search_history` and `recall_answer` find them (hits
carry `canonical_type=memory.file` plus tool, session_id, and raw-line
citations), `list_memories` lists them with metadata, and `get_memory` returns
one file at full content (set `redact=true` for secret-pattern redaction).
`name` is the root-relative path (`MEMORY.md`, `sub/deep.md`). Claude memory
is per-project, so `get_memory` requires `project` for claude and forbids it
for codex/opencode. session_id values are reserved pseudo-sessions
(`memory:{project}`, `memory:global`) and never appear in `list_sessions`.
opencode has no native memory folder and contributes nothing to these
surfaces. Memory is captured by `nabu memory sync` / `nabu index --once`
(not by `index --watch` ticks); only captured files are served. Every
`list_memories` / `get_memory` response carries an `advisory`: captured memory
is a point-in-time snapshot and can be stale relative to the live tool folders
and current project truth.

MVP MCP resources:

- `nabu://sessions`
- `nabu://sessions/{tool}/{session_id}`
- `nabu://memories`
- `nabu://memories/{tool}`
- `nabu://memories/{tool}/{project}/{name}` (codex form: `nabu://memories/codex/{name}`)
- `nabu://schema/tools`

MVP MCP prompts:

- `recall_project_history`
- `prepare_handoff_summary`

## Privacy

nabu is local-first. MVP commands do not send transcript data over the network by default, and there is no product telemetry or central database. Raw files are full fidelity and may contain secrets. Use `export --redact` for agent-facing or shareable output, and `purge` to delete by session or date.
