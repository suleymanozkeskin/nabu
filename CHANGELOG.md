# Changelog

All notable user-facing changes should be recorded here. Release narratives live
in `docs/release-notes.md`.

## Unreleased

## 0.1.20

- An index pass resumes a raw stream that grew at its last indexed line. The
  checkpoint records where that line starts and its line number (`checkpoints`
  columns `last_line_start_offset` and `last_line_number`, schema generation
  4), and the pass reads only that line and the byte before it to confirm the
  checkpoint. It read every line from the start of the stream up to the
  checkpoint before, and for a sealed stream decompressed every frame: 5 new
  events in a 92 MB sealed session took 0.958 billion instructions and 0.13 s,
  and take 0.113 billion and 0.03 s; in a 557 MB session they took 4.3 billion.
  A checkpoint without the position (written by 0.1.19 or before) makes the
  next pass read from the start once and record it.

## 0.1.19

- Opening the index reads the lowest and the highest event id from the two
  ends of the primary key (one subquery each). `SELECT MIN(id), MAX(id)`
  scanned the whole `dedupe_key` index on every open: every index pass,
  search, `doctor`, and `reclaim`. On 3,963,335 events: 90,765 page reads,
  0.41 s with a warm page cache and 4.50 s with a partly cold one; now 13 page
  reads and 0.002 s. An index pass with no new event: 3.56 to 0.52 billion
  instructions, 0.27 s to 0.04-0.07 s.

- Lexical search ranks the matches inside the FTS index first and reads
  `events` rows only for the best window of them. The FTS table is
  contentless, so the filters and the tie-break (newest capture, then raw
  line) read the `events` row of every match before `LIMIT`. The window
  doubles until its kept rows are the exact first rows of the full ranking,
  or until it holds every match; results equal those of the single query.
  The one-word query `postgres` matched 137,203 of 3,963,335 events: 134,944
  to 15,913 page reads, 11.16 to 0.85 billion instructions; 24.7 s with a cold
  page cache before, 1.07 s to 0.11 s with a warm one.

- On aarch64 targets other than MSVC, SHA-256 runs on the ARMv8 SHA-2
  instructions (`sha2` feature `asm`, which builds `sha2-asm`). Sealing hashes
  every frame twice, and capture hashes every raw line: sealing a 557 MB
  stream took 4.4 s and takes 1.7 s on an Apple silicon Mac.

- `nabu reclaim` runs the FTS `optimize` command only together with `VACUUM`,
  under its space rule (free space of twice the live database size), and
  checks that rule before both. `optimize` merges every FTS segment into one,
  so after any index pass it rewrites the whole FTS index through the
  write-ahead log: on a 164 MiB FTS index, 1.8 s and 167 MiB of WAL after one
  100-row pass. It ran on every reclaim before, also when `VACUUM` was skipped
  for space.

## 0.1.18

- `nabu reclaim` checks the free space for `VACUUM` last, against the live
  database size after sealing, sidecar compaction, the batch re-render, and
  FTS `optimize` shrank it. With too little space, `VACUUM` is skipped and the
  report states the needed and the available bytes
  (`VacuumOutcome::SkippedForSpace`) instead of failing the whole run. The
  check ran first before, so on a 12.4 GB index with 22.5 GB free (24.9 GB
  needed) none of the space-cheap steps ran.

## 0.1.17

- `nabu reclaim` decides which calls of an old batch event a twin covers from
  one in-memory set of all `tool.result` twins (128-bit digests of tool,
  session, and tool call id, read in one pass over
  `idx_events_tool_invocation`), instead of one index lookup per call. On a
  12 GB index the per-call lookups read random pages from disk and re-rendered
  about 70,000 batch events per hour.

## 0.1.16

- `nabu reclaim --seal-raw` seals raw streams before the free-space check of
  `VACUUM`, so that check counts the space sealing returned; on a nearly full
  disk the seal can now run and make `VACUUM` possible. Each stream needs free
  space of its current file sizes before it is sealed, else reclaim stops with
  `InsufficientDiskSpace` before that stream changes.

- `nabu reclaim` holds a process-wide guard while it sets SQLite's
  `temp_store_directory` and runs `VACUUM`. The setting is global to the
  process, so two reclaims in one process could read each other's directory
  and fail.

- Update rusqlite 0.32 -> 0.41 (libsqlite3-sys 0.39, bundled SQLite 3.54.1)
  for RUSTSEC-2026-0459: bundled SQLite before 3.54.0 can return uninitialized
  page-cache memory when it opens a database with a `-wal` file of another page
  size. The minimum Rust version is now 1.89.

## 0.1.15

- Add sealed raw streams. `nabu reclaim --seal-raw` compresses the complete
  1 MiB frames of every raw stream into the zstd seekable format (zstd level 3,
  a content checksum per frame) and keeps the rest as a plain tail that hooks
  append to. A manifest (`{base}.raw.json`) names the current generation; its
  rename is the only commit point, so an interrupted seal leaves the previous
  generation readable. Raw offsets stay offsets into the uncompressed stream,
  so index rows, dedupe sidecars, and checkpoints do not change. Every reader
  (pointer reads, search, show, export, index, purge, doctor) reads sealed
  streams. A 2.1 GB Claude session sealed to 240 MB; `zstd -dc` plus the tail
  gives the original bytes.

- Add `nabu raw unseal [--session TOOL:SESSION_ID]`, which writes sealed
  streams back to plain JSONL. Versions before this one cannot read sealed
  streams; run it before going back to one.

- `purge --before` holds each raw file's lock while it rewrites the file, so a
  hook append during the rewrite is no longer lost. A sealed stream is written
  back to its plain file before the rewrite.

## 0.1.14

- Index a Claude `PostToolBatch` event from its calls. A call whose
  `tool_use_id` an indexed `tool.result` event (its own `PostToolUse`)
  already carries contributes only its tool name; every other call keeps its
  full document. Raw capture keeps every batch line as it is. The decision is
  stored per event (`batch_renders`, `batch_render_calls`), so purge and FTS
  rebuild delete and write exactly the rows the index wrote. A new partial
  index `idx_events_tool_invocation` serves the twin lookup. Schema setup runs
  once on the first command of this version (generation 3) to create them.

- `nabu reclaim` renders batch events indexed by earlier versions again in
  the same way, in transactions of 1,000 events, and reports how many calls
  stayed and how many a twin covers.

## 0.1.13

- Size the dedupe sidecar of each raw file to its content. A sidecar now has
  1 to 256 bucket files (a power of two, about 64 KiB of entries per bucket)
  instead of always up to 256: one hook append still reads only the buckets of
  its own keys, and a small session needs one file instead of up to 256 that
  each take a 4 KB disk block. A sidecar grows its bucket count from its own
  entries when it outgrows it. Version 2 sidecars (256 buckets) are read as
  they are.

- `nabu reclaim` also compacts the dedupe sidecars: it rewrites each one at the
  bucket count that fits it, under the raw file's lock; rebuilds stale ones
  from raw; and deletes sidecars whose raw file is gone and the version 1
  `.keys`/`.offsets` files. The report states the `spool/dedupe` disk use
  before and after.

## 0.1.12

- Hook-started `index --once --single-flight` passes take the index lock
  before schema setup, and exit with `skipped` at once when another pass, a
  migration, or `nabu reclaim` holds it. In 0.1.11 each pass first waited for
  the schema setup lock, so during a long migration or reclaim one waiting
  process piled up per hook event.

- Schema setup on a current store only reads `PRAGMA user_version` (now 2):
  it takes no lock and writes nothing, so it never waits for an index pass or
  `VACUUM`. A store that needs setup takes `index/.init.lock` and waits for it
  at most 30 seconds; after that the command fails with `INDEX_UNAVAILABLE`
  (`IndexBusy`) and changes nothing.

- Migrations 5 to 7 run only in schema setup (`init_home`), not when a read
  path opens the index, so a search or MCP request never starts a migration
  that takes minutes.

## 0.1.11

- Store message text in `messages` only for user messages. The other roles
  stored a second copy of text that `events.searchable_text` already holds,
  and no reader used it. On the first open after the upgrade, a migration
  rebuilds `messages` once; it needs free disk space about the size of that
  table.

- Store a file path only when it has no line break and is at most 4096 bytes
  (Linux `PATH_MAX`). Values under `*_path` and `*_file` keys were stored even
  when they held text blocks. A migration deletes the existing rows that break
  this rule, together with their `event_files` links.

- Do not store the 8- and 12-character parts of a UUID as commit references.
  A migration rebuilds the commit references from the indexed text.

- Add `nabu reclaim`. It returns the free pages inside `index/harness.db` to
  the disk: it deletes the vector staging rows that a build without the
  `semantic` feature never reads, runs the FTS5 `optimize` command, and runs
  `VACUUM`. It holds the index lock, and it refuses to start unless the disk
  has free space of twice the live database size. After `purge --session` or
  `purge --before`, nabu prints a hint to run it on stderr.

- Fix `database is locked` failures when processes start on one home at the
  same time, as the Codex `Stop` hook does with `index --once` and the rollout
  import. Schema setup now runs under a file lock (`index/.init.lock`), and an
  index pass takes the write lock when it starts instead of at its first
  write, so it waits for another writer instead of failing.

The three migrations run once, when an index is first opened by this version.
On a large index they can take minutes; index passes, rollout imports, and MCP
reads wait for them. Live hook capture does not use the index and is not
delayed.

## 0.1.10

- Capture Codex replies and tool activity. At each `Stop` and `SubagentStop`
  hook, a detached `nabu ingest codex-rollout` imports the new lines of the
  session or subagent rollout and indexes them. Assistant messages become
  `assistant.message`; the commands, searches, patches, and image reads run
  through the `exec` tool become `tool.result`.

- Keep every Codex hook tool call of a turn. Hook tool events carry the turn's
  `turn_id`, which was used as their identity, so only the first tool call of
  each turn was stored. They now use `tool_use_id` (`agent_id` for subagent
  hooks). Events stored before this change are not recovered by the hooks;
  the rollout import above captures the same commands.

- Keep every Codex rollout line that carries a `turn_id` but no id of its own
  (`token_count`, `task_started`, `task_complete`, `token_usage_record`,
  `turn_context`). All such lines of one turn shared one identity, so backfill
  stored only the first. They are now identified by content and file position.
  A completed rollout tool item and its hook `tool.result` are both stored;
  search shows them as one hit.

- Store rollout lines of a spawned Codex subagent in the subagent's session.
  The `session_meta` and `token_usage_record` lines repeat the parent's
  `session_id` and were filed under the parent session.

- Add the `unclassified` canonical type for native records that no canonical
  type models. These were stored as `error`. `error` now means a real failure.
  On first open, the index schema (v4) widens the `events` CHECK list in
  place: constant time, no table copy. A store with unexpected CHECK text is
  rebuilt instead. Event identity is unchanged, so a re-read source appends no
  duplicates. Events stored before this change keep their `error` type.

- Backfill and rollout import leave a last line without a newline that is not
  valid JSON for the next pass. Before, a line that the tool was still writing
  was stored as a parse error and never read again.

- Doctor counts Codex guardian review sessions as `hookless_sessions`. Codex
  runs them without hooks, so they no longer mark capture as stale.

## 0.1.9

- Keep successful `nabu ingest hook` calls silent. Capture status text no longer
  enters Codex chat context or causes invalid JSON failures in Stop hooks.

## 0.1.8

- Write Codex hooks as matcher groups with nested command handlers. Install
  migrates legacy flat handlers and keeps user handlers. Status rejects the
  legacy shape. Install output tells users to review and trust changed hooks
  with `/hooks` in Codex.

- Add source-to-raw capture health to CLI and MCP doctor reports. Codex native
  session IDs without a non-empty canonical raw file now set `capture.ok=false`
  and list the most recent missing session IDs.

- Update the locked `h2` dependency to 0.4.16 for RUSTSEC-2026-0258.

## 0.1.7

- `nabu install pi` replaces inert non-factory stubs at the extension path
  (e.g. leftover `// foreign` debris) after backup, instead of permanently
  blocking install and breaking `pi` startup. Real unmarked extensions that
  export a factory are still refused.

- Raise the SQLite busy timeout and retry `open_index` when the index is locked
  (e.g. a hook-spawned background `index --once` still writing). Wizard backfill
  no longer treats a locked scan as "already up to date".

- Wizard long steps animate with a braille spinner (health stages, agent
  detection on every frame, capture install, backfill scan/import, indexing)
  so the UI no longer looks frozen. Health is also a fast liveness check only
  (storage/index/backfill) — it skips the storage-footprint walk and raw-file
  freshness scan that dominate on large stores.

## 0.1.6

- Add full pi (`@earendil-works/pi-coding-agent`) support as a fourth harness
  tool: `Tool::Pi`, `raw/pi/`, `--tool pi` everywhere, and `pi` in every SQLite
  tool CHECK (schema v3 rebuild on open, row ids preserved).
- Backfill pi sessions from `~/.pi/agent/sessions` (or `$PI_AGENT_DIR/sessions`)
  with full tree fidelity — every entry in file order, branches included,
  stable source event ids so re-backfill is a no-op.
- Live-capture via `nabu install pi`, which writes
  `~/.pi/agent/extensions/nabu.ts` (capture on `session_start` /
  `message_end` / `session_compact`, fail-open Node spawn to
  `nabu ingest hook --tool pi`). Uninstall removes only nabu-marked files.
- In-agent history tools on pi via `pi.registerTool()` (no MCP client in pi):
  `nabu_search_history`, `nabu_list_sessions`, `nabu_get_session`,
  `nabu_list_memories`, `nabu_get_memory`, `nabu_get_event`, backed by the CLI
  with a 30 s timeout and 256 KiB cap. `nabu mcp install pi` remains
  unsupported.
- New `nabu sessions [--tool] [--limit] [--json]` command; `nabu show --redact`
  for secret-pattern masking on session pages.

## 0.1.5

- Serve each tool's own memory folders as first-class, searchable history.
  `nabu memory sync` (also run by `nabu index --once` and the wizard; not by
  `index --watch` ticks or hook single-flight passes) captures claude
  `projects/<id>/memory/` and codex `memories/` files into the raw store as
  `memory.file` events — content-addressed, so an unchanged file never
  appends a duplicate. Nested files keep root-relative names; binary,
  symlinks, and >1 MiB files are skipped. Memory is searchable through
  `nabu search` and the MCP `search_history`/`recall_answer` (hits carry
  `canonical_type=memory.file` with session/raw-line citations), listed and
  read through new CLI (`nabu memory list|show`) and MCP (`list_memories`,
  `get_memory`, `nabu://memories` resources) surfaces with full content
  hydration from the raw store and optional redaction. Every list/get
  response includes a staleness `advisory` (point-in-time snapshot — treat as
  historical context, not ground truth). Memory lives in reserved
  pseudo-sessions (`memory:{project}`, `memory:global`) that stay out of
  `list_sessions`; opencode has no native memory folder and contributes
  nothing. Existing indexes migrate on first open (events table rebuilt once,
  preserving row ids and restoring the full events index set).

- Add a retrieval advisory to weak lexical-only search pages. When a query
  runs lexical-only (semantic unavailable, `expand_concepts` off) and returns
  nothing or top hits scattered across sessions, the search response carries
  a one-sentence `advisory` field suggesting distinctive literal tokens or
  `expand_concepts=true`. Absent otherwise; hybrid and expanded pages never
  carry it. Surfaces in `search_history`, `recall_answer`, and the CLI
  search output.

## 0.1.4

- Stop indexing the assistant-message copy that Claude's `Stop` hook attaches
  to each turn's `session.ended` event. `last_assistant_message` and
  `transcript_path` no longer enter the session.ended document: the message is
  already indexed as the adjacent `assistant.message` event, so the copy
  doubled index and embedding size for those rows and made `get_session`
  windows spanning a turn end return the same content twice. Raw capture is
  unchanged; the full payload stays readable via `get_event`/`include_payload`.
- Collapse a tool call and its result(s) into one search slot. Search-time
  dedupe now groups `tool.call`/`tool.result` events that share a
  harness-assigned invocation id (codex `call_id`, claude `tool_use_id`),
  recorded at index time in a new `events.tool_invocation_id` column, so one
  invocation no longer fills several ranked slots as call/result twins.
  Collapsed events stay cited in `also_at`; `dedupe=false` still restores
  every row. Rows indexed before the column existed keep per-event slots.
- State the query strategy in the MCP tool descriptions: `search_history` and
  `recall_answer` now say that terms are OR-joined — distinctive literal
  tokens sharpen ranking without erasing recall — and point concept-worded
  queries at `expand_concepts=true`.

## 0.1.3

Hardening release: closes defects found in a full-codebase audit. No new
features.

- Hook install/uninstall safety (Claude Code, Codex, OpenCode):
  - Shell-quote the `--home` path in generated hook commands; a home path
    containing a space no longer silently breaks every capture.
  - Refuse valid-but-unexpected JSON shapes (array root, non-object `hooks`,
    non-array event entry) with an error instead of overwriting user config.
  - Handle multi-hook Claude entries: dedupe, status, and uninstall inspect
    every inner hook; uninstall removes only nabu's hook and keeps co-located
    user hooks; reinstall replaces stale nabu hooks (old command format or a
    changed `--home`) instead of stacking duplicates.
  - Uninstall prunes only the hook events nabu itself emptied; user-created
    empty entries survive, and uninstall on a never-installed config is a
    no-op.
  - `chmod 0o700` applies only to directories nabu itself created, never to
    pre-existing user directories.
  - All config writes are atomic (temp file + rename); a crash mid-write can
    no longer truncate a live agent config.
  - Install/uninstall reports list only the hook entries nabu touched instead
    of printing the full settings file (which can contain API keys).
  - Status and doctor report a config parse error instead of failing outright.
- MCP registration (`nabu mcp install/uninstall/validate`):
  - Codex: a `[mcp_servers.nabu]` header with a trailing comment no longer
    produces a duplicate table (invalid TOML) on reinstall.
  - OpenCode: uninstall no longer leaves a dangling comma when a comment
    precedes the nabu entry.
  - The Claude native path verifies what `claude mcp add/remove` actually did
    and reports failures instead of unconditional success.
  - Dry-run computes `changed` from the real config instead of always `true`.
  - `nabu mcp validate` probes a throwaway temporary home instead of a
    compile-time fixture path; it no longer reports `server_unhealthy` for
    healthy installs and never creates or migrates the user's real index.
- Purge completeness: `purge --session` / `--before` now also remove embedded
  unit plaintext (`vector_unit_texts`), orphaned vector embeddings, and spilled
  >16MB payload blobs no longer referenced by surviving history. The
  `purge --all` preview labels blobs as irreversible — they are authoritative
  payload, not rebuildable derived data.
- Redaction: `export --redact` now catches `export VAR=secret` and mid-line
  assignments (the rule previously anchored at line start and missed both),
  and the JSONL export applies key-based redaction (`"api_key": …`) per line.
- Semantic model download: pinned to a repository revision with per-file
  sha256 verification; files are installed via temp+verify+rename, so a
  truncated or tampered download can never be silently loaded.
- Search: hybrid mode now honors `--corroborate` and reports an exact total
  only when the result set is complete; both were silently dropped whenever
  the semantic model was installed.
- Indexing: incremental passes resume from the checkpoint and parse only the
  appended tail. Previously every hook-triggered pass re-read and re-rendered
  the whole session file, making per-session cost quadratic in session length.
- Capture fidelity: malformed hook stdin is preserved as a synthetic
  `parse_error` event (matching backfill behavior) instead of being dropped.
- `tail --follow` recovers from file truncation or rotation instead of
  streaming nothing forever.
- `NABU_MCP_MAX_CONCURRENCY` is clamped to 1..=64.
- The wizard summary shows whether history is searchable ("Searchable now:
  N matching events") instead of discarding the probe result.
- Docs: the `nabu search` flag table gains the missing `--ref` row.

## 0.1.2

- Index captured events automatically: each capture hook now triggers a
  detached, single-flight incremental index of the new delta, so
  `search_history` / `list_sessions` see sessions without a manual
  `nabu index --once`. Capture stays non-blocking — indexing runs in a spawned
  child, never inline on the hook path.
- Add an index-freshness signal to `history_doctor` and `nabu doctor`: per tool,
  `raw_bytes` / `indexed_bytes` / `unindexed_bytes` plus a `stale` flag, so a
  lagging index fails loudly instead of being masked by the index's own
  timestamp. Freshness is measured by byte offsets, not clocks, so it is not
  fooled by backfilled history whose events keep their original timestamps.

## 0.1.1

- Make the `nabu wizard` capture/backfill/connect checklists Enter-driven:
  ↑/↓ move, Enter toggles the row under the cursor, and a leading `Continue`
  row commits. Previously these used a Space-to-toggle multi-select where
  pressing Enter silently committed every pre-checked agent.

## 0.1.0

- Initial public release. See `docs/release-notes.md`.
