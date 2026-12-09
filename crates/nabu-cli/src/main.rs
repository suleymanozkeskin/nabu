mod backfill;
mod backup;
mod bench;
mod jsonc_edit;
mod mcp_config;
mod opencode_http;
mod paths;
mod progress;
mod render;
mod theme;
mod wizard;

#[cfg(test)]
mod testsupport;

use crate::backfill::{run_backfill_command, run_backfill_dry_run_command};
use crate::bench::{run_ingest_bench, run_search_bench};
use crate::mcp_config::{mcp_apply_all, mcp_validate_all};
use crate::progress::ProgressEmitter;
use crate::render::{
    cli_exit_code, doctor_json_data, json_error, json_success, print_config_change,
    print_purge_all_preview, print_purge_all_result, print_reclaim_report, print_search_page,
    print_session_page, print_tool_doctor_human,
};
use clap::{Parser, Subcommand, ValueEnum};
use nabu_adapters::{
    install_claude, install_codex, install_opencode, install_pi, uninstall_claude, uninstall_codex,
    uninstall_opencode, uninstall_pi, ConfigChangeReport,
};
use nabu_core::{
    canonical_raw_path, codex_rollouts_for_hook, doctor_with_options,
    download_embedding_model_with_progress, embedding_model_disclosure, embedding_model_status,
    export_session_jsonl_with_options, export_session_markdown_with_options, get_memory,
    index_once_single_flight, index_once_with_options_and_progress, ingest_file,
    ingest_hook_events, init_home, list_memories, list_sessions, malformed_native_payload,
    prune_embedding_cache, purge_all, purge_before, purge_session, reconcile_codex_rollout,
    redact_export_text, resolve_home, search_history_page, sync_memory, CodexRollout,
    CodexRolloutClaim, CodexRolloutReconcile, Error, IndexOptions, PurgeAllOptions, SearchMode,
    SearchOptions, SessionOptions, SingleFlightOutcome, Source, Tool,
};
#[cfg(test)]
use nabu_core::{index_once, ingest_hook_event};
use serde_json::{json, Value};
use std::fs::File;
use std::io::{BufRead, BufReader, IsTerminal, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;

#[derive(Debug, Parser)]
#[command(name = "nabu", version, about = "Local coding-agent history keeper")]
struct Cli {
    #[arg(long, global = true, value_name = "PATH")]
    home: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

impl Cli {
    fn renders_errors_as_json(&self) -> bool {
        self.command.renders_errors_as_json()
    }
}

#[derive(Debug, Subcommand)]
enum Command {
    Init,
    /// Guided first-run and management front end over the explicit commands.
    Wizard,
    Ingest {
        #[command(subcommand)]
        command: IngestCommand,
    },
    Index {
        #[arg(long)]
        once: bool,
        #[arg(long)]
        watch: bool,
        #[arg(long)]
        no_embed: bool,
        #[arg(long)]
        json_progress: bool,
        /// Skip (no-op) instead of running when another index pass holds the
        /// index lock. Used by the capture hook so per-event triggers collapse
        /// to a single in-flight pass. Requires --once.
        #[arg(long)]
        single_flight: bool,
    },
    Backfill {
        #[arg(long)]
        tool: BackfillTool,
        #[arg(long)]
        path: Option<PathBuf>,
        #[arg(long)]
        since: Option<String>,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        json_progress: bool,
    },
    Embed {
        #[command(subcommand)]
        command: EmbedCommand,
    },
    Bench {
        #[command(subcommand)]
        command: BenchCommand,
    },
    Install {
        tool: AgentTool,
        #[arg(long)]
        dry_run: bool,
    },
    Uninstall {
        tool: AgentTool,
        #[arg(long)]
        dry_run: bool,
    },
    Search {
        query: String,
        #[arg(long)]
        tool: Option<Tool>,
        #[arg(long)]
        session: Option<String>,
        #[arg(long)]
        cwd: Option<String>,
        #[arg(long)]
        since: Option<String>,
        #[arg(long = "type")]
        canonical_type: Option<String>,
        #[arg(long)]
        file: Option<String>,
        #[arg(long)]
        command: Option<String>,
        /// Filter to events whose extracted provenance refs match, e.g.
        /// `--ref '#54'` (a PR reference) or `--ref <commit-sha-prefix>`.
        #[arg(long = "ref")]
        ref_filter: Option<String>,
        #[arg(long, value_enum, default_value_t = SearchModeArg::Auto)]
        mode: SearchModeArg,
        #[arg(long)]
        corroborate: bool,
        /// Expand query terms with curated concept synonyms (e.g. "bug" also
        /// matches "error"/"failure") to widen lexical recall. Opt-in; does not
        /// affect ranking of literal-term hits.
        #[arg(long)]
        expand_concepts: bool,
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long, default_value_t = 0)]
        offset: usize,
        #[arg(long)]
        full: bool,
        #[arg(long)]
        include_deltas: bool,
        #[arg(long)]
        no_dedupe: bool,
        #[arg(long, default_value_t = 240)]
        max_snippet_chars: usize,
        #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
        format: OutputFormat,
    },
    Show {
        tool: Tool,
        session_id: String,
        #[arg(long, default_value_t = 100)]
        limit_events: usize,
        #[arg(long)]
        after_raw_line: Option<i64>,
        #[arg(long)]
        around_line: Option<i64>,
        #[arg(long, default_value_t = 5)]
        before: usize,
        #[arg(long, default_value_t = 5)]
        after: usize,
        #[arg(long = "type")]
        canonical_type: Option<String>,
        #[arg(long)]
        include_deltas: bool,
        #[arg(long)]
        corroborate: bool,
        #[arg(long)]
        redact: bool,
        #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
        format: OutputFormat,
    },
    Sessions {
        #[arg(long, value_enum)]
        tool: Option<Tool>,
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    Memory {
        #[command(subcommand)]
        command: MemoryCommand,
    },
    Tail {
        tool: Tool,
        session_id: String,
        #[arg(long)]
        follow: bool,
    },
    Export {
        tool: Tool,
        session_id: String,
        #[arg(long, value_enum)]
        format: ExportFormat,
        #[arg(long)]
        redact: bool,
    },
    Purge {
        #[arg(long)]
        session: Option<String>,
        #[arg(long)]
        before: Option<String>,
        /// Remove every nabu artifact: uninstall hooks from all tools and
        /// delete the store. Previews and asks for confirmation first.
        #[arg(long)]
        all: bool,
        /// With --all: keep the downloaded embedding model under models/.
        #[arg(long, requires = "all")]
        keep_model: bool,
        /// With --all: keep config.toml (your settings).
        #[arg(long, requires = "all")]
        keep_config: bool,
        /// With --all: show exactly what would be removed, then exit without deleting.
        #[arg(long, requires = "all")]
        dry_run: bool,
        /// With --all: skip the typed confirmation (required in non-interactive use).
        #[arg(long, requires = "all")]
        yes: bool,
    },
    Doctor {
        #[arg(long, value_enum, default_value_t = DoctorTool::All)]
        tool: DoctorTool,
        #[arg(long)]
        deep: bool,
        #[arg(long)]
        json: bool,
    },
    /// Rewrite index/harness.db without its free pages and drop vector
    /// staging rows an installed non-semantic build never reads. Holds the
    /// index lock; needs free disk space of twice the live database size.
    Reclaim {
        #[arg(long)]
        json: bool,
        /// Also compress the complete 1 MiB frames of every raw stream. A nabu
        /// version before 0.1.15 cannot read sealed streams: run
        /// `nabu raw unseal` before you go back to one.
        #[arg(long)]
        seal_raw: bool,
    },
    /// Raw stream maintenance.
    Raw {
        #[command(subcommand)]
        command: RawCommand,
    },
    Mcp {
        #[command(subcommand)]
        command: McpCommand,
    },
}

impl Command {
    fn renders_errors_as_json(&self) -> bool {
        match self {
            Command::Search { format, .. } | Command::Show { format, .. } => {
                *format == OutputFormat::Json
            }
            Command::Sessions { json, .. } => *json,
            Command::Memory { command } => match command {
                MemoryCommand::List { json, .. } => *json,
                MemoryCommand::Show { format, .. } => *format == OutputFormat::Json,
                MemoryCommand::Sync { .. } => false,
            },
            Command::Doctor { json, .. } | Command::Reclaim { json, .. } => *json,
            Command::Raw {
                command: RawCommand::Unseal { json, .. },
            } => *json,
            Command::Mcp {
                command: McpCommand::Validate { json, .. },
            } => *json,
            _ => false,
        }
    }
}

#[derive(Debug, Subcommand)]
enum MemoryCommand {
    /// List captured memory files from the tools' own memory folders, newest
    /// capture first.
    List {
        #[arg(long, value_enum)]
        tool: Option<Tool>,
        #[arg(long, default_value_t = 50)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Read one captured memory file with its raw citation.
    Show {
        tool: Tool,
        /// Memory file path relative to the tool's memory root (e.g. MEMORY.md
        /// or sub/deep.md).
        name: String,
        /// Claude project slug (the projects/<id> folder name). Required for
        /// claude, whose memory is per-project; omit for codex/opencode.
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        redact: bool,
        #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
        format: OutputFormat,
    },
    /// Capture the tools' current memory folders into the store.
    Sync {
        #[arg(long, value_enum, default_value_t = MemoryTool::All)]
        tool: MemoryTool,
    },
}

#[derive(Debug, Subcommand)]
enum IngestCommand {
    Hook {
        #[arg(long)]
        tool: Tool,
    },
    /// Import the new lines of one Codex rollout file, then index them.
    /// Codex `Stop` and `SubagentStop` hooks start this in the background;
    /// run it by hand to repair one session.
    CodexRollout {
        /// Absolute path of `rollout-<timestamp>-<thread id>.jsonl`.
        #[arg(long)]
        path: PathBuf,
        /// Thread id the file name must carry.
        #[arg(long)]
        thread_id: String,
    },
    File {
        #[arg(long)]
        tool: Tool,
        #[arg(long, value_enum)]
        source: IngestSource,
        #[arg(long)]
        path: PathBuf,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum IngestSource {
    #[value(name = "backfill")]
    Backfill,
    #[value(name = "exec_json")]
    ExecJson,
    #[value(name = "app_server")]
    AppServer,
    #[value(name = "event_stream")]
    EventStream,
    #[value(name = "transcript_tail")]
    TranscriptTail,
}

impl IngestSource {
    fn source(self) -> Source {
        match self {
            IngestSource::Backfill => Source::Backfill,
            IngestSource::ExecJson => Source::ExecJson,
            IngestSource::AppServer => Source::AppServer,
            IngestSource::EventStream => Source::EventStream,
            IngestSource::TranscriptTail => Source::TranscriptTail,
        }
    }
}

#[derive(Debug, Subcommand)]
enum BenchCommand {
    Ingest {
        #[arg(long)]
        events: PathBuf,
        #[arg(long, default_value_t = 0)]
        seed_events: usize,
        #[arg(long, default_value_t = 1000)]
        iterations: usize,
        #[arg(long)]
        json_progress: bool,
    },
    Search {
        #[arg(long)]
        query: String,
        #[arg(long, default_value_t = 100)]
        iterations: usize,
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long)]
        json_progress: bool,
    },
}

#[derive(Debug, Subcommand)]
enum EmbedCommand {
    Status,
    Download {
        #[arg(long, default_value = "embeddinggemma-300m-q4")]
        model: String,
        #[arg(long)]
        yes: bool,
        #[arg(long)]
        json_progress: bool,
    },
    Prune {
        #[arg(long)]
        yes: bool,
        #[arg(long)]
        json_progress: bool,
    },
}

#[derive(Debug, Subcommand)]
enum RawCommand {
    /// Write sealed raw streams back to plain JSONL files: all of them, or
    /// one session. Needed before running a nabu version before 0.1.15.
    Unseal {
        #[arg(long)]
        session: Option<String>,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
enum McpCommand {
    Serve {
        #[arg(long, value_enum)]
        transport: McpTransport,
    },
    Install {
        tool: AgentTool,
        #[arg(long)]
        dry_run: bool,
    },
    Uninstall {
        tool: AgentTool,
        #[arg(long)]
        dry_run: bool,
    },
    Validate {
        tool: AgentTool,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum McpTransport {
    Stdio,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum BackfillTool {
    Codex,
    Claude,
    Opencode,
    Pi,
    All,
}

impl BackfillTool {
    fn selection(self) -> Option<Tool> {
        match self {
            BackfillTool::Codex => Some(Tool::Codex),
            BackfillTool::Claude => Some(Tool::Claude),
            BackfillTool::Opencode => Some(Tool::Opencode),
            BackfillTool::Pi => Some(Tool::Pi),
            BackfillTool::All => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum AgentTool {
    Codex,
    Claude,
    Opencode,
    Pi,
    All,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum MemoryTool {
    Codex,
    Claude,
    Opencode,
    Pi,
    All,
}

impl MemoryTool {
    fn selection(self) -> Option<Tool> {
        match self {
            MemoryTool::Codex => Some(Tool::Codex),
            MemoryTool::Claude => Some(Tool::Claude),
            MemoryTool::Opencode => Some(Tool::Opencode),
            MemoryTool::Pi => Some(Tool::Pi),
            MemoryTool::All => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum DoctorTool {
    Codex,
    Claude,
    Opencode,
    Pi,
    All,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum OutputFormat {
    Human,
    Json,
    Markdown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum SearchModeArg {
    Auto,
    Lexical,
    Hybrid,
}

impl From<SearchModeArg> for SearchMode {
    fn from(value: SearchModeArg) -> Self {
        match value {
            SearchModeArg::Auto => SearchMode::Auto,
            SearchModeArg::Lexical => SearchMode::Lexical,
            SearchModeArg::Hybrid => SearchMode::Hybrid,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ExportFormat {
    Jsonl,
    Markdown,
}

fn main() {
    let cli = Cli::parse();
    let render_errors_as_json = cli.renders_errors_as_json();
    if let Err(error) = run(cli) {
        let exit_code = cli_exit_code(&error);
        if render_errors_as_json {
            println!(
                "{}",
                serde_json::to_string_pretty(&json_error(&error)).unwrap_or_else(|_| {
                    "{\"ok\":false,\"error\":{\"code\":\"INTERNAL_ERROR\",\"message\":\"failed to render error\",\"recoverable\":false,\"hint\":\"Retry with human output.\",\"details\":{}}}".to_string()
                })
            );
        } else {
            eprintln!("{error}");
        }
        std::process::exit(exit_code);
    }
}

/// Spawn a detached, non-blocking incremental index of the freshly captured
/// delta. The child runs `nabu --home <home> index --once --no-embed
/// --single-flight`: `--no-embed` keeps the optional embedding pass — the only
/// slow stage — off the capture path, and `--single-flight` collapses
/// overlapping per-event triggers into one in-flight pass. stdio is detached so
/// the child outlives this short-lived hook process.
///
/// A spawn failure must never fail capture (the hook has already appended the
/// event), but it is reported to stderr rather than swallowed: otherwise the
/// final event of a session — for which no later hook fires to re-trigger —
/// could stay unindexed silently. The next captured event (in this or any later
/// session) re-scans the whole raw dir and drains the backlog.
fn spawn_background_index(home: &Path) {
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(error) => {
            eprintln!("nabu: could not locate executable to trigger indexing: {error}");
            return;
        }
    };
    if let Err(error) = std::process::Command::new(exe)
        .arg("--home")
        .arg(home)
        .arg("index")
        .arg("--once")
        .arg("--no-embed")
        .arg("--single-flight")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
    {
        eprintln!("nabu: failed to spawn background index (run `nabu index --once`): {error}");
    }
}

/// Start `nabu ingest codex-rollout` for one rollout in a detached child, so
/// reading the rollout and indexing it never delay the Codex turn.
fn spawn_background_rollout_reconcile(home: &Path, rollout: &CodexRollout) {
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(error) => {
            eprintln!("nabu: could not locate executable to reconcile Codex rollout: {error}");
            return;
        }
    };
    if let Err(error) = std::process::Command::new(exe)
        .arg("--home")
        .arg(home)
        .arg("ingest")
        .arg("codex-rollout")
        .arg("--path")
        .arg(rollout.path())
        .arg("--thread-id")
        .arg(rollout.thread_id())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
    {
        eprintln!(
            "nabu: failed to start Codex rollout reconcile for {}: {error}",
            rollout.path().display()
        );
    }
}

/// Synthetic session id for hook payloads that failed to parse. Grouping them
/// under one name (rather than a random one per occurrence) keeps parse
/// failures out of the way of real sessions while still landing in a single,
/// greppable raw file instead of being dropped.
const HOOK_PARSE_ERROR_SESSION_ID: &str = "hook-parse-error";

/// Parse raw hook stdin into a payload `ingest_hook_event` can append.
///
/// Live hook ingest must never break the calling agent (see the `Error::Io`
/// handling around its call site) and must never silently drop a capture
/// either. Malformed or truncated JSON is therefore wrapped in the same
/// synthetic `"type": "parse_error"` shape backfill uses for unreadable
/// native lines, tagged with a fixed session id so it can still be ingested
/// (a real session id can't be recovered from unparseable input).
fn hook_stdin_payload(input: &str) -> Value {
    match serde_json::from_str(input) {
        Ok(payload) => payload,
        Err(error) => {
            let mut payload = malformed_native_payload(Path::new("<stdin>"), 0, input, error);
            if let Value::Object(map) = &mut payload {
                map.insert(
                    "session_id".to_string(),
                    Value::String(HOOK_PARSE_ERROR_SESSION_ID.to_string()),
                );
            }
            payload
        }
    }
}

fn run(cli: Cli) -> nabu_core::Result<()> {
    let Cli { home, command } = cli;
    let home = resolve_home(home)?;

    match command {
        Command::Init => {
            let report = init_home(&home)?;
            println!("initialized {}", report.home.display());
        }
        Command::Wizard => {
            wizard::run_wizard(&home)?;
        }
        Command::Ingest {
            command: IngestCommand::Hook { tool },
        } => {
            let mut input = String::new();
            std::io::stdin()
                .read_to_string(&mut input)
                .map_err(|source| Error::Io {
                    path: PathBuf::from("<stdin>"),
                    source,
                })?;
            let payload = hook_stdin_payload(&input);
            let rollout_claims = match tool {
                Tool::Codex => codex_rollouts_for_hook(&payload),
                Tool::Claude | Tool::Opencode | Tool::Pi => Vec::new(),
            };
            match ingest_hook_events(&home, tool, payload) {
                Ok(reports) => {
                    let appended = reports.iter().filter(|report| report.appended).count();
                    if appended > 0 {
                        // Capture must stay non-blocking: trigger an incremental
                        // index of the just-appended delta in a detached child
                        // and return immediately. Indexing latency never lands on
                        // the hook (and thus the prompt) path. Single-flight in the
                        // child collapses concurrent per-event triggers into one
                        // in-flight pass.
                        spawn_background_index(&home);
                    }
                    // Hook stdout is a control and context channel, not a log.
                    // A successful capture has no decision or context to send
                    // back to the calling agent, so keep stdout empty. This is
                    // also the valid continue result for Codex Stop hooks.
                }
                Err(error @ Error::Io { .. }) => {
                    eprintln!("{error}");
                }
                Err(error) => return Err(error),
            }
            for claim in rollout_claims {
                match claim {
                    CodexRolloutClaim::Accepted(rollout) => {
                        spawn_background_rollout_reconcile(&home, &rollout)
                    }
                    CodexRolloutClaim::Rejected(rejection) => {
                        eprintln!("nabu: skipped Codex rollout reconcile: {rejection}")
                    }
                }
            }
        }
        Command::Ingest {
            command: IngestCommand::CodexRollout { path, thread_id },
        } => {
            let rollout = CodexRollout::parse(path, &thread_id)
                .map_err(|rejection| Error::Validation(rejection.to_string()))?;
            match reconcile_codex_rollout(&home, &rollout)? {
                CodexRolloutReconcile::Imported {
                    appended_events,
                    discontinuities,
                } => {
                    if appended_events > 0 || discontinuities > 0 {
                        let index_options = IndexOptions {
                            embed: false,
                            sync_memory: false,
                        };
                        let _outcome: SingleFlightOutcome =
                            index_once_single_flight(&home, index_options)?;
                    }
                    println!(
                        "imported {} new events from {}",
                        appended_events,
                        rollout.path().display()
                    );
                }
                CodexRolloutReconcile::SourceMissing => {
                    println!(
                        "rollout {} no longer exists; nothing imported",
                        rollout.path().display()
                    );
                }
            }
        }
        Command::Ingest {
            command: IngestCommand::File { tool, source, path },
        } => {
            let report = ingest_file(&home, tool, source.source(), &path)?;
            println!(
                "ingested {} events from {}",
                report.appended_events,
                path.display()
            );
        }
        Command::Index {
            once,
            watch,
            no_embed,
            json_progress,
            single_flight,
        } => {
            let progress = ProgressEmitter::new(json_progress);
            // Explicit `index --once` refreshes memory captures. Watch ticks
            // and hook single-flight passes never walk the memory tree — use
            // `nabu memory sync` (or a fresh --once) to recapture.
            let index_options = IndexOptions {
                embed: !no_embed,
                sync_memory: once && !single_flight && !watch,
            };
            if single_flight {
                if !once {
                    return Err(Error::Validation(
                        "index --single-flight requires --once".to_string(),
                    ));
                }
                if watch {
                    return Err(Error::Validation(
                        "index --single-flight cannot be combined with --watch".to_string(),
                    ));
                }
                progress.emit("index", "index", "started", 0, None, "starting index pass");
                match index_once_single_flight(&home, index_options)? {
                    SingleFlightOutcome::Ran(report) => {
                        progress.emit(
                            "index",
                            "index",
                            "completed",
                            report.indexed_events,
                            None,
                            "index pass completed",
                        );
                        println!("indexed {} new events", report.indexed_events);
                    }
                    SingleFlightOutcome::Skipped => {
                        progress.emit(
                            "index",
                            "index",
                            "skipped",
                            0,
                            None,
                            "another index pass is already running",
                        );
                        println!("skipped: another index pass is already running");
                    }
                }
                return Ok(());
            }
            if watch {
                loop {
                    progress.emit("index", "index", "started", 0, None, "starting index pass");
                    let report =
                        index_once_with_options_and_progress(&home, index_options, |event| {
                            progress.emit_embedding_index(event)
                        })?;
                    progress.emit(
                        "index",
                        "index",
                        "completed",
                        report.indexed_events,
                        None,
                        "index pass completed",
                    );
                    std::thread::sleep(Duration::from_secs(2));
                }
            }
            if !once {
                return Err(Error::Validation(
                    "index requires --once or --watch".to_string(),
                ));
            }
            progress.emit("index", "index", "started", 0, None, "starting index pass");
            let report = index_once_with_options_and_progress(&home, index_options, |event| {
                progress.emit_embedding_index(event)
            })?;
            progress.emit(
                "index",
                "index",
                "completed",
                report.indexed_events,
                None,
                "index pass completed",
            );
            println!("indexed {} new events", report.indexed_events);
        }
        Command::Backfill {
            tool,
            path,
            since,
            dry_run,
            json_progress,
        } => {
            if dry_run {
                let report = run_backfill_dry_run_command(
                    &home,
                    tool,
                    path.as_deref(),
                    since.as_deref(),
                    ProgressEmitter::new(json_progress),
                )?;
                println!("{}", serde_json::to_string_pretty(&report)?);
                return Ok(());
            }
            let report = run_backfill_command(
                &home,
                tool,
                path.as_deref(),
                since.as_deref(),
                ProgressEmitter::new(json_progress),
            )?;
            println!(
                "backfilled {} source files, appended {} events, wrote {} checkpoints, emitted {} discontinuities",
                report.source_files,
                report.appended_events,
                report.checkpoint_files,
                report.discontinuities
            );
        }
        Command::Embed { command } => run_embed_command(&home, command)?,
        Command::Bench { command } => run_bench_command(&home, command)?,
        Command::Install { tool, dry_run } => match tool {
            AgentTool::Claude => {
                let report = install_claude(&home, dry_run)?;
                print_config_change(&report);
            }
            AgentTool::All => {
                for report in [
                    install_codex(&home, dry_run)?,
                    install_claude(&home, dry_run)?,
                    install_opencode(&home, dry_run)?,
                    install_pi(&home, dry_run)?,
                ] {
                    print_config_change(&report);
                }
            }
            AgentTool::Opencode => {
                let report = install_opencode(&home, dry_run)?;
                print_config_change(&report);
            }
            AgentTool::Codex => {
                let report = install_codex(&home, dry_run)?;
                print_config_change(&report);
            }
            AgentTool::Pi => {
                let report = install_pi(&home, dry_run)?;
                print_config_change(&report);
            }
        },
        Command::Uninstall { tool, dry_run } => match tool {
            AgentTool::Claude => {
                let report = uninstall_claude(&home, dry_run)?;
                print_config_change(&report);
            }
            AgentTool::All => {
                for report in [
                    uninstall_codex(&home, dry_run)?,
                    uninstall_claude(&home, dry_run)?,
                    uninstall_opencode(&home, dry_run)?,
                    uninstall_pi(&home, dry_run)?,
                ] {
                    print_config_change(&report);
                }
            }
            AgentTool::Opencode => {
                let report = uninstall_opencode(&home, dry_run)?;
                print_config_change(&report);
            }
            AgentTool::Codex => {
                let report = uninstall_codex(&home, dry_run)?;
                print_config_change(&report);
            }
            AgentTool::Pi => {
                let report = uninstall_pi(&home, dry_run)?;
                print_config_change(&report);
            }
        },
        Command::Search {
            query,
            tool,
            session,
            cwd,
            since,
            canonical_type,
            file,
            command,
            ref_filter,
            mode,
            corroborate,
            expand_concepts,
            limit,
            offset,
            full,
            include_deltas,
            no_dedupe,
            max_snippet_chars,
            format,
        } => {
            let page = search_history_page(
                &home,
                &query,
                SearchOptions {
                    tool,
                    session_id: session,
                    cwd,
                    since,
                    canonical_type,
                    file,
                    command,
                    ref_filter,
                    limit,
                    offset,
                    include_payload: full,
                    include_deltas,
                    dedupe: !no_dedupe,
                    max_snippet_chars,
                    mode: mode.into(),
                    corroborate,
                    expand_concepts,
                },
            )?;
            print_search_page(page, format)?;
        }
        Command::Show {
            tool,
            session_id,
            limit_events,
            after_raw_line,
            around_line,
            before,
            after,
            canonical_type,
            include_deltas,
            corroborate,
            redact,
            format,
        } => {
            let page = nabu_core::get_session_page(
                &home,
                tool,
                &session_id,
                SessionOptions {
                    limit_events,
                    after_raw_line,
                    around_raw_line: around_line,
                    before,
                    after,
                    include_deltas,
                    canonical_type,
                    redact,
                    corroborate,
                },
            )?;
            print_session_page(page, format)?;
        }
        Command::Sessions { tool, limit, json } => {
            let sessions = list_sessions(&home, tool, None, None, limit)?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({ "sessions": sessions }))?
                );
            } else if sessions.is_empty() {
                println!("no captured sessions");
            } else {
                for session in sessions {
                    let started = session.started_at.as_deref().unwrap_or("unknown");
                    let updated = session.updated_at.as_deref().unwrap_or("unknown");
                    println!(
                        "{}:{}  events={}  started={}  updated={}  raw={}",
                        session.tool,
                        session.session_id,
                        session.event_count,
                        started,
                        updated,
                        session.raw_file
                    );
                }
            }
        }
        Command::Tail {
            tool,
            session_id,
            follow,
        } => {
            if follow {
                follow_session_jsonl(&home, tool, &session_id)?;
            } else {
                print!(
                    "{}",
                    export_session_jsonl_with_options(&home, tool, &session_id, false)?
                );
            }
        }
        Command::Export {
            tool,
            session_id,
            format,
            redact,
        } => match format {
            ExportFormat::Jsonl => {
                print!(
                    "{}",
                    export_session_jsonl_with_options(&home, tool, &session_id, redact)?
                );
            }
            ExportFormat::Markdown => {
                print!(
                    "{}",
                    export_session_markdown_with_options(&home, tool, &session_id, redact)?
                );
            }
        },
        Command::Purge {
            session,
            before,
            all,
            keep_model,
            keep_config,
            dry_run,
            yes,
        } => {
            if all {
                if session.is_some() || before.is_some() {
                    return Err(Error::Validation(
                        "`--all` cannot be combined with --session or --before".to_string(),
                    ));
                }
                run_purge_all(&home, keep_model, keep_config, dry_run, yes)?;
            } else {
                let report = match (session, before) {
                    (Some(session), None) => {
                        let (tool, session_id) = parse_session_selector(&session)?;
                        purge_session(&home, tool, session_id)?
                    }
                    (None, Some(before)) => purge_before(&home, &before)?,
                    _ => {
                        return Err(Error::Validation(
                            "purge requires exactly one of --session TOOL:SESSION_ID, --before DATE_OR_DURATION, or --all"
                                .to_string(),
                        ))
                    }
                };
                println!("{}", serde_json::to_string_pretty(&report)?);
                // stderr keeps stdout a single JSON document.
                eprintln!("{PURGE_RECLAIM_HINT}");
            }
        }
        Command::Reclaim {
            json: as_json,
            seal_raw,
        } => {
            let sealing = match seal_raw {
                true => nabu_core::RawSealing::Seal,
                false => nabu_core::RawSealing::Keep,
            };
            let report = nabu_core::reclaim_index_with(&home, sealing)?;
            match as_json {
                true => println!(
                    "{}",
                    serde_json::to_string_pretty(&json_success(serde_json::to_value(report)?))?
                ),
                false => print_reclaim_report(&report),
            }
        }
        Command::Raw {
            command:
                RawCommand::Unseal {
                    session,
                    json: as_json,
                },
        } => {
            let scope = match session.as_deref() {
                Some(selector) => {
                    let (tool, session_id) = parse_session_selector(selector)?;
                    nabu_core::UnsealScope::Session {
                        tool,
                        session_id: session_id.to_string(),
                    }
                }
                None => nabu_core::UnsealScope::AllStreams,
            };
            let report = nabu_core::unseal_raw(&home, scope)?;
            match as_json {
                true => println!(
                    "{}",
                    serde_json::to_string_pretty(&json_success(serde_json::to_value(report)?))?
                ),
                false => println!(
                    "nabu raw unseal\n  streams unsealed:  {}\n  already plain:     {}\n  bytes written:     {}",
                    report.streams_unsealed, report.streams_already_plain, report.bytes_written
                ),
            }
        }
        Command::Doctor {
            tool,
            deep,
            json: as_json,
        } => {
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json_success(doctor_json_data(
                        &home, tool, deep
                    )?))?
                );
            } else {
                let report = doctor_with_options(&home, deep);
                println!("level={}", report.level);
                println!("integrity={}", report.integrity);
                println!("storage.ok={}", report.storage.ok);
                println!("index.ok={}", report.index.ok);
                println!("backfill.ok={}", report.backfill.ok);
                println!("capture.ok={}", report.capture.ok);
                print_tool_doctor_human(&home, tool)?;
            }
        }
        Command::Mcp { command } => run_mcp_command(&home, command)?,
        Command::Memory { command } => run_memory_command(&home, command)?,
    }

    Ok(())
}

/// Printed after a successful `purge --session` or `purge --before`: purge
/// frees pages inside the database file but does not shrink the file.
const PURGE_RECLAIM_HINT: &str = "Run nabu reclaim to return the freed space to the disk.";

fn run_mcp_command(home: &Path, command: McpCommand) -> nabu_core::Result<()> {
    match command {
        McpCommand::Serve { transport } => match transport {
            McpTransport::Stdio => nabu_mcp::serve_stdio(home.to_path_buf())?,
        },
        McpCommand::Install { tool, dry_run } => {
            for report in mcp_apply_all(home, tool, McpConfigAction::Install, dry_run)? {
                print_config_change(&report);
            }
        }
        McpCommand::Uninstall { tool, dry_run } => {
            for report in mcp_apply_all(home, tool, McpConfigAction::Uninstall, dry_run)? {
                print_config_change(&report);
            }
        }
        McpCommand::Validate {
            tool,
            json: as_json,
        } => {
            let value = mcp_validate_all(home, tool)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&json_success(value))?);
            } else {
                println!("{}", value);
            }
        }
    }
    Ok(())
}

fn run_memory_command(home: &Path, command: MemoryCommand) -> nabu_core::Result<()> {
    match command {
        MemoryCommand::List { tool, limit, json } => {
            let page = list_memories(home, tool, limit)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&page)?);
            } else if page.memories.is_empty() {
                println!(
                    "no captured memory files (run `nabu memory sync` followed by `nabu index --once` to capture the tools' memory folders)"
                );
            } else {
                println!("advisory: {}", page.advisory);
                for memory in page.memories {
                    let project = memory
                        .project
                        .as_deref()
                        .map(|project| format!("{project}/"))
                        .unwrap_or_default();
                    println!(
                        "{}:{}{}  ({} B, modified {}, captured {})",
                        memory.tool,
                        project,
                        memory.name,
                        memory.size,
                        memory.modified_at.as_deref().unwrap_or("unknown"),
                        memory.captured_at
                    );
                    println!("  native: {}", memory.native_path);
                    println!("  raw: {}:{}", memory.raw_file, memory.raw_line);
                }
            }
        }
        MemoryCommand::Show {
            tool,
            name,
            project,
            redact,
            format,
        } => {
            // Core get_memory validates tool/project pairing; pass through as-is.
            let mut content = get_memory(home, tool, project.as_deref(), &name)?;
            if redact {
                content.content = redact_export_text(&content.content);
            }
            match format {
                OutputFormat::Json => {
                    println!("{}", serde_json::to_string_pretty(&content)?);
                }
                OutputFormat::Markdown => {
                    print!("{}", content.content);
                    if !content.content.ends_with('\n') {
                        println!();
                    }
                }
                OutputFormat::Human => {
                    let project = content
                        .project
                        .as_deref()
                        .map(|project| format!("{project}:"))
                        .unwrap_or_default();
                    println!("{}:{}{}", content.tool, project, content.name);
                    println!("  native: {}", content.native_path);
                    println!(
                        "  modified: {}",
                        content.modified_at.as_deref().unwrap_or("unknown")
                    );
                    println!("  captured: {}", content.captured_at);
                    println!("  raw: {}:{}", content.raw_file, content.raw_line);
                    if redact {
                        println!("  redacted: true");
                    }
                    println!("  advisory: {}", content.advisory);
                    println!("---");
                    print!("{}", content.content);
                    if !content.content.ends_with('\n') {
                        println!();
                    }
                }
            }
        }
        MemoryCommand::Sync { tool } => {
            let mut discovered = 0usize;
            let mut appended = 0usize;
            for candidate in Tool::all() {
                if let Some(selected) = tool.selection() {
                    if selected != candidate {
                        continue;
                    }
                }
                let report = sync_memory(home, candidate)?;
                discovered += report.discovered;
                appended += report.appended;
            }
            println!(
                "memory sync: discovered {discovered} file(s), appended {appended} new capture(s)"
            );
            if appended > 0 {
                println!("run `nabu index --once` to make them searchable and readable");
            }
        }
    }
    Ok(())
}

fn run_embed_command(home: &Path, command: EmbedCommand) -> nabu_core::Result<()> {
    match command {
        EmbedCommand::Status => {
            println!(
                "{}",
                serde_json::to_string_pretty(&json_success(serde_json::to_value(
                    embedding_model_status(home)
                )?))?
            );
        }
        EmbedCommand::Download {
            model,
            yes,
            json_progress,
        } => {
            let progress = ProgressEmitter::new(json_progress);
            progress.emit(
                "embed.download",
                "model_acquisition",
                "started",
                0,
                Some(1),
                "checking model acquisition request",
            );
            if model != "embeddinggemma-300m-q4" {
                progress.emit(
                    "embed.download",
                    "model_acquisition",
                    "failed",
                    0,
                    Some(1),
                    "unsupported model",
                );
                return Err(Error::Validation(format!(
                    "unsupported embedding model: {model}"
                )));
            }
            let disclosure = embedding_model_disclosure(home, &model)?;
            progress.emit_embedding_download_disclosure(&disclosure);
            if !yes {
                progress.emit(
                    "embed.download",
                    "model_acquisition",
                    "failed",
                    0,
                    Some(1),
                    "explicit consent required",
                );
                return Err(Error::Validation(
                        "embed download requires --yes after reviewing the printed model license and measured footprint"
                            .to_string(),
                    ));
            }
            let report =
                download_embedding_model_with_progress(home, &model, |download_progress| {
                    progress.emit(
                        "embed.download",
                        "model_acquisition",
                        &download_progress.phase,
                        download_progress.downloaded_files,
                        Some(download_progress.total_files),
                        &download_progress.file,
                    );
                })?;
            progress.emit(
                "embed.download",
                "model_acquisition",
                "completed",
                report.downloaded_files,
                Some(report.total_files),
                "model cache ready",
            );
            println!(
                "{}",
                serde_json::to_string_pretty(&json_success(serde_json::to_value(report)?))?
            );
        }
        EmbedCommand::Prune { yes, json_progress } => {
            let progress = ProgressEmitter::new(json_progress);
            progress.emit(
                "embed.prune",
                "model_cache",
                "started",
                0,
                Some(1),
                "preparing model-cache prune",
            );
            if !yes {
                progress.emit(
                    "embed.prune",
                    "model_cache",
                    "failed",
                    0,
                    Some(1),
                    "explicit consent required",
                );
                return Err(Error::Validation(
                    "embed prune requires --yes because it removes local model cache files"
                        .to_string(),
                ));
            }
            let footprint = prune_embedding_cache(home)?;
            progress.emit(
                "embed.prune",
                "model_cache",
                "completed",
                1,
                Some(1),
                "model cache pruned",
            );
            println!(
                "{}",
                serde_json::to_string_pretty(&json_success(serde_json::to_value(footprint)?))?
            );
        }
    }
    Ok(())
}

fn run_bench_command(home: &Path, command: BenchCommand) -> nabu_core::Result<()> {
    match command {
        BenchCommand::Ingest {
            events,
            seed_events,
            iterations,
            json_progress,
        } => {
            let progress = ProgressEmitter::new(json_progress);
            progress.emit(
                "bench.ingest",
                "bench",
                "started",
                0,
                Some(iterations),
                "starting ingest benchmark",
            );
            let report = run_ingest_bench(&events, seed_events, iterations)?;
            progress.emit(
                "bench.ingest",
                "bench",
                "completed",
                iterations,
                Some(iterations),
                "ingest benchmark completed",
            );
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        BenchCommand::Search {
            query,
            iterations,
            limit,
            json_progress,
        } => {
            let progress = ProgressEmitter::new(json_progress);
            progress.emit(
                "bench.search",
                "bench",
                "started",
                0,
                Some(iterations),
                "starting search benchmark",
            );
            let report = run_search_bench(home, &query, iterations, limit)?;
            progress.emit(
                "bench.search",
                "bench",
                "completed",
                iterations,
                Some(iterations),
                "search benchmark completed",
            );
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum McpConfigAction {
    Install,
    Uninstall,
}

fn parse_session_selector(selector: &str) -> nabu_core::Result<(Tool, &str)> {
    let Some((tool, session_id)) = selector.split_once(':') else {
        return Err(Error::Validation(
            "--session must use TOOL:SESSION_ID".to_string(),
        ));
    };
    if session_id.is_empty() {
        return Err(Error::Validation(
            "session id must not be empty".to_string(),
        ));
    }
    Ok((Tool::from_str(tool)?, session_id))
}

fn uninstall_all(home: &Path, dry_run: bool) -> nabu_core::Result<[ConfigChangeReport; 3]> {
    Ok([
        uninstall_codex(home, dry_run)?,
        uninstall_claude(home, dry_run)?,
        uninstall_opencode(home, dry_run)?,
    ])
}

/// Orchestrate a full removal: preview (store + hooks), consent, then execute.
/// The store wipe is the closed-allowlist [`purge_all`]; hook removal reuses the
/// contracted uninstall path. Hooks are removed before the store so capture
/// stops before its data goes.
fn run_purge_all(
    home: &Path,
    keep_model: bool,
    keep_config: bool,
    dry_run: bool,
    yes: bool,
) -> nabu_core::Result<()> {
    let preview = purge_all(
        home,
        PurgeAllOptions {
            keep_model,
            keep_config,
            dry_run: true,
        },
    )?;
    let hook_previews = uninstall_all(home, true)?;
    print_purge_all_preview(&preview, &hook_previews);

    if dry_run {
        println!("\ndry run — nothing was removed.");
        return Ok(());
    }

    if !yes {
        if !std::io::stdin().is_terminal() {
            return Err(Error::Validation(
                "purge --all needs confirmation; re-run with --yes in a non-interactive context"
                    .to_string(),
            ));
        }
        print!("\nType \"purge\" to remove everything above (anything else aborts): ");
        std::io::stdout().flush().map_err(|source| Error::Io {
            path: PathBuf::from("<stdout>"),
            source,
        })?;
        let mut answer = String::new();
        std::io::stdin()
            .read_line(&mut answer)
            .map_err(|source| Error::Io {
                path: PathBuf::from("<stdin>"),
                source,
            })?;
        if answer.trim() != "purge" {
            println!("aborted — nothing removed.");
            return Ok(());
        }
    }

    println!("\nremoving integrations...");
    for report in uninstall_all(home, false)? {
        println!(
            "  {:<9} {}",
            report.tool,
            if report.changed {
                "removed"
            } else {
                "not installed"
            }
        );
    }
    let report = purge_all(
        home,
        PurgeAllOptions {
            keep_model,
            keep_config,
            dry_run: false,
        },
    )?;
    print_purge_all_result(&report);
    Ok(())
}

fn follow_session_jsonl(home: &Path, tool: Tool, session_id: &str) -> nabu_core::Result<()> {
    let path = canonical_raw_path(home, tool, session_id);
    let mut position = 0u64;
    let mut line = String::new();
    loop {
        match File::open(&path) {
            Ok(mut file) => {
                let len = file
                    .metadata()
                    .map_err(|source| Error::Io {
                        path: path.clone(),
                        source,
                    })?
                    .len();
                // The file shrank (truncated) or was replaced (rotated) since the
                // last read: the saved position is past EOF, so restart from the
                // top instead of seeking past the end and streaming nothing.
                if len < position {
                    position = 0;
                }
                file.seek(SeekFrom::Start(position))
                    .map_err(|source| Error::Io {
                        path: path.clone(),
                        source,
                    })?;
                let mut reader = BufReader::new(file);
                loop {
                    line.clear();
                    let bytes_read = reader.read_line(&mut line).map_err(|source| Error::Io {
                        path: path.clone(),
                        source,
                    })?;
                    if bytes_read == 0 {
                        break;
                    }
                    print!("{line}");
                    position += bytes_read as u64;
                }
                std::io::stdout().flush().map_err(|source| Error::Io {
                    path: PathBuf::from("<stdout>"),
                    source,
                })?;
            }
            Err(source) if source.kind() == std::io::ErrorKind::NotFound => {}
            Err(source) => {
                return Err(Error::Io {
                    path: path.clone(),
                    source,
                })
            }
        }
        std::thread::sleep(Duration::from_secs(1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backfill::backfill_opencode_server_api_if_configured;
    use crate::jsonc_edit::jsonc_to_json_value;
    use crate::mcp_config::{
        add_claude_mcp, add_codex_mcp_block, add_opencode_mcp, mcp_apply_opencode,
        mcp_validation_status, opencode_mcp_entry_installed,
    };
    use crate::testsupport::{env_lock, file_mode, set_mode, EnvGuard};
    use nabu_core::{search_history, EmbeddingIndexProgress, EmbeddingModelDisclosure};
    use serde_json::json;
    use std::fs;
    use tempfile::tempdir;

    #[test]
    fn parsed_command_controls_json_error_rendering_not_raw_argv() {
        let literal_query = Cli::try_parse_from(["nabu", "search", "--", "--json"]).unwrap();
        assert!(!literal_query.renders_errors_as_json());

        let json_search =
            Cli::try_parse_from(["nabu", "search", "needle", "--format", "json"]).unwrap();
        assert!(json_search.renders_errors_as_json());

        let json_doctor = Cli::try_parse_from(["nabu", "doctor", "--json"]).unwrap();
        assert!(json_doctor.renders_errors_as_json());

        let json_mcp = Cli::try_parse_from(["nabu", "mcp", "validate", "all", "--json"]).unwrap();
        assert!(json_mcp.renders_errors_as_json());
    }

    #[test]
    fn hook_stdin_payload_passes_through_valid_json_unchanged() {
        let payload = hook_stdin_payload(
            r#"{"session_id":"s1","hook_event_name":"UserPromptSubmit","prompt":"hi"}"#,
        );
        assert_eq!(payload["session_id"], "s1");
        assert_eq!(payload["hook_event_name"], "UserPromptSubmit");
    }

    #[test]
    fn hook_stdin_payload_wraps_malformed_json_as_parse_error() {
        let payload = hook_stdin_payload("{not json");

        assert_eq!(payload["type"], "parse_error");
        assert_eq!(payload["raw_line"], "{not json");
        assert_eq!(payload["session_id"], HOOK_PARSE_ERROR_SESSION_ID);
        assert!(payload["parse_error"].is_string());
    }

    #[test]
    fn hook_ingest_never_drops_malformed_stdin_payload() {
        // Mirrors backfill's fidelity contract: unparseable input is captured
        // as a synthetic parse_error event instead of aborting the hook.
        let temp = tempdir().unwrap();
        let home = temp.path().join("home");
        init_home(&home).unwrap();

        let payload = hook_stdin_payload("{ this is not valid json");
        let report = ingest_hook_event(&home, Tool::Claude, payload).unwrap();

        assert!(report.appended);
        assert_eq!(report.session_id, HOOK_PARSE_ERROR_SESSION_ID);
        let raw = fs::read_to_string(&report.raw_file).unwrap();
        assert!(raw.contains("parse_error"));
        assert!(raw.contains("this is not valid json"));

        // The capture is real, not just written to a file: it survives a
        // normal index pass without erroring.
        index_once(&home).unwrap();
    }

    #[test]
    fn human_progress_renderer_includes_terminal_status_and_counts() {
        let rendered = ProgressEmitter::new(false).render(
            "index",
            "index",
            "completed",
            42,
            Some(42),
            "index pass completed",
        );

        assert_eq!(
            rendered,
            "progress operation=index phase=index status=completed items=42/42 message=index pass completed"
        );
    }

    #[test]
    fn json_progress_renderer_emits_ndjson_object_shape() {
        let rendered = ProgressEmitter::new(true).render(
            "embed.download",
            "model_acquisition",
            "failed",
            0,
            Some(1),
            "semantic backend unavailable in this build",
        );
        assert!(!rendered.contains('\n'));

        let payload: Value = serde_json::from_str(&rendered).unwrap();
        assert_eq!(payload["schema_version"], 1);
        assert_eq!(payload["operation"], "embed.download");
        assert_eq!(payload["phase"], "model_acquisition");
        assert_eq!(payload["status"], "failed");
        assert_eq!(payload["processed"], 0);
        assert_eq!(payload["total"], 1);
        assert_eq!(payload["unit"], "items");
        assert_eq!(
            payload["message"],
            "semantic backend unavailable in this build"
        );
        assert!(payload["timestamp"].as_str().unwrap().ends_with('Z'));
    }

    #[test]
    fn embedding_progress_renderer_includes_rate_eta_and_tuning() {
        let progress = EmbeddingIndexProgress {
            phase: "embedding".to_string(),
            status: "running".to_string(),
            embedded_units: 4096,
            total_units: 10_000,
            units_per_second: 512.25,
            eta_seconds: Some(12),
            batch_size: 64,
            write_chunk_size: 2048,
            intra_threads: 8,
        };

        let human = ProgressEmitter::new(false).render_embedding_index(&progress);
        assert_eq!(
            human,
            "progress operation=embed.index phase=embedding status=running units=4096/10000 rate=512.2/s eta=12s threads=8 batch=64 write_chunk=2048"
        );

        let rendered = ProgressEmitter::new(true).render_embedding_index(&progress);
        let payload: Value = serde_json::from_str(&rendered).unwrap();
        assert_eq!(payload["operation"], "embed.index");
        assert_eq!(payload["unit"], "units");
        assert_eq!(payload["processed"], 4096);
        assert_eq!(payload["total"], 10_000);
        assert_eq!(payload["units_per_second"], 512.25);
        assert_eq!(payload["eta_seconds"], 12);
        assert_eq!(payload["batch_size"], 64);
        assert_eq!(payload["write_chunk_size"], 2048);
        assert_eq!(payload["intra_threads"], 8);
    }

    #[test]
    fn embedding_plan_renderer_discloses_cpu_cost_and_no_embed_escape_hatch() {
        let progress = EmbeddingIndexProgress {
            phase: "embedding_plan".to_string(),
            status: "ready".to_string(),
            embedded_units: 0,
            total_units: 273_000,
            units_per_second: 0.0,
            eta_seconds: None,
            batch_size: 128,
            write_chunk_size: 2048,
            intra_threads: 10,
        };

        let human = ProgressEmitter::new(false).render_embedding_index(&progress);
        assert!(human.contains("phase=embedding_plan"));
        assert!(human.contains("273000 unembedded units"));
        assert!(human.contains("one-time CPU-intensive local pass"));
        assert!(human.contains("--no-embed"));

        let rendered = ProgressEmitter::new(true).render_embedding_index(&progress);
        let payload: Value = serde_json::from_str(&rendered).unwrap();
        assert_eq!(payload["operation"], "embed.index");
        assert_eq!(payload["phase"], "embedding_plan");
        assert_eq!(payload["status"], "ready");
        assert_eq!(payload["total"], 273_000);
        assert!(payload["message"].as_str().unwrap().contains("--no-embed"));
    }

    #[test]
    fn embedding_download_disclosure_renderer_lists_model_terms_and_footprint() {
        let disclosure = EmbeddingModelDisclosure {
            model_id: "embeddinggemma-300m-q4".to_string(),
            repository: "onnx-community/embeddinggemma-300m-ONNX".to_string(),
            cache_path: "/tmp/nabu/models/embeddinggemma-300m-q4".to_string(),
            total_files: 6,
            current_on_disk_bytes: 2048,
            model_present: false,
            license_summary: "Gemma Terms of Use: local model, explicit consent, no auto-download."
                .to_string(),
        };

        let human = ProgressEmitter::new(false).render_embedding_download_disclosure(&disclosure);
        assert_eq!(human.len(), 3);
        assert!(human[0].contains("operation=embed.download"));
        assert!(human[0].contains("phase=model_disclosure"));
        assert!(human[0].contains("embeddinggemma-300m-q4"));
        assert!(human[1].contains("Gemma Terms of Use"));
        assert!(human[2].contains("measured local footprint"));
        assert!(human[2].contains("2.0 KB"));

        let rendered = ProgressEmitter::new(true).render_embedding_download_disclosure(&disclosure);
        let payload: Value = serde_json::from_str(&rendered[0]).unwrap();
        assert_eq!(payload["operation"], "embed.download");
        assert_eq!(payload["phase"], "model_disclosure");
        assert_eq!(payload["status"], "info");
        assert_eq!(payload["total"], 6);
    }

    #[test]
    fn search_benchmark_reports_latency_gate() {
        let temp = tempdir().unwrap();
        let home = temp.path().join("home");
        init_home(&home).unwrap();
        ingest_hook_event(
            &home,
            Tool::Claude,
            json!({
                "session_id": "bench-search-session",
                "hook_event_name": "UserPromptSubmit",
                "message_id": "bench-search-1",
                "cwd": "/tmp/nabu-fixture",
                "project_root": "/tmp/nabu-fixture",
                "prompt": "bench search marker"
            }),
        )
        .unwrap();
        index_once(&home).unwrap();

        let report = run_search_bench(&home, "bench search marker", 2, 10).unwrap();

        assert_eq!(report["iterations"], 2);
        assert_eq!(report["result_count"], 1);
        assert!(report["p95_ms"].is_number());
        assert!(report["p95_under_200_ms"].is_boolean());
    }

    #[test]
    fn large_session_ingest_benchmark_exercises_seeded_append_paths() {
        let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let report = run_ingest_bench(&repo.join("fixtures/bench/events.jsonl"), 10_000, 3)
            .expect("large-session ingest bench should run");

        assert_eq!(report["mode"], "large_session");
        assert_eq!(report["seed_events"], 10_000);
        assert_eq!(report["iterations"], 3);
        assert!(report["new_event"]["p95_ms"].is_number());
        assert!(report["new_event"]["p99_ms"].is_number());
        assert!(report["duplicate_event"]["p95_ms"].is_number());
        assert!(report["duplicate_event"]["p99_ms"].is_number());
        assert!(report["new_event"]["p95_under_50_ms"].is_boolean());
        assert!(report["duplicate_event"]["p95_under_50_ms"].is_boolean());
    }

    #[test]
    fn opencode_server_api_backfill_fetches_configured_session_messages() {
        let _guard = env_lock();
        let temp = tempdir().unwrap();
        let harness_home = temp.path().join("harness-home");
        let opencode_root = temp.path().join("opencode");
        let session_id = "ddddddd4-dddd-4ddd-8ddd-ddddddddddd4";
        init_home(&harness_home).unwrap();
        fs::create_dir_all(opencode_root.join("storage/message").join(session_id)).unwrap();
        ingest_hook_event(
            &harness_home,
            Tool::Opencode,
            json!({
                "session_id": session_id,
                "hook_event_name": "message.updated",
                "id": "opencode-api-shared-message",
                "role": "assistant",
                "text": "opencode configured server shared marker"
            }),
        )
        .unwrap();

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = [0u8; 2048];
            let bytes = stream.read(&mut request).unwrap();
            let request = String::from_utf8_lossy(&request[..bytes]);
            assert!(request.contains(&format!("GET /session/{session_id}/message ")));
            let body = serde_json::to_string(&json!([
                {
                    "id": "opencode-api-shared-message",
                    "sessionID": session_id,
                    "role": "assistant",
                    "text": "opencode configured server shared marker"
                },
                {
                    "id": "opencode-api-gap-message",
                    "sessionID": session_id,
                    "role": "assistant",
                    "parts": [
                        {
                            "id": "opencode-api-gap-part",
                            "type": "text",
                            "text": "opencode configured server api marker"
                        }
                    ]
                }
            ]))
            .unwrap();
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(response.as_bytes()).unwrap();
        });

        fs::write(
            harness_home.join("config.toml"),
            format!(
                "schema_version = 1\n\n[opencode]\nserver_url = \"http://{}\"\n",
                address
            ),
        )
        .unwrap();
        let env_guard = EnvGuard::set([
            ("NABU_OPENCODE_URL", std::ffi::OsStr::new("")),
            ("TUPSHARRUM_OPENCODE_URL", std::ffi::OsStr::new("")),
        ]);

        let report =
            backfill_opencode_server_api_if_configured(&harness_home, &opencode_root, None)
                .unwrap();
        server.join().unwrap();

        assert_eq!(report.source_files, 1);
        assert_eq!(report.appended_events, 1);
        assert!(!harness_home.join("spool/opencode-api").exists());
        index_once(&harness_home).unwrap();
        let results =
            search_history(&harness_home, "opencode configured server api marker", 10).unwrap();
        // OR-semantics search (issue #1, P0 bug 1) also matches the pre-existing
        // "shared marker" event on the overlapping terms; the appended gap event
        // still ranks first since it satisfies every query term.
        assert!(results.iter().any(|result| result.session_id == session_id));
        assert_eq!(results[0].session_id, session_id);
        assert!(results[0].snippet.contains("api marker"));
        drop(env_guard);
    }

    #[test]
    fn opencode_server_api_backfill_skips_without_configured_url() {
        let _guard = env_lock();
        let temp = tempdir().unwrap();
        let harness_home = temp.path().join("harness-home");
        let opencode_root = temp.path().join("opencode");
        let session_id = "eeeeeee5-eeee-4eee-8eee-eeeeeeeeeee5";
        init_home(&harness_home).unwrap();
        fs::create_dir_all(opencode_root.join("storage/message").join(session_id)).unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let env_guard = EnvGuard::set([
            ("NABU_OPENCODE_URL", std::ffi::OsStr::new("")),
            ("TUPSHARRUM_OPENCODE_URL", std::ffi::OsStr::new("")),
        ]);

        let report =
            backfill_opencode_server_api_if_configured(&harness_home, &opencode_root, None)
                .unwrap();

        assert_eq!(report.source_files, 0);
        assert_eq!(report.appended_events, 0);
        assert!(matches!(
            listener.accept(),
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock
        ));
        drop(env_guard);
    }

    #[test]
    fn opencode_server_api_backfill_logs_and_continues_on_server_error() {
        let _guard = env_lock();
        let temp = tempdir().unwrap();
        let harness_home = temp.path().join("harness-home");
        let opencode_root = temp.path().join("opencode");
        let session_id = "fffffff6-ffff-4fff-8fff-fffffffffff6";
        init_home(&harness_home).unwrap();
        fs::create_dir_all(opencode_root.join("storage/message").join(session_id)).unwrap();

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let response =
                "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            stream.write_all(response.as_bytes()).unwrap();
        });
        fs::write(
            harness_home.join("config.toml"),
            format!(
                "schema_version = 1\n\n[opencode]\nserver_url = \"http://{}\"\n",
                address
            ),
        )
        .unwrap();
        let env_guard = EnvGuard::set([
            ("NABU_OPENCODE_URL", std::ffi::OsStr::new("")),
            ("TUPSHARRUM_OPENCODE_URL", std::ffi::OsStr::new("")),
        ]);

        let report =
            backfill_opencode_server_api_if_configured(&harness_home, &opencode_root, None)
                .unwrap();
        server.join().unwrap();

        assert_eq!(report.source_files, 0);
        assert_eq!(report.appended_events, 0);
        assert!(!canonical_raw_path(&harness_home, Tool::Opencode, session_id).exists());
        drop(env_guard);
    }

    #[test]
    fn doctor_json_reports_codex_and_opencode_parity_shape() {
        let _guard = env_lock();
        let temp = tempdir().unwrap();
        let harness_home = temp.path().join("harness-home");
        let fake_home = temp.path().join("home");
        let fake_bin = temp.path().join("bin");
        let codex_home = temp.path().join("codex");
        let opencode_config = temp.path().join("opencode-config");
        init_home(&harness_home).unwrap();
        fs::create_dir_all(&fake_home).unwrap();
        fs::create_dir_all(&fake_bin).unwrap();
        fs::create_dir_all(&codex_home).unwrap();
        fs::create_dir_all(&opencode_config).unwrap();
        fs::write(
            harness_home.join("config.toml"),
            "schema_version = 1\n\n[opencode]\nserver_url = \"http://127.0.0.1:4096\"\n",
        )
        .unwrap();
        let env_guard = EnvGuard::set([
            ("HOME", fake_home.as_os_str()),
            ("CODEX_HOME", codex_home.as_os_str()),
            ("OPENCODE_CONFIG_DIR", opencode_config.as_os_str()),
            ("PATH", fake_bin.as_os_str()),
            ("NABU_OPENCODE_URL", std::ffi::OsStr::new("")),
            ("TUPSHARRUM_OPENCODE_URL", std::ffi::OsStr::new("")),
        ]);
        install_codex(&harness_home, false).unwrap();
        install_opencode(&harness_home, false).unwrap();
        ingest_hook_event(
            &harness_home,
            Tool::Codex,
            json!({
                "session_id": "doctor-codex-session",
                "hook_event_name": "UserPromptSubmit",
                "message_id": "doctor-codex-1",
                "prompt": "doctor codex marker"
            }),
        )
        .unwrap();
        ingest_hook_event(
            &harness_home,
            Tool::Opencode,
            json!({
                "session_id": "doctor-opencode-session",
                "hook_event_name": "message.updated",
                "id": "doctor-opencode-1",
                "text": "doctor opencode marker"
            }),
        )
        .unwrap();
        index_once(&harness_home).unwrap();

        let codex = doctor_json_data(&harness_home, DoctorTool::Codex, false).unwrap();
        let opencode = doctor_json_data(&harness_home, DoctorTool::Opencode, false).unwrap();

        assert_eq!(
            codex.pointer("/tools/codex/hooks_installed"),
            Some(&json!(true))
        );
        assert_eq!(
            codex.pointer("/tools/codex/status"),
            Some(&json!("not_applicable"))
        );
        assert!(codex.pointer("/tools/codex/hooks_path").is_some());
        assert!(codex
            .pointer("/tools/codex/latest_captured_event/session_id")
            .is_some());
        assert_eq!(codex.pointer("/capture/ok"), Some(&json!(true)));
        assert_eq!(
            codex.pointer("/capture_freshness/codex/source_sessions"),
            Some(&json!(0))
        );
        assert_eq!(
            opencode.pointer("/tools/opencode/plugin_installed"),
            Some(&json!(true))
        );
        assert_eq!(
            opencode.pointer("/tools/opencode/status"),
            Some(&json!("not_applicable"))
        );
        assert_eq!(
            opencode.pointer("/tools/opencode/reconciliation_enabled"),
            Some(&json!(true))
        );
        assert!(opencode
            .pointer("/tools/opencode/latest_captured_event/session_id")
            .is_some());
        drop(env_guard);
    }

    #[test]
    fn default_backfill_scans_native_roots_for_all_tools() {
        let _guard = env_lock();
        let temp = tempdir().unwrap();
        let native = temp.path().join("native");
        let codex_home = native.join("codex-home");
        let claude_config = native.join("claude-config");
        let fake_home = native.join("home");
        fs::create_dir_all(codex_home.join("sessions")).unwrap();
        fs::create_dir_all(claude_config.join("projects")).unwrap();
        fs::create_dir_all(fake_home.join(".local/share/opencode/project")).unwrap();

        let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        fs::copy(
            repo.join("fixtures/codex/sessions/session_fixture.jsonl"),
            codex_home.join("sessions/session_fixture.jsonl"),
        )
        .unwrap();
        fs::copy(
            repo.join("fixtures/claude-code/transcript.jsonl"),
            claude_config.join("projects/transcript.jsonl"),
        )
        .unwrap();
        fs::copy(
            repo.join("fixtures/opencode/server_session_messages.json"),
            fake_home.join(".local/share/opencode/project/server_session_messages.json"),
        )
        .unwrap();

        let env_guard = EnvGuard::set([
            ("CODEX_HOME", codex_home.as_os_str()),
            ("CLAUDE_CONFIG_DIR", claude_config.as_os_str()),
            ("HOME", fake_home.as_os_str()),
        ]);
        let harness_home = temp.path().join("harness-home");
        init_home(&harness_home).unwrap();

        let report = run_backfill_command(
            &harness_home,
            BackfillTool::All,
            None,
            None,
            ProgressEmitter::new(false),
        )
        .unwrap();
        assert_eq!(report.source_files, 3);
        assert_eq!(report.appended_events, 4);
        assert_eq!(report.checkpoint_files, 3);

        index_once(&harness_home).unwrap();
        assert_eq!(
            search_history(&harness_home, "codex fixture marker", 1).unwrap()[0].tool,
            Tool::Codex
        );
        assert_eq!(
            search_history(&harness_home, "fixture unique phrase", 1).unwrap()[0].tool,
            Tool::Claude
        );
        assert_eq!(
            search_history(&harness_home, "opencode fixture marker", 1).unwrap()[0].tool,
            Tool::Opencode
        );
        drop(env_guard);
    }

    #[test]
    fn mcp_install_removes_legacy_tupsharrum_entry_no_orphans() {
        // Installing the current server over a config that still holds the
        // pre-rename `tupsharrum` entry must drop it — an upgrade leaves no
        // server pointing at a removed binary. (Regression: install previously
        // only added `nabu` and, when already present, wrote nothing.)
        let opencode = add_opencode_mcp(json!({
            "mcp": { "tupsharrum": { "command": ["tupsharrum", "mcp", "serve"] } }
        }))
        .unwrap();
        let mcp = opencode.get("mcp").unwrap().as_object().unwrap();
        assert!(mcp.contains_key("nabu"));
        assert!(!mcp.contains_key("tupsharrum"));

        let claude = add_claude_mcp(json!({
            "mcpServers": { "tupsharrum": { "command": "tupsharrum" } }
        }))
        .unwrap();
        let servers = claude.get("mcpServers").unwrap().as_object().unwrap();
        assert!(servers.contains_key("nabu"));
        assert!(!servers.contains_key("tupsharrum"));

        let codex = add_codex_mcp_block(
            "[mcp_servers.tupsharrum]\ncommand = \"tupsharrum\"\nenabled = true\n",
        );
        assert!(codex.contains("[mcp_servers.nabu]"));
        assert!(!codex.contains("tupsharrum"));
    }

    #[test]
    fn mcp_install_uninstall_preserves_configs_and_records_backups() {
        let _guard = env_lock();
        let temp = tempdir().unwrap();
        let home = temp.path().join("home");
        let codex_home = temp.path().join("codex");
        let opencode_config = temp.path().join("opencode");
        let raven_home = temp.path().join("raven");
        fs::create_dir_all(&home).unwrap();
        fs::create_dir_all(&codex_home).unwrap();
        fs::create_dir_all(&opencode_config).unwrap();
        init_home(&raven_home).unwrap();

        let codex_config = codex_home.join("config.toml");
        let claude_config = home.join(".claude.json");
        let opencode_json = opencode_config.join("opencode.json");
        fs::write(&codex_config, "[model]\nname = \"fixture\"\n").unwrap();
        fs::write(&claude_config, "{\"theme\":\"dark\"}").unwrap();
        fs::write(&opencode_json, "{\"theme\":\"dark\"}").unwrap();
        set_mode(&codex_config, 0o640);
        set_mode(&claude_config, 0o640);
        set_mode(&opencode_json, 0o644);

        let env_guard = EnvGuard::set([
            ("HOME", home.as_os_str()),
            ("CODEX_HOME", codex_home.as_os_str()),
            ("OPENCODE_CONFIG_DIR", opencode_config.as_os_str()),
            ("PATH", std::ffi::OsStr::new("/usr/bin:/bin")),
        ]);

        let before_codex = fs::read_to_string(&codex_config).unwrap();
        let before_claude = fs::read_to_string(&claude_config).unwrap();
        let before_opencode = fs::read_to_string(&opencode_json).unwrap();
        let dry_run_reports =
            mcp_apply_all(&raven_home, AgentTool::All, McpConfigAction::Install, true).unwrap();
        assert_eq!(dry_run_reports.len(), 3);
        assert!(dry_run_reports.iter().all(|report| report.dry_run));
        assert_eq!(fs::read_to_string(&codex_config).unwrap(), before_codex);
        assert_eq!(fs::read_to_string(&claude_config).unwrap(), before_claude);
        assert_eq!(fs::read_to_string(&opencode_json).unwrap(), before_opencode);
        assert!(!raven_home.join("backups/manifest.jsonl").exists());

        let install_reports =
            mcp_apply_all(&raven_home, AgentTool::All, McpConfigAction::Install, false).unwrap();
        assert!(install_reports.iter().all(|report| report.changed));
        assert!(fs::read_to_string(&codex_config)
            .unwrap()
            .contains("[mcp_servers.nabu]"));
        assert!(fs::read_to_string(&codex_config)
            .unwrap()
            .contains("[model]"));
        let claude: Value =
            serde_json::from_str(&fs::read_to_string(&claude_config).unwrap()).unwrap();
        assert_eq!(claude["theme"], "dark");
        assert!(claude.pointer("/mcpServers/nabu").is_some());
        let opencode: Value =
            serde_json::from_str(&fs::read_to_string(&opencode_json).unwrap()).unwrap();
        assert_eq!(opencode["theme"], "dark");
        assert!(opencode.pointer("/mcp/nabu").is_some());
        assert_eq!(file_mode(&codex_config), 0o640);
        assert_eq!(file_mode(&claude_config), 0o640);
        assert_eq!(file_mode(&opencode_json), 0o644);

        let manifest_path = raven_home.join("backups/manifest.jsonl");
        let install_manifest = fs::read_to_string(&manifest_path).unwrap();
        assert_eq!(install_manifest.lines().count(), 3);
        for line in install_manifest.lines() {
            let record: Value = serde_json::from_str(line).unwrap();
            assert_eq!(record["operation"], "mcp-install");
            let backup_path = PathBuf::from(record["backup_path"].as_str().unwrap());
            assert!(backup_path.is_file());
            assert_eq!(file_mode(&backup_path), 0o600);
            assert!(backup_path
                .file_name()
                .unwrap()
                .to_string_lossy()
                .contains(".nabu-backup."));
        }

        let idempotent_reports =
            mcp_apply_all(&raven_home, AgentTool::All, McpConfigAction::Install, false).unwrap();
        assert!(idempotent_reports.iter().all(|report| !report.changed));
        assert_eq!(
            fs::read_to_string(&manifest_path).unwrap().lines().count(),
            3
        );

        let uninstall_reports = mcp_apply_all(
            &raven_home,
            AgentTool::All,
            McpConfigAction::Uninstall,
            false,
        )
        .unwrap();
        assert!(uninstall_reports.iter().all(|report| report.changed));
        assert!(fs::read_to_string(&codex_config)
            .unwrap()
            .contains("[model]"));
        assert!(!fs::read_to_string(&codex_config)
            .unwrap()
            .contains("[mcp_servers.nabu]"));
        let claude: Value =
            serde_json::from_str(&fs::read_to_string(&claude_config).unwrap()).unwrap();
        assert_eq!(claude["theme"], "dark");
        assert!(claude.pointer("/mcpServers/nabu").is_none());
        let opencode: Value =
            serde_json::from_str(&fs::read_to_string(&opencode_json).unwrap()).unwrap();
        assert_eq!(opencode["theme"], "dark");
        assert!(opencode.pointer("/mcp/nabu").is_none());
        assert_eq!(
            fs::read_to_string(&manifest_path).unwrap().lines().count(),
            6
        );
        drop(env_guard);
    }

    #[test]
    fn opencode_mcp_install_preserves_jsonc_comments_without_reformatting() {
        let _guard = env_lock();
        let temp = tempdir().unwrap();
        let harness_home = temp.path().join("harness-home");
        let opencode_config = temp.path().join("opencode");
        fs::create_dir_all(&opencode_config).unwrap();
        init_home(&harness_home).unwrap();

        let opencode_json = opencode_config.join("opencode.json");
        fs::write(
            &opencode_json,
            "{\n  // keep this comment\n  \"theme\": \"dark\"\n}\n",
        )
        .unwrap();
        let env_guard = EnvGuard::set([("OPENCODE_CONFIG_DIR", opencode_config.as_os_str())]);

        let report = mcp_apply_opencode(&harness_home, McpConfigAction::Install, false).unwrap();
        assert!(report.changed);
        let after = fs::read_to_string(&opencode_json).unwrap();
        assert!(after.contains("// keep this comment"));
        assert!(after.contains("\"theme\": \"dark\""));
        assert!(after.contains("\"mcp\""));
        assert!(after.contains("\"nabu\""));
        assert!(after.contains("\"command\""));
        assert!(jsonc_to_json_value(&after).pointer("/mcp/nabu").is_some());
        assert!(opencode_mcp_entry_installed());

        let idempotent =
            mcp_apply_opencode(&harness_home, McpConfigAction::Install, false).unwrap();
        assert!(!idempotent.changed);
        assert_eq!(fs::read_to_string(&opencode_json).unwrap(), after);
        drop(env_guard);
    }

    #[test]
    fn opencode_mcp_install_updates_existing_jsonc_mcp_without_reformatting() {
        let _guard = env_lock();
        let temp = tempdir().unwrap();
        let harness_home = temp.path().join("harness-home");
        let opencode_config = temp.path().join("opencode");
        fs::create_dir_all(&opencode_config).unwrap();
        init_home(&harness_home).unwrap();

        let opencode_json = opencode_config.join("opencode.json");
        fs::write(
            &opencode_json,
            "{\n  // keep this comment\n  \"theme\": \"dark\",\n  \"mcp\": {\n    // keep other server\n    \"other\": { \"type\": \"local\", \"command\": [\"other\"] }\n  }\n}\n",
        )
        .unwrap();
        let env_guard = EnvGuard::set([("OPENCODE_CONFIG_DIR", opencode_config.as_os_str())]);

        let report = mcp_apply_opencode(&harness_home, McpConfigAction::Install, false).unwrap();
        assert!(report.changed);
        let after_install = fs::read_to_string(&opencode_json).unwrap();
        assert!(after_install.contains("// keep this comment"));
        assert!(after_install.contains("// keep other server"));
        assert!(after_install.contains("\"other\": { \"type\": \"local\""));
        assert!(after_install.contains("\"nabu\""));
        assert!(jsonc_to_json_value(&after_install)
            .pointer("/mcp/nabu")
            .is_some());
        assert!(opencode_mcp_entry_installed());

        let uninstall =
            mcp_apply_opencode(&harness_home, McpConfigAction::Uninstall, false).unwrap();
        assert!(uninstall.changed);
        let after_uninstall = fs::read_to_string(&opencode_json).unwrap();
        assert!(after_uninstall.contains("// keep this comment"));
        assert!(after_uninstall.contains("// keep other server"));
        assert!(after_uninstall.contains("\"other\": { \"type\": \"local\""));
        assert!(!after_uninstall.contains("\"nabu\""));
        assert!(jsonc_to_json_value(&after_uninstall)
            .pointer("/mcp/nabu")
            .is_none());
        assert!(!opencode_mcp_entry_installed());
        drop(env_guard);
    }

    #[test]
    fn opencode_mcp_install_preserves_same_line_comments_crlf_and_bom() {
        let _guard = env_lock();
        let temp = tempdir().unwrap();
        let harness_home = temp.path().join("harness-home");
        let opencode_config = temp.path().join("opencode");
        fs::create_dir_all(&opencode_config).unwrap();
        init_home(&harness_home).unwrap();

        let opencode_json = opencode_config.join("opencode.json");
        let before = "\u{feff}{\r\n  \"theme\": \"dark\",\r\n  \"mcp\": {\r\n    \"other\": { \"type\": \"local\", \"command\": [\"other\"] } // keep same-line comment\r\n  }\r\n}\r\n";
        fs::write(&opencode_json, before).unwrap();
        let env_guard = EnvGuard::set([("OPENCODE_CONFIG_DIR", opencode_config.as_os_str())]);

        let report = mcp_apply_opencode(&harness_home, McpConfigAction::Install, false).unwrap();
        assert!(report.changed);
        let after = fs::read_to_string(&opencode_json).unwrap();
        assert!(after.starts_with('\u{feff}'));
        assert!(after.contains("}, // keep same-line comment"));
        assert!(!after.replace("\r\n", "").contains('\n'));
        let parsed = jsonc_to_json_value(&after);
        assert_eq!(parsed["theme"], "dark");
        assert!(parsed.pointer("/mcp/other").is_some());
        assert!(parsed.pointer("/mcp/nabu").is_some());
        drop(env_guard);
    }

    #[test]
    fn opencode_mcp_install_rejects_duplicate_jsonc_mcp_keys_without_rewriting() {
        let _guard = env_lock();
        let temp = tempdir().unwrap();
        let harness_home = temp.path().join("harness-home");
        let opencode_config = temp.path().join("opencode");
        fs::create_dir_all(&opencode_config).unwrap();
        init_home(&harness_home).unwrap();

        let opencode_json = opencode_config.join("opencode.json");
        let before = "{\n  \"mcp\": {},\n  // ambiguous duplicate\n  \"mcp\": {}\n}\n";
        fs::write(&opencode_json, before).unwrap();
        let env_guard = EnvGuard::set([("OPENCODE_CONFIG_DIR", opencode_config.as_os_str())]);

        let error = mcp_apply_opencode(&harness_home, McpConfigAction::Install, false).unwrap_err();
        assert!(matches!(error, Error::Validation(_)));
        assert_eq!(fs::read_to_string(&opencode_json).unwrap(), before);
        drop(env_guard);
    }

    #[test]
    fn codex_mcp_reinstall_over_commented_header_is_idempotent() {
        // A user table whose header carries a trailing comment must be matched
        // and replaced, not left in place while a second `[mcp_servers.nabu]`
        // table is appended (which produced invalid TOML Codex refused to parse).
        let commented = "[model]\nname = \"x\"\n\n[mcp_servers.nabu] # existing\ncommand = \"nabu\"\nargs = [\"mcp\"]\nenabled = true\n";
        let once = add_codex_mcp_block(commented);
        assert_eq!(once.matches("[mcp_servers.nabu]").count(), 1);
        assert!(once.contains("[model]"));
        // Re-running over the canonical output changes nothing.
        assert_eq!(add_codex_mcp_block(&once), once);
    }

    #[test]
    fn codex_mcp_uninstall_removes_commented_header_table() {
        let _guard = env_lock();
        let temp = tempdir().unwrap();
        let codex_home = temp.path().join("codex");
        let raven_home = temp.path().join("raven");
        fs::create_dir_all(&codex_home).unwrap();
        init_home(&raven_home).unwrap();

        let codex_config = codex_home.join("config.toml");
        fs::write(
            &codex_config,
            "[model]\nname = \"x\"\n\n[mcp_servers.nabu] # note\ncommand = \"nabu\"\nargs = [\"mcp\"]\nenabled = true\n",
        )
        .unwrap();
        let env_guard = EnvGuard::set([("CODEX_HOME", codex_home.as_os_str())]);

        let reports = mcp_apply_all(
            &raven_home,
            AgentTool::Codex,
            McpConfigAction::Uninstall,
            false,
        )
        .unwrap();
        assert!(reports[0].changed);
        let after = fs::read_to_string(&codex_config).unwrap();
        assert!(!after.contains("[mcp_servers.nabu]"));
        assert!(after.contains("[model]"));
        drop(env_guard);
    }

    #[test]
    fn claude_mcp_install_refuses_array_root_without_writing() {
        // A valid-JSON-but-non-object user config must be refused, never clobbered
        // with `{}`. Uses the file fallback path (no `claude` on PATH).
        let _guard = env_lock();
        let temp = tempdir().unwrap();
        let home = temp.path().join("home");
        let empty_bin = temp.path().join("bin");
        let raven_home = temp.path().join("raven");
        fs::create_dir_all(&home).unwrap();
        fs::create_dir_all(&empty_bin).unwrap();
        init_home(&raven_home).unwrap();

        let claude_config = home.join(".claude.json");
        let before = "[1, 2, 3]";
        fs::write(&claude_config, before).unwrap();
        let env_guard =
            EnvGuard::set([("HOME", home.as_os_str()), ("PATH", empty_bin.as_os_str())]);

        let error = mcp_apply_all(
            &raven_home,
            AgentTool::Claude,
            McpConfigAction::Install,
            false,
        )
        .unwrap_err();
        assert!(matches!(error, Error::Validation(_)));
        assert_eq!(fs::read_to_string(&claude_config).unwrap(), before);
        drop(env_guard);
    }

    #[test]
    fn opencode_mcp_uninstall_after_line_comment_leaves_no_trailing_comma() {
        // Reproduced case: a line comment sits between the previous property and
        // the nabu key. Removing nabu must strip the joining comma too, so the
        // result stays strict-JSON parseable with no dangling comma.
        let _guard = env_lock();
        let temp = tempdir().unwrap();
        let harness_home = temp.path().join("harness-home");
        let opencode_config = temp.path().join("opencode");
        fs::create_dir_all(&opencode_config).unwrap();
        init_home(&harness_home).unwrap();

        let opencode_json = opencode_config.join("opencode.json");
        fs::write(
            &opencode_json,
            "{\n  \"mcp\": {\n    \"other\": {}, // keep\n    \"nabu\": { \"type\": \"local\", \"command\": [\"nabu\"] }\n  }\n}\n",
        )
        .unwrap();
        let env_guard = EnvGuard::set([("OPENCODE_CONFIG_DIR", opencode_config.as_os_str())]);

        let report = mcp_apply_opencode(&harness_home, McpConfigAction::Uninstall, false).unwrap();
        assert!(report.changed);
        let after = fs::read_to_string(&opencode_json).unwrap();
        assert!(!after.contains("\"nabu\""));
        // Comment-stripping parse panics on a trailing comma, so a clean parse
        // proves the dangling comma is gone.
        let parsed = jsonc_to_json_value(&after);
        assert!(parsed.pointer("/mcp/other").is_some());
        assert!(parsed.pointer("/mcp/nabu").is_none());
        drop(env_guard);
    }

    #[test]
    fn mcp_dry_run_reports_no_change_on_already_installed_config() {
        // Dry-run must compute `changed` from the real before/after, not a canned
        // `true`, so previewing an already-installed config reports no change.
        let _guard = env_lock();
        let temp = tempdir().unwrap();
        let home = temp.path().join("home");
        let codex_home = temp.path().join("codex");
        let opencode_config = temp.path().join("opencode");
        let empty_bin = temp.path().join("bin");
        let raven_home = temp.path().join("raven");
        for dir in [&home, &codex_home, &opencode_config, &empty_bin] {
            fs::create_dir_all(dir).unwrap();
        }
        init_home(&raven_home).unwrap();

        fs::write(codex_home.join("config.toml"), "[model]\nname = \"x\"\n").unwrap();
        fs::write(home.join(".claude.json"), "{\"theme\":\"dark\"}").unwrap();
        fs::write(
            opencode_config.join("opencode.json"),
            "{\"theme\":\"dark\"}",
        )
        .unwrap();
        let env_guard = EnvGuard::set([
            ("HOME", home.as_os_str()),
            ("CODEX_HOME", codex_home.as_os_str()),
            ("OPENCODE_CONFIG_DIR", opencode_config.as_os_str()),
            ("PATH", empty_bin.as_os_str()),
        ]);

        let install =
            mcp_apply_all(&raven_home, AgentTool::All, McpConfigAction::Install, false).unwrap();
        assert!(install.iter().all(|report| report.changed));

        let dry_run =
            mcp_apply_all(&raven_home, AgentTool::All, McpConfigAction::Install, true).unwrap();
        assert!(dry_run.iter().all(|report| report.dry_run));
        assert!(dry_run.iter().all(|report| !report.changed));
        drop(env_guard);
    }

    #[test]
    fn mcp_health_probe_reports_healthy_in_process_server() {
        // The probe seeds a throwaway home and exercises the in-process server;
        // it must not depend on any agent CLI or the user's real home/index.
        let _guard = env_lock();
        let temp = tempdir().unwrap();
        let empty_bin = temp.path().join("bin");
        fs::create_dir_all(&empty_bin).unwrap();
        let env_guard = EnvGuard::set([("PATH", empty_bin.as_os_str())]);

        let value = mcp_validate_all(temp.path(), AgentTool::All).unwrap();
        for tool in ["codex", "claude", "opencode"] {
            let server = &value[tool]["fixture_server"];
            assert_eq!(server["initialize_ok"], json!(true), "{tool}");
            assert_eq!(server["search_history_advertised"], json!(true), "{tool}");
            assert_eq!(server["fixture_query_ok"], json!(true), "{tool}");
        }
        drop(env_guard);
    }

    #[test]
    fn mcp_validation_status_flags_server_health() {
        let client = json!({ "status": "ok", "contains_nabu": true });
        let healthy = json!({ "search_history_advertised": true, "fixture_query_ok": true });
        assert_eq!(mcp_validation_status(true, true, &client, &healthy), "ok");

        let unhealthy = json!({ "search_history_advertised": true, "fixture_query_ok": false });
        assert_eq!(
            mcp_validation_status(true, true, &client, &unhealthy),
            "server_unhealthy"
        );
    }

    #[cfg(unix)]
    #[test]
    fn wizard_full_consent_reaches_setup_end_state_and_reruns_idempotent() {
        use nabu_core::search_history;
        use std::os::unix::fs::PermissionsExt;

        let _guard = env_lock();
        let temp = tempdir().unwrap();
        let harness_home = temp.path().join("harness-home");
        let fake_home = temp.path().join("home");
        let fake_bin = temp.path().join("bin");
        let codex_home = temp.path().join("codex");
        let claude_config = temp.path().join("claude");
        let opencode_config = temp.path().join("opencode");
        for dir in [
            &fake_home,
            &fake_bin,
            &codex_home,
            &claude_config,
            &opencode_config,
        ] {
            fs::create_dir_all(dir).unwrap();
        }
        // Native backfill roots must exist; seed Claude with a real transcript.
        fs::create_dir_all(codex_home.join("sessions")).unwrap();
        fs::create_dir_all(codex_home.join("archived_sessions")).unwrap();
        fs::create_dir_all(claude_config.join("projects")).unwrap();
        fs::create_dir_all(fake_home.join(".local/share/opencode")).unwrap();
        let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        fs::copy(
            repo.join("fixtures/claude-code/transcript.jsonl"),
            claude_config.join("projects/transcript.jsonl"),
        )
        .unwrap();

        // Fake executables so PATH detection finds all three tools. Only
        // `claude` is ever executed (its native MCP CLI): make it a no-op.
        for name in ["codex", "claude", "opencode"] {
            let path = fake_bin.join(name);
            fs::write(&path, "#!/bin/sh\nexit 0\n").unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        }

        // Pre-existing agent configs so MCP install must back them up.
        let codex_toml = codex_home.join("config.toml");
        let opencode_json = opencode_config.join("opencode.json");
        fs::write(&codex_toml, "[model]\nname = \"fixture\"\n").unwrap();
        fs::write(&opencode_json, "{\"theme\":\"dark\"}").unwrap();

        init_home(&harness_home).unwrap();

        let env_guard = EnvGuard::set([
            ("HOME", fake_home.as_os_str()),
            ("CODEX_HOME", codex_home.as_os_str()),
            ("CLAUDE_CONFIG_DIR", claude_config.as_os_str()),
            ("OPENCODE_CONFIG_DIR", opencode_config.as_os_str()),
            ("PATH", fake_bin.as_os_str()),
            ("NABU_OPENCODE_URL", std::ffi::OsStr::new("")),
            ("TUPSHARRUM_OPENCODE_URL", std::ffi::OsStr::new("")),
        ]);

        // First run: full consent through Get started, then Quit. Capture,
        // backfill, and connect are checklists that default to all tools, so the
        // multi-select queue is left empty (= accept all); only menu pick and
        // Quit are scripted as selects.
        let mut prompter = wizard::ScriptedPrompter::new()
            .selects([0usize, 6usize])
            .confirms(std::iter::repeat_n(true, 12));
        let mut actions = wizard::LiveActions;
        wizard::run(&mut prompter, &mut actions, &harness_home).unwrap();

        // Same end state as init + install all + backfill + mcp install.
        let codex_hooks: Value =
            serde_json::from_str(&fs::read_to_string(codex_home.join("hooks.json")).unwrap())
                .unwrap();
        assert!(codex_hooks
            .to_string()
            .contains("nabu ingest hook --tool codex"));
        let claude_settings: Value =
            serde_json::from_str(&fs::read_to_string(claude_config.join("settings.json")).unwrap())
                .unwrap();
        assert!(claude_settings
            .to_string()
            .contains("nabu ingest hook --tool claude"));
        assert!(opencode_config.join("plugins/harness-history.ts").is_file());
        let codex_toml_after = fs::read_to_string(&codex_toml).unwrap();
        assert!(codex_toml_after.contains("[mcp_servers.nabu]"));
        assert!(codex_toml_after.contains("[model]")); // unrelated config preserved
        let opencode_after: Value =
            serde_json::from_str(&fs::read_to_string(&opencode_json).unwrap()).unwrap();
        assert!(opencode_after.pointer("/mcp/nabu").is_some());
        assert_eq!(opencode_after["theme"], "dark"); // unrelated config preserved

        // Backfill imported the seeded Claude transcript.
        index_once(&harness_home).unwrap();
        assert!(!search_history(&harness_home, "fixture unique phrase", 1)
            .unwrap()
            .is_empty());

        // Every applied change to a pre-existing file has a timestamped backup.
        let manifest_path = harness_home.join("backups/manifest.jsonl");
        let backups_after_first = fs::read_to_string(&manifest_path).unwrap().lines().count();
        assert!(
            backups_after_first >= 2,
            "expected codex + opencode MCP backups, got {backups_after_first}"
        );

        // Hooks are not duplicated: exactly one nabu entry per codex event.
        for (_event, entries) in codex_hooks
            .pointer("/hooks")
            .and_then(Value::as_object)
            .unwrap()
        {
            let count = entries
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|entry| {
                    entry
                        .get("hooks")
                        .and_then(Value::as_array)
                        .map(Vec::as_slice)
                        .unwrap_or(&[])
                })
                .filter(|hook| {
                    hook.get("command")
                        .and_then(Value::as_str)
                        .is_some_and(|command| command.contains("nabu"))
                })
                .count();
            assert_eq!(count, 1);
        }

        // Re-run: idempotent — configured tools are not reinstalled, no new
        // agent-config backups, hooks unchanged.
        let mut prompter2 = wizard::ScriptedPrompter::new()
            .selects([0usize, 6usize])
            .confirms(std::iter::repeat_n(true, 12));
        let mut actions2 = wizard::LiveActions;
        wizard::run(&mut prompter2, &mut actions2, &harness_home).unwrap();

        let backups_after_second = fs::read_to_string(&manifest_path).unwrap().lines().count();
        assert_eq!(
            backups_after_second, backups_after_first,
            "re-run must not back up unchanged configs"
        );
        let codex_hooks_rerun: Value =
            serde_json::from_str(&fs::read_to_string(codex_home.join("hooks.json")).unwrap())
                .unwrap();
        assert_eq!(
            codex_hooks_rerun, codex_hooks,
            "re-run must not modify codex hooks"
        );

        drop(env_guard);
    }
}
