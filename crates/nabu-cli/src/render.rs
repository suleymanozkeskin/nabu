//! Output rendering: JSON envelopes, CLI error frames, doctor reports, and the
//! Display newtypes used by human-readable output.
//!
//! Splits the machine-readable surface (`json_success`/`json_error` and the
//! `doctor_json_data` builder) from the human surface (the `print_*` helpers and
//! the `ByteSize`/`AlsoAt`/`OptionalValue`/`OptionalField` formatting newtypes),
//! so both can be asserted in tests independently of command dispatch.

use crate::mcp_config::{
    claude_mcp_entry_installed, codex_mcp_entry_installed, opencode_mcp_entry_installed,
};
use crate::{DoctorTool, OutputFormat};
use nabu_adapters::{claude_status, codex_status, opencode_status, pi_status, ConfigChangeReport};
use nabu_core::{
    capture_freshness, doctor_with_options, index_freshness, latest_event, CaptureFreshness,
    Corroboration, Error, IndexFreshness, PurgeAction, PurgeAllReport, PurgeTier, RawSealOutcome,
    ReclaimReport, SearchPage, SessionPage, SummaryKind, Tool, VacuumOutcome, VectorStagingOutcome,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

pub(crate) fn doctor_json_data(
    home: &Path,
    tool: DoctorTool,
    deep: bool,
) -> nabu_core::Result<Value> {
    let report = doctor_with_options(home, deep);
    let mut value = serde_json::to_value(&report)?;
    if matches!(tool, DoctorTool::Claude | DoctorTool::All) {
        let claude = claude_status(home)?;
        value["tools"]["claude"] = json!({
            "status": tool_status_label(claude.claude_installed, claude.hooks_installed),
            "settings_path": claude.settings_path,
            "hooks_installed": claude.hooks_installed,
            "config_parse_error": claude.parse_error,
            "mcp_entry_installed": claude_mcp_entry_installed(),
            "claude_installed": claude.claude_installed,
            "trusted_active": null,
            "storage_writable": claude.storage_writable,
            "latest_captured_event": latest_event(home, Tool::Claude)?
        });
    }
    if matches!(tool, DoctorTool::Codex | DoctorTool::All) {
        let codex = codex_status(home)?;
        value["tools"]["codex"] = json!({
            "status": tool_status_label(codex.codex_installed, codex.hooks_installed),
            "hooks_path": codex.hooks_path,
            "hooks_installed": codex.hooks_installed,
            "config_parse_error": codex.parse_error,
            "mcp_entry_installed": codex_mcp_entry_installed(),
            "codex_installed": codex.codex_installed,
            "trust_guidance": codex.trust_guidance,
            "storage_writable": codex.storage_writable,
            "latest_captured_event": latest_event(home, Tool::Codex)?
        });
    }
    if matches!(tool, DoctorTool::Opencode | DoctorTool::All) {
        let opencode = opencode_status(home)?;
        value["tools"]["opencode"] = json!({
            "status": tool_status_label(opencode.opencode_installed, opencode.plugin_installed),
            "plugin_path": opencode.plugin_path,
            "plugin_installed": opencode.plugin_installed,
            "mcp_entry_installed": opencode_mcp_entry_installed(),
            "config_status": opencode.config_status,
            "server_url": opencode.server_url,
            "reconciliation_enabled": opencode.reconciliation_enabled,
            "opencode_installed": opencode.opencode_installed,
            "storage_writable": opencode.storage_writable,
            "latest_captured_event": latest_event(home, Tool::Opencode)?
        });
    }
    if matches!(tool, DoctorTool::Pi | DoctorTool::All) {
        let pi = pi_status(home)?;
        value["tools"]["pi"] = json!({
            "status": tool_status_label(pi.pi_installed, pi.extension_installed),
            "extension_path": pi.extension_path,
            "extension_installed": pi.extension_installed,
            "mcp_entry_installed": false,
            "pi_installed": pi.pi_installed,
            "storage_writable": pi.storage_writable,
            "latest_captured_event": latest_event(home, Tool::Pi)?
        });
    }
    Ok(value)
}

fn tool_status_label(upstream_installed: bool, adapter_installed: bool) -> &'static str {
    if !upstream_installed {
        "not_applicable"
    } else if !adapter_installed {
        "not_configured"
    } else {
        "ok"
    }
}

pub(crate) fn json_success(data: Value) -> Value {
    json!({
        "ok": true,
        "data": data
    })
}

pub(crate) fn json_error(error: &Error) -> Value {
    let code = cli_error_code(error);
    json!({
        "ok": false,
        "error": {
            "code": code,
            "message": error.to_string(),
            "recoverable": code != "INTERNAL_ERROR",
            "hint": cli_error_hint(code),
            "details": cli_error_details(error)
        }
    })
}

fn cli_error_code(error: &Error) -> &'static str {
    match error {
        Error::NotFound(_) => "NOT_FOUND",
        Error::SemanticUnavailable(_) => "SEMANTIC_UNAVAILABLE",
        Error::Validation(_) | Error::Json(_) => "VALIDATION_ERROR",
        Error::Io { source, .. } if source.kind() == std::io::ErrorKind::PermissionDenied => {
            "PERMISSION_DENIED"
        }
        Error::HomeUnavailable | Error::Io { .. } => "STORAGE_UNAVAILABLE",
        Error::Sqlite { .. } | Error::IndexBusy { .. } => "INDEX_UNAVAILABLE",
        Error::InsufficientDiskSpace { .. } | Error::RawStream { .. } => "STORAGE_UNAVAILABLE",
        Error::TimeFormat(_) => "INTERNAL_ERROR",
    }
}

fn cli_error_hint(code: &str) -> &'static str {
    match code {
        "VALIDATION_ERROR" => "Fix the command arguments or input JSON and retry.",
        "NOT_FOUND" => "Run a discovery command such as search or show with a known session.",
        "PERMISSION_DENIED" => "Check ownership and filesystem permissions for the reported path.",
        "STORAGE_UNAVAILABLE" => "Run nabu init and check filesystem permissions.",
        "INDEX_UNAVAILABLE" => "Run nabu index --once and retry.",
        "SEMANTIC_UNAVAILABLE" => {
            "Use --mode lexical, install the model with embed download --yes, or rebuild with --features semantic."
        }
        _ => "Retry with human output and file an issue if it persists.",
    }
}

fn cli_error_details(error: &Error) -> Value {
    match error {
        Error::Io { path, source } if source.kind() == std::io::ErrorKind::PermissionDenied => {
            json!({
                "path": path.display().to_string(),
                "attempted_operation": "filesystem access"
            })
        }
        _ => json!({}),
    }
}

pub(crate) fn cli_exit_code(error: &Error) -> i32 {
    match cli_error_code(error) {
        "VALIDATION_ERROR" | "NOT_FOUND" => 1,
        "STORAGE_UNAVAILABLE" | "INDEX_UNAVAILABLE" | "PERMISSION_DENIED" => 3,
        _ => 5,
    }
}

pub(crate) struct ByteSize(pub(crate) u64);

impl std::fmt::Display for ByteSize {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
        let bytes = self.0;
        let mut value = bytes as f64;
        let mut unit = 0;
        while value >= 1024.0 && unit < UNITS.len() - 1 {
            value /= 1024.0;
            unit += 1;
        }
        if unit == 0 {
            write!(formatter, "{bytes} {}", UNITS[unit])
        } else {
            write!(formatter, "{value:.1} {}", UNITS[unit])
        }
    }
}

pub(crate) fn print_reclaim_report(report: &ReclaimReport) {
    println!("nabu reclaim");
    println!(
        "  index size before: {}",
        ByteSize(report.database_bytes_before)
    );
    println!(
        "  index size after:  {}",
        ByteSize(report.database_bytes_after)
    );
    match report.vacuum {
        VacuumOutcome::Vacuumed => println!("  vacuum:            done"),
        VacuumOutcome::SkippedForSpace {
            required_bytes,
            available_bytes,
        } => println!(
            "  vacuum:            skipped: needs {} free, {} available (run nabu reclaim again with more space)",
            ByteSize(required_bytes),
            ByteSize(available_bytes)
        ),
    }
    match report.vector_staging {
        VectorStagingOutcome::Removed { units, texts } => {
            println!("  vector staging:    removed {units} units and {texts} texts");
        }
        VectorStagingOutcome::KeptForSemanticBuild => {
            println!("  vector staging:    kept (this build uses it)");
        }
        VectorStagingOutcome::NoStagingTables => {
            println!("  vector staging:    none present");
        }
    }
    let dedupe = &report.dedupe;
    println!(
        "  dedupe sidecars:   {} rewritten, {} rebuilt from raw, {} already compact, {} orphans removed, {} old v1 files removed",
        dedupe.sidecars_rewritten,
        dedupe.sidecars_rebuilt_from_raw,
        dedupe.sidecars_already_compact,
        dedupe.orphan_sidecars_removed,
        dedupe.legacy_files_removed,
    );
    let batch = &report.batch_rerender;
    println!(
        "  batch events:      {} rendered again; {} calls kept, {} covered by their own tool result",
        batch.events_rerendered, batch.calls_kept, batch.calls_covered_by_twin,
    );
    match report.raw_seal {
        RawSealOutcome::NotRequested => {
            println!("  raw streams:       not sealed (run with --seal-raw)")
        }
        RawSealOutcome::Sealed(seal) => println!(
            "  raw streams:       {} sealed, {} unchanged; {} -> {}",
            seal.streams_sealed,
            seal.streams_unchanged,
            ByteSize(seal.raw_bytes_before),
            ByteSize(seal.raw_bytes_after)
        ),
    }
    println!(
        "  dedupe spool:      {} -> {}",
        ByteSize(dedupe.spool_bytes_before),
        ByteSize(dedupe.spool_bytes_after)
    );
}

pub(crate) fn print_purge_all_preview(preview: &PurgeAllReport, hooks: &[ConfigChangeReport]) {
    println!("nabu purge --all");
    println!("home: {}", preview.home.display());
    println!();
    println!("integrations (hooks live in each tool's own config, not in the store):");
    for hook in hooks {
        let state = if hook.changed {
            "will remove"
        } else {
            "not installed"
        };
        println!(
            "  {:<9} {:<13} {}",
            hook.tool,
            state,
            hook.target_path.display()
        );
    }
    println!();
    println!("store artifacts under the home:");
    for artifact in &preview.artifacts {
        let note = match artifact.action {
            PurgeAction::Absent => "absent",
            PurgeAction::Preserved => "[preserved]",
            PurgeAction::WouldRemove | PurgeAction::Removed => match artifact.tier {
                PurgeTier::Authoritative => "remove  ⚠ IRREVERSIBLE",
                PurgeTier::Derived => "remove  (rebuildable from raw)",
                PurgeTier::Model | PurgeTier::Config => "remove",
            },
        };
        println!(
            "  {:<13} {:>10}   {}",
            artifact.name,
            ByteSize(artifact.bytes),
            note
        );
    }
    println!();
    if preview.unknown_entries.is_empty() {
        println!("untouched (non-nabu files): none");
    } else {
        println!("untouched (non-nabu files, left in place):");
        for path in &preview.unknown_entries {
            println!("  {}", path.display());
        }
    }
    println!();
    println!("total to remove: {}", ByteSize(preview.bytes_in_scope));
    if preview.authoritative_in_scope {
        println!(
            "⚠ includes raw/ — sessions no longer held by the native tool stores cannot be recovered."
        );
    }
    println!("note: the installed `nabu` binary is not removed (it lives outside the store).");
}

pub(crate) fn print_purge_all_result(report: &PurgeAllReport) {
    println!("\nremoved:");
    for artifact in &report.artifacts {
        if artifact.action == PurgeAction::Removed {
            println!("  {:<13} {:>10}", artifact.name, ByteSize(artifact.bytes));
        }
    }
    for artifact in &report.artifacts {
        if artifact.action == PurgeAction::Preserved {
            println!("  {:<13} kept", artifact.name);
        }
    }
    println!("\nfreed {}.", ByteSize(report.bytes_reclaimed));
    if !report.unknown_entries.is_empty() {
        println!(
            "left {} non-nabu entr{} untouched under {}.",
            report.unknown_entries.len(),
            if report.unknown_entries.len() == 1 {
                "y"
            } else {
                "ies"
            },
            report.home.display()
        );
    }
    println!("nabu artifacts removed. Reinstall any time with `nabu wizard` or `nabu install`.");
}

pub(crate) fn print_tool_doctor_human(home: &Path, tool: DoctorTool) -> nabu_core::Result<()> {
    // Freshness only — the full doctor pipeline (footprint walk, coverage,
    // latest-event queries) is not displayed here, so do not pay for it.
    let freshness = index_freshness(home);
    let capture = capture_freshness(home);
    if matches!(tool, DoctorTool::Claude | DoctorTool::All) {
        let status = claude_status(home)?;
        println!("claude.installed={}", status.claude_installed);
        println!("claude.hooks_installed={}", status.hooks_installed);
        if let Some(error) = &status.parse_error {
            println!("claude.config_parse_error={error}");
        }
        println!("claude.storage_writable={}", status.storage_writable);
        println!("claude.settings_path={}", status.settings_path.display());
        print_freshness_human(&freshness, "claude");
    }
    if matches!(tool, DoctorTool::Codex | DoctorTool::All) {
        let status = codex_status(home)?;
        println!("codex.installed={}", status.codex_installed);
        println!("codex.hooks_installed={}", status.hooks_installed);
        if let Some(error) = &status.parse_error {
            println!("codex.config_parse_error={error}");
        }
        println!("codex.storage_writable={}", status.storage_writable);
        println!("codex.hooks_path={}", status.hooks_path.display());
        println!("codex.trust_guidance={}", status.trust_guidance);
        print_capture_freshness_human(&capture, "codex");
        print_freshness_human(&freshness, "codex");
    }
    if matches!(tool, DoctorTool::Opencode | DoctorTool::All) {
        let status = opencode_status(home)?;
        println!("opencode.installed={}", status.opencode_installed);
        println!("opencode.plugin_installed={}", status.plugin_installed);
        println!("opencode.storage_writable={}", status.storage_writable);
        println!("opencode.plugin_path={}", status.plugin_path.display());
        println!("opencode.config_status={}", status.config_status);
        println!(
            "opencode.reconciliation_enabled={}",
            status.reconciliation_enabled
        );
        if let Some(server_url) = status.server_url {
            println!("opencode.server_url={server_url}");
        }
        print_freshness_human(&freshness, "opencode");
    }
    if matches!(tool, DoctorTool::Pi | DoctorTool::All) {
        let status = pi_status(home)?;
        println!("pi.installed={}", status.pi_installed);
        println!("pi.extension_installed={}", status.extension_installed);
        println!("pi.storage_writable={}", status.storage_writable);
        println!("pi.extension_path={}", status.extension_path.display());
        print_freshness_human(&freshness, "pi");
    }
    Ok(())
}

fn print_capture_freshness_human(freshness: &BTreeMap<String, CaptureFreshness>, tool: &str) {
    let Some(freshness) = freshness.get(tool) else {
        return;
    };
    println!(
        "{tool}.capture_stale={}{}",
        freshness.stale,
        if freshness.stale {
            format!(
                "  STALE missing={} of {} native session(s)",
                freshness.missing_sessions, freshness.source_sessions
            )
        } else {
            String::new()
        }
    );
    println!("{tool}.source_sessions={}", freshness.source_sessions);
    println!("{tool}.captured_sessions={}", freshness.captured_sessions);
    println!("{tool}.hookless_sessions={}", freshness.hookless_sessions);
    if !freshness.missing_session_ids.is_empty() {
        println!(
            "{tool}.missing_session_ids={}",
            freshness.missing_session_ids.join(",")
        );
    }
    if let Some(error) = &freshness.scan_error {
        println!("{tool}.capture_scan_error={error}");
    }
}

/// Print one `<tool>.index_*` line group from the freshness map. When the index
/// is behind capture, the `STALE` detail names the unindexed byte count so a
/// broken capture→index chain is visible at a glance.
fn print_freshness_human(freshness: &BTreeMap<String, IndexFreshness>, tool: &str) {
    let Some(freshness) = freshness.get(tool) else {
        return;
    };
    println!(
        "{tool}.index_stale={}{}",
        freshness.stale,
        if freshness.stale {
            format!(
                "  STALE unindexed={}B in {} file(s)",
                freshness.unindexed_bytes, freshness.pending_files
            )
        } else {
            String::new()
        }
    );
    println!("{tool}.raw_bytes={}", freshness.raw_bytes);
    println!("{tool}.indexed_bytes={}", freshness.indexed_bytes);
}

pub(crate) struct AlsoAt<'a>(pub(crate) &'a [i64]);

impl std::fmt::Display for AlsoAt<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0.is_empty() {
            return Ok(());
        }
        formatter.write_str(" also_at=[")?;
        for (index, raw_line) in self.0.iter().enumerate() {
            if index > 0 {
                formatter.write_str(",")?;
            }
            write!(formatter, "{raw_line}")?;
        }
        formatter.write_str("]")
    }
}

pub(crate) struct OptionalValue<T>(pub(crate) Option<T>);

impl<T: std::fmt::Display> std::fmt::Display for OptionalValue<T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.0 {
            Some(value) => write!(formatter, "{value}"),
            None => formatter.write_str("none"),
        }
    }
}

struct OptionalField<'a> {
    label: &'static str,
    value: Option<&'a str>,
    markdown: bool,
}

impl<'a> OptionalField<'a> {
    fn plain(label: &'static str, value: Option<&'a str>) -> Self {
        Self {
            label,
            value,
            markdown: false,
        }
    }

    fn markdown(label: &'static str, value: Option<&'a str>) -> Self {
        Self {
            label,
            value,
            markdown: true,
        }
    }
}

impl std::fmt::Display for OptionalField<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Some(value) = self.value else {
            return Ok(());
        };
        if self.markdown {
            write!(formatter, " {}=`{}`", self.label, value)
        } else {
            write!(formatter, " {}={}", self.label, value)
        }
    }
}

/// Renders a leading `[summary:<kind>]` marker for one-line phase-handover
/// events (session start/end, post-compaction recap) and nothing otherwise, so
/// these high-value hits stand out in search and session output.
pub(crate) struct SummaryMarker(pub(crate) Option<SummaryKind>);

impl std::fmt::Display for SummaryMarker {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some(kind) => write!(formatter, "[summary:{}] ", kind.as_str()),
            None => Ok(()),
        }
    }
}

pub(crate) fn print_corroboration_human(corroboration: Option<&Corroboration>) {
    let Some(corroboration) = corroboration else {
        return;
    };
    if corroboration.refs.is_empty() {
        return;
    }
    println!(
        "  corroboration repo={}",
        corroboration.repo.as_deref().unwrap_or("none")
    );
    for reference in &corroboration.refs {
        println!(
            "    {} {} {}{}{}",
            reference.kind,
            reference.reference,
            reference.status,
            OptionalField::plain("detail", reference.detail.as_deref()),
            OptionalField::plain("reason", reference.reason.as_deref())
        );
    }
}

pub(crate) fn print_corroboration_markdown(corroboration: Option<&Corroboration>) {
    let Some(corroboration) = corroboration else {
        return;
    };
    if corroboration.refs.is_empty() {
        return;
    }
    println!(
        "\n  corroboration repo: `{}`",
        corroboration.repo.as_deref().unwrap_or("none")
    );
    for reference in &corroboration.refs {
        println!(
            "  - `{}` `{}` `{}`{}{}",
            reference.kind,
            reference.reference,
            reference.status,
            OptionalField::markdown("detail", reference.detail.as_deref()),
            OptionalField::markdown("reason", reference.reason.as_deref())
        );
    }
}

/// The summary/target/diff block printed for one applied config change. Returned
/// as a string so it can be asserted without capturing stdout; byte-identical to
/// the three `println!` calls it replaces (each line plus a trailing newline).
pub(crate) fn render_config_change(report: &ConfigChangeReport) -> String {
    format!(
        "{}\ntarget: {}\n{}\n",
        report.summary,
        report.target_path.display(),
        report.diff
    )
}

pub(crate) fn print_config_change(report: &ConfigChangeReport) {
    print!("{}", render_config_change(report));
}

pub(crate) fn print_search_page(page: SearchPage, format: OutputFormat) -> nabu_core::Result<()> {
    match format {
        OutputFormat::Json => {
            println!("{}", serde_json::to_string_pretty(&page)?);
        }
        OutputFormat::Markdown => {
            println!(
                "returned: {}  truncated: {}  next_offset: {}  max_snippet_chars_applied: {}",
                page.returned,
                page.truncated,
                OptionalValue(
                    page.continuation
                        .as_ref()
                        .map(|continuation| continuation.next_offset)
                ),
                page.max_snippet_chars_applied
            );
            if let Some(advisory) = page.advisory.as_deref() {
                println!("advisory: {advisory}");
            }
            for result in page.results {
                println!(
                    "- {}`{}` `{}` `{}` score={:.3} `{}` {}:{}{}\n  {}",
                    SummaryMarker(result.summary_kind),
                    result.tool,
                    result.session_id,
                    result.canonical_type,
                    result.score,
                    result.timestamp,
                    result.raw_file,
                    result.raw_line,
                    AlsoAt(&result.also_at),
                    result.snippet
                );
                if let Some(command) = result.native_command.as_deref() {
                    println!("  jump: `{command}`");
                }
                print_corroboration_markdown(result.corroboration.as_ref());
            }
        }
        OutputFormat::Human => {
            println!(
                "returned={} truncated={} next_offset={} max_snippet_chars_applied={}",
                page.returned,
                page.truncated,
                OptionalValue(
                    page.continuation
                        .as_ref()
                        .map(|continuation| continuation.next_offset)
                ),
                page.max_snippet_chars_applied
            );
            if let Some(advisory) = page.advisory.as_deref() {
                println!("advisory: {advisory}");
            }
            for result in page.results {
                println!(
                    "{}{} {} {}:{} score={:.3}{} {}",
                    SummaryMarker(result.summary_kind),
                    result.tool,
                    result.session_id,
                    result.raw_file,
                    result.raw_line,
                    result.score,
                    AlsoAt(&result.also_at),
                    result.snippet
                );
                print_corroboration_human(result.corroboration.as_ref());
            }
        }
    }

    Ok(())
}

pub(crate) fn print_session_page(page: SessionPage, format: OutputFormat) -> nabu_core::Result<()> {
    match format {
        OutputFormat::Json => {
            println!("{}", serde_json::to_string_pretty(&page)?);
        }
        OutputFormat::Markdown => {
            println!(
                "mode: {}  truncated: {}  next_after_raw_line: {}",
                page.mode,
                page.truncated,
                OptionalValue(page.next_after_raw_line)
            );
            for event in page.events {
                println!(
                    "## {}{} {}:{}\n\n{}\n",
                    SummaryMarker(event.summary_kind),
                    event.canonical_type,
                    event.raw_file,
                    event.raw_line,
                    event.text
                );
                print_corroboration_markdown(event.corroboration.as_ref());
            }
        }
        OutputFormat::Human => {
            println!(
                "mode={} truncated={} next_after_raw_line={}",
                page.mode,
                page.truncated,
                OptionalValue(page.next_after_raw_line)
            );
            for event in page.events {
                println!(
                    "{}{} {}:{} {}",
                    SummaryMarker(event.summary_kind),
                    event.canonical_type,
                    event.raw_file,
                    event.raw_line,
                    event.text
                );
                print_corroboration_human(event.corroboration.as_ref());
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn config_change_render_matches_the_three_line_block() {
        let report = ConfigChangeReport {
            tool: Tool::Codex,
            target_path: PathBuf::from("/tmp/config.toml"),
            changed: true,
            dry_run: false,
            summary: "installed Codex MCP server config".to_string(),
            diff: "--- before\n--- after".to_string(),
        };
        assert_eq!(
            render_config_change(&report),
            "installed Codex MCP server config\ntarget: /tmp/config.toml\n--- before\n--- after\n"
        );
    }
}
