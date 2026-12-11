//! One-call agent tools: each answers from a file path or a binary ID alone,
//! on a cold store, and prepares what it needs inside the call.
//!
//! | task                    | prepared on demand                              |
//! |-------------------------|-------------------------------------------------|
//! | find a function by name | function index                                  |
//! | function at an address  | function index and a check of inferred bodies    |
//! | extent coverage         | function index                                  |
//! | decompile a function    | function index, then that one function          |
//! | references to a target  | function index, quick reference index           |
//! | callers and callees     | function index, quick reference index           |
//! | find by string          | string index, function index, quick references  |
//!
//! Preparation is bounded by a wall-clock budget per call. When the budget
//! is spent the call returns `status: "preparing"` with a progress fraction,
//! what is already known, and the call to repeat. Every call completes at
//! least one stage or one batch of a stage and saves it, so repeating the
//! call always finishes. No task needs a semantic sweep.
//!
//! Addresses are hexadecimal strings in every result. Function starts found
//! by decoding, extents without a declared size, and every reference row
//! are inferred. Names, declared sizes, and string bytes are observed.

use std::{
    cell::{Cell, OnceCell, RefCell},
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU32, Ordering},
    },
    time::{Duration, Instant, UNIX_EPOCH},
};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{
    decomp_store,
    decompile::{SourceLine, SourceSpan, provenance::Provenance, tokens::TokenKind},
    discovery::DiscoveryStatus,
    function_index::{
        self, Containing, ExtentKind, Function, FunctionIndex, IndexStatus, Name, NameKind,
        NameQuery,
    },
    image::Image,
    lookup::{self, OpenedImage, QuickOutcome},
    pe_metadata::PeImportTable,
    quick_refs::{self, BuildOutcome, PartialRows, QuickRefs, RefKind, ReferenceSource, Row},
    store, strings,
};

/// `source_is` of an evidence line whose `source` is not the call or the
/// branch the line shows: the span is the first instruction the line cites.
const SOURCE_IS_LOWEST: &str = "lowest_cited_instruction";

/// Optional control-transfer address for a pseudocode page. The line's
/// `source` remains its lowest cited instruction; a condition keyword names
/// its block-ending instruction through the saved origin table.
struct ControlEvidence {
    provenance: Provenance,
    terminators: BTreeMap<u64, SourceSpan>,
}

impl ControlEvidence {
    fn origin(line: &SourceLine) -> Option<u32> {
        line.tokens
            .iter()
            .find(|token| {
                token.kind == TokenKind::Keyword
                    && !token.origin_truncated
                    && matches!(
                        line.text
                            .get(token.start as usize..token.start as usize + token.len as usize),
                        Some("if" | "while")
                    )
            })
            .map(|token| token.origin)
    }

    fn load(
        root: &Path,
        binary_id: &str,
        entry: u64,
        decompilation_id: &str,
        graph_id: Option<&str>,
    ) -> Result<Option<Self>> {
        const MAX_PROVENANCE_BYTES: u64 = 2 * 1024 * 1024;
        let Some(provenance) = decomp_store::read_provenance_for_evidence(
            root,
            binary_id,
            entry,
            decompilation_id,
            MAX_PROVENANCE_BYTES,
        )?
        else {
            return Ok(None);
        };
        let mut terminators = BTreeMap::new();
        if let Some(graph_id) = graph_id {
            let limits = lookup::SEMANTIC_GRAPH_LIMITS;
            let (graph, _) = store::load_function_graph(
                root,
                binary_id,
                entry,
                Some(graph_id),
                limits.max_instructions,
                limits.max_blocks,
            )?;
            for instruction in graph
                .blocks
                .into_iter()
                .filter_map(|mut block| block.instructions.pop())
            {
                terminators.insert(
                    instruction.address,
                    SourceSpan {
                        address: instruction.address,
                        size: instruction.size,
                        bytes: instruction.bytes.to_hex(),
                    },
                );
            }
        }
        Ok(Some(Self {
            provenance,
            terminators,
        }))
    }

    fn address(&self, line: &SourceLine) -> Option<(u64, u32)> {
        let origin = Self::origin(line)?;
        // The printer gives these keywords the terminator's singleton
        // origin. A larger or missing set cannot identify one control site.
        let [index] = self.provenance.members(origin) else {
            return None;
        };
        self.provenance
            .instructions
            .get(*index as usize)
            .map(|&(address, size, _)| (address, size))
    }

    fn distinct_span(&self, line: &SourceLine, address: u64, size: u32) -> Option<&SourceSpan> {
        if line
            .source
            .as_ref()
            .is_some_and(|source| source.address == address)
        {
            return None;
        }
        self.terminators
            .get(&address)
            .filter(|source| source.size == size)
    }
}

/// Return distinct original branch witnesses for the condition lines in a pinned page.
pub fn saved_control_sources(
    root: &Path,
    page: &decomp_store::DecompilationPage,
) -> Result<Vec<Option<SourceSpan>>> {
    if !page
        .lines
        .iter()
        .any(|line| ControlEvidence::origin(line).is_some())
    {
        return Ok(Vec::new());
    }
    let artifact = &page.artifact;
    let Some(evidence) = ControlEvidence::load(
        root,
        &artifact.binary_id,
        artifact.address,
        &artifact.artifact_id,
        Some(&artifact.graph_artifact_id),
    )?
    else {
        return Ok(Vec::new());
    };
    Ok(page
        .lines
        .iter()
        .map(|line| {
            let (address, size) = evidence.address(line)?;
            evidence.distinct_span(line, address, size).cloned()
        })
        .collect())
}

pub const MAX_INSTRUCTION_EVIDENCE: usize = 64;

/// Read a bounded instruction prefix from the same immutable graph as the pseudocode.
pub fn pinned_instruction_evidence(
    root: &Path,
    binary_id: &str,
    entry: u64,
    graph_id: &str,
    limit: usize,
) -> Result<Value> {
    ensure!(
        (1..=MAX_INSTRUCTION_EVIDENCE).contains(&limit),
        "instruction_limit must be between 1 and {MAX_INSTRUCTION_EVIDENCE}"
    );
    // Each stored block contains at least one instruction. The graph reader also
    // caps its page bytes, so a truncated prefix can contain fewer than limit rows.
    let page =
        store::read_function_page_artifact(root, binary_id, entry, 0, limit, Some(graph_id))?;
    let instructions: Vec<Value> = page
        .blocks
        .into_iter()
        .flat_map(|block| block.instructions)
        .take(limit)
        .map(|instruction| {
            json!({
                "address": hex(instruction.address),
                "size": instruction.size,
                "bytes": instruction.bytes,
                "instruction": instruction.text
            })
        })
        .collect();
    Ok(json!({
        "rows": instructions,
        "total": page.instruction_count,
        "truncated": instructions.len() < page.instruction_count,
    }))
}

/// The local call targets a saved decompilation took to be MSVC's
/// `__security_check_cookie`: calls with an unnamed direct target handed the
/// function's cookie scrambled with its stack pointer (see
/// `decompile::calls::is_stack_check`). The name is inferred from the shape
/// of the call, not read from a table. Empty when the provenance is not kept.
pub fn stack_cookie_check_targets(
    root: &Path,
    binary_id: &str,
    entry: u64,
    decompilation_id: &str,
) -> Result<BTreeSet<u64>> {
    const MAX_PROVENANCE_BYTES: u64 = 2 * 1024 * 1024;
    let Some(provenance) = decomp_store::read_provenance_for_evidence(
        root,
        binary_id,
        entry,
        decompilation_id,
        MAX_PROVENANCE_BYTES,
    )?
    else {
        return Ok(BTreeSet::new());
    };
    Ok(provenance
        .calls
        .iter()
        .filter(|call| {
            call.kind == crate::decompile::calls::CalleeKind::Address
                && call.name.as_deref() == Some(crate::decompile::calls::SECURITY_CHECK_COOKIE)
        })
        .filter_map(|call| call.target)
        .collect())
}

pub const DEFAULT_BUDGET_MS: u64 = 2_000;
pub const MAX_BUDGET_MS: u64 = 600_000;
pub const DEFAULT_PAGE: usize = 32;
pub const MAX_PAGE: usize = 256;
pub const DEFAULT_STRING_PAGE: usize = 8;
pub const MAX_STRING_PAGE: usize = 32;
pub const DEFAULT_STRING_REFERENCES: usize = 16;
pub const MAX_STRING_REFERENCES: usize = 128;
/// Pseudocode bytes one decompile call returns before it pages.
pub const DEFAULT_DECOMPILE_BYTES: usize = 256 * 1024;
pub const MAX_DECOMPILE_BYTES: usize = 1024 * 1024;
pub const MAX_QUERY_BYTES: usize = 512;
const MAX_CANDIDATES_LISTED: usize = 16;
const MAX_SITES_LISTED: usize = 8;
const MAX_ALIASES_LISTED: usize = 8;
const MAX_CACHED_BINARIES: usize = 16;
/// References examined to decide whether a function is a fragment of another.
const MAX_FRAGMENT_ROWS: usize = 64;
const PATH_CACHE_DIRECTORY: &str = "path-cache";
/// Function index builds a long-lived process runs on threads of their own.
/// Past this count a call builds the index on its own thread, as a
/// one-shot process always does.
const MAX_BACKGROUND_INDEX_BUILDS: usize = 4;
/// A call waits at least this long for a function index build before it
/// returns `preparing`, so a small binary answers in its first call even
/// with a zero budget.
const MIN_INDEX_WAIT: Duration = Duration::from_millis(250);
/// How often a call waiting for a function index build checks whether its
/// client cancelled.
const CANCEL_POLL: Duration = Duration::from_millis(50);
const SAMPLE_EDGE_BYTES: u64 = 64 * 1024;
const SAMPLE_BLOCK_BYTES: u64 = 4 * 1024;
const SAMPLE_BLOCKS: u64 = 14;

pub fn hex(address: u64) -> String {
    format!("0x{address:x}")
}

/// True for a 64-digit hexadecimal SHA-256 digest: a binary ID, not a path.
pub fn is_binary_id(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// A binary resolved from an ID or a local path.
#[derive(Debug, Clone, Serialize)]
pub struct Target {
    pub binary_id: String,
    /// The path as resolved, when the caller gave a path.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// True when this call copied the file into the store.
    pub imported: bool,
    /// How a path was tied to its ID in this call: `full_digest` when the
    /// file was hashed, `sampled` when a saved record of the same path,
    /// size, modification time, file identity, and sampled content was
    /// reused.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path_check: Option<&'static str>,
    #[serde(skip)]
    pub snapshot: Option<PathBuf>,
}

#[derive(Serialize, Deserialize)]
struct PathRecord {
    path: String,
    size: u64,
    modified_ns: u128,
    /// What the file system says identifies this version of the file,
    /// besides its size and modification time. See [`file_identity`].
    #[serde(default)]
    identity: String,
    sample_sha256: String,
    binary_id: String,
}

/// SHA-256 over the size, both edges, and evenly spaced blocks of a file.
/// A changed file of the same size and time is caught when the change
/// touches a sampled byte. The full digest is the binary ID itself.
fn sample_digest(file: &mut File, size: u64) -> Result<String> {
    let mut hasher = Sha256::new();
    hasher.update(size.to_le_bytes());
    let mut buffer = vec![0_u8; SAMPLE_EDGE_BYTES as usize];
    let mut read_at = |offset: u64, length: u64, hasher: &mut Sha256| -> Result<()> {
        let length = length.min(size.saturating_sub(offset)) as usize;
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut buffer[..length])?;
        hasher.update(&buffer[..length]);
        Ok(())
    };
    read_at(0, SAMPLE_EDGE_BYTES, &mut hasher)?;
    if size > SAMPLE_EDGE_BYTES {
        read_at(
            size.saturating_sub(SAMPLE_EDGE_BYTES),
            SAMPLE_EDGE_BYTES,
            &mut hasher,
        )?;
        for block in 1..=SAMPLE_BLOCKS {
            let offset = size / (SAMPLE_BLOCKS + 1) * block;
            read_at(offset, SAMPLE_BLOCK_BYTES, &mut hasher)?;
        }
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn path_cache_file(root: &Path, canonical: &Path, create: bool) -> Result<PathBuf> {
    let directory = root.join(PATH_CACHE_DIRECTORY);
    if create {
        fs::create_dir_all(&directory)?;
    }
    if let Ok(metadata) = fs::symlink_metadata(&directory) {
        ensure!(
            metadata.is_dir() && !store::is_redirect(&metadata),
            "the store path cache is not a plain directory"
        );
    }
    let key = format!(
        "{:x}",
        Sha256::digest(canonical.to_string_lossy().as_bytes())
    );
    Ok(directory.join(format!("{key}.json")))
}

fn modified_ns(metadata: &fs::Metadata) -> u128 {
    metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |duration| duration.as_nanos())
}

/// File system facts used by the Unix sampled path-record shortcut: device,
/// inode, and inode change time. Windows exposes no equivalent change time
/// here, so its records are written for diagnostics but never trusted to
/// skip the full content digest.
fn file_identity(metadata: &fs::Metadata) -> String {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        format!(
            "unix:{}:{}:{}:{}",
            metadata.dev(),
            metadata.ino(),
            metadata.ctime(),
            metadata.ctime_nsec()
        )
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        format!(
            "windows:{}:{}",
            metadata.creation_time(),
            metadata.last_write_time()
        )
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = metadata;
        String::new()
    }
}

/// Resolve a path the caller's policy already accepted to a binary ID,
/// importing the file on first use. On Unix, a later call with the same
/// unchanged file can reuse the saved path record. Windows rehashes because
/// its available file identity does not detect every in-place edit.
pub fn import_path(root: &Path, canonical: &Path, max_input_bytes: u64) -> Result<Target> {
    let file = File::open(canonical);
    // Windows rejects opening a directory as a file before we can inspect its handle.
    if file.is_err() {
        ensure!(!canonical.is_dir(), "input must be a regular file");
    }
    let file = file.with_context(|| format!("opening {}", canonical.display()))?;
    import_open_file(root, canonical, file, max_input_bytes)
}

/// Import a canonical path through a no-follow walk of a path-only import
/// root. MCP servers with a lifetime root anchor use `import_admitted_file`
/// instead so a rebound root pathname cannot change the source object.
pub fn import_path_under_root(
    root: &Path,
    canonical: &Path,
    import_root: &Path,
    max_input_bytes: u64,
) -> Result<Target> {
    let file = store::open_import_root_file(import_root, canonical)?;
    import_open_file(root, canonical, file, max_input_bytes)
}

/// Import bytes from a handle already admitted by the MCP server's pinned
/// import root. The caller keeps the root identity policy across requests.
pub fn import_admitted_file(
    root: &Path,
    canonical: &Path,
    file: File,
    max_input_bytes: u64,
) -> Result<Target> {
    import_open_file(root, canonical, file, max_input_bytes)
}

/// Import from the admitted handle. The pathname is only a cache key and
/// display name; every byte sampled, hashed and copied comes from this FD.
pub(crate) fn import_open_file(
    root: &Path,
    canonical: &Path,
    file: File,
    max_input_bytes: u64,
) -> Result<Target> {
    import_open_file_inner(root, canonical, file, max_input_bytes, true)
}

/// Import an already admitted cache backing file with a single full source
/// read when the store has no same-size object. A possible duplicate is
/// hashed first so a second pathname can reuse it without staging another
/// multi-gigabyte copy. A matching path record remains a fast warm exit.
pub(crate) fn import_open_file_streaming(
    root: &Path,
    canonical: &Path,
    file: File,
    max_input_bytes: u64,
) -> Result<Target> {
    import_open_file_inner(root, canonical, file, max_input_bytes, false)
}

fn import_open_file_inner(
    root: &Path,
    canonical: &Path,
    mut file: File,
    max_input_bytes: u64,
    probe_existing_digest: bool,
) -> Result<Target> {
    let metadata = file.metadata()?;
    ensure!(metadata.is_file(), "input must be a regular file");
    let size = metadata.len();
    ensure!(
        size <= max_input_bytes,
        "input is {size} bytes, above configured limit {max_input_bytes}"
    );
    let shown = canonical.display().to_string();
    // Windows canonical paths carry a verbatim prefix that callers never typed.
    let shown = shown.strip_prefix(r"\\?\").unwrap_or(&shown).to_owned();
    let sample = sample_digest(&mut file, size)?;
    #[cfg(not(windows))]
    {
        let record_path = path_cache_file(root, canonical, false)?;
        if let Ok(bytes) = fs::read(&record_path)
            && bytes.len() <= 16 * 1024
            && let Ok(record) = serde_json::from_slice::<PathRecord>(&bytes)
            && record.path == shown
            && record.size == size
            && record.modified_ns == modified_ns(&metadata)
            && !record.identity.is_empty()
            && record.identity == file_identity(&metadata)
            && record.sample_sha256 == sample
            && is_binary_id(&record.binary_id)
            && store::object_directory(root, &record.binary_id, false)
                .ok()
                .and_then(|directory| fs::metadata(directory.join("input.bin")).ok())
                .is_some_and(|stored| stored.is_file() && stored.len() == size)
            && file.metadata().is_ok_and(|current| {
                current.len() == size
                    && modified_ns(&current) == modified_ns(&metadata)
                    && file_identity(&current) == file_identity(&metadata)
            })
        {
            return Ok(Target {
                binary_id: record.binary_id,
                path: Some(shown),
                imported: false,
                path_check: Some("sampled"),
                snapshot: None,
            });
        }
    }
    // A same-size object is only a possible duplicate: hash the admitted
    // source handle before staging, then verify any matching stored object.
    // When there is no size candidate, the staged copy computes its digest
    // on the source's only full pass. Generic imports keep their prehash.
    let probe_existing_digest =
        probe_existing_digest || store::has_snapshot_size_candidate(root, size)?;
    let existing = if !probe_existing_digest {
        None
    } else {
        match fs::symlink_metadata(root.join("objects")) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            _ => {
                let digest = store::hash_open_file_bounded(&mut file, max_input_bytes)?;
                store::open_snapshot_with_max_bytes(root, &digest, Some(max_input_bytes))
                    .ok()
                    .map(|snapshot| (digest, snapshot))
            }
        }
    };
    let (binary_id, snapshot, imported) = match existing {
        Some((digest, snapshot)) => (digest, snapshot, false),
        None => {
            let (snapshot, published) = store::snapshot_input_from_file_with_status(
                canonical,
                file,
                root,
                max_input_bytes,
            )?;
            (snapshot.binary_id, snapshot.path, published)
        }
    };
    let record = PathRecord {
        path: shown.clone(),
        size,
        modified_ns: modified_ns(&metadata),
        identity: file_identity(&metadata),
        sample_sha256: sample,
        binary_id: binary_id.clone(),
    };
    // The record is a cache. Failing to save it only costs a later hash.
    if let Ok(record_path) = path_cache_file(root, canonical, true) {
        let temporary = record_path.with_extension(format!("{}.tmp", std::process::id()));
        if fs::write(&temporary, serde_json::to_vec(&record)?).is_ok()
            && fs::rename(&temporary, &record_path).is_err()
        {
            let _ = fs::remove_file(&temporary);
        }
    }
    // The `.mui` files beside a PE image, linked once (`pe_resource_links`).
    crate::pe_resource_links::record(root, &binary_id, canonical);
    Ok(Target {
        binary_id,
        path: Some(shown),
        imported,
        path_check: Some("full_digest"),
        snapshot: Some(snapshot),
    })
}

/// Resolve a CLI target: a binary ID as given, or a local file path.
pub fn resolve_cli_target(root: &Path, text: &str, max_input_bytes: u64) -> Result<Target> {
    if is_binary_id(text) {
        return Ok(Target {
            binary_id: text.to_ascii_lowercase(),
            path: None,
            imported: false,
            path_check: None,
            snapshot: None,
        });
    }
    import_path(root, &cli_input_path(text)?, max_input_bytes)
}

fn cli_input_path(text: &str) -> Result<PathBuf> {
    ensure!(!text.is_empty(), "provide a binary ID or a file path");
    ensure!(text.len() <= 4096, "path exceeds 4096 bytes");
    Path::new(text)
        .canonicalize()
        .with_context(|| format!("{text} is neither a 64-digit binary ID nor a readable file path"))
}

/// Capture once inside the active private capsule draft's empty store.
/// There is no snapshot or path record to reuse in that store.
pub(crate) fn capture_private_draft_input(
    root: &Path,
    text: &str,
    max_input_bytes: u64,
) -> Result<store::Snapshot> {
    let canonical = private_draft_input_path(root, text, max_input_bytes)?;
    store::snapshot_input(&canonical, root, max_input_bytes)
}

pub(crate) fn capture_private_draft_bytes(
    root: &Path,
    text: &str,
    max_input_bytes: u64,
) -> Result<store::CapturedDraftSnapshot> {
    let canonical = private_draft_input_path(root, text, max_input_bytes)?;
    store::snapshot_input_with_capture(&canonical, root, max_input_bytes)
}

fn private_draft_input_path(root: &Path, text: &str, max_input_bytes: u64) -> Result<PathBuf> {
    ensure!(
        crate::capsule::owns_draft_store(root),
        "capture requires the active private capsule draft store"
    );
    match fs::symlink_metadata(root) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
        Ok(_) => bail!("capture requires a new private capsule draft store"),
    }
    ensure!(!is_binary_id(text), "cold capsule requires an input path");
    let canonical = cli_input_path(text)?;
    let metadata =
        fs::metadata(&canonical).with_context(|| format!("opening {}", canonical.display()))?;
    ensure!(metadata.is_file(), "input must be a regular file");
    let size = metadata.len();
    ensure!(
        size <= max_input_bytes,
        "input is {size} bytes, above configured limit {max_input_bytes}"
    );
    Ok(canonical)
}

/// Verified indexes kept in memory by a long-lived process.
#[derive(Default)]
pub struct IndexCache {
    functions: Mutex<HashMap<String, Arc<FunctionIndex>>>,
    references: Mutex<HashMap<String, Arc<QuickRefs>>>,
    /// The string index ID of a binary and, when it fits the in-memory
    /// bound, its verified rows.
    strings: Mutex<HashMap<String, CachedStrings>>,
    /// The instruction coverage of proposed owners already probed, by
    /// binary ID and function start. An address inside a function is
    /// attributed to it only when a recovered instruction covers it; this
    /// keeps the recovered ranges, so a later address of the same function
    /// needs neither the image nor a second analysis.
    bodies: Mutex<HashMap<(String, u64), Arc<lookup::BodySpans>>>,
    /// The image the last ownership probe or PE import lookup read, with
    /// its binary ID and snapshot path. An image computes its lookup tables
    /// on first use; a probe of another function of the same binary reuses
    /// them instead of opening the image and computing them again.
    probed_image: Mutex<Option<(String, PathBuf, Arc<Image>)>>,
}

type CachedStrings = (String, Option<Arc<strings::LoadedIndex>>);

/// Functions whose instruction coverage one process keeps.
const MAX_CACHED_BODIES: usize = 4096;
/// A function whose coverage has more separate ranges is probed each time.
const MAX_CACHED_BODY_SPANS: usize = 512;
/// The largest snapshot whose opened image a process keeps between probes.
const MAX_KEPT_IMAGE_BYTES: u64 = 1 << 30;

impl IndexCache {
    /// True when a call for this binary needs no file access to answer:
    /// the function index, and the reference and string indexes when the
    /// task uses them, are already in memory.
    pub fn is_warm(&self, binary_id: &str, references: bool, strings: bool) -> bool {
        Self::get(&self.functions, binary_id).is_some()
            && (!references || Self::get(&self.references, binary_id).is_some())
            && (!strings
                || self
                    .strings
                    .lock()
                    .is_ok_and(|map| map.contains_key(binary_id)))
    }

    fn get<T>(map: &Mutex<HashMap<String, Arc<T>>>, binary_id: &str) -> Option<Arc<T>> {
        map.lock().ok()?.get(binary_id).cloned()
    }

    fn put<T>(map: &Mutex<HashMap<String, Arc<T>>>, binary_id: &str, value: Arc<T>) {
        if let Ok(mut map) = map.lock() {
            if map.len() >= MAX_CACHED_BINARIES && !map.contains_key(binary_id) {
                map.clear();
            }
            map.insert(binary_id.to_owned(), value);
        }
    }

    /// Evict any cached function or reference indexes scoped to `overlay_root`.
    pub fn evict_overlay(&self, overlay_root: &Path) {
        let mut prefixes = vec![format!("{}@", overlay_root.display())];
        if let Ok(canon) = overlay_root.canonicalize() {
            let canon_prefix = format!("{}@", canon.display());
            if !prefixes.contains(&canon_prefix) {
                prefixes.push(canon_prefix);
            }
        }
        if let Ok(mut functions) = self.functions.lock() {
            functions.retain(|key, _| !prefixes.iter().any(|prefix| key.starts_with(prefix)));
        }
        if let Ok(mut references) = self.references.lock() {
            references.retain(|key, _| !prefixes.iter().any(|prefix| key.starts_with(prefix)));
        }
    }
}

/// A function index build running on a thread of its own in this process.
struct IndexBuild {
    /// `None` while running; then `Ok` once the index is published, or the
    /// error or panic that stopped the build.
    outcome: Mutex<Option<std::result::Result<Arc<FunctionIndex>, String>>>,
    finished: std::sync::Condvar,
}

impl IndexBuild {
    /// Wait for the outcome until `deadline` (forever with `None`), or, with
    /// a deadline, until the calling thread's unit of work is cancelled (see
    /// [`crate::decompile::cancel::ambient_cancelled`]): a client that stops
    /// waiting does not keep its worker. The build itself continues and is
    /// published for a later call.
    fn wait(
        &self,
        deadline: Option<Instant>,
    ) -> Option<std::result::Result<Arc<FunctionIndex>, String>> {
        let mut outcome = self
            .outcome
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        loop {
            if let Some(done) = outcome.as_ref() {
                return Some(done.clone());
            }
            if deadline.is_some() && crate::decompile::cancel::ambient_cancelled() {
                return None;
            }
            let wait = match deadline {
                Some(deadline) => match deadline.checked_duration_since(Instant::now()) {
                    Some(left) if !left.is_zero() => left,
                    _ => return None,
                },
                None => Duration::from_secs(3600),
            }
            .min(CANCEL_POLL);
            outcome = self
                .finished
                .wait_timeout(outcome, wait)
                .unwrap_or_else(|error| error.into_inner())
                .0;
        }
    }
}

/// Builds in flight in this process, by store root and binary ID.
fn index_builds() -> &'static Mutex<HashMap<(PathBuf, String), Arc<IndexBuild>>> {
    static BUILDS: std::sync::OnceLock<Mutex<HashMap<(PathBuf, String), Arc<IndexBuild>>>> =
        std::sync::OnceLock::new();
    BUILDS.get_or_init(Default::default)
}

/// True while this process builds the function index of `binary_id` in
/// `root` on a thread of its own. A caller can wait for the build to be
/// published without taking a worker: the build needs none of its own.
pub fn index_build_running(root: &Path, binary_id: &str) -> bool {
    let idx_root =
        crate::overlay::effective_index_root(root, binary_id).unwrap_or_else(|_| root.to_path_buf());
    index_builds()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .contains_key(&(idx_root, binary_id.to_owned()))
}

/// The running build of this binary's function index, or a new one started
/// on its own thread from the verified snapshot. `None` when the process
/// already runs [`MAX_BACKGROUND_INDEX_BUILDS`] builds or no thread starts.
fn background_index_build(
    root: &Path,
    binary_id: &str,
    snapshot: &Path,
    image: Arc<Image>,
) -> Option<Arc<IndexBuild>> {
    let idx_root =
        crate::overlay::effective_index_root(root, binary_id).unwrap_or_else(|_| root.to_path_buf());
    let key = (idx_root.clone(), binary_id.to_owned());
    let mut builds = index_builds()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if let Some(build) = builds.get(&key) {
        return Some(build.clone());
    }
    if builds.len() >= MAX_BACKGROUND_INDEX_BUILDS {
        return None;
    }
    let build = Arc::new(IndexBuild {
        outcome: Mutex::new(None),
        finished: std::sync::Condvar::new(),
    });
    let binding = crate::overlay::current();
    let (shared, root, binary_id, snapshot) = (
        build.clone(),
        root.to_path_buf(),
        binary_id.to_owned(),
        snapshot.to_path_buf(),
    );
    let started = std::thread::Builder::new()
        .name("zword-function-index".to_owned())
        .spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                crate::overlay::with_binding(binding, || {
                    function_index::build(&root, &binary_id, &snapshot, &image).map(Arc::new)
                })
            }))
            .map_err(|panic| {
                let message = panic
                    .downcast_ref::<&str>()
                    .map(|text| (*text).to_owned())
                    .or_else(|| panic.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "unknown panic".to_owned());
                format!(
                    "function index build panicked: {}",
                    crate::sweep_results::inert_panic_text(&message, 512)
                )
            })
            .and_then(|built| built.map_err(|error| format!("{error:#}")));
            // Leave the table first, so a later call that finds no entry
            // finds the published index instead.
            index_builds()
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .remove(&(idx_root, binary_id));
            *shared
                .outcome
                .lock()
                .unwrap_or_else(|error| error.into_inner()) = Some(outcome);
            shared.finished.notify_all();
        });
    if started.is_err() {
        return None;
    }
    builds.insert(key, build.clone());
    Some(build)
}

/// A wall-clock bound on the preparation one call performs.
#[derive(Debug, Clone, Copy)]
pub struct Budget {
    pub ms: Option<u64>,
    started: Instant,
}

impl Budget {
    /// `None` selects the default. Values are clamped to the maximum.
    pub fn new(ms: Option<u64>) -> Self {
        Self {
            ms: Some(ms.unwrap_or(DEFAULT_BUDGET_MS).min(MAX_BUDGET_MS)),
            started: Instant::now(),
        }
    }

    /// Run preparation to completion.
    pub fn unbounded() -> Self {
        Self {
            ms: None,
            started: Instant::now(),
        }
    }

    fn deadline(&self) -> Option<Instant> {
        self.ms.map(|ms| self.started + Duration::from_millis(ms))
    }

    fn spent(&self) -> bool {
        self.deadline()
            .is_some_and(|deadline| Instant::now() >= deadline)
    }

    fn elapsed_ms(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }
}

/// A function or address named by the caller.
#[derive(Debug, Clone)]
pub enum Subject {
    Address(u64),
    Name(String),
}

/// Parse a CLI function argument. `0x` marks an address. Any other text is
/// a name, including text that is also a hexadecimal number such as `add`.
pub fn parse_subject(text: &str) -> Result<Subject> {
    ensure!(
        !text.is_empty() && text.len() <= MAX_QUERY_BYTES,
        "function must be 1..={MAX_QUERY_BYTES} bytes"
    );
    if let Some(digits) = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        ensure!(
            (1..=16).contains(&digits.len()) && digits.bytes().all(|b| b.is_ascii_hexdigit()),
            "address must contain 1 to 16 hexadecimal digits"
        );
        return Ok(Subject::Address(u64::from_str_radix(digits, 16)?));
    }
    Ok(Subject::Name(text.to_owned()))
}

type Opened = std::result::Result<(PathBuf, Arc<Image>), String>;
/// A stage result: the value, or the response to return instead.
pub(crate) type Stage<T> = Result<std::result::Result<T, Value>>;

macro_rules! stage {
    ($expression:expr) => {
        match $expression? {
            Ok(value) => value,
            Err(response) => return Ok(response),
        }
    };
}

/// One call's view of a binary: where the store is, how to open the image,
/// and how much preparation the call may do.
pub struct Session<'a> {
    pub root: &'a Path,
    pub binary_id: &'a str,
    /// Returns the verified snapshot path and the image it denotes. Called
    /// at most once, and only when an index must be built or code analyzed.
    pub open: &'a dyn Fn() -> Result<(PathBuf, OpenedImage)>,
    pub cache: Option<&'a IndexCache>,
    pub budget: Budget,
    /// The call to repeat, echoed in a `preparing` result.
    pub retry: Value,
    /// The bytes one reply may hold on the calling interface, when the
    /// interface has a reply budget (the MCP server's answer pages). The
    /// CLI prints one answer whole and leaves it unset.
    pub reply_bytes: Option<usize>,
    /// Receives the reference scan's progress in thousandths.
    pub progress: Option<&'a AtomicU32>,
    opened: OnceCell<Opened>,
    /// A function index loaded from the store before `functions` asked.
    loaded: OnceCell<Arc<FunctionIndex>>,
    worked: Cell<bool>,
    /// The stored lines the last `decompile` of this session returned.
    returned: RefCell<Option<Arc<ReturnedLines>>>,
    /// The indexes this call built (or waited for while another thread of
    /// this process built them), with the milliseconds each took.
    built: RefCell<Vec<(&'static str, u64)>>,
}

/// The stored lines (with their tokens and call sites) that a
/// [`decompile`] answer returned, kept by its session so that the
/// read-time layers (annotations, types, classes) apply to them without
/// reading the stored page again.
#[derive(Debug)]
pub struct ReturnedLines {
    pub entry: u64,
    pub artifact_id: String,
    pub offset: usize,
    pub lines: Vec<crate::decompile::SourceLine>,
}

/// The stored lines of a decompile answer: the ones its session kept, or
/// read again from the store.
pub enum AnswerLines {
    Kept(Arc<ReturnedLines>),
    Read(Vec<crate::decompile::SourceLine>),
}

impl std::ops::Deref for AnswerLines {
    type Target = [crate::decompile::SourceLine];

    fn deref(&self) -> &Self::Target {
        match self {
            AnswerLines::Kept(kept) => &kept.lines,
            AnswerLines::Read(lines) => lines,
        }
    }
}

/// The `count` stored lines from `offset` of decompilation `artifact_id`
/// of the function at `entry`: from `session` when its last `decompile`
/// returned exactly them, otherwise read from the store. Fewer lines when
/// the stored pseudocode ends early.
pub fn answer_lines(
    root: &Path,
    binary_id: &str,
    session: Option<&Session<'_>>,
    entry: u64,
    artifact_id: &str,
    offset: usize,
    count: usize,
) -> Result<AnswerLines> {
    if let Some(kept) =
        session.and_then(|session| session.returned_lines(entry, artifact_id, offset, count))
    {
        return Ok(AnswerLines::Kept(kept));
    }
    let mut lines = Vec::with_capacity(count.min(4096));
    while lines.len() < count {
        let page = decomp_store::read_decompilation_page(
            root,
            binary_id,
            entry,
            artifact_id,
            offset + lines.len(),
            (count - lines.len()).min(decomp_store::MAX_DECOMPILATION_PAGE_LINES),
        )?;
        if page.lines.is_empty() {
            break;
        }
        lines.extend(page.lines);
    }
    lines.truncate(count);
    Ok(AnswerLines::Read(lines))
}

impl<'a> Session<'a> {
    /// The stored lines the last [`decompile`] of this session returned,
    /// when they are the `count` lines from `offset` of decompilation
    /// `artifact_id` of the function at `entry`.
    pub fn returned_lines(
        &self,
        entry: u64,
        artifact_id: &str,
        offset: usize,
        count: usize,
    ) -> Option<Arc<ReturnedLines>> {
        let returned = self.returned.borrow();
        let known = returned.as_ref()?;
        (known.entry == entry
            && known.artifact_id == artifact_id
            && known.offset == offset
            && known.lines.len() == count)
            .then(|| known.clone())
    }

    pub fn new(
        root: &'a Path,
        binary_id: &'a str,
        open: &'a dyn Fn() -> Result<(PathBuf, OpenedImage)>,
    ) -> Self {
        Self {
            root,
            binary_id,
            open,
            cache: None,
            budget: Budget::new(None),
            retry: Value::Null,
            reply_bytes: None,
            progress: None,
            opened: OnceCell::new(),
            loaded: OnceCell::new(),
            worked: Cell::new(false),
            returned: RefCell::new(None),
            built: RefCell::new(Vec::new()),
        }
    }

    /// What this call prepared before answering: `None` when every index it
    /// used was already cached or stored. Otherwise `built_now: true`, the
    /// indexes in the order they were built, and the milliseconds spent on
    /// them, so a reply says when it paid for its prerequisites.
    pub fn prepared(&self) -> Option<Value> {
        let built = self.built.borrow();
        if built.is_empty() {
            return None;
        }
        Some(json!({
            "built_now": true,
            "indexes": built.iter().map(|(name, _)| *name).collect::<Vec<_>>(),
            "ms": built.iter().map(|(_, ms)| *ms).sum::<u64>(),
            "stage_ms": built
                .iter()
                .map(|(name, ms)| (name.to_string(), json!(ms)))
                .collect::<serde_json::Map<String, Value>>(),
        }))
    }

    fn record_built(&self, index: &'static str, started: Instant) {
        self.built
            .borrow_mut()
            .push((index, started.elapsed().as_millis() as u64));
    }

    pub(crate) fn image(&self) -> Result<&Opened> {
        if self.opened.get().is_none() {
            let opened = match (self.open)()? {
                (path, OpenedImage::Image(image)) => Ok((path, Arc::from(image))),
                (_, OpenedImage::Unsupported(message)) => Err(message),
            };
            let _ = self.opened.set(opened);
        }
        Ok(self.opened.get().expect("image slot was just filled"))
    }

    /// The image, for an ownership probe or a PE import lookup: work a
    /// navigation answer repeats for each address. A long-lived process
    /// keeps the image of the binary such a call read last, so this call
    /// opens it only when another binary was read since, or none.
    fn kept_image(&self) -> Result<&Opened> {
        let Some(cache) = self.cache else {
            return self.image();
        };
        if self.opened.get().is_none()
            && let Ok(kept) = cache.probed_image.lock()
            && let Some((binary_id, snapshot, image)) = kept.as_ref()
            && binary_id == self.binary_id
        {
            let _ = self.opened.set(Ok((snapshot.clone(), image.clone())));
        }
        let opened = self.image()?;
        if let Ok((snapshot, image)) = opened
            && let Ok(mut kept) = cache.probed_image.lock()
            && !kept
                .as_ref()
                .is_some_and(|(_, _, held)| Arc::ptr_eq(held, image))
        {
            // The image of another binary is dropped either way.
            *kept = fs::metadata(snapshot)
                .is_ok_and(|metadata| metadata.len() <= MAX_KEPT_IMAGE_BYTES)
                .then(|| (self.binary_id.to_owned(), snapshot.clone(), image.clone()));
        }
        Ok(opened)
    }

    fn unsupported(&self, message: &str) -> Value {
        json!({
            "status": "unsupported",
            "binary_id": self.binary_id,
            "message": message,
        })
    }

    fn preparing(
        &self,
        stage: &str,
        fraction: f64,
        done: usize,
        total: usize,
        known: Value,
    ) -> Value {
        let overall = ((done as f64 + fraction.clamp(0.0, 1.0)) / total.max(1) as f64).min(0.999);
        json!({
            "status": "preparing",
            "binary_id": self.binary_id,
            "retryable": true,
            "preparing": {
                "stage": stage,
                "stage_progress": (fraction * 1000.0).round() / 1000.0,
                "progress": (overall * 1000.0).round() / 1000.0,
                "stages_done": done,
                "stages_total": total,
                "budget_ms": self.budget.ms,
                "elapsed_ms": self.budget.elapsed_ms(),
                // Why this is not an answer yet: the call's own time bound,
                // not a discovery bound or missing analysis.
                "bounded_by": "budget_ms",
                "max_budget_ms": MAX_BUDGET_MS,
            },
            "known": known,
            "retry": self.retry,
            "next": format!(
                "Repeat retry: it continues from the saved work. To wait for the answer in \
                 one call instead, repeat it with a larger budget_ms (at most {MAX_BUDGET_MS}); \
                 the call blocks until preparation finishes or the budget ends."
            ),
            "message": "Preparation did not finish within this call's budget. What was \
                        prepared is saved. Repeat the same call to continue; it finishes in a \
                        bounded number of calls. Pass a larger budget_ms to wait longer in one \
                        call. This is not an empty result.",
        })
    }

    /// True when a later stage must not start in this call.
    fn out_of_budget(&self) -> bool {
        self.worked.get() && self.budget.spent()
    }

    fn index_cache_key(&self) -> Result<String> {
        let idx_root = crate::overlay::effective_index_root(self.root, self.binary_id)?;
        if idx_root == self.root {
            Ok(self.binary_id.to_owned())
        } else {
            Ok(format!("{}@{}", idx_root.display(), self.binary_id))
        }
    }

    /// The function index: cached, loaded, or built from the image.
    pub(crate) fn functions(&self, done: usize, total: usize) -> Stage<Arc<FunctionIndex>> {
        if let Some(index) = self.loaded.get() {
            return Ok(Ok(index.clone()));
        }
        let cache_key = self.index_cache_key()?;
        // A kept index is reused while the user's function definitions are
        // the ones it was built with (another process may have changed them).
        if let Some(cache) = self.cache
            && let Some(index) = IndexCache::get(&cache.functions, &cache_key)
            && function_index::definitions_current(self.root, self.binary_id, &index.header)?
        {
            return Ok(Ok(index));
        }
        let index = match function_index::load(self.root, self.binary_id)? {
            function_index::Stored::Ready(index) => Arc::new(index),
            function_index::Stored::Absent | function_index::Stored::Damaged(_) => {
                if self.out_of_budget() {
                    return Ok(Err(self.preparing(
                        "function_index",
                        0.0,
                        done,
                        total,
                        Value::Null,
                    )));
                }
                let (snapshot, image) = match self.image()? {
                    Ok(opened) => opened,
                    Err(message) => return Ok(Err(self.unsupported(message))),
                };
                if image.info.format == "macho" && image.info.architecture == "arm" {
                    return Ok(Err(self.unsupported(
                        "ARMv7 Mach-O supports targeted entry analysis. Inspect the slice for its verified Thumb entry, then pass that address to decompile.",
                    )));
                }
                self.worked.set(true);
                let started = Instant::now();
                // A long-lived process builds on a thread of its own and
                // waits within the budget; the build continues after a
                // `preparing` answer and a later call finds it published.
                // A one-shot process builds here: its threads end with it.
                let build = self.cache.and_then(|_| {
                    background_index_build(self.root, self.binary_id, snapshot, image.clone())
                });
                let built = match build {
                    Some(build) => {
                        let wait = self
                            .budget
                            .deadline()
                            .map(|deadline| deadline.max(Instant::now() + MIN_INDEX_WAIT));
                        match build.wait(wait) {
                            None => {
                                return Ok(Err(self.preparing(
                                    "function_index",
                                    0.0,
                                    done,
                                    total,
                                    Value::Null,
                                )));
                            }
                            Some(Err(message)) => bail!("{message}"),
                            Some(Ok(index)) => index,
                        }
                    }
                    None => Arc::new(function_index::build(
                        self.root,
                        self.binary_id,
                        snapshot,
                        image,
                    )?),
                };
                self.record_built("function_index", started);
                built
            }
        };
        if let Some(cache) = self.cache {
            IndexCache::put(&cache.functions, &cache_key, index.clone());
        }
        Ok(Ok(index))
    }

    /// Drop the function index this process keeps for the binary after the
    /// user's function definitions changed: the next use loads or rebuilds
    /// it. (A kept reference index names the function index it was built
    /// on and is not reused with another.)
    pub(crate) fn forget_function_index(&self) {
        if let Some(cache) = self.cache
            && let Ok(mut functions) = cache.functions.lock()
        {
            functions.remove(self.binary_id);
            if let Some(ov) = crate::overlay::overlay_for(self.root) {
                functions.remove(&format!("{}@{}", ov.display(), self.binary_id));
                if let Ok(canon) = ov.canonicalize() {
                    functions.remove(&format!("{}@{}", canon.display(), self.binary_id));
                }
            }
        }
    }

    /// The image, opened for this caller alone, when no function index is
    /// cached or stored and a table of the image (PE exception directory,
    /// symbols, unwind or Go runtime table) declares a function start at
    /// `address`. The caller can then decompile from that start without
    /// building the index, which costs a pass of function discovery over the
    /// whole image. Otherwise `None`, with the image or the stored index
    /// kept for the call's later stages.
    fn table_entry(&self, address: u64) -> Result<Option<Box<Image>>> {
        if self.opened.get().is_some() || self.loaded.get().is_some() {
            return Ok(None);
        }
        let cache_key = self.index_cache_key()?;
        if let Some(cache) = self.cache
            && IndexCache::get(&cache.functions, &cache_key).is_some()
        {
            return Ok(None);
        }
        if let function_index::Stored::Ready(index) =
            function_index::load(self.root, self.binary_id)?
        {
            let index = Arc::new(index);
            if let Some(cache) = self.cache {
                IndexCache::put(&cache.functions, &cache_key, index.clone());
            }
            let _ = self.loaded.set(index);
            return Ok(None);
        }
        let (snapshot, image) = match (self.open)()? {
            (snapshot, OpenedImage::Image(image)) => (snapshot, image),
            (_, OpenedImage::Unsupported(message)) => {
                let _ = self.opened.set(Err(message));
                return Ok(None);
            }
        };
        let declared = if image.info.format == "macho" && image.info.architecture == "arm" {
            let entry = lookup::canonical_native_entry(&image, address);
            image
                .armv7_macho_entry_window()
                .is_some_and(|(start, _)| entry == start)
        } else {
            image.function_extents().contains_key(&address)
        };
        if declared {
            return Ok(Some(image));
        }
        let _ = self.opened.set(Ok((snapshot, image.into())));
        Ok(None)
    }

    /// The quick reference index. `known` builds the partial answer from the
    /// rows an unfinished scan already has.
    pub(crate) fn references(
        &self,
        index: &FunctionIndex,
        done: usize,
        total: usize,
        known: &dyn Fn(Option<&PartialRows>) -> Value,
    ) -> Stage<Arc<QuickRefs>> {
        let cache_key = self.index_cache_key()?;
        if let Some(cache) = self.cache
            && let Some(refs) = IndexCache::get(&cache.references, &cache_key)
            && refs.header.function_index_id == index.index_id()
        {
            return Ok(Ok(refs));
        }
        let refs = match quick_refs::load(self.root, self.binary_id, index.index_id())? {
            quick_refs::Stored::Ready(refs) => refs,
            quick_refs::Stored::Absent | quick_refs::Stored::Damaged(_) => {
                if self.out_of_budget() {
                    return Ok(Err(self.preparing(
                        "reference_scan",
                        0.0,
                        done,
                        total,
                        known(None),
                    )));
                }
                let (snapshot, image) = match self.image()? {
                    Ok(opened) => opened,
                    Err(message) => return Ok(Err(self.unsupported(message))),
                };
                self.worked.set(true);
                let started = Instant::now();
                let report = |fraction: f64| {
                    if let Some(progress) = self.progress {
                        progress.store((fraction * 1000.0) as u32, Ordering::Relaxed);
                    }
                };
                match quick_refs::build(
                    self.root,
                    self.binary_id,
                    snapshot,
                    image,
                    index,
                    self.budget.deadline(),
                    &report,
                )? {
                    BuildOutcome::Ready(refs) => {
                        self.record_built("reference_index", started);
                        refs
                    }
                    BuildOutcome::Preparing { fraction, partial } => {
                        return Ok(Err(self.preparing(
                            "reference_scan",
                            fraction,
                            done,
                            total,
                            known(Some(&partial)),
                        )));
                    }
                }
            }
        };
        let refs = Arc::new(refs);
        if let Some(cache) = self.cache {
            IndexCache::put(&cache.references, &cache_key, refs.clone());
        }
        Ok(Ok(refs))
    }

    /// The string index ID and its rows when a process cache holds them,
    /// building the index when the store has none.
    fn string_index(&self, done: usize, total: usize) -> Stage<CachedStrings> {
        if let Some(cache) = self.cache
            && let Ok(map) = cache.strings.lock()
            && let Some(cached) = map.get(self.binary_id)
        {
            return Ok(Ok(cached.clone()));
        }
        let index_id = match strings::find_index(self.root, self.binary_id)? {
            Some(index) => index.index_id,
            None => {
                if self.out_of_budget() {
                    return Ok(Err(self.preparing(
                        "string_index",
                        0.0,
                        done,
                        total,
                        Value::Null,
                    )));
                }
                let snapshot = match self.image()? {
                    Ok((snapshot, _)) => snapshot,
                    Err(message) => return Ok(Err(self.unsupported(message))),
                };
                self.worked.set(true);
                let started = Instant::now();
                match strings::build_with_snapshot(self.root, self.binary_id, snapshot)? {
                    strings::StringBuild::Built(index) => {
                        self.record_built("string_index", started);
                        index.index_id
                    }
                    strings::StringBuild::Unsupported(unsupported) => {
                        return Ok(Err(self.unsupported(&unsupported.message)));
                    }
                }
            }
        };
        let Some(cache) = self.cache else {
            return Ok(Ok((index_id, None)));
        };
        // A long-lived process keeps the verified rows, so later searches
        // do not read the index file again.
        let loaded = strings::load(self.root, self.binary_id, &index_id)?.map(Arc::new);
        let cached = (index_id, loaded);
        if let Ok(mut map) = cache.strings.lock() {
            if map.len() >= MAX_CACHED_BINARIES {
                map.clear();
            }
            map.insert(self.binary_id.to_owned(), cached.clone());
        }
        Ok(Ok(cached))
    }

    /// Prepare every index to completion or until the budget is spent.
    /// Returns `status: "ready"` or a `preparing` result.
    pub fn prepare(&self, with_strings: bool) -> Result<Value> {
        let total = if with_strings { 3 } else { 2 };
        let index = stage!(self.functions(0, total));
        let mut done = 1;
        let mut string_index_id = None;
        if with_strings {
            string_index_id = Some(stage!(self.string_index(done, total)).0);
            done += 1;
        }
        let refs = stage!(self.references(&index, done, total, &|_| Value::Null));
        Ok(json!({
            "status": "ready",
            "binary_id": self.binary_id,
            "function_index": index_summary(&index),
            "reference_index": refs_summary(&refs),
            "string_index_id": string_index_id,
        }))
    }
}

fn index_summary(index: &FunctionIndex) -> Value {
    json!({
        "index_id": index.index_id(),
        "status": index.header.status,
        "functions": index.len(),
        "named_functions": index.header.named_function_count,
        "names": index.name_count(),
        "discovery_status": index.header.discovery_status,
        "candidates_truncated": index.header.candidates_truncated,
        "unexplored_bytes": index.header.unexplored_bytes,
        "symbol_tables": index.header.symbol_tables,
        "not_read": index.header.not_read,
        "completeness": function_index_completeness(&index.header),
    })
}

/// The discovery warnings that name a resource bound, and the bound. The
/// texts are the ones `discovery` records with its `limits_reached`.
const DISCOVERY_BOUND_WARNINGS: &[(&str, &str)] = &[
    ("candidate limit reached", "max_candidates"),
    (
        "candidate limit reached during executable gap scan",
        "max_candidates",
    ),
    ("instruction decode limit reached", "max_instructions"),
    ("decode read budget reached", "decode_read_bytes"),
    ("executable gap scan limit reached", "max_scan_bytes"),
    ("data pointer scan limit reached", "max_scan_bytes"),
    (
        "Mach-O inline data screening reached its byte scan limit",
        "max_scan_bytes",
    ),
    ("ELF symbol discovery limit reached", "metadata_rows"),
    ("runtime function discovery limit reached", "metadata_rows"),
    ("Mach-O symbol discovery limit reached", "metadata_rows"),
    (
        "Mach-O Objective-C tail branch evidence limit reached",
        "metadata_rows",
    ),
    ("PE export discovery limit reached", "metadata_rows"),
    ("Mach-O inline data evidence limit reached", "metadata_rows"),
    (
        "Mach-O relative dispatch slot check limit reached",
        "max_instructions",
    ),
];

/// Why a function index is or is not complete, in the vocabulary every
/// index summary uses:
///
/// - `complete`: discovery decoded every file-backed executable byte, no
///   bound was reached and every name table was read.
/// - `bounded`: a configured discovery bound stopped part of the work;
///   `bounded_by` names each bound. Raising it can finish the work.
/// - `incomplete`: no bound was reached, but `reasons` lists what is
///   missing (for example executable bytes that no decoded control flow,
///   symbol or table reaches), each with its size. More time does not
///   change this answer.
/// - `unsupported`: the instruction set has no decoder; functions come from
///   symbols only.
/// - `failed`: discovery failed.
///
/// A call's own time bound is reported by `status: "preparing"` instead.
pub fn function_index_completeness(header: &function_index::FunctionIndexHeader) -> Value {
    let mut bounded_by: Vec<&str> = Vec::new();
    let mut reasons: Vec<Value> = Vec::new();
    if header.candidates_truncated {
        bounded_by.push("max_candidates");
    }
    for warning in &header.warnings {
        match DISCOVERY_BOUND_WARNINGS
            .iter()
            .find(|(text, _)| text == warning)
        {
            Some((_, bound)) => {
                if !bounded_by.contains(bound) {
                    bounded_by.push(bound);
                }
            }
            None => reasons.push(json!({"reason": "warning", "warning": warning})),
        }
    }
    if header.unexplored_bytes > 0 {
        reasons.push(json!({
            "reason": "unreached_executable_bytes",
            "bytes": header.unexplored_bytes,
            "why": "no decoded control flow, symbol or table reaches them: padding, inline \
                    data, or code reached only indirectly; functions there are not indexed",
        }));
    }
    if matches!(header.symbol_tables.as_str(), "partial" | "truncated") {
        reasons.push(json!({
            "reason": format!("symbol_tables_{}", header.symbol_tables),
        }));
    }
    let state = match (header.status, header.discovery_status) {
        (_, DiscoveryStatus::Failed) => "failed",
        (IndexStatus::Unsupported, _) => "unsupported",
        (IndexStatus::Complete, _) => "complete",
        (IndexStatus::Partial, _) if !bounded_by.is_empty() => "bounded",
        (IndexStatus::Partial, _) => "incomplete",
    };
    let mut out = json!({ "state": state });
    if !bounded_by.is_empty() {
        out["bounded_by"] = json!(bounded_by);
        out["limits"] = json!(header.discovery_limits);
    }
    if state != "complete" && !reasons.is_empty() {
        out["reasons"] = json!(reasons);
    }
    out
}

/// When an answer's reference index is partial only because its function
/// index is (`function_index_partial`), add the function index's own
/// completeness, so the answer names the bytes or bound behind it: in a
/// brief answer as `partial_reasons.function_index`, in a full answer
/// without an `index` summary as
/// `reference_index.function_index_completeness`. Reads only the cached or
/// stored index.
pub fn explain_partial(session: &Session<'_>, answer: &mut Value) {
    let inherited = |completeness: &Value| {
        completeness["reasons"].as_array().is_some_and(|reasons| {
            reasons
                .iter()
                .any(|reason| reason["reason"] == "function_index_partial")
        })
    };
    let brief = inherited(&answer["partial_reasons"]["reference_index"]);
    let full =
        answer.get("index").is_none() && inherited(&answer["reference_index"]["completeness"]);
    if !(brief || full) {
        return;
    }
    let Ok(Some(index)) = session.stored_function_index() else {
        return;
    };
    let completeness = function_index_completeness(&index.header);
    if brief {
        answer["partial_reasons"]["function_index"] = completeness.clone();
    }
    if full {
        answer["reference_index"]["function_index_completeness"] = completeness;
    }
}

/// [`function_index_completeness`] for a quick reference index. A partial
/// function index leaves the reference index partial too
/// (`function_index_partial`).
pub fn reference_index_completeness(refs: &QuickRefs) -> Value {
    let coverage = &refs.header.coverage;
    let mut bounded_by = Vec::new();
    let mut reasons = Vec::new();
    for (reached, bound) in [
        (coverage.row_limit_reached, "max_reference_rows"),
        (coverage.decode_limit_reached, "max_total_decode_bytes"),
        (coverage.data_scan_limit_reached, "max_data_scan_bytes"),
        (
            coverage.truncated_functions != 0,
            "max_function_decode_bytes",
        ),
    ] {
        if reached {
            bounded_by.push(bound);
        }
    }
    if coverage.unreadable_functions != 0 {
        reasons.push(json!({
            "reason": "unreadable_functions",
            "functions": coverage.unreadable_functions,
        }));
    }
    let state = match refs.header.status {
        quick_refs::RefStatus::Complete => "complete",
        quick_refs::RefStatus::Unsupported => "unsupported",
        quick_refs::RefStatus::Partial if !bounded_by.is_empty() => "bounded",
        quick_refs::RefStatus::Partial => {
            if reasons.is_empty() {
                reasons.push(json!({"reason": "function_index_partial"}));
            }
            "incomplete"
        }
    };
    let mut out = json!({ "state": state });
    if !bounded_by.is_empty() {
        out["bounded_by"] = json!(bounded_by);
    }
    if state != "complete" && !reasons.is_empty() {
        out["reasons"] = json!(reasons);
    }
    out
}

/// Measure how much of the image's file-backed executable address space is
/// covered by indexed extents. This measures neither decode nor call coverage.
pub fn function_coverage(session: &Session<'_>) -> Result<Value> {
    let index = stage!(session.functions(0, 1));
    let status = match (index.header.status, index.header.discovery_status) {
        (_, DiscoveryStatus::Failed) => "failed",
        (IndexStatus::Unsupported, _) => "unsupported",
        (IndexStatus::Partial, _) => "partial",
        (IndexStatus::Complete, _) => "complete",
    };
    let mut result = json!({
        "status": status,
        "binary_id": session.binary_id,
        "index": index_summary(&index),
        "coverage": Value::Null,
        "note": "Attributed bytes measure indexed extents. Inferred extents may include padding or data. An absence claim requires separate instruction and reference evidence.",
    });
    if let Some(scope) = index.header.discovery_scope {
        result["index"]["discovery_scope"] = json!(scope);
    }
    if let Some(message) = &index.header.extent_coverage_unsupported {
        result["status"] = json!("unsupported");
        result["message"] = json!(message);
        return Ok(result);
    }
    let coverage = if let Some(coverage) = index.extent_coverage() {
        coverage
    } else {
        match session.image() {
            Ok(Ok((_, image))) => {
                if let Some(message) = image.extent_coverage_backing_issue() {
                    result["status"] = json!("unsupported");
                    result["message"] = json!(message);
                    return Ok(result);
                }
                index.measure_legacy_extent_coverage(image)
            }
            Ok(Err(message)) => {
                result["status"] = json!("unsupported");
                result["message"] = json!(message);
                return Ok(result);
            }
            Err(error) => {
                result["status"] = json!("partial");
                result["message"] = json!(format!(
                    "This index predates extent metrics and its original image is unavailable: {error:#}"
                ));
                return Ok(result);
            }
        }
    };
    let bytes = coverage.file_backed_executable_bytes;
    if bytes == 0 && status != "failed" {
        result["status"] = json!("unsupported");
        result["message"] = json!("The image has no file-backed executable mappings.");
    }
    let attributed = coverage.attributed_bytes;
    let declared = coverage.declared_extent_bytes;
    result["coverage"] = json!({
        "scope": "file_backed_executable_mappings",
        "file_backed_executable_bytes": bytes,
        "attributed_bytes": attributed,
        "declared_extent_bytes": declared,
        "inferred_only_bytes": attributed - declared,
        "unattributed_bytes": bytes - attributed,
        "attributed_percent": (bytes != 0).then(|| 100.0 * attributed as f64 / bytes as f64),
    });
    Ok(result)
}

fn refs_summary(refs: &QuickRefs) -> Value {
    json!({
        "index_id": refs.index_id(),
        "kind": "quick_decode_scan",
        "status": refs.header.status,
        "references": refs.len(),
        "functions_scanned": refs.header.coverage.functions_scanned,
        "unreadable_functions": refs.header.coverage.unreadable_functions,
        "row_limit_reached": refs.header.coverage.row_limit_reached,
        "decode_limit_reached": refs.header.coverage.decode_limit_reached,
        "data_reference_model": refs.header.data_reference_model,
        "completeness": reference_index_completeness(refs),
    })
}

fn status_of(complete: bool) -> &'static str {
    if complete { "complete" } else { "partial" }
}

fn functions_complete(index: &FunctionIndex) -> bool {
    index.header.status == function_index::IndexStatus::Complete
}

fn refs_complete(refs: &QuickRefs) -> bool {
    refs.header.status == quick_refs::RefStatus::Complete
}

const PARTIAL_NOTE: &str = "The index is partial: discovery did not decode every executable \
                            byte or a bound was reached. Rows are valid, but a missing row is \
                            not evidence of absence.";

fn function_json(index: &FunctionIndex, function: &Function) -> Value {
    let name = index.function_name(function);
    let mut row = json!({
        "address": hex(function.address),
        "end": hex(function.end),
        "size": function.end.saturating_sub(function.address),
        "extent": function.extent_kind(),
        "confidence": function.confidence(),
        "evidence": function.evidence(),
    });
    if let Some(name) = name {
        row["name"] = json!(name.name);
        if let Some(detail) = name.detail {
            let key = if name.kind == NameKind::ImportThunk {
                "library"
            } else {
                "demangled"
            };
            row[key] = json!(detail);
        }
        if name.kind == NameKind::ImportThunk {
            row["import_thunk"] = json!(true);
        }
        inferred_name_json(&mut row, &name);
        if function.has_evidence(function_index::evidence::HELPER_SIGNATURE) {
            row["name_inferred_from"] = json!("helper_signature");
        }
        let tables = named_by(Some(function), &name);
        if !tables.is_empty() {
            row["named_by"] = json!(tables);
        }
    }
    row
}

/// The tables of the file that name an address: the observed sources of a
/// name, as short tags (`symbol`, `pe_export`, `go_runtime_function`,
/// `objc_metadata`, `swift_metadata`, `import_table`). Empty when the name
/// is not read from a table: an inferred name (`name_inferred_from` says
/// how it was found) and the name a thunk takes from the import it jumps
/// through (`import_thunk`).
///
/// The function index keeps the evidence of each function start, not the
/// table each name row came from, so the tags are the name-carrying tables
/// whose rows point at the start. A start with none of them was named by a
/// symbol-table row (a symbol without a function type, a dyld cache name).
fn named_by(function: Option<&Function>, name: &Name<'_>) -> Vec<&'static str> {
    use function_index::evidence as bit;
    if name.inferred_from.is_some() {
        return Vec::new();
    }
    match name.kind {
        NameKind::Import => return vec!["import_table"],
        NameKind::ImportThunk => return Vec::new(),
        NameKind::Function | NameKind::Data => {}
    }
    let Some(function) = function else {
        // A named address that starts no function: a symbol-table row.
        return vec!["symbol"];
    };
    if function.has_evidence(bit::HELPER_SIGNATURE) {
        return Vec::new();
    }
    let mut tables: Vec<&'static str> = [
        (bit::SYMBOL, "symbol"),
        (bit::EXPORT, "pe_export"),
        (bit::GO_RUNTIME, "go_runtime_function"),
        (bit::OBJC_METADATA, "objc_metadata"),
        (bit::SWIFT_METADATA, "swift_metadata"),
    ]
    .into_iter()
    .filter(|(evidence, _)| function.has_evidence(*evidence))
    .map(|(_, tag)| tag)
    .collect();
    if tables.is_empty() {
        tables.push(if function.has_evidence(bit::IMPORT_THUNK) {
            "import_table"
        } else {
            "symbol"
        });
    }
    tables
}

/// A function row of a string answer: the short row and, under the keys
/// and labels of `function_at`, the function's end, what bounds it
/// (`extent`), and the basis of its start (`confidence`, `evidence`). They
/// are read from the function index the answer already holds, so the row
/// needs no second lookup to be placed.
fn string_function_row(index: &FunctionIndex, function: &Function) -> Value {
    let mut row = brief(index, function);
    row["end"] = json!(hex(function.end));
    row["extent"] = json!(function.extent_kind());
    row["confidence"] = json!(function.confidence());
    row["evidence"] = json!(function.evidence());
    row
}

/// The address and name of a function, for a row of a list. A name that
/// is not read from a table of the file says so where it is shown:
/// `name_inferred_from` for an inferred name, `import_thunk` for the name
/// a thunk takes from the import it jumps through. A name without either
/// key is observed.
fn brief(index: &FunctionIndex, function: &Function) -> Value {
    let mut row = json!({ "address": hex(function.address) });
    if let Some(name) = index.function_name(function) {
        row["name"] = json!(name.name);
        if let Some(inferred) = name.inferred_from {
            let source = inferred
                .split_once("; ")
                .map_or(inferred, |(_, source)| source);
            row["name_inferred_from"] = json!(source);
        } else if function.has_evidence(function_index::evidence::HELPER_SIGNATURE) {
            row["name_inferred_from"] = json!("helper_signature");
        } else if name.kind == NameKind::ImportThunk {
            row["import_thunk"] = json!(true);
        }
    }
    row
}

/// The function an unnamed piece of code belongs to, and the basis of that
/// attribution.
///
/// An x86-64 PE chained unwind record names the function a fragment was
/// split from; that is observed metadata and is used first
/// (`pe_chained_unwind`). Otherwise the references must show exactly one
/// function (`single_branching_function`, inferred):
///
/// Compilers move rarely executed blocks of a function out of line, and
/// unwind tables then list the moved blocks as a function of their own. A
/// reference inside such a fragment belongs to the function it was split
/// from. A fragment is recognized by what refers to it: nothing calls it or
/// takes its address, every jump into it comes from one function, and that
/// function reaches it with a conditional branch or jumps past its first
/// instruction. A tail call to a separate function does neither. The
/// result is inferred.
#[cfg(test)]
fn fragment_parent(
    index: &FunctionIndex,
    refs: &dyn ReferenceSource,
    function: &Function,
) -> Option<Function> {
    fragment_parent_with_basis(index, refs, function).map(|(parent, _)| parent)
}

/// As [`fragment_parent`], with the basis: `pe_chained_unwind` (observed)
/// or `single_branching_function` (inferred from references).
fn fragment_parent_with_basis(
    index: &FunctionIndex,
    refs: &dyn ReferenceSource,
    function: &Function,
) -> Option<(Function, &'static str)> {
    if let Some(parent) = refs.chained_parent(function.ordinal as u32)
        && (parent as usize) < index.len()
    {
        return Some((index.function(parent as usize), "pe_chained_unwind"));
    }
    if index.function_name(function).is_some() {
        return None;
    }
    let end = function.end.max(function.address.saturating_add(1));
    let (total, rows) = refs.references_to(function.address, end, 0, MAX_FRAGMENT_ROWS);
    if total == 0 || total > rows.len() {
        return None;
    }
    let mut parent: Option<u32> = None;
    let mut split = false;
    for row in &rows {
        match row.kind {
            RefKind::Jump | RefKind::ConditionalBranch => {
                let source = row.function?;
                if source as usize == function.ordinal {
                    continue;
                }
                if parent.is_some_and(|known| known != source) {
                    return None;
                }
                parent = Some(source);
                split |= row.kind == RefKind::ConditionalBranch || row.target != function.address;
            }
            // Called, or its address is taken or stored: a function.
            RefKind::Call
            | RefKind::DataAddress
            | RefKind::ImmediateAddress
            | RefKind::DataPointer => return None,
            RefKind::IndirectCallSlot
            | RefKind::IndirectJumpSlot
            | RefKind::DataRead
            | RefKind::DataWrite
            | RefKind::DataReadWrite
            | RefKind::SelfJump => {}
        }
    }
    parent
        .filter(|_| split)
        .map(|parent| (index.function(parent as usize), "single_branching_function"))
}

/// The `fragment_of` value: the parent's address and name, and the basis.
fn fragment_json(index: &FunctionIndex, parent: &Function, basis: &str) -> Value {
    let mut row = brief(index, parent);
    row["basis"] = json!(basis);
    row
}

/// `brief`, with the function a fragment belongs to when one is shown.
fn brief_with_parent(
    index: &FunctionIndex,
    refs: Option<&dyn ReferenceSource>,
    function: &Function,
) -> Value {
    let mut row = brief(index, function);
    if let Some(refs) = refs
        && let Some((parent, basis)) = fragment_parent_with_basis(index, refs, function)
    {
        row["fragment_of"] = fragment_json(index, &parent, basis);
    }
    row
}

/// How an inferred name was found (kernelcache names), as its own keys:
/// `name_inferred_from` (the source) and `name_confidence`.
fn inferred_name_json(row: &mut Value, name: &Name<'_>) {
    if let Some(inferred) = name.inferred_from {
        let (confidence, source) = inferred.split_once("; ").unwrap_or(("", inferred));
        row["name_inferred_from"] = json!(source);
        if !confidence.is_empty() {
            row["name_confidence"] = json!(confidence);
        }
    }
}

fn name_json(index: &FunctionIndex, name: &Name<'_>) -> Value {
    let mut row = json!({
        "name": name.name,
        "kind": name.kind,
        "address": hex(name.address),
    });
    if let Some(detail) = name.detail {
        let key = match name.kind {
            NameKind::Import | NameKind::ImportThunk => "library",
            NameKind::Function | NameKind::Data => "demangled",
        };
        row[key] = json!(detail);
    }
    inferred_name_json(&mut row, name);
    let function = name.function.map(|ordinal| index.function(ordinal));
    if let Some(function) = &function {
        row["end"] = json!(hex(function.end));
        row["size"] = json!(function.end.saturating_sub(function.address));
        row["extent"] = json!(function.extent_kind());
        row["confidence"] = json!(function.confidence());
        row["evidence"] = json!(function.evidence());
        if name.kind == NameKind::Function
            && function.has_evidence(function_index::evidence::HELPER_SIGNATURE)
        {
            // No table names this function. The name comes from its bytes.
            row["name_inferred_from"] = json!("helper_signature");
        }
    }
    let tables = named_by(function.as_ref(), name);
    if !tables.is_empty() {
        row["named_by"] = json!(tables);
    }
    row
}

/// Names whose spelling in pseudocode is `text`: the printer writes a name
/// as a C identifier (`main.(*reporter).Write` as `main___reporter__Write`,
/// the Mach-O symbol `_main.gofmtMain` as `main_gofmtMain`), so a name
/// copied from pseudocode differs from the name the tables hold. Only text
/// that is itself such an identifier is looked up; the scan reads every
/// name once and is used when no name matches as written.
fn names_spelled(index: &FunctionIndex, text: &str) -> Vec<usize> {
    use crate::decompile::callees::{c_identifier, go_identifier};
    if !text
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b':' | b'~'))
    {
        return Vec::new();
    }
    let macho = index.header.format == "macho";
    (0..index.name_count())
        .filter(|&ordinal| {
            let name = index.name(ordinal).name;
            let spelled = |name: &str| c_identifier(name) == text || go_identifier(name) == text;
            spelled(name)
                || (macho
                    && name
                        .strip_prefix('_')
                        .is_some_and(|stripped| !stripped.is_empty() && spelled(stripped)))
        })
        .collect()
}

fn page_bounds(offset: usize, limit: usize, total: usize, max: usize) -> Result<usize> {
    ensure!(
        (1..=max).contains(&limit),
        "limit must be between 1 and {max}"
    );
    ensure!(offset <= total, "offset exceeds total {total}");
    Ok(offset.saturating_add(limit).min(total))
}

fn validate_query(text: &str) -> Result<()> {
    ensure!(
        !text.is_empty() && text.len() <= MAX_QUERY_BYTES,
        "query must be 1..={MAX_QUERY_BYTES} bytes"
    );
    Ok(())
}

/// The ordinal a query names a PE export by: `Ordinal_270` (the name other
/// tools give an export that has no name), `ordinal#270`, `#270`, or
/// `shell32_ordinal_270` (how zword prints a call to it). Case is ignored.
pub fn ordinal_query(text: &str) -> Option<u32> {
    ordinal_spelling(text).map(|(_, ordinal)| ordinal)
}

/// [`ordinal_query`] with the image the query names first, if any: the text
/// before the separator (`_`, `.` or `!`), lowercase.
fn ordinal_spelling(text: &str) -> Option<(Option<String>, u32)> {
    let lower = text.to_ascii_lowercase();
    let (image, digits) = match lower.strip_prefix('#') {
        Some(digits) => (None, digits),
        None => {
            let at = lower.rfind("ordinal")?;
            let prefix = &lower[..at];
            // An image stem may come first, joined by `_`, `.` or `!`.
            let image = if prefix.is_empty() {
                None
            } else if let Some(stem) = prefix.strip_suffix(['_', '.', '!']) {
                if stem.is_empty() {
                    return None;
                }
                Some(stem.to_owned())
            } else {
                return None;
            };
            let rest = &lower[at + "ordinal".len()..];
            (image, rest.strip_prefix(['_', '#']).unwrap_or(rest))
        }
    };
    if digits.is_empty() || digits.len() > 5 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let ordinal = digits
        .parse::<u32>()
        .ok()
        .filter(|&n| n <= u32::from(u16::MAX))?;
    Some((image, ordinal))
}

/// Whether `image`, the name a query gives first, names the binary whose
/// export directory is named `own` (`SHELL32.dll`): the whole name or its
/// stem, case ignored. `shell32_ordinal_270` is shell32's export, while
/// `user32_ordinal_270` is how zword prints a call to an import of USER32
/// and is never answered with shell32's export.
fn names_own_image(image: &str, own: &str) -> bool {
    let stem = |name: &str| {
        name.rsplit_once('.')
            .map_or(name, |(stem, _)| stem)
            .to_ascii_lowercase()
    };
    image.eq_ignore_ascii_case(own) || stem(image) == stem(own)
}

/// The name the export directory of a stored PE gives its own image.
fn own_export_name(session: &Session<'_>) -> Option<String> {
    let snapshot = crate::store::open_snapshot(session.root, session.binary_id).ok()?;
    let crate::nav_format::Opened::Image(mut source, _) =
        crate::nav_format::open_analysis(session.root, &snapshot).ok()?
    else {
        return None;
    };
    let layout = crate::nav_format::parse(&mut source).ok()??;
    crate::decompile::callees::export_image_name(&mut source, &layout).ok()?
}

/// The address of the PE export a query names by ordinal, and its name
/// when it has one. Read from the export directory of the binary itself,
/// so the answer is observed; only the spelling of the query is a
/// convention. A query that names another image first finds nothing.
fn export_by_ordinal(session: &Session<'_>, text: &str) -> Option<(u64, Option<String>)> {
    let (image_name, ordinal) = ordinal_spelling(text)?;
    let Ok(Ok((_, image))) = session.image() else {
        return None;
    };
    if image.info.format != "pe" {
        return None;
    }
    if let Some(image_name) = image_name {
        let own = own_export_name(session)?;
        if !names_own_image(&image_name, &own) {
            return None;
        }
    }
    let (base, page) = image.pe_discovery_exports(65_536).ok()?;
    let export = page
        .records
        .into_iter()
        .find(|export| export.ordinal == ordinal)?;
    Some((
        base.checked_add(u64::from(export.target_rva))?,
        export.name.map(|name| name.text),
    ))
}

/// The address of the PE export that an `Ordinal_N`, `#N` or
/// `image_ordinal_N` query names, and the export's name when it has one.
/// Read from the export directory, so the address is observed.
pub fn export_address_by_ordinal(
    session: &Session<'_>,
    text: &str,
) -> Option<(u64, Option<String>)> {
    export_by_ordinal(session, text)
}

/// The row `find_function` answers an ordinal query with.
fn ordinal_json(
    index: &FunctionIndex,
    query: &str,
    ordinal: u32,
    address: u64,
    name: Option<String>,
) -> Value {
    let mut row = json!({
        "name": query,
        "kind": NameKind::Function,
        "address": hex(address),
        "ordinal": ordinal,
        "export_name": name,
        "name_inferred_from": "pe_export_ordinal",
    });
    if let Containing::Inside(function) = index.containing(address)
        && function.address == address
    {
        row["end"] = json!(hex(function.end));
        row["size"] = json!(function.end.saturating_sub(function.address));
        row["extent"] = json!(function.extent_kind());
        row["confidence"] = json!(function.confidence());
    }
    row
}

/// Read a bounded, file-backed x86-64 thunk entry. An optional ENDBR64
/// precedes a single indirect jump through a RIP-relative pointer.
fn pe_thunk_jump(image: &Image, address: u64) -> Option<(u64, crate::image::MappedBytes)> {
    use iced_x86::{Code, Decoder, DecoderOptions, OpKind, Register};

    if image.info.architecture == "i386" {
        return pe32_thunk_jump(image, address);
    }
    if image.info.architecture != "x86_64" {
        return None;
    }
    let code = image.read_code_evidence(address, 19).ok()?;
    let mut decoder = Decoder::with_ip(64, &code.bytes, address, DecoderOptions::NONE);
    let mut jump = decoder.decode();
    if jump.code() == Code::Endbr64 {
        jump = decoder.decode();
    }
    if jump.code() != Code::Jmp_rm64
        || jump.op0_kind() != OpKind::Memory
        || jump.memory_base() != Register::RIP
        || jump.segment_prefix() != Register::None
        || jump.has_lock_prefix()
        || jump.has_rep_prefix()
    {
        return None;
    }
    // The instruction ends with its signed disp32. Do not accept a
    // wraparound from malformed addresses in the executable mapping.
    let end = decoder.position();
    let start = jump.ip().checked_sub(address)? as usize;
    let bytes = code.bytes.get(start..end)?;
    let displacement =
        i32::from_le_bytes(bytes.get(bytes.len().checked_sub(4)?..)?.try_into().ok()?);
    let next = address.checked_add(end as u64)?;
    let slot = next.checked_add_signed(i64::from(displacement))?;
    // Refuse conflicting segment mappings as well as truncated code.
    let byte_evidence = image.read_mapped_bytes(jump.ip(), jump.len()).ok()?;
    (byte_evidence.bytes == bytes
        && code.file_offset.checked_add(start as u64) == Some(byte_evidence.file_offset))
    .then_some((slot, byte_evidence))
}

/// The i386 form of [`pe_thunk_jump`]: an optional ENDBR32, then `jmp
/// dword ptr [slot]` with an absolute address and no segment override.
fn pe32_thunk_jump(image: &Image, address: u64) -> Option<(u64, crate::image::MappedBytes)> {
    use iced_x86::{Code, Decoder, DecoderOptions, OpKind, Register};

    let code = image.read_code_evidence(address, 10).ok()?;
    let mut decoder = Decoder::with_ip(32, &code.bytes, address, DecoderOptions::NONE);
    let mut jump = decoder.decode();
    if jump.code() == Code::Endbr32 {
        jump = decoder.decode();
    }
    if jump.code() != Code::Jmp_rm32
        || jump.op0_kind() != OpKind::Memory
        || jump.memory_base() != Register::None
        || jump.memory_index() != Register::None
        || jump.memory_displ_size() != 4
        || jump.segment_prefix() != Register::None
        || jump.has_lock_prefix()
        || jump.has_rep_prefix()
    {
        return None;
    }
    let start = jump.ip().checked_sub(address)? as usize;
    let bytes = code.bytes.get(start..decoder.position())?;
    let byte_evidence = image.read_mapped_bytes(jump.ip(), jump.len()).ok()?;
    (byte_evidence.bytes == bytes
        && code.file_offset.checked_add(start as u64) == Some(byte_evidence.file_offset))
    .then_some((u64::from(jump.memory_displacement32()), byte_evidence))
}

fn row_address(row: &Value, key: &str) -> Option<u64> {
    let digits = row.get(key)?.as_str()?.strip_prefix("0x")?;
    u64::from_str_radix(digits, 16).ok()
}

/// Bind delay-load annotations to the observed PE import slot address.
/// A thunk name, even with a library name, does not identify a slot.
fn mark_pe_delay_load(session: &Session<'_>, index: &FunctionIndex, row: &mut Value) {
    if index.header.format != "pe" || !row.is_object() {
        return;
    }
    let kind = row["kind"].as_str();
    let thunk = kind == Some("import_thunk") || row["import_thunk"] == true;
    let import = kind == Some("import") || row["import"] == true;
    let address = row_address(row, "address");
    let slot = row_address(row, "slot_address").or_else(|| if import { address } else { None });
    let entry = address.filter(|_| thunk || matches!(kind, None | Some("function")));
    if slot.is_none() && entry.is_none() {
        return;
    }

    let Ok(Ok((_, image))) = session.kept_image() else {
        if import || thunk {
            row["delay_load_status"] = json!("unverified");
        }
        return;
    };
    let jump = entry
        .filter(|_| slot.is_none())
        .and_then(|address| pe_thunk_jump(image, address));
    let Some(slot) = slot.or_else(|| jump.as_ref().map(|(slot, _)| *slot)) else {
        if thunk {
            row["delay_load_status"] = json!("unverified");
        }
        return;
    };
    // A PE32 i386 image's 4-byte import table is read by its own reader
    // (`pe_import_index` is PE32+ only); an unreadable one is unverified.
    let pe32 = (image.info.architecture == "i386").then(|| {
        crate::x86_32_abi::pe32_imports(image, crate::callee_effects::image_key(image))
            .ok_or("PE32 import table was not read")
    });
    let imports = match &pe32 {
        Some(read) => read.as_deref().map(Some).map_err(|error| *error),
        None => image.pe_import_index(),
    };
    let Ok(Some(imports)) = imports else {
        if import || thunk || jump.is_some() && imports.is_err() {
            row["delay_load_status"] = json!("unverified");
        }
        return;
    };
    let Some(target) = imports.get(&slot) else {
        if import || thunk {
            row["delay_load_status"] = json!("unverified");
        }
        return;
    };
    if target.table != PeImportTable::DelayLoad {
        return;
    }

    let import_name = target
        .name
        .as_ref()
        .map(|name| name.text.clone())
        .or_else(|| target.ordinal.map(|ordinal| format!("ordinal#{ordinal}")));
    let mut evidence = json!({
        "descriptor_file_offset": target.descriptor_file_offset,
        "iat_file_offset": target.iat_file_offset,
    });
    if let Some((_, witness)) = jump {
        row["jumps_through_delay_load_slot"] = json!({"slot": hex(slot), "import": import_name});
        evidence["jump"] = json!({
            "address": hex(witness.address),
            "file_offset": witness.file_offset,
            "bytes": witness.bytes.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
        });
        if thunk {
            row["delay_load"] = json!(true);
            row["delay_load_slot"] = json!(hex(slot));
        }
    } else {
        row["delay_load"] = json!(true);
        if row.get("slot_address").is_some() && !import {
            if let Some(name) = import_name {
                row["name"] = json!(name);
            }
            row["library"] = json!(target.library.text);
            row["import"] = json!(true);
            if let Some(row) = row.as_object_mut() {
                row.remove("note");
            }
        }
    }
    row["delay_load_evidence"] = evidence;
}

/// The `next` hint of a `find_function` page, from the kinds on it. Data
/// symbols and import slots are said not to be code whenever they appear.
fn find_function_next(kinds: &[NameKind]) -> String {
    let has = |kind: NameKind| kinds.contains(&kind);
    let mut parts = Vec::new();
    if has(NameKind::Function) || has(NameKind::ImportThunk) {
        parts.push(
            "Pass the address or name of a row with decompilable true to decompile, xrefs, \
             callers, or callees.",
        );
    }
    if has(NameKind::Import) {
        parts.push(
            "kind import is an import slot (a pointer the loader fills), not code: do not \
             decompile or call it; xrefs and callers accept its name.",
        );
    }
    if has(NameKind::Data) {
        parts.push(
            "kind data is a data symbol (a variable, constant, or pointer), not code: do not \
             decompile or call it; pointee shows what it holds, resolve_data reads it, and xrefs \
             accepts its address.",
        );
    }
    parts.join(" ")
}

/// Find functions, imports, and named data by name. The rows are in
/// `matches`, each with its `kind` (`function`, `import_thunk`, `import`,
/// or `data`), `section`, and `decompilable`.
pub fn find_function(
    session: &Session<'_>,
    query: &NameQuery,
    offset: usize,
    limit: usize,
) -> Result<Value> {
    validate_query(&query.text)?;
    ensure!(
        (1..=MAX_PAGE).contains(&limit),
        "limit must be between 1 and {MAX_PAGE}"
    );
    let index = stage!(session.functions(0, 1));
    let mut matched = index.search(query);
    let mut fallback = None;
    // No table name, but the query names an export by ordinal.
    if matched.is_empty()
        && !query.contains
        && let Some(ordinal) = ordinal_query(&query.text)
        && let Some((address, name)) = export_by_ordinal(session, &query.text)
    {
        let complete = functions_complete(&index);
        let mut row = ordinal_json(&index, &query.text, ordinal, address, name);
        mark_pe_delay_load(session, &index, &mut row);
        // An export of code that discovery has not indexed stays a
        // function (decompilable false says why); an export of data is data.
        let reader = data_symbols::Reader::new(session, &index);
        let kind = if index.at_entry(address).is_some() || reader.in_code(address) {
            NameKind::Function
        } else {
            NameKind::Data
        };
        row["kind"] = json!(kind);
        reader.annotate_row(&mut row, kind, address);
        return Ok(json!({
            "status": status_of(complete),
            "binary_id": session.binary_id,
            "query": query.text,
            "match": "ordinal",
            "offset": 0,
            "total": 1,
            "next_offset": null,
            "matches": [row],
            "index": index_summary(&index),
            "note": "The query names a PE export by its ordinal. The address is read from the \
                     export directory; the name is a spelling of the ordinal, not a symbol.",
            "next": find_function_next(&[kind]),
        }));
    }
    // A role name of a PE entry point (WinMain, DllMain, DriverEntry, ...)
    // that no table of the image gives.
    if matched.is_empty()
        && !query.contains
        && let Some(answer) = entry_role_answer(session, &index, query)
    {
        return Ok(answer);
    }
    // A name copied from pseudocode, where it is spelled as a C identifier.
    let mut spelled = false;
    if matched.is_empty() && !query.contains {
        matched = names_spelled(&index, &query.text);
        spelled = !matched.is_empty();
    }
    if matched.is_empty() && !query.contains {
        // Nothing has exactly this name. Offer the names that contain it.
        let relaxed = NameQuery {
            text: query.text.clone(),
            contains: true,
            ignore_case: true,
        };
        matched = index.search(&relaxed);
        if !matched.is_empty() {
            fallback = Some(
                "No name is exactly the query, so this fell back from exact to substring \
                 matching: these names contain it, ignoring case. They are not the queried name.",
            );
        }
    }
    let total = matched.len();
    let end = page_bounds(offset, limit, total, MAX_PAGE)?;
    let reader = (end > offset).then(|| data_symbols::Reader::new(session, &index));
    let mut kinds = Vec::new();
    let rows: Vec<Value> = matched[offset..end]
        .iter()
        .map(|&ordinal| {
            let name = index.name(ordinal);
            let mut row = name_json(&index, &name);
            mark_pe_delay_load(session, &index, &mut row);
            if let Some(reader) = &reader {
                reader.annotate_row(&mut row, name.kind, name.address);
            }
            kinds.push(name.kind);
            row
        })
        .collect();
    let complete = functions_complete(&index);
    let mut result = json!({
        "status": status_of(complete),
        "binary_id": session.binary_id,
        "query": query.text,
        "match": if spelled {
            "pseudocode_spelling"
        } else if fallback.is_some() {
            "substring_fallback"
        } else if query.contains {
            "contains"
        } else {
            "exact"
        },
        "offset": offset,
        "total": total,
        "next_offset": (end < total).then_some(end),
        "matches": rows,
        "index": index_summary(&index),
    });
    if !kinds.is_empty() {
        result["next"] = json!(find_function_next(&kinds));
    }
    if let Some(note) = fallback {
        result["note"] = json!(note);
    } else if total == 0 {
        result["note"] = json!(if complete {
            "No function, import, or named address has this name."
        } else {
            "No indexed name matches. The index is partial or the image is stripped, so this \
             is not evidence that no such function exists."
        });
    } else if !complete {
        result["note"] = json!(PARTIAL_NOTE);
    }
    Ok(result)
}

/// The narrow and wide spellings of one role: a query for `WinMain` in an
/// image whose main function is `wWinMain` names it.
fn entry_role_spellings(query: &str) -> &'static [&'static str] {
    match query {
        "WinMain" | "wWinMain" => &["WinMain", "wWinMain"],
        "main" | "wmain" => &["main", "wmain"],
        "WinMainCRTStartup" | "wWinMainCRTStartup" => &["WinMainCRTStartup", "wWinMainCRTStartup"],
        "mainCRTStartup" | "wmainCRTStartup" => &["mainCRTStartup", "wmainCRTStartup"],
        _ => &[],
    }
}

/// Answer a query for a PE entry-point role name (see
/// [`crate::pe_header::entry_names`]) that no table of the image gives.
fn entry_role_answer(
    session: &Session<'_>,
    index: &FunctionIndex,
    query: &NameQuery,
) -> Option<Value> {
    if index.header.format != "pe" {
        return None;
    }
    let Ok(Ok((path, _))) = session.image() else {
        return None;
    };
    let names = crate::pe_header::entry_names::read_for_lookup(path).ok()?;
    let mut found: Vec<&crate::pe_header::EntryName> = names
        .iter()
        .filter(|entry| entry.answers(&query.text, query.ignore_case))
        .collect();
    let mut respelled = false;
    if found.is_empty() {
        let spellings = entry_role_spellings(&query.text);
        found = names
            .iter()
            .filter(|entry| spellings.contains(&entry.name.as_str()))
            .collect();
        respelled = !found.is_empty();
    }
    if found.is_empty() {
        return None;
    }
    let rows: Vec<Value> = found
        .iter()
        .map(|entry| {
            let mut row = json!({
                "address": entry.address,
                "name": entry.name,
                "kind": "function",
                "role": entry.role,
                "basis": entry.basis,
                "evidence": entry.evidence,
            });
            if entry.basis == "symbol" || entry.basis == "export" {
                row["named_by"] = json!([if entry.basis == "symbol" {
                    "symbol"
                } else {
                    "pe_export"
                }]);
            } else {
                row["name_inferred_from"] = json!("entry_role");
                row["name_confidence"] = json!(entry.confidence);
            }
            row
        })
        .collect();
    let exact = found.iter().any(|entry| entry.name == query.text);
    let note = if respelled {
        format!(
            "No name is exactly {:?}. zword names this image's entry points by role, and the \
             same role here is spelled {}. Each row's basis says how the name was established \
             (crt_pattern and subsystem_derived are inferred).",
            query.text,
            found
                .iter()
                .map(|entry| entry.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )
    } else if exact {
        "No table of the image names this function. zword named it by its entry-point role; \
         each row's basis says how (crt_pattern and subsystem_derived are inferred, symbol and \
         export are observed)."
            .to_owned()
    } else {
        format!(
            "No name is exactly {:?}. The row is the entry point that plays that role, under the \
             name zword gave it by role; its basis and evidence say how far that is established.",
            query.text
        )
    };
    let complete = functions_complete(index);
    Some(json!({
        "status": status_of(complete),
        "binary_id": session.binary_id,
        "query": query.text,
        "match": "entry_role",
        "offset": 0,
        "total": rows.len(),
        "next_offset": null,
        "matches": rows,
        "index": index_summary(index),
        "note": note,
        "next": "Pass the address to decompile, xrefs, callers, or callees.",
    }))
}

/// Which functions [`list_functions`] pages through.
#[derive(Debug, Clone, Default)]
pub struct FunctionListing {
    pub offset: usize,
    pub limit: usize,
    /// Only functions some table or inference names.
    pub named_only: bool,
    /// Start at the first function at or above this address; `offset`
    /// counts from there.
    pub from: Option<u64>,
}

/// Page through the function index in address order, without a sweep. The
/// rows are discovery results (function starts, extents, names), not
/// analyzed functions: the answer says so in `source`.
pub fn list_functions(session: &Session<'_>, listing: &FunctionListing) -> Result<Value> {
    validate_listing(listing)?;
    let index = stage!(session.functions(0, 1));
    list_function_rows(&index, listing)
}

fn validate_listing(listing: &FunctionListing) -> Result<()> {
    ensure!(
        (1..=MAX_PAGE).contains(&listing.limit),
        "limit must be between 1 and {MAX_PAGE}"
    );
    Ok(())
}

/// Run the same function discovery and name indexing over a private, verified
/// copy, without retaining a snapshot or an index. A preview ID is a digest
/// of the copied bytes, not a store handle.
pub fn preview_function_inventory(
    root: &Path,
    path: &Path,
    max_input_bytes: u64,
    listing: &FunctionListing,
) -> Result<Value> {
    validate_listing(listing)?;
    let input = store::transient_input(
        path,
        root,
        max_input_bytes.min(crate::native_preview::MAX_INPUT_BYTES),
    )?;
    let opened = lookup::open_image(&input.path, |path| {
        crate::native_view::ImageSource::resolve_in_store(root, path)
    })?;
    let result = match opened {
        OpenedImage::Image(image) => {
            let index =
                function_index::build_transient(root, &input.binary_id, &input.path, &image)?;
            let mut result = list_function_rows(&index, listing)?;
            if index.header.status == function_index::IndexStatus::Unsupported {
                result["status"] = json!("unsupported");
                result.as_object_mut().unwrap().remove("partial_note");
            }
            result.as_object_mut().unwrap().remove("binary_id");
            result["note"] = json!(
                "Whole-image discovery and original name tables, with inferred starts and extents. The index and input copy are transient."
            );
            result["next"] = json!(
                "To save the input and build a reusable index, call list_functions with the original path."
            );
            result
        }
        OpenedImage::Unsupported(message) => json!({"status": "unsupported", "message": message}),
    };
    let mut result = result;
    result["artifact_sha256"] = json!(input.binary_id);
    result["size"] = json!(input.size);
    result["storage"] = json!("transient");
    Ok(result)
}

fn list_function_rows(index: &FunctionIndex, listing: &FunctionListing) -> Result<Value> {
    // Functions are stored in address order.
    let first = match listing.from {
        Some(address) => {
            let (mut low, mut high) = (0, index.len());
            while low < high {
                let middle = low + (high - low) / 2;
                if index.function(middle).address < address {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            low
        }
        None => 0,
    };
    let selected = |ordinal: &usize| {
        !listing.named_only || index.function_name(&index.function(*ordinal)).is_some()
    };
    let total = if listing.named_only {
        (first..index.len()).filter(selected).count()
    } else {
        index.len() - first
    };
    ensure!(listing.offset <= total, "offset exceeds total {total}");
    let (first_ordinal, remaining_offset) = if listing.named_only {
        (first, listing.offset)
    } else {
        (first + listing.offset, 0)
    };
    let rows: Vec<Value> = (first_ordinal..index.len())
        .filter(selected)
        .skip(remaining_offset)
        .take(listing.limit)
        .map(|ordinal| function_json(index, &index.function(ordinal)))
        .collect();
    let end = listing.offset + rows.len();
    let complete = functions_complete(index);
    let mut result = json!({
        "status": status_of(complete),
        "binary_id": index.header.binary_id,
        "source": "discovery_only",
        "offset": listing.offset,
        "total": total,
        "next_offset": (end < total).then_some(end),
        "functions": rows,
        "index": index_summary(index),
        "note": "Rows come from function discovery and the name tables (the one-call function \
                 index), not from a sweep: starts and extents are inferred unless extent is \
                 declared, and no function was analyzed or decompiled to list it. Run \
                 start_sweep for analyzed results.",
        "next": "Pass an address or name to decompile, callers, callees, or xrefs.",
    });
    if listing.named_only {
        result["named_only"] = json!(true);
    }
    if let Some(from) = listing.from {
        result["from"] = json!(hex(from));
    }
    if !complete {
        result["partial_note"] = json!(PARTIAL_NOTE);
    }
    Ok(result)
}

const UNRESOLVED_BODY: &str = "The address lies inside the proposed function's indexed range. \
    Its recovered instructions leave this address uncovered, so function ownership is unresolved.";
const KNOWN_START: &str = "If you independently know that the requested address starts a function, \
    use --assume-entry (CLI) or assume_entry: true (MCP) with decompile.";

fn probe_body(session: &Session<'_>, function: &Function, address: u64) -> Result<bool> {
    let image = || {
        Ok(session
            .kept_image()?
            .as_ref()
            .ok()
            .map(|(_, image)| image.as_ref()))
    };
    let Some(cache) = session.cache else {
        return lookup::probe_function_body(
            session.root,
            session.binary_id,
            function.address,
            address,
            image,
        );
    };
    // The graph the probe reads: a saved one, else one analyzed from the
    // image. Coverage kept from another graph is not reused.
    let source = lookup::probe_graph_source(session.root, session.binary_id, function.address)?;
    let key = (session.binary_id.to_owned(), function.address);
    let kept = cache
        .bodies
        .lock()
        .ok()
        .and_then(|bodies| bodies.get(&key).cloned())
        .filter(|kept| kept.source == source);
    if let Some(kept) = kept {
        return Ok(kept.covers(address));
    }
    let Some(spans) = lookup::function_body_spans(
        session.root,
        session.binary_id,
        function.address,
        source,
        image,
    )?
    else {
        return Ok(false);
    };
    let covered = spans.covers(address);
    if spans.spans.len() <= MAX_CACHED_BODY_SPANS
        && let Ok(mut bodies) = cache.bodies.lock()
    {
        if bodies.len() >= MAX_CACHED_BODIES && !bodies.contains_key(&key) {
            bodies.clear();
        }
        bodies.insert(key, Arc::new(spans));
    }
    Ok(covered)
}

fn function_at_row(index: &FunctionIndex, function: &Function) -> Value {
    let mut row = function_json(index, function);
    if function.extent_kind() == ExtentKind::NextStart {
        let next = (function.ordinal + 1 < index.len())
            .then(|| index.function(function.ordinal + 1))
            .filter(|next| next.address == function.end);
        row["extent_boundary"] = match next {
            Some(next) => json!({
                "basis": "next_indexed_start",
                "end_exclusive": hex(function.end),
                "next_start_confidence": next.confidence(),
                "next_start_evidence": next.evidence(),
            }),
            None => json!({
                "basis": "executable_region_end",
                "end_exclusive": hex(function.end),
            }),
        };
    }
    row
}

/// Find the function that contains an address.
pub fn function_at(session: &Session<'_>, address: u64) -> Result<Value> {
    let index = stage!(session.functions(0, 1));
    let complete = functions_complete(&index);
    let mut result = json!({
        "status": status_of(complete),
        "binary_id": session.binary_id,
        "address": hex(address),
        "index": index_summary(&index),
    });
    match index.containing(address) {
        Containing::Inside(function) => {
            let mut row = function_at_row(&index, &function);
            let interior = function.address != address;
            if interior && !probe_body(session, &function, address)? {
                result["status"] = json!("partial");
                result["match"] = json!("unresolved");
                result["function"] = Value::Null;
                result["candidate_function"] = row;
                result["message"] = json!(UNRESOLVED_BODY);
                result["next"] = json!(KNOWN_START);
                return Ok(result);
            }
            let aliases: Vec<&str> = index
                .aliases(function.ordinal, MAX_ALIASES_LISTED)
                .iter()
                .map(|name| name.name)
                .collect();
            if aliases.len() > 1 {
                row["names"] = json!(aliases);
            }
            result["match"] = json!(if interior { "body" } else { "entry" });
            result["offset_in_function"] = json!(address - function.address);
            mark_pe_delay_load(session, &index, &mut row);
            result["function"] = row;
            result["note"] = json!(if interior {
                "A recovered instruction covers the address inside this function."
            } else {
                "The address matches the indexed function start."
            });
            result["next"] =
                json!("Pass function.address to decompile, xrefs, callers, or callees.");
        }
        Containing::Gap { preceding } => {
            result["match"] = json!("gap");
            result["function"] = Value::Null;
            let mut row = function_at_row(&index, &preceding);
            mark_pe_delay_load(session, &index, &mut row);
            result["preceding_function"] = row;
            result["note"] = json!(match preceding.extent_kind() {
                ExtentKind::Declared =>
                    "The address is past the nearest preceding indexed function's declared end. The gap can contain padding, data, or unindexed code.",
                ExtentKind::NextStart =>
                    "The address is past the nearest preceding indexed function's inferred end. The gap can contain padding, data, or unindexed code.",
                ExtentKind::Unknown =>
                    "The nearest preceding indexed function has an unknown end. The index has no extent covering this address.",
            });
            name_data_symbol(session, &index, address, &mut result);
        }
        Containing::None => {
            result["match"] = json!("none");
            result["function"] = Value::Null;
            result["note"] = json!(if index.is_empty() {
                "The function index is empty for this image."
            } else {
                "The address is below every indexed function."
            });
            name_data_symbol(session, &index, address, &mut result);
        }
    }
    Ok(result)
}

/// For an address no function holds: the data symbol that holds it, as
/// `data_symbol`, with a note that it is data and not code.
fn name_data_symbol(
    session: &Session<'_>,
    index: &FunctionIndex,
    address: u64,
    result: &mut Value,
) {
    // Without a data name at or below the address there is nothing to name,
    // and the image is not opened.
    let candidate = (0..index.name_count()).any(|ordinal| {
        let name = index.name(ordinal);
        name.kind == NameKind::Data && name.address <= address
    });
    if !candidate {
        return;
    }
    let reader = data_symbols::Reader::new(session, index);
    let Some(symbol) = reader.data_symbol_at(address) else {
        return;
    };
    let name = symbol["name"].as_str().unwrap_or_default().to_owned();
    let inferred = symbol["extent"] == "next_name" && symbol["offset_in_symbol"] != 0;
    result["data_symbol"] = symbol;
    result["note"] = json!(format!(
        "No function holds the address. It lies in data symbol {name} (kind data, not code){}: \
         do not decompile or call it.",
        if inferred {
            ", whose end is inferred from the next name"
        } else {
            ""
        }
    ));
    result["next"] = json!(
        "data_symbol.pointee shows what it holds; resolve_data reads it in full; xrefs with the \
         address lists the code that uses it."
    );
}

/// What a subject denotes in the function index.
struct Resolved {
    /// The function the subject names or contains.
    function: Option<Function>,
    /// Addresses whose references answer a query about the subject, with
    /// the kind of thing at each.
    targets: Vec<(u64, NameKind)>,
    /// How an address subject related to `function`.
    address_match: Option<&'static str>,
    label: Option<String>,
}

enum Resolution {
    Found(Resolved),
    /// The response to return: not found or ambiguous.
    Response(Value),
}

fn plt_alias_of_matching_body(index: &FunctionIndex, name: &Name<'_>, matched: &[usize]) -> bool {
    let Some((symbol, ordinal)) = name.name.strip_suffix("@plt").zip(name.function) else {
        return false;
    };
    let thunk = function_index::evidence::IMPORT_THUNK;
    index.function(ordinal).has_evidence(thunk)
        && index.names_exact(symbol).any(|candidate| {
            if matched.binary_search(&candidate).is_err() {
                return false;
            }
            let body = index.name(candidate);
            body.kind == NameKind::Function
                && body
                    .function
                    .is_some_and(|ordinal| !index.function(ordinal).has_evidence(thunk))
        })
}

fn resolve(session: &Session<'_>, index: &FunctionIndex, subject: &Subject) -> Resolution {
    let by_address = |address: u64, label: Option<String>| match index.containing(address) {
        Containing::Inside(function) => Resolved {
            function: Some(function),
            targets: vec![(address, NameKind::Function)],
            address_match: Some(if function.address == address {
                "entry"
            } else {
                "body"
            }),
            label,
        },
        _ => Resolved {
            function: None,
            targets: vec![(address, NameKind::Data)],
            address_match: Some("none"),
            label,
        },
    };
    let name = match subject {
        Subject::Address(address) => return Resolution::Found(by_address(*address, None)),
        Subject::Name(name) => name,
    };
    let exact = NameQuery {
        text: name.clone(),
        ..NameQuery::default()
    };
    let mut matched = index.search(&exact);
    if matched.is_empty() {
        matched = index.search(&NameQuery {
            ignore_case: true,
            ..exact.clone()
        });
    }
    if matched.is_empty()
        && let Some((address, _)) = export_by_ordinal(session, name)
    {
        return Resolution::Found(by_address(address, Some(name.clone())));
    }
    if matched.is_empty() {
        // The spelling pseudocode gives a name (`main_gofmtMain`).
        matched = names_spelled(index, name);
    }
    if matched.is_empty() {
        // Text such as `add`, `dead`, or `face` is also a hexadecimal
        // number. It was asked for as a name, so it is never silently
        // taken as an address: the answer would be about another function.
        let as_address = (name.len() <= 16 && name.bytes().all(|byte| byte.is_ascii_hexdigit()))
            .then(|| u64::from_str_radix(name, 16).ok())
            .flatten();
        let near: Vec<Value> = index
            .search(&NameQuery {
                text: name.clone(),
                contains: true,
                ignore_case: true,
            })
            .into_iter()
            .take(MAX_CANDIDATES_LISTED)
            .map(|ordinal| name_json(index, &index.name(ordinal)))
            .collect();
        let mut response = json!({
            "status": "not_found",
            "binary_id": session.binary_id,
            "name": name,
            "similar": near,
            "index": index_summary(index),
            "message": if functions_complete(index) {
                "No function, import, or named address has this name. Names that contain it \
                 are listed in similar. Pass one of them or an address."
            } else {
                "No indexed name matches. The index is partial or the image is stripped, so \
                 the function may exist without a name. Names that contain the query are \
                 listed in similar. Use find-function to search, or pass an address."
            },
        });
        if let Some(address) = as_address {
            response["if_address"] = json!({
                "address": hex(address),
                "note": "The text is also a hexadecimal number. It was not used as an address. \
                         To ask about this address, write it with 0x on the command line or \
                         pass it as address to the MCP tool.",
            });
        }
        return Resolution::Response(response);
    }
    let names: Vec<Name<'_>> = matched.iter().map(|&ordinal| index.name(ordinal)).collect();
    // One name may label a function, the thunk that jumps to an import,
    // and the import slot itself. Distinct functions are an ambiguity.
    let mut functions: Vec<usize> = names.iter().filter_map(|name| name.function).collect();
    functions.sort_unstable();
    functions.dedup();
    // Several names of one function can match, for example two mangled
    // names with one demangled form that the linker folded to one address.
    let mut exact_functions: Vec<usize> = names
        .iter()
        .filter(|candidate| {
            candidate.kind == NameKind::Function
                && !(index.header.format == "elf"
                    && !candidate.name.eq_ignore_ascii_case(name)
                    && plt_alias_of_matching_body(index, candidate, &matched))
        })
        .filter_map(|name| name.function)
        .collect();
    exact_functions.sort_unstable();
    exact_functions.dedup();
    let chosen = match (exact_functions.as_slice(), functions.as_slice()) {
        ([one], _) => Some(*one),
        ([], [one]) => Some(*one),
        ([], []) => None,
        _ => {
            return Resolution::Response(json!({
                "status": "ambiguous",
                "binary_id": session.binary_id,
                "name": name,
                "candidates": names
                    .iter()
                    .take(MAX_CANDIDATES_LISTED)
                    .map(|name| name_json(index, name))
                    .collect::<Vec<_>>(),
                "total": names.len(),
                "message": "Several functions have this name. Repeat the call with the address \
                            of the one you mean.",
            }));
        }
    };
    let mut targets: Vec<(u64, NameKind)> = names
        .iter()
        .filter(|name| name.function.is_none() || name.function == chosen)
        .map(|name| (name.address, name.kind))
        .collect();
    targets.sort_unstable_by_key(|(address, kind)| (*address, *kind as u8));
    targets.dedup_by_key(|(address, _)| *address);
    Resolution::Found(Resolved {
        function: chosen.map(|ordinal| index.function(ordinal)),
        targets,
        address_match: None,
        label: Some(names[0].name.to_owned()),
    })
}

/// Exact reference targets remain usable when a proposed function owner is unverified.
fn check_reference_subject(session: &Session<'_>, resolved: &mut Resolved) -> Result<()> {
    if let (Some(function), Some((address, _))) = (resolved.function, resolved.targets.first())
        && resolved.address_match == Some("body")
        && !probe_body(session, &function, *address)?
    {
        resolved.function = None;
        resolved.address_match = Some("unresolved");
    }
    Ok(())
}

fn subject_json(index: &FunctionIndex, resolved: &Resolved) -> Value {
    let mut subject = json!({
        "targets": resolved
            .targets
            .iter()
            .map(|(address, kind)| if resolved.address_match == Some("unresolved") {
                json!({"address": hex(*address), "kind": "address"})
            } else {
                json!({"address": hex(*address), "kind": kind})
            })
            .collect::<Vec<_>>(),
    });
    if let Some(label) = &resolved.label {
        subject["name"] = json!(label);
    }
    if let Some(matched) = resolved.address_match {
        subject["address_match"] = json!(matched);
    }
    if resolved.address_match == Some("unresolved") {
        subject["note"] = json!(UNRESOLVED_BODY);
    }
    subject["function"] = resolved
        .function
        .as_ref()
        .map_or(Value::Null, |function| function_json(index, function));
    subject
}

fn row_json(index: &FunctionIndex, refs: Option<&dyn ReferenceSource>, row: &Row) -> Value {
    let mut value = json!({
        "kind": row.kind,
        "source": hex(row.source),
        "target": hex(row.target),
        "size": row.size,
        "function": row.function.map_or(Value::Null, |ordinal| {
            brief_with_parent(index, refs, &index.function(ordinal as usize))
        }),
    });
    if row.function.is_none()
        && let Containing::Inside(function) = index.containing(row.source)
    {
        if function.address == row.source {
            value["function"] = brief(index, &function);
        } else if function.extent_kind() == ExtentKind::Declared {
            value["function"] = brief(index, &function);
            value["function_ownership"] = json!("declared_extent");
        }
    }
    value
}

/// A PLT stub of one of an ELF image's own exports (issue #25): the stub
/// jumps through a slot whose relocation names a symbol the image itself
/// defines. A shared object calls its own default-visibility functions
/// this way, so that another object's definition of the symbol can answer
/// the call at run time.
struct OwnPltStub {
    stub: u64,
    slot: u64,
    name: String,
    definition: u64,
    interposable: bool,
}

/// Longest function, in bytes, that is decoded as a possible PLT stub.
const MAX_PLT_STUB_BYTES: u64 = 64;

/// The PLT stubs of the image's own exports, in stub order: the indexed
/// functions whose first instructions jump through a slot that
/// `Image::elf_slot_definitions` lists. The stub's jump is decoded and the
/// slot's relocation and symbol row are read; nothing is taken from names.
fn own_plt_stubs(session: &Session<'_>, index: &FunctionIndex) -> Vec<OwnPltStub> {
    if index.header.format != "elf" {
        return Vec::new();
    }
    let Some((_, image)) = session.image().ok().and_then(|opened| opened.as_ref().ok()) else {
        return Vec::new();
    };
    let definitions = image.elf_slot_definitions();
    if definitions.is_empty() {
        return Vec::new();
    }
    let mut stubs = Vec::new();
    for ordinal in 0..index.len() {
        let function = index.function(ordinal);
        if function.end.saturating_sub(function.address) > MAX_PLT_STUB_BYTES {
            continue;
        }
        let Some(slot) = crate::analysis::import_stub_slot(image, function.address) else {
            continue;
        };
        if let Some(definition) = definitions.get(&slot) {
            stubs.push(OwnPltStub {
                stub: function.address,
                slot,
                name: definition.name.clone(),
                definition: definition.address,
                interposable: definition.interposable,
            });
        }
    }
    stubs.sort_unstable_by_key(|stub| stub.stub);
    stubs
}

/// The stubs of `stubs` that reach the subject: those of the symbol the
/// subject's function defines, when the subject is that function's entry.
fn stubs_of_subject<'a>(stubs: &'a [OwnPltStub], resolved: &Resolved) -> Vec<&'a OwnPltStub> {
    let Some(function) = resolved.function else {
        return Vec::new();
    };
    if resolved.address_match == Some("unresolved")
        || !matches!(resolved.address_match, None | Some("entry"))
    {
        return Vec::new();
    }
    stubs
        .iter()
        .filter(|stub| stub.definition == function.address)
        .collect()
}

/// What an answer says about the PLT stubs it followed to the subject.
fn plt_json(stubs: &[&OwnPltStub]) -> Value {
    let interposable = stubs.iter().any(|stub| stub.interposable);
    json!({
        "symbol": stubs[0].name,
        "stubs": stubs
            .iter()
            .map(|stub| json!({"stub": hex(stub.stub), "slot": hex(stub.slot)}))
            .collect::<Vec<_>>(),
        "interposable": interposable,
        "note": if interposable {
            "Rows through the PLT call a stub that jumps through a slot whose relocation \
             names this symbol. The image defines the symbol at the subject's address, and \
             the symbol has default visibility: the dynamic linker binds the slot to the \
             first definition in its search order, so these are calls to the symbol, not \
             provably to this definition."
        } else {
            "Rows through the PLT call a stub that jumps through a slot whose relocation \
             names this symbol. The image defines the symbol at the subject's address, and \
             the symbol's visibility binds the slot to that definition."
        },
    })
}

/// Collect the references to every target of a subject, merged in target
/// then source order.
fn rows_to(refs: &dyn ReferenceSource, targets: &[(u64, NameKind)]) -> Vec<Row> {
    let mut rows = Vec::new();
    for (address, _) in targets {
        let (_, mut found) = refs.references_to(*address, address.saturating_add(1), 0, usize::MAX);
        rows.append(&mut found);
    }
    // Address order of the referencing instruction across every target
    // (a function and its import slot, a thunk and the slot it jumps
    // through), so "the first N" are the N lowest sites.
    rows.sort_unstable_by_key(|row| (row.source, row.target, row.kind, row.function, row.size));
    rows.dedup();
    rows
}

/// Objective-C and Swift metadata of the image: one bounded, paged answer
/// per call (see `crate::macho_meta_query`). For `senders`, the references
/// to the selector's selector-reference slots and the callers of its
/// `objc_msgSend$` stubs are added from the reference index.
pub fn metadata(
    session: &Session<'_>,
    request: &crate::macho_meta_query::Request,
) -> Result<Value> {
    use crate::macho_meta_query as query;
    let image = match session.image()? {
        Ok((_, image)) => image,
        Err(message) => return Ok(session.unsupported(message)),
    };
    let parsed = query::for_binary(session.binary_id, image);
    let mut value = match parsed.as_ref() {
        Ok(Some(md)) => query::answer(session.binary_id, md, request)?,
        Ok(None) => query::absent(session.binary_id, request, None),
        Err(error) => query::absent(session.binary_id, request, Some(error)),
    };
    if request.kind == "senders" && value["status"] != json!("not_found") {
        let mut senders = Vec::new();
        let addresses: Vec<String> = ["selector_references", "msgsend_stubs"]
            .iter()
            .flat_map(|key| value[*key].as_array().cloned().unwrap_or_default())
            .filter_map(|address| address.as_str().map(str::to_owned))
            .collect();
        for address in addresses {
            let subject = parse_subject(&address)?;
            let found = xrefs(session, &subject, 0, request.limit.clamp(1, MAX_PAGE))?;
            if found["status"] == json!("preparing") {
                return Ok(found);
            }
            if found["status"] != json!("complete") && value["status"] == json!("complete") {
                value["status"] = json!("partial");
            }
            senders.push(json!({
                "target": address,
                "status": found["status"],
                "total": found["total"],
                "references": found["references"],
            }));
        }
        value["senders"] = json!(senders);
    }
    Ok(value)
}

/// List the references to a function, import, or address.
pub fn xrefs(
    session: &Session<'_>,
    subject: &Subject,
    offset: usize,
    limit: usize,
) -> Result<Value> {
    ensure!(
        (1..=MAX_PAGE).contains(&limit),
        "limit must be between 1 and {MAX_PAGE}"
    );
    let index = stage!(session.functions(0, 2));
    let mut resolved = match resolve(session, &index, subject) {
        Resolution::Found(resolved) => resolved,
        Resolution::Response(response) => return Ok(response),
    };
    check_reference_subject(session, &mut resolved)?;
    // Calls a shared object makes to its own export go through the PLT
    // stub of the symbol: references to the stub are references to the
    // function, marked as such (issue #25).
    let plt_stubs = own_plt_stubs(session, &index);
    let through_plt = stubs_of_subject(&plt_stubs, &resolved);
    for stub in &through_plt {
        if !resolved
            .targets
            .iter()
            .any(|(address, _)| *address == stub.stub)
        {
            resolved.targets.push((stub.stub, NameKind::ImportThunk));
        }
    }
    let xbe_import = match subject {
        Subject::Address(address) if index.header.format == crate::xbe::FORMAT => session
            .image()
            .ok()
            .and_then(|opened| opened.as_ref().ok())
            .and_then(|(_, image)| image.xbe_kernel_import(*address).map(|slot| (image, slot))),
        _ => None,
    };
    let data_address = match subject {
        Subject::Address(address) => Some(*address),
        _ => None,
    };
    let mut subject = subject_json(&index, &resolved);
    if let Some((_, slot)) = xbe_import {
        subject["observed"] = json!({
            "xbe_kernel_import": {
                "address": hex(slot.address),
                "file_offset": slot.file_offset,
                "raw": slot.raw,
                "ordinal": slot.ordinal,
            }
        });
    }
    let known = |partial: Option<&PartialRows>| {
        let rows: Vec<Value> = partial
            .map(|partial| {
                resolved
                    .targets
                    .iter()
                    .flat_map(|(address, _)| {
                        partial.references_to(*address, address.saturating_add(1), limit)
                    })
                    .take(limit)
                    .map(|row| row_json(&index, None, &row))
                    .collect()
            })
            .unwrap_or_default();
        json!({
            "subject": subject,
            "references_so_far": rows,
            "note": "references_so_far lists rows from the part of the image already scanned.",
        })
    };
    let refs = stage!(session.references(&index, 1, 2, &known));
    let rows = rows_to(refs.as_ref(), &resolved.targets);
    // Objective-C message sends of the selector of a method IMP subject,
    // listed after the encoded references (see `objc_callers`).
    let objc = resolved
        .function
        .filter(|function| {
            resolved
                .targets
                .iter()
                .any(|(address, _)| *address == function.address)
        })
        .and_then(|function| objc_callers::edges(session, &index, refs.as_ref(), function.address));
    let objc_rows: Vec<Value> = objc
        .as_ref()
        .map(|objc| objc.edges.iter().map(|edge| edge.row.clone()).collect())
        .unwrap_or_default();
    let total = rows.len() + objc_rows.len();
    let end = page_bounds(offset, limit, total, MAX_PAGE)?;
    let mut by_kind: BTreeMap<RefKind, usize> = BTreeMap::new();
    for row in &rows {
        *by_kind.entry(row.kind).or_default() += 1;
    }
    let complete = resolved.address_match != Some("unresolved")
        && functions_complete(&index)
        && refs_complete(&refs)
        && objc.as_ref().is_none_or(|objc| objc.complete);
    let mut result = json!({
        "status": status_of(complete),
        "binary_id": session.binary_id,
        "subject": subject,
        "offset": offset,
        "total": total,
        "next_offset": (end < total).then_some(end),
        "by_kind": by_kind
            .iter()
            .map(|(kind, count)| (serde_json::to_value(kind).unwrap_or_default(), count))
            .map(|(kind, count)| (kind.as_str().unwrap_or("").to_owned(), json!(count)))
            .collect::<serde_json::Map<_, _>>(),
        "references": rows[offset.min(rows.len())..end.min(rows.len())]
            .iter()
            .map(|row| {
                let mut value = row_json(&index, Some(refs.as_ref()), row);
                if let Some(stub) = through_plt.iter().find(|stub| stub.stub == row.target) {
                    value["through_plt"] = json!({"stub": hex(stub.stub), "slot": hex(stub.slot)});
                }
                if let Some((image, slot)) = xbe_import
                    && row.kind.is_slot_transfer()
                    && row.target == slot.address
                    && let Ok(witness) = image.read_mapped_bytes(row.source, usize::from(row.size))
                    && crate::xbe::transfer_slot(&witness.bytes) == Some(row.target)
                {
                    value["observed"] = json!({
                        "file_offset": witness.file_offset,
                        "bytes": witness.bytes.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
                    });
                }
                value
            })
            .collect::<Vec<_>>(),
        "reference_index": refs_summary(&refs),
        "next": "source is the instruction or data slot that encodes the target. Pass a \
                 references[].function.address to decompile, or use callers for one row per \
                 calling function.",
    });
    if !through_plt.is_empty() {
        result["plt"] = plt_json(&through_plt);
    }
    result["note"] = json!(if total == 0 {
        "No statically encoded reference to this target was found. Register calls, jump \
         tables, and pointer arithmetic are not covered, so this is not evidence that nothing \
         uses it."
    } else if complete {
        "Rows are inferred from a linear decode of each indexed function."
    } else {
        PARTIAL_NOTE
    });
    // An address in data may be reached only through pointers in other
    // data: list the words that hold it.
    if let Some(address) = data_address
        && offset == 0
        && let Ok(Ok((snapshot, image))) = session.image()
        && !image.is_executable_address(address)
    {
        {
            let stop = scan_deadline(session);
            let scan = crate::data_refs::scan(session.root, snapshot, image, &[address], &stop);
            if scan.section_of(address).is_some() {
                let (listed, found) =
                    data_references_json(&scan, image, &index, address, XREFS_DATA_REFERENCES);
                result["data_references_state"] = json!(match (found, scan.complete()) {
                    (0, true) => "none",
                    (_, true) => "found",
                    _ => "partial",
                });
                result["data_references_total"] = json!(found);
                result["data_references_truncated"] = json!(found > listed.len());
                if !listed.is_empty() {
                    result["next"] = json!(format!(
                        "data_references lists data words that hold this address, with the \
                         record_fields around each; pass a code_pointer field's function \
                         address to decompile. {}",
                        result["next"].as_str().unwrap_or_default()
                    ));
                    if total == 0 {
                        result["note"] = json!(
                            "No instruction encodes this address; data_references lists the \
                             data words that hold it."
                        );
                    }
                }
                result["data_references"] = json!(listed);
                result["data_reference_scan"] = data_scan_json(&scan);
            }
        }
    }
    if let Some(objc) = objc {
        let start = offset.max(rows.len()) - rows.len();
        let stop = end.max(rows.len()) - rows.len();
        if let Some(references) = result["references"].as_array_mut() {
            references.extend(objc_rows[start..stop].iter().cloned());
        }
        if !objc_rows.is_empty() {
            result["by_kind"]["objc_message_send"] = json!(objc_rows.len());
        }
        result["objc_message_send"] = objc.summary;
        if let Some(note) = result["note"].as_str() {
            result["note"] = json!(format!(
                "{note} Rows of kind objc_message_send are Objective-C message sends of the \
                 method's selector, after the encoded references, each with a confidence."
            ));
        }
    }
    Ok(result)
}

/// List the functions that call a function, or the functions it calls.
pub fn call_graph(
    session: &Session<'_>,
    subject: &Subject,
    callees: bool,
    offset: usize,
    limit: usize,
) -> Result<Value> {
    ensure!(
        (1..=MAX_PAGE).contains(&limit),
        "limit must be between 1 and {MAX_PAGE}"
    );
    let index = stage!(session.functions(0, 2));
    let mut resolved = match resolve(session, &index, subject) {
        Resolution::Found(resolved) => resolved,
        Resolution::Response(response) => return Ok(response),
    };
    check_reference_subject(session, &mut resolved)?;
    let unresolved = resolved.address_match == Some("unresolved");
    if callees && unresolved {
        page_bounds(offset, limit, 0, MAX_PAGE)?;
        return Ok(json!({
            "status": "partial",
            "binary_id": session.binary_id,
            "direction": "callees",
            "subject": subject_json(&index, &resolved),
            "offset": offset,
            "total": 0,
            "next_offset": Value::Null,
            "callees": [],
            "message": UNRESOLVED_BODY,
            "next": KNOWN_START,
        }));
    }
    let known = |_: Option<&PartialRows>| json!({ "subject": subject_json(&index, &resolved) });
    let refs = stage!(session.references(&index, 1, 2, &known));
    let complete = !unresolved && functions_complete(&index) && refs_complete(&refs);
    let direction = if callees { "callees" } else { "callers" };
    let mut result = json!({
        "status": status_of(complete),
        "binary_id": session.binary_id,
        "direction": direction,
        "subject": subject_json(&index, &resolved),
        "reference_index": refs_summary(&refs),
    });
    if callees && let Some(function) = result["subject"].get_mut("function") {
        mark_pe_delay_load(session, &index, function);
    }
    // A subject that is a block split out of another function (a cold path
    // with its own unwind row) is entered by a branch of that function,
    // which is the function to ask about next.
    if let Some(function) = &resolved.function
        && let Some((parent, basis)) = fragment_parent_with_basis(&index, refs.as_ref(), function)
    {
        result["subject"]["fragment_of"] = fragment_json(&index, &parent, basis);
    }

    // Group the sites by the function on the other end. `via` of a row is
    // how its first listed site transfers; a row whose sites transfer in
    // more than one way counts them in `via_counts`.
    struct Group {
        key: u64,
        row: Value,
        sites: Vec<String>,
        count: usize,
        kinds: BTreeMap<&'static str, usize>,
    }
    let mut groups: Vec<Group> = Vec::new();
    // A group is a function on the other end and how it is reached:
    // directly (0), through a pointer slot (1), or through the PLT stub of
    // the subject's symbol (2).
    let mut positions: HashMap<(u64, u8), usize> = HashMap::new();
    let plt_stubs = own_plt_stubs(session, &index);
    let through_plt = if callees {
        Vec::new()
    } else {
        stubs_of_subject(&plt_stubs, &resolved)
    };
    // Objective-C message sends per caller, and how they were found.
    let mut objc_sends: HashMap<u64, Vec<Value>> = HashMap::new();
    let mut objc: Option<objc_callers::Edges> = None;
    let mut add = |key: u64, class: u8, via: &'static str, row: &dyn Fn() -> Value, site: u64| {
        let position = *positions.entry((key, class)).or_insert_with(|| {
            groups.push(Group {
                key,
                row: row(),
                sites: Vec::new(),
                count: 0,
                kinds: BTreeMap::new(),
            });
            groups.len() - 1
        });
        let group = &mut groups[position];
        group.count += 1;
        *group.kinds.entry(via).or_default() += 1;
        if group.sites.len() < MAX_SITES_LISTED {
            group.sites.push(hex(site));
        }
    };
    if callees {
        let Some(function) = resolved.function else {
            result["status"] = json!("not_found");
            result["message"] = json!(
                "No indexed function contains this address, so it has no callees to list. Use \
                 function-at to find the nearest function."
            );
            return Ok(result);
        };
        let slots = index.import_slots();
        for row in refs.references_from(function.ordinal as u32) {
            match row.kind {
                // A conditional branch that leaves the function enters a
                // block split out of it, or another function's code.
                RefKind::Call | RefKind::Jump | RefKind::ConditionalBranch => {
                    let target = index.at_entry(row.target);
                    let via = match row.kind {
                        RefKind::Call => "call",
                        RefKind::Jump => "tail_jump",
                        _ => "conditional_branch",
                    };
                    let own = plt_stubs
                        .binary_search_by_key(&row.target, |stub| stub.stub)
                        .ok()
                        .map(|found| &plt_stubs[found]);
                    add(
                        row.target,
                        0,
                        via,
                        &|| {
                            let mut value = match &target {
                                Some(function) => function_json(&index, function),
                                None => json!({"address": hex(row.target)}),
                            };
                            value["via"] = json!(via);
                            if target.is_none() {
                                value["note"] = json!("not an indexed function start");
                            }
                            if let Some(own) = own {
                                // The PLT stub of one of the image's own
                                // exports (issue #25): the call is a call
                                // to the symbol the stub's slot names.
                                if value.get("name").is_none() {
                                    value["name"] = json!(format!("{}@plt", own.name));
                                    value["named_by"] = json!(["import_table"]);
                                }
                                value["plt_stub_of"] = json!({
                                    "name": own.name,
                                    "address": hex(own.definition),
                                    "slot": hex(own.slot),
                                    "interposable": own.interposable,
                                });
                            }
                            value
                        },
                        row.source,
                    );
                }
                RefKind::IndirectCallSlot | RefKind::IndirectJumpSlot => {
                    let import = slots.get(&row.target).map(|&ordinal| index.name(ordinal));
                    let via = if row.kind == RefKind::IndirectCallSlot {
                        "call_through_slot"
                    } else {
                        "jump_through_slot"
                    };
                    add(
                        row.target,
                        1,
                        via,
                        &|| {
                            let mut value = json!({
                                "slot_address": hex(row.target),
                                "via": via,
                            });
                            match &import {
                                Some(import) => {
                                    value["name"] = json!(import.name);
                                    value["import"] = json!(true);
                                    if let Some(library) = import.detail {
                                        value["library"] = json!(library);
                                    }
                                }
                                None => {
                                    value["note"] = json!(
                                        "a pointer slot with no import name: the destination is \
                                         whatever the slot holds at run time"
                                    );
                                }
                            }
                            value
                        },
                        row.source,
                    );
                }
                _ => {}
            }
        }
    } else {
        // An address inside a function asks for the callers of that
        // function, so the references wanted are those to its start.
        let mut targets = match (subject, resolved.function) {
            (Subject::Address(_), Some(function)) => vec![(function.address, NameKind::Function)],
            _ => resolved.targets.clone(),
        };
        // Calls to the PLT stub of the subject's symbol are calls of the
        // subject through the PLT (issue #25).
        for stub in &through_plt {
            if !targets.iter().any(|(address, _)| *address == stub.stub) {
                targets.push((stub.stub, NameKind::ImportThunk));
            }
        }
        for row in rows_to(refs.as_ref(), &targets) {
            let stub = through_plt.iter().find(|stub| stub.stub == row.target);
            let via = match (row.kind, stub.is_some()) {
                (RefKind::Call, false) => "call",
                (RefKind::Jump, false) => "tail_jump",
                // The branch of a function into a block split out of it.
                (RefKind::ConditionalBranch, false) => "conditional_branch",
                (RefKind::Call, true) => "call_through_plt",
                (RefKind::Jump | RefKind::ConditionalBranch, true) => "jump_through_plt",
                (RefKind::IndirectCallSlot, _) => "call_through_slot",
                (RefKind::IndirectJumpSlot, _) => "jump_through_slot",
                _ => continue,
            };
            let caller = row.function.map(|ordinal| index.function(ordinal as usize));
            // A thunk that jumps through the import slot is the import
            // itself under another address, not a caller of it.
            if caller
                .is_some_and(|caller| Some(caller.ordinal) == resolved.function.map(|f| f.ordinal))
                && row.kind != RefKind::Call
            {
                continue;
            }
            let key = caller.map_or(row.source, |caller| caller.address);
            add(
                key,
                if stub.is_some() { 2 } else { 0 },
                via,
                &|| {
                    let mut value = match &caller {
                        Some(caller) => function_json(&index, caller),
                        None => json!({"address": Value::Null}),
                    };
                    value["via"] = json!(via);
                    if let Some(stub) = stub {
                        value["plt_stub"] = json!(hex(stub.stub));
                    }
                    if let Some(caller) = &caller
                        && let Some((parent, basis)) =
                            fragment_parent_with_basis(&index, refs.as_ref(), caller)
                    {
                        // The call is in a block split out of this function.
                        value["fragment_of"] = fragment_json(&index, &parent, basis);
                    }
                    value
                },
                row.source,
            );
        }
        // Objective-C message sends of the method's selector, when the
        // subject is a method IMP (see `objc_callers`).
        if let Some(function) = resolved.function
            && let Some(found) =
                objc_callers::edges(session, &index, refs.as_ref(), function.address)
        {
            for edge in &found.edges {
                let caller = edge
                    .function
                    .map(|ordinal| index.function(ordinal as usize));
                add(
                    edge.key,
                    0,
                    "objc_message_send",
                    &|| {
                        let mut value = match &caller {
                            Some(caller) => function_json(&index, caller),
                            None => json!({"address": Value::Null}),
                        };
                        value["via"] = json!("objc_message_send");
                        value
                    },
                    edge.site,
                );
                let listed = objc_sends.entry(edge.key).or_default();
                if listed.len() < MAX_SITES_LISTED {
                    let mut row = edge.row.clone();
                    if let Some(row) = row.as_object_mut() {
                        row.remove("function");
                        row.remove("target");
                    }
                    listed.push(row);
                }
            }
            objc = Some(found);
        }
    }
    groups.sort_by_key(|group| group.key);
    let total = groups.len();
    let end = page_bounds(offset, limit, total, MAX_PAGE)?;
    let rows: Vec<Value> = groups
        .into_iter()
        .skip(offset)
        .take(limit)
        .map(|group| {
            let mut row = group.row;
            row["call_sites"] = json!(group.sites);
            row["call_site_count"] = json!(group.count);
            // The list is capped; the count is not. A row that hides sites
            // says so instead of leaving a reader to conclude they do not
            // exist (calls in cold blocks reached by early branches sort
            // last and would otherwise vanish silently).
            if group.count > group.sites.len() {
                row["call_sites_truncated"] = json!(true);
                row["call_sites_listed"] = json!(group.sites.len());
            }
            if group.kinds.len() > 1 {
                row["via_counts"] = json!(group.kinds);
            }
            if let Some(sends) = objc_sends.remove(&group.key) {
                row["objc_message_sends"] = json!(sends);
            }
            if callees {
                mark_pe_delay_load(session, &index, &mut row);
            }
            row
        })
        .collect();
    result["offset"] = json!(offset);
    result["total"] = json!(total);
    result["next_offset"] = json!((end < total).then_some(end));
    result[direction] = json!(rows);
    if !through_plt.is_empty() {
        result["plt"] = plt_json(&through_plt);
    }
    if let Some(objc) = objc {
        if !objc.complete {
            result["status"] = json!("partial");
        }
        result["objc_message_send"] = objc.summary;
    }
    let truncated = rows
        .iter()
        .any(|row| row.get("call_sites_truncated").is_some());
    let mut note = if total == 0 {
        "No direct call, jump, or conditional branch to the entry was found, and none through \
         a named import slot. Transfers through registers, virtual tables, and jump tables are \
         not covered, so this is not evidence of no caller or callee."
            .to_owned()
    } else if result["status"] == "complete" {
        "Rows are inferred from a linear decode of each indexed function: direct calls, jumps \
         and conditional branches that leave their function, and transfers through named \
         pointer slots; via says which. call_sites lists at most eight sites per row and \
         call_site_count counts the sites found; call_sites_truncated marks a row with more, \
         whose sites xrefs pages. Transfers through registers and virtual tables are not \
         listed."
            .to_owned()
    } else {
        PARTIAL_NOTE.to_owned()
    };
    // A truncated row must say so whatever else the answer says about the
    // index: the count covers every site, the list covers eight, and xrefs
    // pages the rest.
    if truncated && total > 0 && !note.contains("call_sites_truncated") {
        note.push_str(
            " A row with call_sites_truncated lists at most eight sites: call_site_count counts \
             every site found, and xrefs pages the truncated ones.",
        );
    }
    result["note"] = json!(note);
    if result.get("objc_message_send").is_some()
        && let Some(note) = result["note"].as_str()
    {
        result["note"] = json!(format!(
            "{note} Rows with via objc_message_send are Objective-C message sends of the \
             method's selector, each with a confidence (objc_message_send says how they were \
             found)."
        ));
    }
    result["next"] = json!("Pass a listed address to decompile, callers, or callees.");
    Ok(result)
}

/// Options of a string search.
#[derive(Debug, Clone, Default)]
pub struct StringSearch {
    pub text: String,
    pub ignore_case: bool,
    /// Keep only strings equal to the text, not those that contain it.
    pub exact: bool,
}

/// Find strings and the functions that reference them.
pub fn find_string(
    session: &Session<'_>,
    search: &StringSearch,
    offset: usize,
    limit: usize,
    max_references: usize,
) -> Result<Value> {
    find_string_impl(session, search, offset, limit, max_references, false)
}

/// Answer an MCP string search, including a separate substring preview for
/// an empty first page of an exact query.
pub fn find_string_with_substrings(
    session: &Session<'_>,
    search: &StringSearch,
    offset: usize,
    limit: usize,
    max_references: usize,
) -> Result<Value> {
    find_string_impl(session, search, offset, limit, max_references, true)
}

const SUBSTRING_PREVIEW_ROWS: usize = 3;
const SUBSTRING_PREVIEW_REFERENCES: usize = 8;
/// A unique exact string is a strong clue, but it may live in a diagnostic
/// helper rather than in the routine the analyst is seeking. List a few
/// direct callers of its reference holders without turning a string search
/// into an unbounded call-graph traversal.
const STRING_NAVIGATION_FUNCTIONS: usize = 4;
const STRING_NAVIGATION_CALL_SITES: usize = 32;
const STRING_NAVIGATION_CALLERS: usize = 4;
// ReferenceSource::references_from materializes all rows for a function, so
// gate the query on a small known extent before applying the row scan cap.
const STRING_NAVIGATION_CALLER_BYTES: u64 = 4096;
const STRING_NAVIGATION_ROWS_PER_CALLER: usize = 96;
const STRING_NAVIGATION_SHARED_CALLEES: usize = 4;
const STRING_NAVIGATION_SITES_PER_EDGE: usize = 2;

fn string_reference_callers(index: &FunctionIndex, refs: &QuickRefs, address: u64) -> Value {
    let (total_sites, sites) = refs.references_to(
        address,
        address.saturating_add(1),
        0,
        STRING_NAVIGATION_CALL_SITES,
    );
    let mut callers: BTreeMap<u64, (Value, Vec<String>, BTreeSet<&'static str>)> = BTreeMap::new();
    for site in sites {
        let via = match site.kind {
            RefKind::Call => "call",
            RefKind::Jump => "tail_jump",
            RefKind::ConditionalBranch => "conditional_branch",
            _ => continue,
        };
        let Some(ordinal) = site.function else {
            continue;
        };
        let caller = index.function(ordinal as usize);
        if caller.address == address && site.kind != RefKind::Call {
            continue;
        }
        let (_, listed, kinds) = callers
            .entry(caller.address)
            .or_insert_with(|| (brief(index, &caller), Vec::new(), BTreeSet::new()));
        if listed.len() < MAX_SITES_LISTED {
            listed.push(hex(site.source));
        }
        kinds.insert(via);
    }
    let truncated =
        total_sites > STRING_NAVIGATION_CALL_SITES || callers.len() > STRING_NAVIGATION_CALLERS;
    let rows = callers
        .into_iter()
        .take(STRING_NAVIGATION_CALLERS)
        .map(|(_, (mut caller, sites, kinds))| {
            caller["call_sites"] = json!(sites);
            caller["via"] = json!(kinds);
            caller["inferred"] = json!(true);
            caller
        })
        .collect::<Vec<_>>();
    json!({"rows": rows, "truncated": truncated})
}

/// A diagnostic's direct callers may converge on the routine that computes
/// the condition. This is a preview of decoded direct transfers, not proof
/// that the string or the condition flows through the shared target.
fn shared_direct_callees(
    index: &FunctionIndex,
    refs: &QuickRefs,
    holder: u64,
    callers: &[Value],
    callers_truncated: bool,
    index_complete: bool,
) -> Value {
    let mut partial =
        !index_complete || callers_truncated || callers.len() > STRING_NAVIGATION_CALLERS;
    let mut callers_scanned = 0;
    let mut references_scanned = 0;
    type Edge = (Vec<String>, BTreeSet<&'static str>);
    let mut targets: BTreeMap<u64, (Value, BTreeMap<u64, Edge>)> = BTreeMap::new();
    for caller in callers.iter().take(STRING_NAVIGATION_CALLERS) {
        let Some(address) = caller["address"]
            .as_str()
            .and_then(|address| address.strip_prefix("0x"))
            .and_then(|address| u64::from_str_radix(address, 16).ok())
        else {
            partial = true;
            continue;
        };
        let Some(function) = index.at_entry(address) else {
            partial = true;
            continue;
        };
        if function.end <= function.address
            || function.end - function.address > STRING_NAVIGATION_CALLER_BYTES
        {
            partial = true;
            continue;
        }
        callers_scanned += 1;
        let rows = refs.references_from(function.ordinal as u32);
        if rows.len() > STRING_NAVIGATION_ROWS_PER_CALLER {
            partial = true;
        }
        for row in rows.into_iter().take(STRING_NAVIGATION_ROWS_PER_CALLER) {
            references_scanned += 1;
            let via = match row.kind {
                RefKind::Call => "call",
                RefKind::Jump => "tail_jump",
                _ => continue,
            };
            if row.target == holder || row.target == address {
                continue;
            }
            let Some(target) = index.at_entry(row.target) else {
                continue;
            };
            let (_, edges) = targets
                .entry(target.address)
                .or_insert_with(|| (brief(index, &target), BTreeMap::new()));
            let (sites, kinds) = edges.entry(address).or_default();
            if sites.len() < STRING_NAVIGATION_SITES_PER_EDGE {
                sites.push(hex(row.source));
            } else {
                partial = true;
            }
            kinds.insert(via);
        }
    }
    let mut shared = targets
        .into_iter()
        .filter_map(|(address, (mut target, edges))| {
            (edges.len() >= 2).then(|| {
                target["shared_by"] = json!(edges.len());
                target["callers"] = json!(
                    edges
                        .into_iter()
                        .map(|(caller, (sites, kinds))| json!({
                            "address": hex(caller),
                            "call_sites": sites,
                            "via": kinds,
                        }))
                        .collect::<Vec<_>>()
                );
                target["inferred"] = json!(true);
                (address, target)
            })
        })
        .collect::<Vec<_>>();
    shared.sort_by(|left, right| {
        right.1["shared_by"]
            .as_u64()
            .cmp(&left.1["shared_by"].as_u64())
            .then_with(|| left.0.cmp(&right.0))
    });
    let total = shared.len();
    partial |= total > STRING_NAVIGATION_SHARED_CALLEES;
    json!({
        "status": if partial { "partial" } else { "complete" },
        "rows": shared.into_iter().take(STRING_NAVIGATION_SHARED_CALLEES)
            .map(|(_, row)| row).collect::<Vec<_>>(),
        "total_found": total,
        "callers_scanned": callers_scanned,
        "references_scanned": references_scanned,
        "index_complete": index_complete,
        "limits": {
            "callers": STRING_NAVIGATION_CALLERS,
            "caller_bytes": STRING_NAVIGATION_CALLER_BYTES,
            "rows_per_caller": STRING_NAVIGATION_ROWS_PER_CALLER,
            "shared_callees": STRING_NAVIGATION_SHARED_CALLEES,
            "call_sites_per_edge": STRING_NAVIGATION_SITES_PER_EDGE,
        }
    })
}

/// The trace keeps running past a spent call budget for this long, so a
/// cold call that spent its budget on the indexes still answers, and never
/// runs longer than the hard limit.
const SELECTOR_TRACE_MIN_MS: u64 = 250;
const SELECTOR_TRACE_MAX_MS: u64 = 1_500;

/// When one case of a switch in `holder` selects the instructions that
/// address the string, record the selector values (`selector`, observed)
/// and the stores of those values in code the holder's direct callers
/// reach (`selector_stores`, observed instructions with inferred linkage).
/// A detection that finds nothing leaves `selector` with its reason.
#[allow(clippy::too_many_arguments)]
fn attach_selector_trace(
    session: &Session<'_>,
    index: &FunctionIndex,
    refs: &QuickRefs,
    holder: u64,
    sites: &[u64],
    navigation: &Value,
    index_complete: bool,
    function: &mut Value,
) {
    let Ok(Ok((_, image))) = session.image() else {
        return;
    };
    let selector = match crate::selector_trace::detect(image, holder, sites) {
        crate::selector_trace::Detection::Found(selector) => selector,
        absent => {
            if let Some(reason) = absent.absent_json() {
                function["selector"] = reason;
            }
            return;
        }
    };
    function["selector"] = selector.json.clone();
    let callers: Vec<u64> = navigation["rows"]
        .as_array()
        .map(|rows| {
            rows.iter()
                .filter_map(|row| row_address(row, "address"))
                .collect()
        })
        .unwrap_or_default();
    let started = Instant::now();
    let stop = || {
        let elapsed = started.elapsed();
        elapsed >= Duration::from_millis(SELECTOR_TRACE_MAX_MS)
            || (elapsed >= Duration::from_millis(SELECTOR_TRACE_MIN_MS) && session.budget.spent())
    };
    let mut stores = crate::selector_trace::walk(&crate::selector_trace::Walk {
        index,
        refs,
        image,
        holder,
        callers: &callers,
        callers_truncated: navigation["truncated"] == true,
        index_complete,
        selector: &selector,
        stop: &stop,
        brief: &|function| brief(index, function),
    });
    stores["limits"]["min_ms_after_budget"] = json!(SELECTOR_TRACE_MIN_MS);
    stores["limits"]["max_ms"] = json!(SELECTOR_TRACE_MAX_MS);
    function["selector_stores"] = stores;
}

/// True for a holder row that lists at least one selector store.
fn has_selector_stores(function: &Value) -> bool {
    function["selector_stores"]["rows"]
        .as_array()
        .is_some_and(|rows| !rows.is_empty())
}

const SELECTOR_STORES_BRIEF_NEXT: &str = "functions[].selector is the switch case that selects \
    the string (observed jump-table entry). selector_stores lists observed instructions that \
    store that value in code the holder's direct callers reach: decompile a listed function \
    with instruction_limit to read its original bytes. The link from a store to the string and \
    its path are inferred; the same constant may be stored for another reason, and indirect \
    calls are not followed. direct_callers and shared_direct_callees remain as fallbacks.";
const SELECTOR_STORES_FULL_NEXT: &str = "functions[].selector is the switch case that selects \
    the string (observed jump-table entry), and selector_stores lists observed stores of that \
    value in code the holder's direct callers reach, with an inferred path: decompile a listed \
    function to check it.";

fn find_string_impl(
    session: &Session<'_>,
    search: &StringSearch,
    offset: usize,
    limit: usize,
    max_references: usize,
    preview: bool,
) -> Result<Value> {
    validate_query(&search.text)?;
    ensure!(
        (1..=MAX_STRING_PAGE).contains(&limit),
        "limit must be between 1 and {MAX_STRING_PAGE}"
    );
    ensure!(
        (1..=MAX_STRING_REFERENCES).contains(&max_references),
        "max_references must be between 1 and {MAX_STRING_REFERENCES}"
    );
    let (string_index_id, loaded) = stage!(session.string_index(0, 3));
    let query = strings::StringQuery {
        contains: Some(search.text.clone()),
        ignore_case: search.ignore_case,
        min_chars: strings::MIN_INDEXED_CHARS,
        ..strings::StringQuery::default()
    };
    // Rows held in memory by a long-lived process, else one pass over the
    // index file.
    let read_page = |offset: usize, limit: usize| match &loaded {
        Some(loaded) => loaded.page(&query, offset, limit),
        None => strings::page(
            session.root,
            session.binary_id,
            &string_index_id,
            &query,
            offset,
            limit,
        ),
    };
    // An exact search compares whole texts in one pass over the index and
    // stops at the call's deadline (finding AE-M1: it used to re-read every
    // row once per 256 substring matches).
    let stop = scan_deadline(session);
    let read_exact = |offset: usize, limit: usize| match &loaded {
        Some(loaded) => loaded.page_exact(&query, offset, limit, &stop),
        None => strings::page_exact(
            session.root,
            session.binary_id,
            &string_index_id,
            &query,
            offset,
            limit,
            &stop,
        ),
    };
    let first_page = |offset: usize| {
        let read = if search.exact {
            read_exact(offset, limit)
        } else {
            read_page(offset, limit)
        };
        match read {
            Ok(page) => Ok(page),
            // The offset may page past the indexed strings into the
            // reference-anchored ones that follow them.
            Err(error)
                if offset > 0 && error.downcast_ref::<strings::OffsetPastEnd>().is_some() =>
            {
                let mut page = if search.exact {
                    read_exact(0, 1)?
                } else {
                    read_page(0, 1)?
                };
                page.strings.clear();
                Ok(page)
            }
            Err(error) => Err(error),
        }
    };
    let mut page = first_page(offset)?;
    let exact_stopped = page.stopped;
    let mut total = page.total;
    // The substring rows an empty exact page may preview, read only then.
    let substring_page =
        (preview && search.exact && offset == 0 && total == 0).then(|| -> Result<_> {
            let page = read_page(0, limit.min(SUBSTRING_PREVIEW_ROWS))?;
            Ok((page.total, page.strings))
        });
    let substring_page = match substring_page {
        Some(Ok(found)) => Some(found),
        Some(Err(error)) if error.downcast_ref::<strings::OffsetPastEnd>().is_some() => {
            Some((0, Vec::new()))
        }
        Some(Err(error)) => return Err(error),
        None => None,
    };
    let strings_known = |rows: &[strings::StringRow]| -> Vec<Value> {
        rows.iter()
            .map(|row| {
                json!({
                    "text": row.text,
                    "text_truncated": row.text_truncated,
                    "address": row.address.map(hex),
                    "file_offset": row.file_offset,
                    "encoding": row.encoding,
                    "section": row.section,
                    "segment": row.segment,
                    "byte_length": row.byte_length,
                    "confidence": row.confidence,
                })
            })
            .collect()
    };
    let string_status = page.status;
    let mut known_strings = strings_known(&page.strings);
    let index = stage!(session.functions(1, 3));
    let known = |_: Option<&PartialRows>| {
        json!({
            "strings": known_strings,
            "note": "The strings are found. The functions that reference them are still being \
                     indexed.",
        })
    };
    let refs = stage!(session.references(&index, 2, 3, &known));
    let navigation_index_complete = functions_complete(&index) && refs_complete(&refs);
    let complete = navigation_index_complete
        && string_status == strings::StringStatus::Complete
        && !refs.header.coverage.anchored_string_limit_reached
        && exact_stopped.is_none();
    let string_scan = exact_stopped.map(|stop| {
        json!({
            "status": "partial",
            "reason": "budget",
            "rows_scanned": stop.rows_scanned,
            "rows_total": stop.rows_total,
            "note": "The call's budget ended the exact comparison before the last indexed \
                     string: total counts the matches in the rows scanned. Repeat the call \
                     with a larger budget_ms for the full count.",
        })
    });

    let mut room = limit - page.strings.len().min(limit);
    let mut anchored = anchored_string_matches(&refs, search, offset.saturating_sub(total), room);
    let scope = string_scope(session);
    let empty = |complete, note| {
        let mut answer = json!({
            "status": status_of(complete),
            "binary_id": session.binary_id,
            "query": search.text,
            "offset": offset,
            "total": 0,
            "next_offset": Value::Null,
            "strings": [],
            "string_index_id": string_index_id,
            "reference_index": refs_summary(&refs),
            "note": note,
        });
        if let Some(scope) = &scope {
            answer["string_scope"] = scope.clone();
        }
        if let Some(scan) = &string_scan {
            answer["string_scan"] = scan.clone();
        }
        answer
    };
    let exact_note = "The searched records contain zero whole-string matches. Use exact:false \
                      for substrings, including text inside longer runs.";
    let mut exact_answer = None;
    let substring_search;
    let mut matching = search;
    let mut max_references = max_references;
    if let Some((candidate_total, candidates)) = substring_page
        && total == 0
        && anchored.total == 0
    {
        if session.budget.spent() {
            return Ok(empty(complete, exact_note));
        }
        exact_answer = Some(empty(complete, exact_note));
        // Exact matching already read this first page of substring rows.
        // Reuse the open indexes and scan long runs only for this preview.
        total = candidate_total;
        page.strings = candidates;
        known_strings = strings_known(&page.strings);
        room = limit.min(SUBSTRING_PREVIEW_ROWS) - page.strings.len();
        max_references = max_references.min(SUBSTRING_PREVIEW_REFERENCES);
        substring_search = StringSearch {
            exact: false,
            ..search.clone()
        };
        matching = &substring_search;
        anchored = anchored_string_matches(&refs, matching, 0, room);
    }
    let finish = |mut answer: Value| {
        if let Some(mut exact) = exact_answer {
            answer["match"] = json!("substring");
            answer["next"] = json!(
                "Use exact:false to continue this substring search. Its next_offset, \
                 when present, pages the substring matches."
            );
            exact["substring_candidates"] = answer;
            exact
        } else {
            answer
        }
    };
    // Matches deeper inside long runs than the index's stored prefix (Go
    // packs its string constants into such runs) follow the anchored ones.
    let inside = InsideRuns::find(
        session,
        &loaded,
        &string_index_id,
        matching,
        offset.saturating_sub(total + anchored.total),
        room - anchored.rows.len(),
        &anchored.spans,
    );
    let inside = match inside {
        Ok(inside) => inside,
        Err(error) if preview && search.exact && !matching.exact => {
            return Ok(finish(json!({
                "status": "failed",
                "message": format!("{error:#}"),
            })));
        }
        Err(error) => return Err(error),
    };
    let inside_total = inside.search.total;
    let combined = total + anchored.total + inside_total;
    ensure!(
        offset <= combined,
        "offset {offset} exceeds the {combined} matching strings"
    );
    if combined == 0 {
        let note = if matching.exact && preview {
            exact_note
        } else {
            "No string matches. The string index holds ASCII, UTF-8, and UTF-16LE \
             runs of 4 or more characters; text anywhere inside a longer run, and text \
             at the address a reference computes, is matched too. Try ignore_case or a \
             shorter query."
        };
        let mut answer = empty(complete && inside.complete(), note);
        if let Some(state) = inside.state() {
            answer["inside_runs"] = state;
        }
        return Ok(finish(answer));
    }
    let mut rows: Vec<(Value, Option<u64>, u64)> = known_strings
        .into_iter()
        .zip(&page.strings)
        .map(|(row, string)| (row, string.address, string.byte_length))
        .chain(anchored.rows)
        .chain(
            inside
                .rows
                .iter()
                .map(|row| (row.json.clone(), Some(row.address), row.match_bytes)),
        )
        .collect();
    let shown = rows.len();
    let next_offset = (offset + shown < combined).then_some(offset + shown);
    for (row, address, byte_length) in rows.iter_mut() {
        let (address, byte_length) = (*address, *byte_length);
        let Some(address) = address else {
            row["references_state"] = json!("unmapped");
            row["references_total"] = json!(0);
            row["functions"] = json!([]);
            continue;
        };
        // An instruction may address any byte of the string.
        let end = address.saturating_add(byte_length.max(1));
        let (count, found) = refs.references_to(address, end, 0, max_references);
        let mut functions: Vec<(u64, Value, Vec<String>)> = Vec::new();
        let mut loose: Vec<Value> = Vec::new();
        for reference in &found {
            let holder = reference
                .function
                .map(|ordinal| index.function(ordinal as usize));
            match holder {
                Some(function) => {
                    let position = functions
                        .iter()
                        .position(|(address, _, _)| *address == function.address)
                        .unwrap_or_else(|| {
                            functions.push((
                                function.address,
                                string_function_row(&index, &function),
                                Vec::new(),
                            ));
                            functions.len() - 1
                        });
                    if functions[position].2.len() < MAX_SITES_LISTED {
                        functions[position].2.push(hex(reference.source));
                    }
                }
                None => loose.push(json!({
                    "source": hex(reference.source),
                    "kind": reference.kind,
                })),
            }
        }
        // A reference inside a block split out of a function belongs to
        // that function too. List it, and say through which fragment.
        let mut parents: Vec<(u64, Value, Vec<String>)> = Vec::new();
        for (holder, row, sites) in functions.iter_mut() {
            let Some(fragment) = index.at_entry(*holder) else {
                continue;
            };
            let Some((parent, basis)) =
                fragment_parent_with_basis(&index, refs.as_ref(), &fragment)
            else {
                continue;
            };
            row["fragment_of"] = fragment_json(&index, &parent, basis);
            if !parents
                .iter()
                .any(|(address, _, _)| *address == parent.address)
            {
                let mut listed = string_function_row(&index, &parent);
                listed["via_fragment"] = json!(hex(*holder));
                parents.push((parent.address, listed, sites.clone()));
            }
        }
        let holders = functions.len();
        for parent in parents {
            if !functions.iter().any(|(address, _, _)| *address == parent.0) {
                functions.push(parent);
            }
        }
        let via_fragment = functions.len() - holders;
        if via_fragment > 0 {
            row["functions_by_basis"] = json!({
                "holding_references": holders,
                "via_fragment": via_fragment,
            });
        }
        if search.exact && combined == 1 && functions.len() <= STRING_NAVIGATION_FUNCTIONS {
            for (address, function, _) in &mut functions {
                let navigation = string_reference_callers(&index, refs.as_ref(), *address);
                if let Some(callers) = navigation["rows"].as_array()
                    && callers.len() >= 2
                {
                    function["shared_direct_callees"] = shared_direct_callees(
                        &index,
                        refs.as_ref(),
                        *address,
                        callers,
                        navigation["truncated"] == true,
                        navigation_index_complete,
                    );
                }
                if navigation["rows"]
                    .as_array()
                    .is_some_and(|rows| !rows.is_empty())
                    || navigation["truncated"] == true
                {
                    function["direct_callers"] = navigation["rows"].clone();
                    function["direct_callers_truncated"] = navigation["truncated"].clone();
                }
                // Only a complete list of the holder's reference sites shows
                // that specific cases select the string.
                if count == found.len() {
                    let sites: Vec<u64> = found
                        .iter()
                        .filter(|reference| {
                            reference.function.is_some_and(|ordinal| {
                                index.function(ordinal as usize).address == *address
                            })
                        })
                        .map(|reference| reference.source)
                        .collect();
                    if !sites.is_empty() {
                        attach_selector_trace(
                            session,
                            &index,
                            refs.as_ref(),
                            *address,
                            &sites,
                            &navigation,
                            navigation_index_complete,
                            function,
                        );
                    }
                }
            }
        }
        row["references_state"] = json!(if count == 0 { "none" } else { "found" });
        row["references_total"] = json!(count);
        row["references_truncated"] = json!(count > found.len());
        row["functions"] = json!(
            functions
                .into_iter()
                .map(|(_, mut function, sites)| {
                    function["sites"] = json!(sites);
                    function
                })
                .collect::<Vec<_>>()
        );
        if !loose.is_empty() {
            row["other_references"] = json!(loose);
        }
    }
    // Strings no instruction addresses: the data words that hold their
    // address, and the record around each (a method table row, a vtable,
    // a command table entry). Rows inside long runs have their own
    // pointer_slots below.
    let first_inside = rows.len() - inside.rows.len();
    let unreferenced: Vec<(usize, u64)> = rows[..first_inside]
        .iter()
        .enumerate()
        .filter(|(_, (row, _, _))| row["references_state"] == "none")
        .filter_map(|(at, (_, address, _))| Some((at, (*address)?)))
        .collect();
    let mut data_scan = None;
    if !unreferenced.is_empty() {
        let scanned = unreferenced.len().min(crate::data_refs::MAX_TARGETS);
        let skipped = |rows: &mut [(Value, Option<u64>, u64)], state: &str, reason: &str| {
            for &(at, _) in &unreferenced {
                rows[at].0["data_references_state"] = json!(state);
                rows[at].0["data_references_reason"] = json!(reason);
            }
        };
        {
            match session.image()? {
                Err(message) => skipped(&mut rows, "unsupported", message),
                Ok((snapshot, image)) => {
                    let targets: Vec<u64> = unreferenced[..scanned]
                        .iter()
                        .map(|&(_, address)| address)
                        .collect();
                    let stop = scan_deadline(session);
                    let scan =
                        crate::data_refs::scan(session.root, snapshot, image, &targets, &stop);
                    for (position, &(at, address)) in unreferenced.iter().enumerate() {
                        let row = &mut rows[at].0;
                        if position >= scanned {
                            row["data_references_state"] = json!("not_scanned");
                            row["data_references_reason"] = json!("address_limit");
                            continue;
                        }
                        let (listed, total) = data_references_json(
                            &scan,
                            image,
                            &index,
                            address,
                            FIND_STRING_DATA_REFERENCES,
                        );
                        row["data_references_state"] = json!(match (total, scan.complete()) {
                            (0, true) => "none",
                            (_, true) => "found",
                            _ => "partial",
                        });
                        row["data_references_total"] = json!(total);
                        row["data_references_truncated"] = json!(total > listed.len());
                        row["data_references"] = json!(listed);
                    }
                    data_scan = Some(data_scan_json(&scan));
                }
            }
        }
    }
    // Rows inside long runs: the pieces around the match, and the functions
    // that reach the match through pointers in data.
    for (row, found) in rows[first_inside..].iter_mut().zip(&inside.rows) {
        inside.annotate(&mut row.0, found, refs.as_ref(), &index, max_references);
    }
    for (row, _, _) in &mut rows {
        if let Some(functions) = row["functions"].as_array_mut() {
            functions.sort_by_key(excerpt::string_rank);
        }
    }
    let mut answer = json!({
        "status": status_of(complete && inside.complete()),
        "binary_id": session.binary_id,
        "query": search.text,
        "offset": offset,
        "total": combined,
        "indexed_total": total,
        "anchored_total": anchored.total,
        "inside_run_total": inside_total,
        "next_offset": next_offset,
        "strings": rows.into_iter().map(|(row, _, _)| row).collect::<Vec<_>>(),
        "string_index_id": string_index_id,
        "reference_index": refs_summary(&refs),
        "note": "String bytes and offsets are observed. That an instruction addressing a \
                 string uses it is inferred from the instruction's encoded operand. \
                 references_state none means no instruction encodes an address inside the \
                 string: a pointer table or computed address may still reach it. Rows with \
                 evidence reference_anchored are text read at an address a reference \
                 computes, ended at the next referenced address or a terminator (extent): \
                 the start is observed in the instruction, the end is inferred. Rows with \
                 evidence inside_run are matches deeper inside a long run than the index's \
                 256-byte prefix: match.offset_in_run and run say where, run.concatenated_blob \
                 that several referenced strings are packed in the run without separators \
                 (inferred from the references), and functions with via pointer reach the \
                 match through pointer_slots, data words equal to its address (observed \
                 values; that they are pointers is inferred).",
        "next": "Pass a functions[].address to decompile for pseudocode, or a \
                 functions[].sites[] address to instructions_at for the original bytes and \
                 instructions there. For a diagnostic string, inspect \
                 functions[].direct_callers and shared_direct_callees when present. The path \
                 from a caller to the code producing the condition may require several hops. \
                 A broad observed-value search is a fallback when graph links are missing. \
                 Pass the string address to xrefs for reference sites. Caller and callee links \
                 are inferred from decoded direct transfers and omit indirect calls.",
    });
    if answer["strings"].as_array().is_some_and(|strings| {
        strings.iter().any(|string| {
            string["functions"]
                .as_array()
                .is_some_and(|functions| functions.iter().any(has_selector_stores))
        })
    }) {
        answer["next"] = json!(format!(
            "{SELECTOR_STORES_FULL_NEXT} {}",
            answer["next"].as_str().unwrap_or_default()
        ));
    }
    if let Some(scope) = scope {
        answer["string_scope"] = scope;
    }
    if let Some(scan) = string_scan {
        answer["string_scan"] = scan;
    }
    if let Some(state) = inside.state() {
        answer["inside_runs"] = state;
    }
    if let Some(scan) = data_scan {
        answer["data_reference_scan"] = scan;
    }
    if answer["strings"].as_array().is_some_and(|strings| {
        strings.iter().any(|string| {
            string["data_references"]
                .as_array()
                .is_some_and(|rows| !rows.is_empty())
        })
    }) {
        answer["next"] = json!(format!(
            "{DATA_REFERENCES_NEXT} {}",
            answer["next"].as_str().unwrap_or_default()
        ));
    }
    Ok(finish(answer))
}

/// A bounded scan runs at least this long even when index preparation
/// in the same call spent the budget, so a first call still answers.
const SCAN_MIN_MS: u64 = 500;

/// When a bounded scan of this call should stop: the budget is spent and
/// the scan has had [`SCAN_MIN_MS`].
fn scan_deadline<'s>(session: &'s Session<'_>) -> impl Fn() -> bool + 's {
    let started = Instant::now();
    move || started.elapsed() >= Duration::from_millis(SCAN_MIN_MS) && session.budget.spent()
}

/// The `next` lead of a `find_string` answer that lists data references.
const DATA_REFERENCES_NEXT: &str = "A string with data_references is reached through data, not \
     code: each row is a pointer-sized word holding its address, and record_fields are the words \
     around it (offsets in bytes). Pass a code_pointer field's function.address, or its value \
     with assume_entry true when no function is listed, to decompile for the code the record \
     names; pass a data_references[].address to xrefs for the code that reads the record.";

/// Data references listed per string by `find_string`, and per address by
/// `xrefs`.
const FIND_STRING_DATA_REFERENCES: usize = 4;
const XREFS_DATA_REFERENCES: usize = 16;

const DATA_REFERENCES_NOTE: &str = "data_references are naturally aligned pointer-sized words in \
     loaded non-executable sections whose value, as the loader leaves it, equals the address \
     (observed: the stored bytes, or the value a relocation the image declares writes). That a \
     word is a pointer is inferred. record_fields are the words from three before to four after \
     it inside its section: their values are observed; the record boundary and the field kinds \
     are inferred. A code_pointer's function is the indexed function that starts at (match \
     entry) or contains (match inside) the value. evidence relocation means the loader \
     relocates the word; value_equality means the image has no relocation metadata to check \
     against, so an integer that happens to equal the address cannot be told apart.";

/// The scan summary of a `data_refs` pass.
fn data_scan_json(scan: &crate::data_refs::Scan) -> Value {
    let mut out = json!({
        "status": if scan.complete() { "complete" } else { "partial" },
        "pointer_width": scan.width,
        "bytes_scanned": scan.bytes_scanned,
        "ranges_scanned": scan.ranges_scanned,
        "scan_truncated": scan.scan_truncated,
        "stopped_by_budget": scan.stopped,
        "relocation_model": scan.loader.model,
        "relocation_filter": scan.loader.filter,
        "rejected_without_relocation": scan.rejected_without_relocation,
        "elapsed_ms": scan.elapsed_ms,
        "limits": {
            "max_scan_bytes": crate::data_refs::MAX_SCAN_BYTES,
            "max_section_scan_bytes": crate::data_refs::MAX_SECTION_SCAN_BYTES,
            "max_matches_per_address": crate::data_refs::MAX_HITS_PER_TARGET,
        },
        "note": DATA_REFERENCES_NOTE,
    });
    if !scan.sections_truncated.is_empty() {
        out["sections_truncated"] = json!(scan.sections_truncated);
    }
    if !scan.loader.notes.is_empty() {
        out["relocation_notes"] = json!(scan.loader.notes);
    }
    out
}

/// One record field, with the function a code pointer reaches.
fn data_field_json(index: &FunctionIndex, field: &crate::data_refs::Field) -> Value {
    use crate::data_refs::FieldKind;
    let mut out = json!({
        "offset": field.offset,
        "address": hex(field.address),
        "kind": field.kind,
    });
    match field.value {
        Some(value) => out["value"] = json!(hex(value)),
        None => out["raw"] = json!(hex(field.raw)),
    }
    if let Some(relocation) = field.relocation {
        out["relocation"] = json!(relocation);
    }
    if let Some(section) = &field.section {
        out["section"] = json!(section);
    }
    if let Some(import) = &field.import {
        out["import"] = json!(import);
    }
    if let Some(text) = &field.text {
        out["text"] = json!(text);
        if field.text_truncated {
            out["text_truncated"] = json!(true);
        }
    }
    if field.kind == FieldKind::CodePointer
        && let Some(value) = field.value
    {
        let (function, matched) = match index.at_entry(value) {
            Some(function) => (Some(function), "entry"),
            None => match index.containing(value) {
                function_index::Containing::Inside(function) => (Some(function), "inside"),
                _ => (None, "none"),
            },
        };
        out["function_match"] = json!(matched);
        if let Some(function) = function {
            out["function"] = brief(index, &function);
        }
    }
    out
}

/// The listed data references of one target.
fn data_references_json(
    scan: &crate::data_refs::Scan,
    image: &Image,
    index: &FunctionIndex,
    target: u64,
    listed: usize,
) -> (Vec<Value>, usize) {
    let Some((_, hits, total)) = scan.hits.iter().find(|(wanted, _, _)| *wanted == target) else {
        return (Vec::new(), 0);
    };
    let rows = hits
        .iter()
        .take(listed)
        .map(|hit| {
            let mut row = json!({
                "address": hex(hit.slot),
                "section": hit.section,
                "file_offset": hit.file_offset,
                "evidence": if hit.relocation.is_some() { "relocation" } else { "value_equality" },
                "record_fields": scan
                    .record_fields(image, hit)
                    .iter()
                    .map(|field| data_field_json(index, field))
                    .collect::<Vec<_>>(),
            });
            if let Some(relocation) = hit.relocation {
                row["relocation"] = json!(relocation);
            }
            row
        })
        .collect();
    (rows, *total)
}

/// Reference-anchored rows follow the indexed ones. They include unterminated
/// Go string constants that the run-based index only sees as part of a long run.
#[derive(Default)]
struct AnchoredMatches {
    total: usize,
    rows: Vec<(Value, Option<u64>, u64)>,
    /// Text spans already covered by an anchored row.
    spans: Vec<(u64, u64)>,
}

fn anchored_string_matches(
    refs: &QuickRefs,
    search: &StringSearch,
    skip: usize,
    limit: usize,
) -> AnchoredMatches {
    let mut matches = AnchoredMatches::default();
    let needle = if search.ignore_case {
        search.text.to_lowercase()
    } else {
        search.text.clone()
    };
    for anchored in refs.anchored_strings() {
        let text = if search.ignore_case {
            std::borrow::Cow::Owned(anchored.text.to_lowercase())
        } else {
            std::borrow::Cow::Borrowed(anchored.text)
        };
        let matches_text = if search.exact {
            anchored.end != quick_refs::AnchoredEnd::ByteBound && *text == needle
        } else {
            text.contains(needle.as_str())
        };
        if !matches_text {
            continue;
        }
        let byte_length = anchored.text.len() as u64;
        matches.spans.push((
            anchored.address,
            anchored.address.saturating_add(byte_length),
        ));
        if matches.total >= skip && matches.rows.len() < limit {
            matches.rows.push((
                json!({
                    "text": anchored.text,
                    "text_truncated": anchored.end == quick_refs::AnchoredEnd::ByteBound,
                    "address": hex(anchored.address),
                    "file_offset": Value::Null,
                    "encoding": if anchored.text.is_ascii() { "ascii" } else { "utf8" },
                    "section": Value::Null,
                    "segment": Value::Null,
                    "byte_length": byte_length,
                    "confidence": "medium",
                    "evidence": "reference_anchored",
                    "extent": anchored.end,
                    "inside_longer_run": anchored.inside_run,
                }),
                Some(anchored.address),
                byte_length,
            ));
        }
        matches.total += 1;
    }
    matches
}

/// One match inside a long run, with its row as listed.
struct InsideRow {
    json: Value,
    address: u64,
    match_bytes: u64,
    run_start: u64,
    run_end: u64,
}

/// Matches of a `find_string` query inside long string runs, past the
/// prefix the string index stores (see [`crate::string_runs`]).
#[derive(Default)]
struct InsideRuns {
    search: crate::string_runs::Search,
    rows: Vec<InsideRow>,
    long_runs: usize,
    more_long_runs: bool,
    /// Why the runs were not searched, when they were not.
    skipped: Option<String>,
    /// Data words equal to a listed match address (level 1) or to such a
    /// word (level 2), and whether the scan for them was complete.
    slots: Vec<(crate::string_runs::Slot, u8)>,
    slots_complete: bool,
    pointer_width: usize,
}

/// Distinct referenced addresses counted in one run.
const MAX_RUN_REFERENCES: usize = 4096;

impl InsideRuns {
    fn find(
        session: &Session<'_>,
        loaded: &Option<Arc<strings::LoadedIndex>>,
        string_index_id: &str,
        search: &StringSearch,
        skip: usize,
        room: usize,
        anchored: &[(u64, u64)],
    ) -> Result<Self> {
        use crate::string_runs;
        let mut out = Self {
            slots_complete: true,
            ..Self::default()
        };
        // An exact match is a whole string; a match inside a run is not.
        if search.exact {
            return Ok(out);
        }
        let (long, more) = match loaded {
            Some(loaded) => loaded.long_rows(string_runs::MAX_LONG_RUNS),
            None => strings::long_rows(
                session.root,
                session.binary_id,
                string_index_id,
                string_runs::MAX_LONG_RUNS,
            )?,
        };
        out.long_runs = long.len();
        out.more_long_runs = more;
        if long.is_empty() {
            return Ok(out);
        }
        let (snapshot, image) = match session.image()? {
            Ok(opened) => opened,
            Err(message) => {
                out.skipped = Some(message.clone());
                return Ok(out);
            }
        };
        out.search = string_runs::search(
            image,
            &long,
            &search.text,
            search.ignore_case,
            skip,
            room,
            |start, end| anchored.iter().any(|&(a, b)| a <= start && end <= b),
        );
        if more {
            out.search.limits.push(string_runs::SearchLimit::RunCount);
        }
        for found in &out.search.matches {
            let row = &long[found.run];
            let run_start = row.address.unwrap_or(found.address);
            out.rows.push(InsideRow {
                json: json!({
                    "text": found.text,
                    "address": hex(found.address),
                    "file_offset": row.file_offset + found.offset_in_run,
                    "encoding": row.encoding,
                    "section": row.section,
                    "segment": row.segment,
                    "byte_length": found.text_bytes,
                    "confidence": "low",
                    "evidence": "inside_run",
                    "match": {
                        "offset_in_run": found.offset_in_run,
                        "bytes": found.match_bytes,
                        "context_before": found.before,
                    },
                    "run": {
                        "address": hex(run_start),
                        "file_offset": row.file_offset,
                        "byte_length": row.byte_length,
                        "nul_terminated": row.nul_terminated,
                        "evidence": row.evidence,
                    },
                }),
                address: found.address,
                match_bytes: found.match_bytes,
                run_start,
                run_end: run_start.saturating_add(row.byte_length),
            });
        }
        if out.rows.is_empty() {
            return Ok(out);
        }
        // One and two levels of pointers: a string header or table slot
        // holding the match address, and a slice header or pointer holding
        // that slot's address.
        let (width, _, big_endian) = crate::quick_refs::pointer_format(image);
        out.pointer_width = width;
        let ranges = crate::function_index::pointer_data_ranges(session.root, snapshot, image);
        let mut wanted: Vec<u64> = out.rows.iter().map(|row| row.address).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let (first, complete) =
            string_runs::pointer_slots(image, &ranges, width, big_endian, &wanted);
        out.slots_complete = complete;
        if !first.is_empty() {
            let mut wanted: Vec<u64> = first.iter().map(|slot| slot.address).collect();
            wanted.sort_unstable();
            wanted.dedup();
            let (second, complete) =
                string_runs::pointer_slots(image, &ranges, width, big_endian, &wanted);
            out.slots_complete &= complete;
            out.slots.extend(second.into_iter().map(|slot| (slot, 2)));
        }
        out.slots
            .splice(0..0, first.into_iter().map(|slot| (slot, 1)));
        Ok(out)
    }

    fn complete(&self) -> bool {
        self.skipped.is_none() && self.search.limits.is_empty() && self.slots_complete
    }

    /// The search summary, when there were long runs to search.
    fn state(&self) -> Option<Value> {
        if self.long_runs == 0 {
            return None;
        }
        Some(json!({
            "status": if self.skipped.is_some() {
                "unsupported"
            } else if self.complete() {
                "complete"
            } else {
                "partial"
            },
            "long_runs": self.long_runs,
            "runs_searched": self.search.runs_searched,
            "bytes_searched": self.search.bytes_read,
            "limits": self.search.limits,
            "pointer_scan_complete": self.slots_complete,
            "reason": self.skipped,
        }))
    }

    /// Add the run's referenced pieces and the pointer users to one row.
    fn annotate(
        &self,
        row: &mut Value,
        found: &InsideRow,
        refs: &QuickRefs,
        index: &FunctionIndex,
        max_references: usize,
    ) {
        // Referenced addresses inside the run: several mean the run packs
        // several strings without separators.
        let (count, rows) = refs.references_to(
            found.run_start,
            found.run_end.max(found.run_start + 1),
            0,
            MAX_RUN_REFERENCES,
        );
        let mut targets: Vec<u64> = rows.iter().map(|row| row.target).collect();
        targets.dedup();
        let counted = count <= rows.len();
        row["run"]["referenced_addresses"] = json!(targets.len());
        row["run"]["referenced_addresses_complete"] = json!(counted);
        row["run"]["concatenated_blob"] = json!(targets.len() >= 2);
        // The piece holding the match: from the nearest referenced address
        // at or before it to the next one after it, inside the run.
        let start = targets
            .iter()
            .rev()
            .find(|&&target| target <= found.address)
            .copied();
        let match_end = found.address + found.match_bytes;
        let next = refs
            .references_to(match_end, found.run_end, 0, 1)
            .1
            .first()
            .map(|row| row.target);
        row["piece"] = json!({
            "start": start.map(hex),
            "end": next.map(hex),
            "basis": "nearest referenced addresses before and after the match inside the run \
                      (inferred: a reference's own length may end its string sooner)",
        });
        // Cut the text at the next referenced address after the match.
        if let (Some(next), Some(text)) = (next, row["text"].as_str().map(str::to_owned)) {
            let wide = row["encoding"] == json!(strings::Encoding::Utf16le);
            let (cut, bytes) =
                crate::string_runs::cut_text(&text, wide, next - found.address, found.match_bytes);
            if bytes < row["byte_length"].as_u64().unwrap_or(0) {
                row["text"] = json!(cut);
                row["byte_length"] = json!(bytes);
                row["extent"] = json!("next_reference");
            }
        }
        if row.get("extent").is_none() {
            let shown = found.address + row["byte_length"].as_u64().unwrap_or(0);
            row["extent"] = json!(if shown >= found.run_end {
                "run_end"
            } else {
                "byte_bound"
            });
        }
        row["text_truncated"] = json!(row["extent"] == json!("byte_bound"));
        // Pointer users.
        let mut slots: Vec<Value> = Vec::new();
        let mut users: Vec<(u64, Value)> = Vec::new();
        let add_users = |slot: u64, chain: Vec<String>, users: &mut Vec<(u64, Value)>| {
            let chain_json = json!(chain);
            let (total, found) =
                refs.references_to(slot, slot + self.pointer_width as u64, 0, max_references);
            for reference in &found {
                let Some(ordinal) = reference.function else {
                    continue;
                };
                let function = index.function(ordinal as usize);
                match users
                    .iter_mut()
                    .find(|(address, _)| *address == function.address)
                {
                    Some((_, listed)) => {
                        if listed["pointer_chain"] != chain_json {
                            listed["pointer_chains_truncated"] = json!(true);
                        } else if let Some(sites) = listed["sites"].as_array_mut()
                            && sites.len() < MAX_SITES_LISTED
                        {
                            sites.push(json!(hex(reference.source)));
                        }
                    }
                    None => {
                        let mut listed = string_function_row(index, &function);
                        listed["via"] = json!("pointer");
                        listed["pointer_chain"] = chain_json.clone();
                        listed["sites"] = json!([hex(reference.source)]);
                        users.push((function.address, listed));
                    }
                }
            }
            total
        };
        for (slot, level) in self
            .slots
            .iter()
            .filter(|(slot, level)| *level == 1 && slot.value == found.address)
        {
            let chain = vec![hex(slot.address)];
            let total = add_users(slot.address, chain.clone(), &mut users);
            slots.push(json!({
                "slot": hex(slot.address),
                "level": level,
                "holds": hex(slot.value),
                "references_total": total,
            }));
            for (outer, level) in self
                .slots
                .iter()
                .filter(|(outer, level)| *level == 2 && outer.value == slot.address)
            {
                let total = add_users(
                    outer.address,
                    vec![hex(slot.address), hex(outer.address)],
                    &mut users,
                );
                slots.push(json!({
                    "slot": hex(outer.address),
                    "level": level,
                    "holds": hex(outer.value),
                    "references_total": total,
                }));
            }
        }
        if !slots.is_empty() {
            row["pointer_slots"] = json!(slots);
        }
        if !users.is_empty()
            && let Some(functions) = row["functions"].as_array_mut()
        {
            let before = functions.len();
            for (address, listed) in users {
                if !functions
                    .iter()
                    .any(|function| function["address"] == json!(hex(address)))
                {
                    functions.push(listed);
                }
            }
            let via_pointer = functions.len() - before;
            if via_pointer > 0 {
                if !row["functions_by_basis"].is_object() {
                    row["functions_by_basis"] = json!({ "holding_references": before });
                }
                row["functions_by_basis"]["via_pointer"] = json!(via_pointer);
            }
        }
    }
}

/// How the string index of a kernel collection member was built: from the
/// whole collection (see `strings::build_with_limits`), so its rows are not
/// all the member's own. `None` for every other binary.
fn string_scope(session: &Session<'_>) -> Option<Value> {
    let snapshot = crate::store::open_snapshot(session.root, session.binary_id).ok()?;
    match crate::native_view::ImageSource::resolve_in_store(session.root, &snapshot).ok()? {
        crate::native_view::ImageSource::Fileset { ordinal, .. } => Some(json!({
            "scope": "kernel_collection",
            "fileset_ordinal": ordinal,
            "note": "This binary is one member of a kernel collection. Its string index holds \
                     the strings of the whole collection: a string of another member is listed \
                     with no referencing function of this image, and file_offset is an offset \
                     into the collection file, not into this member. Addresses are the \
                     collection's, which this member shares.",
        })),
        _ => None,
    }
}

/// Options of a whole-function decompilation.
#[derive(Debug, Clone, Copy)]
pub struct DecompileOptions {
    /// First pseudocode line to return.
    pub offset: usize,
    /// Pseudocode bytes to return before paging.
    pub max_bytes: usize,
    /// Return each line with its source instruction address and bytes.
    pub with_evidence: bool,
    /// Return only the text and original byte spans in each evidence row.
    pub compact_evidence: bool,
    /// Treat an address as a function start without consulting the index.
    pub assume_entry: bool,
    /// When no function index exists yet, decompile an address that a
    /// table of the image declares as a function start without building
    /// one. The answer then has no `function` row and no `index` summary,
    /// which only a full answer shows.
    pub tables_first: bool,
}

impl Default for DecompileOptions {
    fn default() -> Self {
        Self {
            offset: 0,
            max_bytes: DEFAULT_DECOMPILE_BYTES,
            with_evidence: false,
            compact_evidence: false,
            assume_entry: false,
            tables_first: false,
        }
    }
}

/// Most functions one call decompiles beside a listing.
pub const MAX_ATTACHED_DECOMPILATIONS: usize = 8;
/// Default and largest pseudocode bytes of one attached decompilation.
pub const DEFAULT_ATTACHED_BYTES: usize = 24 * 1024;
pub const MAX_ATTACHED_BYTES: usize = 128 * 1024;
/// Pseudocode bytes all attached decompilations of one MCP answer hold when
/// the caller gives no `decompile_bytes`: two attachments of the default
/// size. With the rows of the listing the answer stays near 50 KiB.
pub const DEFAULT_ATTACHED_TOTAL_BYTES: usize = 2 * DEFAULT_ATTACHED_BYTES;
/// The least room left in an answer for which another function is attached.
const MIN_ATTACHED_BYTES: usize = 1024;
/// Pseudocode bytes a `decompile` answer over MCP holds when the caller
/// gives no `max_bytes`. MCP clients cap what one tool result may hold
/// (Claude Code refuses a result over 25,000 tokens by default); 32 KiB of
/// pseudocode is about half of that, and `next_call` returns the rest.
pub const MCP_DECOMPILE_BYTES: usize = 32 * 1024;

/// The compact form of a [`decompile`] answer attached to another answer:
/// the function, the decompilation status and pins, and the first page of
/// pseudocode, with `next_offset` when more text is left.
fn attached(decompiled: Value) -> Value {
    let mut row = json!({ "status": decompiled["status"].clone() });
    if let Some(status) = decompiled.get("analysis_status") {
        row["analysis_status"] = status.clone();
    }
    for key in [
        "address",
        "function",
        "pseudocode",
        "next_offset",
        "next_call",
        "complete_text",
        "message",
        "preparing",
    ] {
        if let Some(value) = decompiled.get(key)
            && !value.is_null()
        {
            row[key] = value.clone();
        }
    }
    if matches!(
        decompiled["address_match"].as_str(),
        Some("unresolved" | "not_in_an_indexed_function")
    ) {
        row["address_match"] = decompiled["address_match"].clone();
    }
    if decompiled["address_match"] == "unresolved" {
        row["next"] = decompiled["next"].clone();
    }
    if let Some(decompilation) = decompiled.get("decompilation") {
        row["decompilation"] = json!({
            "status": decompilation["status"].clone(),
            "artifact_id": decompilation["artifact_id"].clone(),
            "graph_artifact_id": decompilation["graph_artifact_id"].clone(),
            "line_count": decompilation["line_count"].clone(),
            "coverage": decompilation["coverage"].clone(),
        });
        for key in [
            "unmodeled_instructions",
            "unmodeled_instruction_count",
            "returns",
        ] {
            if let Some(value) = decompilation.get(key) {
                row["decompilation"][key] = value.clone();
            }
        }
    }
    row
}

/// Decompile the functions an answer lists and attach them to it as
/// `decompiled` (and the subject itself as `target_decompilation`), so one
/// call answers "what does the code that uses X do". Each attachment is
/// bounded by `max_bytes` and all of them together by `total_bytes`; a
/// function that cannot be decompiled within the call is attached with its
/// own status (preparing, unsupported, failed). An attachment that was cut,
/// or left out because the answer's bytes were used up, carries
/// `complete_text: false`, the `next_offset` its text continues at, and
/// `next_call`, the call that returns the rest.
pub fn attach_decompilations(
    session: &Session<'_>,
    answer: &mut Value,
    target: Option<&Subject>,
    functions: &[u64],
    max_bytes: usize,
    total_bytes: usize,
) -> Result<()> {
    ensure!(
        (1..=MAX_ATTACHED_BYTES).contains(&max_bytes),
        "decompile_bytes must be between 1 and {MAX_ATTACHED_BYTES}"
    );
    if !matches!(answer["status"].as_str(), Some("complete" | "partial")) {
        return Ok(());
    }
    let remaining = Cell::new(total_bytes);
    let one = |subject: &Subject, assume_entry: bool| -> Value {
        // Text is cut at a line end, so a cut attachment leaves a few bytes
        // over: under a kibibyte of what is left is not worth a function.
        let left = remaining.get();
        if left == 0 || (left < total_bytes && left < MIN_ATTACHED_BYTES) {
            // The answer's bytes are used up: name the call instead.
            let mut arguments = json!({ "binary_id": session.binary_id });
            match subject {
                Subject::Address(address) => {
                    arguments["address"] = json!(hex(*address));
                    if assume_entry {
                        arguments["assume_entry"] = json!(true);
                    }
                }
                Subject::Name(name) => arguments["name"] = json!(name),
            }
            let mut row = json!({
                "complete_text": false,
                "next_offset": 0,
                "next_call": {"tool": "decompile", "arguments": arguments},
            });
            if let Subject::Address(address) = subject {
                row["address"] = json!(hex(*address));
            }
            return row;
        }
        let options = DecompileOptions {
            offset: 0,
            max_bytes: max_bytes.min(remaining.get()),
            with_evidence: false,
            compact_evidence: false,
            assume_entry,
            tables_first: false,
        };
        match decompile(session, subject, options) {
            Ok(value) => {
                let used = value["pseudocode"].as_str().map_or(0, str::len);
                remaining.set(remaining.get().saturating_sub(used));
                attached(value)
            }
            Err(error) => json!({
                "status": "failed",
                "message": format!("{error:#}").chars().take(512).collect::<String>(),
            }),
        }
    };
    if let Some(subject) = target {
        answer["target_decompilation"] = one(subject, false);
    }
    if !functions.is_empty() {
        let rows: Vec<Value> = functions
            .iter()
            .take(MAX_ATTACHED_DECOMPILATIONS)
            .map(|&address| one(&Subject::Address(address), true))
            .collect();
        answer["decompiled"] = json!(rows);
    }
    answer["decompiled_note"] = json!(
        "Pseudocode is inferred. Each decompilation is cut at decompile_bytes, and all of them \
         together at the answer's byte budget; complete_text false with next_offset says text \
         is left, and next_call is the decompile call that returns it."
    );
    Ok(())
}

/// Function start addresses listed in rows of an answer (`address` keys),
/// first `limit`, without repeats.
pub fn listed_functions(rows: &Value, limit: usize) -> Vec<u64> {
    let mut found = Vec::new();
    for row in rows.as_array().map(Vec::as_slice).unwrap_or_default() {
        let Some(address) = row["address"]
            .as_str()
            .and_then(|text| text.strip_prefix("0x"))
            .and_then(|digits| u64::from_str_radix(digits, 16).ok())
        else {
            continue;
        };
        if found.len() >= limit {
            break;
        }
        if !found.contains(&address) {
            found.push(address);
        }
    }
    found
}

/// The entry point of an ELF image and the address its startup code passes
/// to `__libc_start_main` as `main`, read from the entry point's
/// pseudocode. Inferred: a C runtime that does not call
/// `__libc_start_main` with a constant gives `None`.
fn main_from_entry(session: &Session<'_>) -> Option<(u64, u64)> {
    let Ok(Ok((_, image))) = session.image() else {
        return None;
    };
    if image.info.format != "elf" {
        return None;
    }
    let entry = image.info.entry?;
    let options = DecompileOptions {
        offset: 0,
        max_bytes: 16 * 1024,
        with_evidence: false,
        compact_evidence: false,
        assume_entry: true,
        tables_first: false,
    };
    let decompiled = decompile(session, &Subject::Address(entry), options).ok()?;
    let text = decompiled["pseudocode"].as_str()?;
    let call = "__libc_start_main(";
    let rest = &text[text.find(call)? + call.len()..];
    // The first argument is a constant, possibly followed by a comment the
    // printer adds (`0x5188c0 /* &name */`): read the hexadecimal digits.
    let argument = rest.trim_start().strip_prefix("0x")?;
    let digits = argument
        .find(|c: char| !c.is_ascii_hexdigit())
        .unwrap_or(argument.len());
    if !argument[digits..].trim_start().starts_with([',', ')', '/']) {
        return None;
    }
    let main = u64::from_str_radix(&argument[..digits], 16).ok()?;
    (main != 0 && main != entry).then_some((entry, main))
}

/// Decompile the native image header entry and publish the usual durable pins.
pub fn decompile_image_entry(session: &Session<'_>, options: DecompileOptions) -> Result<Value> {
    let image = match session.image()? {
        Ok((_, image)) => image,
        Err(message) => return Ok(session.unsupported(message)),
    };
    let Some(candidate) = crate::discovery::native_entry_candidate(image)? else {
        return Ok(session.unsupported("No supported file-backed executable header entry."));
    };
    let mut value = decompile_function(
        session,
        &Subject::Address(candidate.address),
        DecompileOptions {
            assume_entry: true,
            ..options
        },
        true,
    )?;
    let mut entry = serde_json::to_value(&candidate)?;
    entry["address"] = json!(hex(candidate.address));
    let window = crate::instruction_window::instructions_at(image, candidate.address, 1)?;
    entry["instruction_status"] = json!(window.status);
    if let Some(instruction) = window.instructions.first() {
        entry["instruction"] = serde_json::to_value(instruction)?;
    } else if let Some(reason) = window.reason {
        entry["instruction_reason"] = json!(reason);
    }
    value["image_entry"] = entry;
    if value["address_match"] == "assumed_entry" {
        value["address_match"] = json!("image_entry");
    }
    Ok(value)
}

/// Decompile a case-sensitive PE export name backed by executable file bytes.
pub fn decompile_pe_export(
    session: &Session<'_>,
    name: &str,
    options: DecompileOptions,
) -> Result<Value> {
    ensure!(
        !name.is_empty()
            && name.len() <= MAX_QUERY_BYTES
            && name.is_ascii()
            && !name.as_bytes().contains(&0),
        "PE export name must contain 1..={MAX_QUERY_BYTES} non-NUL ASCII bytes"
    );
    let image = match session.image()? {
        Ok((_, image)) => image,
        Err(message) => return Ok(session.unsupported(message)),
    };
    if image.info.format != "pe" {
        return Ok(session.unsupported("An exact PE export requires a linked PE image."));
    }
    // The parser applies a fixed scan limit and reports when that limit cuts the table.
    let (base, page) = match image.pe_discovery_exports(usize::MAX) {
        Ok(exports) => exports,
        Err(error) => {
            return Ok(json!({
                "status": "failed",
                "binary_id": session.binary_id,
                "name": name,
                "message": format!("Could not read the PE export table: {error:#}"),
            }));
        }
    };
    if page.status != "complete" || page.next_offset.is_some() {
        return Ok(json!({
            "status": "partial",
            "binary_id": session.binary_id,
            "name": name,
            "error": "pe_export_scan_incomplete",
            "message": page.diagnostic.as_deref().unwrap_or(
                "The bounded PE export scan could not establish a unique executable target."
            ),
        }));
    }

    // The image has already filtered out forwarders and non-executable or
    // unbacked targets and verified that the preferred address fits.
    let mut matches = BTreeMap::new();
    for export in page.records {
        if export
            .name
            .as_ref()
            .is_some_and(|export| export.text == name)
        {
            matches.entry(export.target_rva).or_insert(export);
        }
    }
    let function =
        |address| json!({ "address": hex(address), "name": name, "named_by": ["pe_export"] });
    if matches.len() > 1 {
        let candidates: Vec<_> = matches
            .keys()
            .take(MAX_CANDIDATES_LISTED)
            .map(|rva| function(base + u64::from(*rva)))
            .collect();
        return Ok(json!({
            "status": "ambiguous",
            "binary_id": session.binary_id,
            "name": name,
            "candidates": candidates,
            "total": matches.len(),
            "message": "This PE export name has multiple executable targets. Select an address.",
        }));
    }
    let Some((rva, export)) = matches.into_iter().next() else {
        return Ok(json!({
            "status": "not_found",
            "binary_id": session.binary_id,
            "name": name,
            "message": "No exact PE export with this name maps to executable file bytes.",
        }));
    };
    let address = base + u64::from(rva);
    let mut value = decompile_function(
        session,
        &Subject::Address(address),
        DecompileOptions {
            assume_entry: true,
            ..options
        },
        false,
    )?;
    let mut witness = serde_json::to_value(export)?;
    witness["address"] = json!(hex(address));
    value["pe_export"] = witness;
    value["function"] = function(address);
    if value["address_match"] == "assumed_entry" {
        value["address_match"] = json!("pe_export");
    }
    if let Some(arguments) = value
        .get_mut("next_call")
        .and_then(|next| next.get_mut("arguments"))
        .and_then(Value::as_object_mut)
    {
        arguments.remove("address");
        arguments.remove("assume_entry");
        arguments.insert("export".into(), json!(name));
    }
    Ok(value)
}

/// Decompile the whole function a name or address denotes.
pub fn decompile(
    session: &Session<'_>,
    subject: &Subject,
    options: DecompileOptions,
) -> Result<Value> {
    decompile_function(session, subject, options, false)
}

fn decompile_function(
    session: &Session<'_>,
    subject: &Subject,
    options: DecompileOptions,
    check_saved_entry: bool,
) -> Result<Value> {
    ensure!(
        (1..=MAX_DECOMPILE_BYTES).contains(&options.max_bytes),
        "max_bytes must be between 1 and {MAX_DECOMPILE_BYTES}"
    );
    let mut function_row = Value::Null;
    let address_match;
    let mut index_row = Value::Null;
    let mut body_address = None;
    // An x86-64 PE unwind fragment that holds the address, with its row,
    // when the answer is for the primary function its chained unwind record
    // names (issue #48).
    let mut fragment: Option<(Function, Value)> = None;
    // The ARM32 mode the index inferred for the function it resolved (a
    // direct call's encoding from code of a known mode), as a sweep passes
    // its candidate's mode to the analysis.
    let mut index_arm_mode = None;
    // An image opened to find a declared start, handed to the analysis.
    let mut declared = match (subject, options.assume_entry, options.tables_first) {
        (Subject::Address(address), false, true) => session.table_entry(*address)?,
        _ => None,
    };
    let entry = match (subject, options.assume_entry) {
        (Subject::Address(address), true) => {
            address_match = Some("assumed_entry");
            *address
        }
        (Subject::Address(address), false) if declared.is_some() => {
            address_match = Some("entry");
            *address
        }
        _ => {
            let index = match session.functions(0, 2)? {
                Ok(index) => index,
                Err(response) => {
                    if let (Subject::Address(address), Some(Ok((_, image)))) =
                        (subject, session.opened.get())
                        && image.info.format == "macho"
                        && image.info.architecture == "arm"
                    {
                        let address = lookup::canonical_native_entry(image, *address);
                        if let Some(message) = lookup::armv7_macho_entry_issue(image, address) {
                            return Ok(session.unsupported(&message));
                        }
                        let mut result = decompile(
                            session,
                            &Subject::Address(address),
                            DecompileOptions {
                                assume_entry: true,
                                ..options
                            },
                        )?;
                        if result["address_match"] == "assumed_entry" {
                            result["address_match"] = json!("entry");
                        }
                        return Ok(result);
                    }
                    return Ok(response);
                }
            };
            let resolved = match resolve(session, &index, subject) {
                Resolution::Found(resolved) => resolved,
                Resolution::Response(response) => {
                    if response["status"] == "not_found"
                        && matches!(subject, Subject::Name(name) if name == "main")
                        && let Some((entry, main)) = main_from_entry(session)
                    {
                        let mut value = decompile(session, &Subject::Address(main), options)?;
                        value["main_inference"] = json!({
                            "name": "main",
                            "address": hex(main),
                            "entry": hex(entry),
                            "basis": "first argument of the __libc_start_main call in the entry point's pseudocode",
                            "confidence": "inferred",
                            "note": "No symbol names main. The entry point passes this address to __libc_start_main, which calls it as main.",
                        });
                        return Ok(value);
                    }
                    return Ok(response);
                }
            };
            index_row = index_summary(&index);
            match resolved.function {
                Some(mut function) => {
                    address_match = resolved.address_match;
                    // Inside a fragment that MSVC split from a function
                    // (UNW_FLAG_CHAININFO), the address belongs to the
                    // function whose primary RUNTIME_FUNCTION the chain
                    // names: observed metadata, so the whole function is
                    // decompiled. Its graph must still reach the address
                    // (below); otherwise the fragment is answered as before.
                    if let Subject::Address(address) = subject
                        && *address != function.address
                        && function.has_evidence(function_index::evidence::FRAGMENT)
                        && let Ok((snapshot, image)) = session.image()?
                        && let Some(primary) =
                            quick_refs::pe_chained_primary(snapshot, image, &index, &function)
                    {
                        fragment = Some((function, function_json(&index, &function)));
                        function = primary;
                    }
                    function_row = function_json(&index, &function);
                    index_arm_mode = function.arm_mode();
                    if let Subject::Address(address) = subject
                        && *address != function.address
                    {
                        body_address = Some(*address);
                    }
                    function.address
                }
                None => match (subject, resolved.targets.first()) {
                    (Subject::Name(name), Some((address, kind))) => {
                        return Ok(json!({
                            "status": "not_found",
                            "binary_id": session.binary_id,
                            "name": name,
                            "target": {"address": hex(*address), "kind": kind},
                            "message": "This name is an import slot or a data address, not code \
                                        in this image, so there is nothing to decompile. Use \
                                        callers or xrefs with the same name to find its users.",
                        }));
                    }
                    (_, Some((address, _))) => {
                        // No indexed function holds the address. Decompile
                        // from it as given and say so.
                        address_match = Some("not_in_an_indexed_function");
                        *address
                    }
                    (_, None) => bail!("the subject resolved to no address"),
                },
            }
        }
    };
    if session.out_of_budget() {
        return Ok(session.preparing("decompile", 0.0, 1, 2, json!({ "function": function_row })));
    }
    // Reuse this request's verified image, with its original view and mappings.
    let decompile_at = if check_saved_entry {
        lookup::decompile_entry_at_keeping_in_mode
    } else {
        lookup::decompile_at_keeping_in_mode
    };
    let mut entry = entry;
    let quick = loop {
        let mut declared = declared.take();
        let (outcome, _) = decompile_at(
            session.root,
            session.binary_id,
            entry,
            decomp_store::MAX_DECOMPILATION_PAGE_LINES,
            index_arm_mode,
            move || {
                if let Some(image) = declared.take() {
                    return Ok(Ok(Arc::from(image)));
                }
                Ok(match session.image()? {
                    Ok((_, image)) => Ok(Arc::clone(image)),
                    Err(message) => Err(message.clone()),
                })
            },
        )?;
        let quick = match outcome {
            QuickOutcome::Decompiled(quick) => *quick,
            QuickOutcome::Unsupported { message, .. } => {
                return Ok(session.unsupported(&message));
            }
        };
        if let Some(address) = body_address
            && lookup::body_hit(
                session.root,
                session.binary_id,
                quick.address,
                &quick.graph.artifact_id,
                address,
            )?
            .is_none()
        {
            // The primary function's graph does not reach the address:
            // answer for the fragment that holds it, as without the chain.
            if let Some((held, row)) = fragment.take() {
                entry = held.address;
                function_row = row;
                index_arm_mode = held.arm_mode();
                continue;
            }
            return Ok(json!({
                "status": "partial",
                "binary_id": session.binary_id,
                "address": hex(address),
                "address_match": "unresolved",
                "function": Value::Null,
                "candidate_function": function_row,
                "index": index_row,
                "message": UNRESOLVED_BODY,
                "next": KNOWN_START,
            }));
        }
        break quick;
    };
    let entry = quick.address;
    let artifact = quick.decompilation.artifact.clone();
    let line_count = artifact.line_count;
    ensure!(
        options.offset <= line_count,
        "offset exceeds the function's {line_count} pseudocode lines"
    );
    let mut text = String::new();
    let mut evidence: Vec<Value> = Vec::new();
    let mut at = options.offset;
    let mut bytes = 0_usize;
    let mut page = if options.offset == 0 {
        quick.decompilation
    } else {
        decomp_store::read_decompilation_page(
            session.root,
            session.binary_id,
            entry,
            &artifact.artifact_id,
            options.offset,
            decomp_store::MAX_DECOMPILATION_PAGE_LINES,
        )?
    };
    let mut full = false;
    let with_evidence = options.with_evidence || options.compact_evidence;
    let mut control_evidence = None;
    let mut control_attempted = false;
    // The returned lines, kept for the read-time layers.
    let mut returned = Vec::new();
    // Returned lines that end a path at the function's end (issue #24).
    let mut function_ends = 0_usize;
    'pages: loop {
        for line in std::mem::take(&mut page.lines) {
            if with_evidence && !control_attempted && ControlEvidence::origin(&line).is_some() {
                control_attempted = true;
                control_evidence = ControlEvidence::load(
                    session.root,
                    session.binary_id,
                    entry,
                    &artifact.artifact_id,
                    options
                        .compact_evidence
                        .then_some(artifact.graph_artifact_id.as_str()),
                )?;
            }
            let row = if with_evidence {
                let mut row = if options.compact_evidence {
                    let mut row = json!({ "text": line.text, "source": line.source });
                    if !line.call_sites.is_empty() {
                        row["call_sites"] = serde_json::to_value(&line.call_sites)?;
                    }
                    row
                } else {
                    serde_json::to_value(&line)?
                };
                if let Some(address) = line.source.as_ref().map(|source| source.address) {
                    row["source"]["address"] = json!(hex(address));
                }
                if let Some(evidence) = &control_evidence
                    && let Some((address, size)) = evidence.address(&line)
                {
                    row["control_address"] = json!(hex(address));
                    if let Some(source) = evidence.distinct_span(&line, address, size) {
                        row["control_source"] = serde_json::to_value(source)?;
                        row["control_source"]["address"] = json!(hex(address));
                    }
                }
                if let Some(sites) = row.get_mut("call_sites").and_then(Value::as_array_mut) {
                    for (value, site) in sites.iter_mut().zip(&line.call_sites) {
                        value["address"] = json!(hex(site.source.address));
                    }
                }
                // `source` is the lowest-address instruction the line cites.
                // Say so where the line also names a call or a branch at
                // another address, so the span is not read as that transfer.
                if let Some(source) = &line.source
                    && (!line.call_sites.is_empty() || row.get("control_address").is_some())
                    && line
                        .call_sites
                        .iter()
                        .all(|site| site.source.address != source.address)
                    && row["control_address"] != row["source"]["address"]
                {
                    row["source_is"] = json!(SOURCE_IS_LOWEST);
                }
                if let Some(tokens) = row.get_mut("tokens") {
                    crate::decompile::tokens::encode_wide_token_addresses(tokens);
                }
                Some(row)
            } else {
                None
            };
            let cost = if let Some(row) = row.as_ref() {
                if options.compact_evidence {
                    serde_json::to_vec(row)?.len() + 1
                } else {
                    let mut cost = serde_json::to_vec(&line)?.len() + 1;
                    if let Some(address) = row.get("control_address") {
                        // One comma, key, and colon beyond the saved line's JSON.
                        cost += serde_json::to_vec(address)?.len() + 19;
                    }
                    if row.get("source_is").is_some() {
                        // The quoted value, comma, key, and colon.
                        cost += SOURCE_IS_LOWEST.len() + 15;
                    }
                    cost
                }
            } else {
                line.text.len() + 1
            };
            // Always return at least one line, so paging makes progress.
            if bytes + cost > options.max_bytes && at > options.offset {
                full = true;
                break 'pages;
            }
            bytes += cost;
            if let Some(row) = row {
                evidence.push(row);
            } else {
                text.push_str(&line.text);
                text.push('\n');
            }
            function_ends += usize::from(
                line.text
                    .trim_start()
                    .starts_with(crate::decompile::emit_text::FUNCTION_END_STATEMENT),
            );
            returned.push(line);
            at += 1;
        }
        let Some(next) = page.next_offset else { break };
        page = decomp_store::read_decompilation_page(
            session.root,
            session.binary_id,
            entry,
            &artifact.artifact_id,
            next,
            decomp_store::MAX_DECOMPILATION_PAGE_LINES,
        )?;
    }
    let next_offset = (full || at < line_count).then_some(at);
    *session.returned.borrow_mut() = Some(Arc::new(ReturnedLines {
        entry,
        artifact_id: artifact.artifact_id.clone(),
        offset: options.offset,
        lines: returned,
    }));
    // Request/text completion is distinct from completeness of the inferred
    // graph, lifted effects, and SSA. Keep the existing status contract and
    // expose the latter as a separate, conservative status.
    let analysis_status = combined_analysis_status(
        artifact.status,
        artifact.ir_status,
        artifact.ssa_status,
        &quick.graph.status,
    );
    let mut result = json!({
        "status": artifact.status,
        "analysis_status": analysis_status,
        "binary_id": session.binary_id,
        "address": hex(entry),
        "function": function_row,
        "decompilation": {
            "artifact_id": artifact.artifact_id,
            "graph_artifact_id": artifact.graph_artifact_id,
            "status": artifact.status,
            "ir_status": artifact.ir_status,
            "ssa_status": artifact.ssa_status,
            "boundary_confidence": artifact.boundary_confidence,
            "coverage": artifact.coverage,
            "line_count": line_count,
            "unknown_count": artifact.unknown_count,
            "cached": quick.decompilation_cached,
        },
        "graph": {
            "artifact_id": quick.graph.artifact_id,
            "status": quick.graph.status,
            "instruction_count": quick.graph.instruction_count,
            "block_count": quick.graph.block_count,
            "cached": quick.graph.cached,
        },
        "offset": options.offset,
        "lines_returned": at - options.offset,
        "next_offset": next_offset,
        "complete_text": next_offset.is_none() && options.offset == 0,
    });
    if let Some(confidence) = &artifact.confidence {
        result["decompilation"]["confidence"] = json!(confidence);
        if confidence.abi_assumed_calls > 0 || confidence.heuristic_arity_calls > 0 {
            result["decompilation"]["note"] = json!(
                "This status describes pseudocode coverage. Some calls use an inferred calling convention or argument count."
            );
        }
    }
    // Paths that end at the function's end without proof that the call
    // there does not return (issue #24): the reply names the reason the
    // function is partial, beside the statement the text carries.
    if function_ends > 0 {
        result["decompilation"]["function_end"] = json!({
            "paths": function_ends,
            "note": "A path ends at a call whose fallthrough is another function's by the image's own tables (a symbol or unwind row starts there, the declared range ends with the call, or no executable byte follows). Nothing proves that the callee does not return: the call does not return there, or control continues outside this function. The function is partial for it.",
        });
    }
    // The return-types layer dropped the function's result because every
    // caller in the image overwrites it: the reply says so, rather than
    // returning pseudocode whose missing result nothing explains.
    if let Some(returns) = artifact
        .library_types
        .as_ref()
        .and_then(|types| types.returns.as_ref())
        && returns.source == "callers"
    {
        result["decompilation"]["returns"] = json!({
            "type": returns.ty,
            "source": returns.source,
            "dropped": true,
            "via": returns.via,
            "note": "The function's returned value is not shown: every call in the image overwrites the result registers before reading them, and nothing in the image takes the function's address.",
        });
    }
    if artifact.coverage.rendered_opaque > 0
        && let Some((listed, total)) = unmodeled_instructions(
            session,
            entry,
            &artifact.artifact_id,
            &quick.graph.artifact_id,
        )
    {
        // Which instructions stand behind the `__opaque` lines, and how
        // many there are: the count is the complete number even when the
        // list shows every one of them.
        result["decompilation"]["unmodeled_instructions"] = json!(listed);
        result["decompilation"]["unmodeled_instruction_count"] = json!(total);
    }
    if let Some(offset) = next_offset {
        // The exact call that returns the next lines.
        let mut arguments = json!({
            "binary_id": session.binary_id,
            "address": hex(entry),
            "offset": offset,
        });
        if options.compact_evidence {
            arguments["compact_evidence"] = json!(true);
        } else if with_evidence {
            arguments["with_evidence"] = json!(true);
        }
        if address_match == Some("assumed_entry") {
            arguments["assume_entry"] = json!(true);
        }
        result["next_call"] = json!({"tool": "decompile", "arguments": arguments});
    }
    if let Some(matched) = address_match {
        result["address_match"] = json!(matched);
    }
    if let Some((held, _)) = &fragment {
        result["unwind_fragment"] = json!({
            "address": hex(held.address),
            "basis": "pe_chained_unwind",
            "note": "The address lies in an x64 unwind fragment (UNW_FLAG_CHAININFO) whose chained unwind record names this function's primary entry, so the whole function is decompiled. Pass the fragment's own address to decompile the fragment alone.",
        });
    }
    if !index_row.is_null() {
        result["index"] = index_row;
    }
    if with_evidence {
        result["lines"] = json!(evidence);
    } else {
        result["pseudocode"] = json!(text);
    }
    result["next"] = json!(match next_offset {
        Some(_) =>
            "The function is longer than this call's byte budget. Repeat the call with offset \
             set to next_offset, or raise max_bytes.",
        None =>
            "This is the whole function. Pseudocode, the function boundary, and the graph are \
             inferred. Check analysis_status, decompilation.ir_status and graph.status; \
             read_decompilation_diagnostics lists \
             unresolved effects of a partial result. Use callers, callees, or xrefs with the \
             same address to move through the call graph.",
    });
    Ok(result)
}

/// The worst completeness state across the inferred native pipeline. A
/// completed request may still contain partial, unsupported, or failed work.
fn combined_analysis_status(
    decompilation: crate::decompile::DecompilationStatus,
    ir: crate::analysis::AnalysisStatus,
    ssa: crate::ssa::SsaStatus,
    graph: &Value,
) -> &'static str {
    use crate::decompile::DecompilationStatus;
    use crate::ssa::SsaStatus;

    let graph = graph.as_str();
    if decompilation == DecompilationStatus::Failed
        || ssa == SsaStatus::Failed
        || graph == Some("failed")
    {
        "failed"
    } else if decompilation == DecompilationStatus::Unsupported
        || ssa == SsaStatus::Unsupported
        || graph == Some("unsupported")
    {
        "unsupported"
    } else if decompilation == DecompilationStatus::Partial
        || ir == crate::analysis::AnalysisStatus::Partial
        || ssa == SsaStatus::Partial
        || graph != Some("complete")
    {
        "partial"
    } else {
        "complete"
    }
}

/// Most unmodeled instructions a decompilation answer names.
const MAX_UNMODELED_LISTED: usize = 4;

/// The instructions of a saved decompilation whose semantics the lifter
/// does not model (each prints as an `__opaque` line and leaves its results
/// unknown): the first [`MAX_UNMODELED_LISTED`] in address order with their
/// disassembly, and how many there are. The addresses are the saved
/// diagnostics'; the text is the saved graph's. `None` when either cannot
/// be read or names no instruction.
fn unmodeled_instructions(
    session: &Session<'_>,
    entry: u64,
    artifact_id: &str,
    graph_artifact_id: &str,
) -> Option<(Vec<Value>, usize)> {
    let unknowns = decomp_store::read_decompilation_diagnostics(
        session.root,
        session.binary_id,
        entry,
        artifact_id,
    )
    .ok()?;
    let mut addresses: Vec<u64> = unknowns
        .iter()
        .filter(|unknown| unknown.reason.starts_with("instruction is not modeled"))
        .filter_map(|unknown| unknown.address)
        .collect();
    addresses.sort_unstable();
    addresses.dedup();
    if addresses.is_empty() {
        return None;
    }
    let (graph, _) = store::load_function_graph(
        session.root,
        session.binary_id,
        entry,
        Some(graph_artifact_id),
        65_536,
        4_096,
    )
    .ok()?;
    let listed = addresses
        .iter()
        .take(MAX_UNMODELED_LISTED)
        .map(|&address| {
            let text = graph
                .blocks
                .iter()
                .flat_map(|block| block.instructions.iter())
                .find(|record| record.address == address)
                .map(|record| record.text.as_str());
            json!({"address": hex(address), "text": text})
        })
        .collect();
    Some((listed, addresses.len()))
}

/// How much of an answer a one-call tool returns.
///
/// `Brief` (the default) keeps the answer, its status, which of its
/// sources are partial, what in it is inferred, and the binary ID of a call
/// made by path. Every key it keeps has the meaning and the value it has in
/// `Full`: a brief answer is the full answer with keys left out, plus
/// `detail`, `partial` and `inferred`. `Full` adds the provenance: the
/// index summaries and IDs, artifact pins, coverage, extents, evidence,
/// per-site lists, and the explanatory notes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Detail {
    #[default]
    Brief,
    Full,
}

impl Detail {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Brief => "brief",
            Self::Full => "full",
        }
    }
}

impl std::str::FromStr for Detail {
    type Err = anyhow::Error;

    fn from_str(text: &str) -> Result<Self> {
        match text {
            "brief" => Ok(Self::Brief),
            "full" => Ok(Self::Full),
            _ => bail!("detail must be brief or full"),
        }
    }
}

/// The one-call tools whose answers have a brief form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tool {
    FindFunction,
    FunctionAt,
    Decompile,
    Xrefs,
    Callers,
    Callees,
    FindString,
}

/// The answer in the requested detail. `by_path` says the caller named the
/// binary by a file path, so the answer keeps the `binary_id` to use next;
/// a caller that passed the ID already has it.
pub fn shaped(tool: Tool, detail: Detail, answer: Value, by_path: bool) -> Value {
    match detail {
        Detail::Full => answer,
        Detail::Brief => brief::answer(tool, answer, by_path),
    }
}

/// The brief form of each tool's answer. See [`Detail`].
mod brief {
    use serde_json::{Map, Value, json};

    use super::Tool;

    /// Copy `keys` of `from` that are present and not null.
    fn pick(from: &Value, keys: &[&str]) -> Map<String, Value> {
        let mut out = Map::new();
        for key in keys {
            if let Some(value) = from.get(*key)
                && !value.is_null()
            {
                out.insert((*key).to_owned(), value.clone());
            }
        }
        out
    }

    fn is_true(value: &Value, key: &str) -> bool {
        value.get(key) == Some(&Value::Bool(true))
    }

    /// A function, import, or name row: what it is and where, and the
    /// basis of the start (`confidence`) and of an inferred name.
    fn name_row(row: &Value) -> Value {
        let mut out = pick(
            row,
            &[
                "address",
                "name",
                "demangled",
                "library",
                "import_thunk",
                "delay_load",
                "delay_load_slot",
                "delay_load_status",
                "jumps_through_delay_load_slot",
                "confidence",
                "named_by",
                "name_inferred_from",
                "name_confidence",
                // An entry-point role name's basis (entry_role rows only).
                "basis",
            ],
        );
        if let Some(kind) = row.get("kind")
            && kind != "function"
        {
            out.insert("kind".into(), kind.clone());
        }
        Value::Object(out)
    }

    /// A `find_function` row (or a `function_at` data symbol): a name row
    /// that always states its `kind`, its `section`, whether `decompile`
    /// accepts it, and for data what it holds.
    fn match_row(row: &Value) -> Value {
        let mut out = match name_row(row) {
            Value::Object(map) => map,
            _ => Map::new(),
        };
        out.extend(pick(
            row,
            &["kind", "section", "decompilable", "decompilable_reason"],
        ));
        if row["kind"] == "data" {
            out.extend(pick(
                row,
                &["size", "extent", "offset_in_symbol", "pointee"],
            ));
        }
        Value::Object(out)
    }

    /// A function row with its extent: `extent` says whether the end is
    /// declared by a table or inferred from the next start.
    fn function_row(row: &Value) -> Value {
        if !row.is_object() {
            return row.clone();
        }
        let mut out = pick(
            row,
            &[
                "address",
                "name",
                "demangled",
                "library",
                "import_thunk",
                "delay_load",
                "delay_load_slot",
                "delay_load_status",
                "jumps_through_delay_load_slot",
                "end",
                "extent",
                "confidence",
                "names",
                "named_by",
                "name_inferred_from",
                "name_confidence",
            ],
        );
        if let Some(parent) = row.get("fragment_of") {
            out.insert("fragment_of".into(), parent.clone());
        }
        if let Some(boundary) = row.get("extent_boundary") {
            out.insert(
                "extent_boundary".into(),
                Value::Object(pick(boundary, &["basis", "end_exclusive"])),
            );
        }
        Value::Object(out)
    }

    /// The subject of a reference or call-graph answer: the function it
    /// resolved to, and how, when that is not simply its entry.
    fn subject(full: &Value) -> Value {
        let mut out = pick(full, &["observed", "note", "fragment_of"]);
        let function = &full["function"];
        if function.is_object() {
            out.insert(
                "function".into(),
                Value::Object(pick(
                    function,
                    &[
                        "address",
                        "name",
                        "demangled",
                        "import_thunk",
                        "delay_load",
                        "delay_load_slot",
                        "delay_load_status",
                        "jumps_through_delay_load_slot",
                        "name_inferred_from",
                    ],
                )),
            );
        }
        let targets = full["targets"].as_array().map(Vec::len).unwrap_or(0);
        if targets > 1 || !function.is_object() {
            if let Some(targets) = full.get("targets") {
                out.insert("targets".into(), targets.clone());
            }
        }
        if let Some(matched) = full.get("address_match")
            && matched != "entry"
        {
            out.insert("address_match".into(), matched.clone());
        }
        if let Some(label) = full.get("name")
            && function.get("name") != Some(label)
        {
            out.insert("name".into(), label.clone());
        }
        Value::Object(out)
    }

    /// Which sources of a partial answer are partial. A decompilation's
    /// status is its own, whatever the function index's.
    fn partial_sources(tool: Tool, full: &Value) -> Vec<&'static str> {
        let mut sources = Vec::new();
        if full["status"] != "partial" {
            return sources;
        }
        if full["address_match"] == "unresolved"
            || full["match"] == "unresolved"
            || full["subject"]["address_match"] == "unresolved"
        {
            sources.push("function_ownership");
        }
        if tool == Tool::Decompile {
            if full["error"] == "pe_export_scan_incomplete" {
                sources.push("pe_exports");
            } else if sources.is_empty() {
                sources.push("decompilation");
            }
            return sources;
        }
        if full["index"]["status"] == "partial" {
            sources.push("function_index");
        }
        if full["reference_index"]["status"] == "partial" {
            sources.push("reference_index");
        }
        if sources.is_empty() {
            sources.push(if tool == Tool::FindString {
                "string_index"
            } else {
                "function_index"
            });
        }
        sources
    }

    fn decompiled(full: &Value) -> Value {
        let mut out = pick(
            full,
            &[
                "status",
                "analysis_status",
                "address",
                "message",
                "preparing",
                "retry",
                "main_inference",
                "image_entry",
                "pe_export",
                "complete_text",
                "next_offset",
                "next_call",
                "pseudocode",
                "lines",
                "instruction_evidence",
                "fragment_of",
                "via_fragment",
                "unwind_fragment",
                "at_uses",
            ],
        );
        // The name asked for or found, and whether a table of the file
        // gives it (`named_by`) or it is inferred (`name_inferred_from`).
        if full["function"]["name"].is_string() {
            let mut function = pick(
                &full["function"],
                &[
                    "name",
                    "demangled",
                    "import_thunk",
                    "named_by",
                    "name_inferred_from",
                    "name_confidence",
                ],
            );
            if full.get("pe_export").is_some() {
                function.extend(pick(&full["function"], &["address"]));
            }
            out.insert("function".into(), Value::Object(function));
        }
        if full["error"] == "pe_export_scan_incomplete" {
            out.extend(pick(full, &["error", "name"]));
        }
        if let Some(matched) = full.get("address_match")
            && matched != "entry"
        {
            out.insert("address_match".into(), matched.clone());
        }
        if full["address_match"] == "unresolved" {
            out.extend(pick(full, &["next"]));
        }
        if let Some(offset) = full.get("offset")
            && offset != 0
        {
            out.insert("offset".into(), offset.clone());
        }
        if full["decompilation"].is_object() {
            out.insert(
                "decompilation".into(),
                Value::Object(pick(
                    &full["decompilation"],
                    &[
                        "artifact_id",
                        "graph_artifact_id",
                        "status",
                        "line_count",
                        "ir_status",
                        "confidence",
                        "note",
                        "returns",
                        "function_end",
                        "unmodeled_instructions",
                        "unmodeled_instruction_count",
                    ],
                )),
            );
        }
        if let Some(status) = full["graph"].get("status") {
            out.insert("graph".into(), json!({ "status": status }));
        }
        Value::Object(out)
    }

    fn rows(full: &Value, key: &str, row: impl Fn(&Value) -> Value) -> Value {
        Value::Array(
            full[key]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or_default()
                .iter()
                .map(row)
                .collect(),
        )
    }

    /// The data references of a string row or an `xrefs` answer: each
    /// word's address and section, and the record fields that point
    /// somewhere or hold a small integer.
    fn data_references(full: &Value, out: &mut serde_json::Map<String, Value>) {
        let Some(listed) = full["data_references"].as_array() else {
            if let Some(state) = full.get("data_references_state")
                && state != "none"
            {
                out.insert("data_references_state".into(), state.clone());
            }
            return;
        };
        if listed.is_empty() {
            if full["data_references_state"] != "none" {
                out.extend(pick(full, &["data_references_state"]));
            }
            return;
        }
        out.extend(pick(
            full,
            &["data_references_state", "data_references_total"],
        ));
        if is_true(full, "data_references_truncated") {
            out.insert("data_references_truncated".into(), json!(true));
        }
        out.insert(
            "data_references".into(),
            Value::Array(
                listed
                    .iter()
                    .map(|row| {
                        let mut brief = pick(row, &["address", "section", "evidence"]);
                        brief.insert(
                            "record_fields".into(),
                            rows(row, "record_fields", |field| {
                                let mut kept = pick(
                                    field,
                                    &[
                                        "offset",
                                        "kind",
                                        "value",
                                        "function",
                                        "function_match",
                                        "import",
                                        "text",
                                        "text_truncated",
                                    ],
                                );
                                if field["kind"] == "data_pointer" {
                                    kept.extend(pick(field, &["section"]));
                                }
                                Value::Object(kept)
                            }),
                        );
                        Value::Object(brief)
                    })
                    .collect(),
            ),
        );
    }

    fn string_row(row: &Value) -> Value {
        let mut out = pick(
            row,
            &[
                "text",
                "address",
                "references_total",
                "functions_by_basis",
                "evidence",
                "extent",
                "inside_longer_run",
                "other_references",
            ],
        );
        if let Some(slots) = row["pointer_slots"].as_array() {
            const MAX_BRIEF_POINTER_SLOTS: usize = 4;
            let shown = slots
                .iter()
                .take(MAX_BRIEF_POINTER_SLOTS)
                .map(|slot| Value::Object(pick(slot, &["slot", "level", "references_total"])))
                .collect();
            out.insert("pointer_slots".into(), Value::Array(shown));
            if slots.len() > MAX_BRIEF_POINTER_SLOTS {
                out.insert("pointer_slots_total".into(), json!(slots.len()));
            }
        }
        for flag in ["text_truncated", "references_truncated"] {
            if is_true(row, flag) {
                out.insert(flag.into(), Value::Bool(true));
            }
        }
        data_references(row, &mut out);
        if let Some(encoding) = row.get("encoding")
            && encoding != "ascii"
        {
            out.insert("encoding".into(), encoding.clone());
        }
        if row["references_state"] == "unmapped" {
            out.insert("references_state".into(), json!("unmapped"));
        }
        let single_reference = row["references_state"] == "found"
            && row["references_total"] == 1
            && !is_true(row, "references_truncated");
        out.insert(
            "functions".into(),
            rows(row, "functions", |function| {
                let mut brief = pick(
                    function,
                    &[
                        "address",
                        "name",
                        "import_thunk",
                        "name_inferred_from",
                        "end",
                        "extent",
                        "confidence",
                        "fragment_of",
                        "via_fragment",
                        "via",
                        "pointer_chain",
                        "pointer_chains_truncated",
                    ],
                );
                if single_reference
                    && function.get("via").is_none()
                    && function.get("via_fragment").is_none()
                    && function.get("pointer_chain").is_none()
                    && let Some(sites) = function.get("sites")
                    && matches!(sites.as_array().map(Vec::as_slice), Some([site]) if site.is_string())
                {
                    brief.insert("sites".into(), sites.clone());
                }
                if let Some(callers) = function["direct_callers"].as_array() {
                    brief.insert(
                        "direct_callers".into(),
                        Value::Array(
                            callers
                                .iter()
                                .map(|caller| {
                                    Value::Object(pick(
                                        caller,
                                        &["address", "name", "call_sites", "via", "inferred"],
                                    ))
                                })
                                .collect(),
                        ),
                    );
                    if is_true(function, "direct_callers_truncated") {
                        brief.insert("direct_callers_truncated".into(), json!(true));
                    }
                }
                if let Some(shared) = function.get("shared_direct_callees") {
                    let mut preview = pick(
                        shared,
                        &[
                            "status",
                            "total_found",
                            "callers_scanned",
                            "references_scanned",
                            "index_complete",
                        ],
                    );
                    preview.insert(
                        "rows".into(),
                        rows(shared, "rows", |target| {
                            let mut target_row = pick(
                                target,
                                &[
                                    "address",
                                    "name",
                                    "name_inferred_from",
                                    "shared_by",
                                    "inferred",
                                ],
                            );
                            target_row.insert(
                                "callers".into(),
                                rows(target, "callers", |caller| {
                                    Value::Object(pick(caller, &["address", "call_sites", "via"]))
                                }),
                            );
                            Value::Object(target_row)
                        }),
                    );
                    brief.insert("shared_direct_callees".into(), Value::Object(preview));
                }
                if let Some(selector) = function.get("selector")
                    && selector["status"] == "detected"
                {
                    let mut compact = pick(
                        selector,
                        &[
                            "values",
                            "basis",
                            "sites",
                            "values_total",
                            "values_truncated",
                        ],
                    );
                    compact.insert(
                        "table_entries".into(),
                        rows(selector, "table_entries", |entry| {
                            Value::Object(pick(entry, &["value", "entry_address"]))
                        }),
                    );
                    brief.insert("selector".into(), Value::Object(compact));
                }
                if let Some(stores) = function.get("selector_stores") {
                    const MAX_BRIEF_STORE_FUNCTIONS: usize = 4;
                    let mut compact = pick(
                        stores,
                        &[
                            "status",
                            "partial_reasons",
                            "total_found",
                            "functions_found",
                            "functions_visited",
                            "skipped_total",
                        ],
                    );
                    let shown = stores["rows"]
                        .as_array()
                        .map(Vec::as_slice)
                        .unwrap_or_default()
                        .iter()
                        .take(MAX_BRIEF_STORE_FUNCTIONS)
                        .map(|target| {
                            let mut target_row = pick(
                                target,
                                &[
                                    "address",
                                    "name",
                                    "name_inferred_from",
                                    "stores_total",
                                    "other_switch_values_at_field",
                                ],
                            );
                            target_row.insert(
                                "stores".into(),
                                rows(target, "stores", |store| {
                                    Value::Object(pick(store, &["address", "bytes", "text"]))
                                }),
                            );
                            target_row.insert(
                                "linkage".into(),
                                Value::Object(pick(
                                    &target["linkage"],
                                    &["inferred", "depth", "reached_from", "path"],
                                )),
                            );
                            Value::Object(target_row)
                        })
                        .collect();
                    compact.insert("rows".into(), Value::Array(shown));
                    brief.insert("selector_stores".into(), Value::Object(compact));
                }
                Value::Object(brief)
            }),
        );
        Value::Object(out)
    }

    fn graph_row(row: &Value) -> Value {
        let mut out = pick(
            row,
            &[
                "address",
                "slot_address",
                "name",
                "demangled",
                "library",
                "import",
                "import_thunk",
                "delay_load",
                "delay_load_slot",
                "delay_load_status",
                "jumps_through_delay_load_slot",
                "name_inferred_from",
                "via",
                "via_counts",
                "plt_stub",
                "plt_stub_of",
                "call_sites",
                "call_sites_truncated",
                "call_sites_listed",
                "fragment_of",
                "note",
            ],
        );
        let listed = row["call_sites"].as_array().map(Vec::len).unwrap_or(0) as u64;
        if let Some(count) = row["call_site_count"].as_u64()
            && count > listed
        {
            out.insert("call_site_count".into(), json!(count));
        }
        Value::Object(out)
    }

    pub(super) fn answer(tool: Tool, mut full: Value, by_path: bool) -> Value {
        let status = full["status"].as_str().unwrap_or_default().to_owned();
        if !matches!(status.as_str(), "complete" | "partial") {
            // not_found, ambiguous, preparing, unsupported, failed: the
            // full answer without the index summary and input record.
            if let Value::Object(map) = &mut full {
                map.remove("index");
                map.remove("input");
                for key in ["similar", "candidates"] {
                    if let Some(Value::Array(rows)) = map.get_mut(key) {
                        for row in rows.iter_mut() {
                            *row = name_row(row);
                        }
                    }
                }
                map.insert("detail".into(), json!("brief"));
            }
            return full;
        }
        let mut out = Map::new();
        out.insert("status".into(), json!(status));
        out.insert("detail".into(), json!("brief"));
        if (by_path || tool == Tool::Decompile || full.get("image_selection").is_some())
            && let Some(id) = full.get("binary_id")
        {
            out.insert("binary_id".into(), id.clone());
        }
        let partial = partial_sources(tool, &full);
        if !partial.is_empty() {
            out.insert("partial".into(), json!(partial));
            // Why each partial index is partial: bounded by a setting, or
            // incomplete with the bytes and the reason.
            let mut reasons = Map::new();
            for (source, key) in [
                ("function_index", "index"),
                ("reference_index", "reference_index"),
            ] {
                if partial.contains(&source)
                    && let Some(completeness) = full[key].get("completeness")
                    && completeness["state"] != "complete"
                {
                    reasons.insert(source.into(), completeness.clone());
                }
            }
            if partial.contains(&"decompilation")
                && let Some(ends) = full["decompilation"].get("function_end")
            {
                reasons.insert(
                    "decompilation".into(),
                    json!({
                        "state": "incomplete",
                        "reasons": [{
                            "reason": "function_end",
                            "paths": ends["paths"],
                            "why": ends["note"],
                        }],
                    }),
                );
            }
            if !reasons.is_empty() {
                out.insert("partial_reasons".into(), Value::Object(reasons));
            }
        }
        let paging = |out: &mut Map<String, Value>| {
            out.extend(pick(&full, &["total", "next_offset"]));
            if let Some(offset) = full.get("offset")
                && offset != 0
            {
                out.insert("offset".into(), offset.clone());
            }
            // An empty answer keeps its note: it says what an empty list
            // does and does not prove.
            if full["total"] == 0
                && let Some(note) = full.get("note")
            {
                out.insert("note".into(), note.clone());
            }
        };
        match tool {
            Tool::FindFunction => {
                paging(&mut out);
                out.extend(pick(&full, &["match"]));
                // A fallback or a role name is never silent: its note stays.
                if matches!(
                    full["match"].as_str(),
                    Some("substring_fallback" | "entry_role")
                ) {
                    out.extend(pick(&full, &["note"]));
                }
                out.insert("matches".into(), rows(&full, "matches", match_row));
                out.extend(pick(&full, &["next"]));
                out.insert(
                    "inferred".into(),
                    json!(["decompilable", "pointee.kind", "pointee.to"]),
                );
            }
            Tool::FunctionAt => {
                out.extend(pick(&full, &["match", "offset_in_function"]));
                for key in ["function", "preceding_function"] {
                    if let Some(row) = full.get(key) {
                        out.insert(key.into(), function_row(row));
                    }
                }
                if full["match"] == "gap" || full["match"] == "none" {
                    out.extend(pick(&full, &["note"]));
                }
                if let Some(symbol) = full.get("data_symbol") {
                    out.insert("data_symbol".into(), match_row(symbol));
                    out.extend(pick(&full, &["next"]));
                }
                if full["match"] == "unresolved" {
                    out.extend(pick(&full, &["address", "message", "next"]));
                }
            }
            Tool::Decompile => {
                out.extend(match decompiled(&full) {
                    Value::Object(map) => map,
                    _ => Map::new(),
                });
                out.insert("status".into(), json!(status));
                if full.get("pseudocode").is_some() || full.get("lines").is_some() {
                    out.insert("inferred".into(), json!(["pseudocode"]));
                }
            }
            Tool::Xrefs => {
                paging(&mut out);
                out.extend(pick(&full, &["by_kind", "plt"]));
                let subject = subject(&full["subject"]);
                let keep_target = subject.get("targets").is_some();
                out.insert("subject".into(), subject);
                out.insert(
                    "references".into(),
                    rows(&full, "references", |row| {
                        let mut keys = vec![
                            "source",
                            "kind",
                            "function",
                            "function_ownership",
                            "through_plt",
                        ];
                        if keep_target {
                            keys.push("target");
                        }
                        Value::Object(pick(row, &keys))
                    }),
                );
                data_references(&full, &mut out);
                if out.contains_key("data_references") {
                    out.extend(pick(&full, &["next"]));
                    out.insert(
                        "inferred".into(),
                        json!(["references", "data_references.record_fields"]),
                    );
                } else {
                    out.insert("inferred".into(), json!(["references"]));
                }
            }
            Tool::Callers | Tool::Callees => {
                let key = if tool == Tool::Callers {
                    "callers"
                } else {
                    "callees"
                };
                paging(&mut out);
                out.insert("subject".into(), subject(&full["subject"]));
                if full["subject"]["address_match"] == "unresolved" {
                    out.extend(pick(&full, &["message", "next"]));
                }
                out.insert(key.into(), rows(&full, key, graph_row));
                out.extend(pick(&full, &["plt"]));
                if out[key].as_array().is_some_and(|rows| {
                    rows.iter()
                        .any(|row| row.get("call_sites_truncated").is_some())
                }) && let Some(note) = full.get("note")
                {
                    // The brief answer keeps the full answer's note (and so
                    // its value) rather than synthesizing another: a brief
                    // answer is the full answer with keys left out.
                    out.insert("note".into(), note.clone());
                }
                out.insert("inferred".into(), json!([key]));
            }
            Tool::FindString => {
                paging(&mut out);
                out.extend(pick(&full, &["string_scope", "use_excerpts"]));
                out.insert("strings".into(), rows(&full, "strings", string_row));
                let any_function = |test: &dyn Fn(&Value) -> bool| {
                    out.get("strings")
                        .and_then(Value::as_array)
                        .is_some_and(|strings| {
                            strings.iter().any(|string| {
                                string["functions"]
                                    .as_array()
                                    .is_some_and(|functions| functions.iter().any(test))
                            })
                        })
                };
                let data_listed =
                    out.get("strings")
                        .and_then(Value::as_array)
                        .is_some_and(|strings| {
                            strings
                                .iter()
                                .any(|string| string.get("data_references").is_some())
                        });
                if data_listed {
                    out.insert("next".into(), json!(super::DATA_REFERENCES_NEXT));
                } else if any_function(&super::has_selector_stores) {
                    out.insert("next".into(), json!(super::SELECTOR_STORES_BRIEF_NEXT));
                } else if any_function(&|function| function.get("direct_callers").is_some()) {
                    out.insert(
                        "next".into(),
                        json!("Inspect functions[].shared_direct_callees and direct_callers. The caller-to-condition path may require several hops; a broad observed-value search is a fallback. These links are inferred and omit indirect calls."),
                    );
                }
                if let Some(candidates) = full.get_mut("substring_candidates").map(Value::take) {
                    let extra = pick(&candidates, &["match", "next", "message"]);
                    let mut candidates = answer(tool, candidates, false);
                    if let Value::Object(fields) = &mut candidates {
                        fields.extend(extra);
                    }
                    out.insert("substring_candidates".into(), candidates);
                }
                if data_listed {
                    out.insert(
                        "inferred".into(),
                        json!(["strings.functions", "strings.data_references.record_fields"]),
                    );
                } else {
                    out.insert("inferred".into(), json!(["strings.functions"]));
                }
                out.extend(pick(&full, &["string_scan"]));
            }
        }
        // Decompilations attached to a listing.
        if let Some(target) = full.get("target_decompilation") {
            out.insert("target_decompilation".into(), decompiled(target));
        }
        if full.get("decompiled").is_some() {
            out.insert("decompiled".into(), rows(&full, "decompiled", decompiled));
            if let Some(Value::Array(inferred)) = out.get_mut("inferred") {
                inferred.push(json!("decompiled"));
            }
        }
        for key in ["image_selection", "kernelcache", "dyld_image"] {
            out.extend(pick(&full, &[key]));
        }
        Value::Object(out)
    }
}

/// Data-flow questions: value origin, value uses, caller arguments.
pub mod dataflow;

/// Objective-C message sends as `callers` / `xrefs` edges of a method IMP.
mod objc_callers;

/// The emulator tools: run a function, or run until an address.
pub mod emulate;

/// The live-debugger tools: a GDB remote protocol connection per binary.
pub mod debugger;

/// Excerpts of saved pseudocode around listed uses.
pub mod excerpt;

/// Data symbols: section, decompilability, and the simple pointee, for
/// `find_function`, `function_at` and `resolve_data`.
mod data_symbols;
pub use data_symbols::resolve_data;

/// The base fixtures with a caller, a callee and a string reference.
#[cfg(test)]
#[path = "../tests/common/onecall_fixtures.rs"]
mod navigation_fixtures;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strings::{fixtures, import_fixture};

    #[cfg(unix)]
    #[test]
    fn admitted_import_keeps_original_bytes_when_root_path_is_rebound() -> Result<()> {
        let scratch = fixtures::Scratch::new("onecall-anchored-root-rebind");
        let root = scratch.0.join("imports");
        let moved = scratch.0.join("moved");
        let store = scratch.0.join("store");
        std::fs::create_dir(&root)?;
        let original = root.join("sample.bin");
        std::fs::write(&original, b"original admitted bytes")?;
        let root = root.canonicalize()?;
        let anchor = store::ImportRootAnchor::new(&root)?;
        let admitted = anchor.open_file(&original)?;

        std::fs::rename(&root, &moved)?;
        std::fs::create_dir(&root)?;
        std::fs::write(&original, b"replacement root bytes")?;
        ensure!(anchor.open_file(&original).is_err());
        let result = import_admitted_file(&store, &original, admitted, 1024)?;
        ensure!(
            std::fs::read(store::open_snapshot(&store, &result.binary_id)?)?
                == b"original admitted bytes"
        );
        Ok(())
    }

    fn opener<'a>(
        root: &'a Path,
        binary_id: &'a str,
    ) -> impl Fn() -> Result<(PathBuf, OpenedImage)> + 'a {
        move || {
            let snapshot = store::open_snapshot(root, binary_id)?;
            let image = lookup::open_image(&snapshot, |path| {
                crate::native_view::ImageSource::resolve_in_store(root, path)
            })?;
            Ok((snapshot, image))
        }
    }

    #[test]
    fn coverage_and_next_start_evidence_survive_a_reopen_without_reading_the_image() {
        use crate::discovery::{
            CandidateConfidence, CandidateEvidence, Discovery, FunctionCandidate,
        };
        let scratch = fixtures::Scratch::new("onecall-function-coverage");
        let root = &scratch.0;
        let binary_id = import_fixture(root, &fixtures::elf64_code(&[0x90; 0x80]));
        let snapshot = store::open_snapshot(root, &binary_id).unwrap();
        let image = Image::open(&snapshot).unwrap();
        let candidate = |address, declared_size| FunctionCandidate {
            address,
            arm_mode: None,
            code_architecture: None,
            name: None,
            confidence: CandidateConfidence::SymbolTable,
            evidence: vec![CandidateEvidence::ElfSymbol {
                declared_size,
                dynamic: false,
            }],
            extent: None,
        };
        let discovery = Discovery {
            status: DiscoveryStatus::Partial,
            scope: None,
            limits: function_index::DISCOVERY_LIMITS,
            candidates: vec![
                candidate(0x1000, None),
                candidate(0x1020, Some(8)),
                candidate(0x1060, None),
            ],
            inferred_macho_data: Vec::new(),
            unexplored_ranges: vec![crate::discovery::ExecutableRange {
                start: 0x1000,
                end: 0x1080,
            }],
            decoded_instructions: 0,
            decoded_bytes: 0,
            scanned_bytes: 0,
            warnings: Vec::new(),
            limits_reached: Vec::new(),
        };
        function_index::build_from_discovery(root, &binary_id, &snapshot, &image, discovery)
            .unwrap();
        let no_open = || panic!("stored coverage and entry evidence need no image read");
        let session = Session::new(root, &binary_id, &no_open);
        let coverage = function_coverage(&session).unwrap();
        assert_eq!(coverage["status"], "partial");
        assert_eq!(coverage["index"]["unexplored_bytes"], 128);
        assert_eq!(
            coverage["coverage"],
            json!({
                "scope": "file_backed_executable_mappings",
                "file_backed_executable_bytes": 128,
                "attributed_bytes": 72,
                "declared_extent_bytes": 8,
                "inferred_only_bytes": 64,
                "unattributed_bytes": 56,
                "attributed_percent": 56.25,
            })
        );
        let entry = function_at(&session, 0x1000).unwrap();
        assert_eq!(entry["function"]["extent"], "next_start");
        assert_eq!(
            entry["function"]["extent_boundary"],
            json!({
                "basis": "next_indexed_start",
                "end_exclusive": "0x1020",
                "next_start_confidence": "symbol_table",
                "next_start_evidence": ["symbol"],
            })
        );
        let brief = shaped(Tool::FunctionAt, Detail::Brief, entry, false);
        assert_eq!(
            brief["function"]["extent_boundary"],
            json!({"basis": "next_indexed_start", "end_exclusive": "0x1020"})
        );
        let last = function_at(&session, 0x1060).unwrap();
        assert_eq!(
            last["function"]["extent_boundary"],
            json!({"basis": "executable_region_end", "end_exclusive": "0x1080"})
        );
        let gap = function_at(&session, 0x1080).unwrap();
        assert_eq!(gap["match"], "gap");
        assert!(gap["note"].as_str().unwrap().contains("inferred end"));
    }

    /// A wait for a background index build ends at its deadline without an
    /// outcome, and with the outcome once the build publishes one; the
    /// build itself publishes the same index an inline build would.
    #[test]
    fn background_index_builds_are_waited_for_within_a_deadline() {
        let pending = Arc::new(IndexBuild {
            outcome: Mutex::new(None),
            finished: std::sync::Condvar::new(),
        });
        // A deadline already past returns at once; a short one after it.
        assert!(pending.wait(Some(Instant::now())).is_none());
        let started = Instant::now();
        assert!(
            pending
                .wait(Some(started + Duration::from_millis(30)))
                .is_none()
        );
        assert!(started.elapsed() >= Duration::from_millis(30));
        let finisher = {
            let pending = pending.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                *pending.outcome.lock().unwrap() = Some(Err("stopped".to_owned()));
                pending.finished.notify_all();
            })
        };
        assert!(matches!(pending.wait(None), Some(Err(message)) if message == "stopped"));
        finisher.join().unwrap();

        let scratch = fixtures::Scratch::new("onecall-background-index");
        let binary_id = import_fixture(&scratch.0, &fixtures::elf64());
        let snapshot = store::open_snapshot(&scratch.0, &binary_id).unwrap();
        let image = Arc::new(Image::open(&snapshot).unwrap());
        let build = background_index_build(&scratch.0, &binary_id, &snapshot, image)
            .expect("a build starts");
        let built = build.wait(None).unwrap().unwrap();
        // The finished build left the table, and its index is published.
        assert!(
            !index_builds()
                .lock()
                .unwrap()
                .contains_key(&(scratch.0.clone(), binary_id.clone()))
        );
        let function_index::Stored::Ready(index) =
            function_index::load(&scratch.0, &binary_id).unwrap()
        else {
            panic!("the background build must publish the index");
        };
        assert_eq!(built.index_id(), index.index_id());
        // The same index an inline build of the same snapshot produces.
        let other = fixtures::Scratch::new("onecall-inline-index");
        let inline_id = import_fixture(&other.0, &fixtures::elf64());
        let inline_snapshot = store::open_snapshot(&other.0, &inline_id).unwrap();
        let OpenedImage::Image(image) = lookup::open_image(&inline_snapshot, |path| {
            crate::native_view::ImageSource::resolve_in_store(&other.0, path)
        })
        .unwrap() else {
            panic!("the fixture is a native image");
        };
        let inline = function_index::build(&other.0, &inline_id, &inline_snapshot, &image).unwrap();
        assert_eq!(index.index_id(), inline.index_id());
        assert_eq!(index.len(), inline.len());
    }

    /// A call whose client cancelled stops waiting for a background build
    /// at once instead of holding its worker until the deadline.
    #[test]
    fn a_cancelled_call_stops_waiting_for_an_index_build() {
        let pending = Arc::new(IndexBuild {
            outcome: Mutex::new(None),
            finished: std::sync::Condvar::new(),
        });
        let token = crate::decompile::cancel::CancelToken::new();
        let waiter = {
            let pending = pending.clone();
            let id = token.id();
            std::thread::spawn(move || {
                let started = Instant::now();
                let outcome = crate::decompile::cancel::with_ambient(Some(id), || {
                    pending.wait(Some(started + Duration::from_secs(600)))
                });
                (outcome.is_none(), started.elapsed())
            })
        };
        std::thread::sleep(Duration::from_millis(30));
        token.cancel();
        let (stopped, waited) = waiter.join().unwrap();
        assert!(stopped);
        assert!(waited < Duration::from_secs(5), "{waited:?}");
    }

    /// The completeness vocabulary: complete, bounded by a named discovery
    /// bound, incomplete with the unreached byte count, unsupported.
    #[test]
    fn completeness_separates_bounds_from_unreached_bytes() {
        let scratch = fixtures::Scratch::new("onecall-completeness");
        let root = &scratch.0;
        let binary_id = import_fixture(root, &fixtures::elf64_code(&[0xc3; 0x40]));
        let opener = opener(root, &binary_id);
        let session = Session::new(root, &binary_id, &opener);
        let index = session.functions(0, 1).unwrap().unwrap();
        let mut header = index.header.clone();
        header.status = IndexStatus::Complete;
        header.discovery_status = DiscoveryStatus::Complete;
        header.unexplored_bytes = 0;
        header.warnings.clear();
        header.candidates_truncated = false;
        header.symbol_tables = "read".to_owned();
        assert_eq!(
            function_index_completeness(&header),
            json!({"state": "complete"})
        );

        let mut incomplete = header.clone();
        incomplete.status = IndexStatus::Partial;
        incomplete.discovery_status = DiscoveryStatus::Partial;
        incomplete.unexplored_bytes = 1700;
        let reasons = function_index_completeness(&incomplete);
        assert_eq!(reasons["state"], "incomplete");
        assert!(reasons.get("bounded_by").is_none());
        assert_eq!(
            reasons["reasons"][0]["reason"],
            "unreached_executable_bytes"
        );
        assert_eq!(reasons["reasons"][0]["bytes"], 1700);

        let mut bounded = incomplete.clone();
        bounded
            .warnings
            .push("instruction decode limit reached".to_owned());
        bounded.candidates_truncated = true;
        let bound = function_index_completeness(&bounded);
        assert_eq!(bound["state"], "bounded");
        assert_eq!(
            bound["bounded_by"],
            json!(["max_candidates", "max_instructions"])
        );
        assert_eq!(bound["limits"]["max_candidates"], 1 << 20);
        // The unreached bytes are still counted.
        assert_eq!(bound["reasons"][0]["bytes"], 1700);

        let mut unsupported = header.clone();
        unsupported.status = IndexStatus::Unsupported;
        assert_eq!(
            function_index_completeness(&unsupported)["state"],
            "unsupported"
        );

        // A brief partial answer says why each partial index is partial.
        let full = json!({
            "status": "partial",
            "index": {"status": "partial", "completeness": reasons},
            "functions": [],
            "total": 0,
        });
        let brief = shaped(Tool::FindFunction, Detail::Brief, full, false);
        assert_eq!(brief["partial"], json!(["function_index"]));
        assert_eq!(
            brief["partial_reasons"]["function_index"]["reasons"][0]["bytes"],
            1700
        );
    }

    /// A reference index partial only through its function index gets the
    /// function index's reasons: here the 128 unreached bytes.
    #[test]
    fn an_inherited_partial_names_the_function_index_reason() {
        let scratch = fixtures::Scratch::new("onecall-explain-partial");
        let root = &scratch.0;
        let binary_id = import_fixture(root, &fixtures::elf64_code(&[0x90; 0x80]));
        let snapshot = store::open_snapshot(root, &binary_id).unwrap();
        let image = Image::open(&snapshot).unwrap();
        let discovery = crate::discovery::Discovery {
            status: DiscoveryStatus::Partial,
            scope: None,
            limits: function_index::DISCOVERY_LIMITS,
            candidates: Vec::new(),
            inferred_macho_data: Vec::new(),
            unexplored_ranges: vec![crate::discovery::ExecutableRange {
                start: 0x1000,
                end: 0x1080,
            }],
            decoded_instructions: 0,
            decoded_bytes: 0,
            scanned_bytes: 0,
            warnings: Vec::new(),
            limits_reached: Vec::new(),
        };
        function_index::build_from_discovery(root, &binary_id, &snapshot, &image, discovery)
            .unwrap();
        let no_open = || -> Result<(PathBuf, OpenedImage)> { bail!("not opened") };
        let session = Session::new(root, &binary_id, &no_open);
        let mut brief = json!({
            "status": "partial",
            "partial": ["reference_index"],
            "partial_reasons": {"reference_index": {
                "state": "incomplete",
                "reasons": [{"reason": "function_index_partial"}],
            }},
        });
        explain_partial(&session, &mut brief);
        let named = &brief["partial_reasons"]["function_index"];
        assert_eq!(named["state"], "incomplete", "{brief}");
        let unreached = named["reasons"]
            .as_array()
            .unwrap()
            .iter()
            .find(|reason| reason["reason"] == "unreached_executable_bytes")
            .unwrap_or_else(|| panic!("{brief}"));
        assert_eq!(unreached["bytes"], 128);
    }

    /// A call reports the indexes it built and the time they took; a later
    /// call that reads them reports nothing, and the status poll, which
    /// never opens the image, sees them ready.
    #[test]
    fn a_call_reports_what_it_built_and_the_status_poll_sees_it() {
        let scratch = fixtures::Scratch::new("onecall-prepared");
        let root = &scratch.0;
        let binary_id = import_fixture(root, &fixtures::elf64());
        let no_open = || -> Result<(PathBuf, OpenedImage)> { bail!("not opened") };
        let poll = Session::new(root, &binary_id, &no_open);
        assert_eq!(poll.preparation_state().unwrap()["status"], "not_ready");

        let opener = opener(root, &binary_id);
        let mut first = Session::new(root, &binary_id, &opener);
        first.budget = Budget::unbounded();
        assert_eq!(first.prepare(true).unwrap()["status"], "ready");
        let prepared = first.prepared().expect("the first call built its indexes");
        assert_eq!(prepared["built_now"], true);
        assert_eq!(
            prepared["indexes"],
            json!(["function_index", "string_index", "reference_index"])
        );
        assert!(prepared["ms"].is_u64());
        assert!(prepared["stage_ms"]["reference_index"].is_u64());

        let second = Session::new(root, &binary_id, &opener);
        assert_eq!(second.prepare(true).unwrap()["status"], "ready");
        assert!(second.prepared().is_none());

        let state = Session::new(root, &binary_id, &no_open)
            .preparation_state()
            .unwrap();
        assert_eq!(state["status"], "ready", "{state}");
        assert!(state["function_index"]["completeness"]["state"].is_string());
        assert!(state["reference_index"]["completeness"]["state"].is_string());
    }

    #[test]
    fn inventory_preview_matches_saved_rows_without_publishing() -> Result<()> {
        let scratch = fixtures::Scratch::new("onecall-inventory-preview");
        let raw = fixtures::elf64();
        let source = scratch.0.join("original.elf");
        let preview_root = scratch.0.join("preview");
        std::fs::write(&source, &raw)?;
        let listing = FunctionListing {
            limit: 64,
            ..FunctionListing::default()
        };
        let preview =
            preview_function_inventory(&preview_root, &source, raw.len() as u64, &listing)?;
        assert_eq!(preview["storage"], "transient");
        assert!(preview.get("binary_id").is_none());
        assert!(!preview_root.join("objects").exists());
        assert!(
            std::fs::read_dir(preview_root.join("staging"))?
                .next()
                .is_none()
        );
        let binary_id = import_fixture(&scratch.0, &raw);
        assert_eq!(preview["artifact_sha256"], binary_id);
        let open = || {
            let snapshot = store::open_snapshot(&scratch.0, &binary_id)?;
            let image = lookup::open_image(&snapshot, |path| {
                crate::native_view::ImageSource::resolve_in_store(&scratch.0, path)
            })?;
            Ok((snapshot, image))
        };
        let session = Session::new(&scratch.0, &binary_id, &open);
        let saved = list_functions(&session, &listing)?;
        for field in ["status", "functions", "index", "total", "next_offset"] {
            assert_eq!(preview[field], saved[field], "{field}");
        }
        Ok(())
    }

    #[test]
    fn ordinal_queries_take_the_spellings_tools_print() {
        for text in [
            "Ordinal_270",
            "ordinal_270",
            "ORDINAL#270",
            "#270",
            "shell32_ordinal_270",
            "SHELL32.ordinal270",
            "shell32!Ordinal_270",
        ] {
            assert_eq!(ordinal_query(text), Some(270), "{text}");
        }
        for text in [
            "GetOrdinal_270",
            "Ordinal_",
            "Ordinal_27a",
            "#",
            "#123456",
            "Ordinal_70000",
            "add",
            "ordinal",
        ] {
            assert_eq!(ordinal_query(text), None, "{text}");
        }
    }

    /// A PE whose only export has an ordinal and no name: a query that
    /// spells the ordinal finds the export's address, read from the export
    /// address table, while the name index has no name for it.
    #[test]
    fn an_export_without_a_name_is_found_by_its_ordinal() {
        let mut pe = fixtures::pe64();
        let put32 = |bytes: &mut Vec<u8>, at: usize, value: u32| {
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        // Data directory 0 (export table, PE/COFF specification 2.4.3):
        // optional header at 0x98, directories from offset 112.
        put32(&mut pe, 0x98 + 112, 0x2100);
        put32(&mut pe, 0x98 + 116, 0x60);
        // .rdata (section header 1 at 0x1b0) grows to 0x200 bytes, so RVA
        // 0x2100 is file offset 0x500.
        put32(&mut pe, 0x1b0 + 8, 0x200);
        // IMAGE_EXPORT_DIRECTORY: Name RVA at 12, Base at 16, one address
        // and no names, address table at 0x2140.
        put32(&mut pe, 0x500 + 12, 0x2150);
        put32(&mut pe, 0x500 + 16, 270);
        put32(&mut pe, 0x500 + 20, 1);
        put32(&mut pe, 0x500 + 28, 0x2140);
        // The one exported function: the `ret` at RVA 0x1000.
        put32(&mut pe, 0x540, 0x1000);
        pe[0x550..0x559].copy_from_slice(b"test.dll\0");
        let scratch = fixtures::Scratch::new("onecall-ordinal");
        let binary_id = import_fixture(&scratch.0, &pe);
        let open = opener(&scratch.0, &binary_id);
        let session = Session::new(&scratch.0, &binary_id, &open);
        let query = |text: &str| NameQuery {
            text: text.to_owned(),
            ..NameQuery::default()
        };
        let found = find_function(&session, &query("Ordinal_270"), 0, 8).unwrap();
        assert_eq!(found["match"], "ordinal", "{found}");
        assert_eq!(found["matches"][0]["address"], "0x140001000");
        assert_eq!(found["matches"][0]["ordinal"], 270);
        assert_eq!(found["matches"][0]["kind"], "function");
        assert_eq!(found["matches"][0]["decompilable"], true);
        assert_eq!(found["matches"][0]["section"], ".text");
        assert_eq!(
            found["matches"][0]["name_inferred_from"],
            "pe_export_ordinal"
        );
        // Another ordinal is not exported: no answer is made up.
        let missing = find_function(&session, &query("Ordinal_271"), 0, 8).unwrap();
        assert_eq!(missing["total"], 0, "{missing}");
        // The image's own name (its export directory says `test.dll`) may
        // come first; another image's name is how zword prints a call to an
        // import of that image by ordinal, which is not this export.
        for own in [
            "test_ordinal_270",
            "TEST.dll!Ordinal_270",
            "test.ordinal270",
        ] {
            let found = find_function(&session, &query(own), 0, 8).unwrap();
            assert_eq!(
                found["matches"][0]["address"], "0x140001000",
                "{own}: {found}"
            );
        }
        for other in [
            "user32_ordinal_270",
            "kernel32!Ordinal_270",
            "testx_ordinal_270",
        ] {
            let found = find_function(&session, &query(other), 0, 8).unwrap();
            assert_eq!(found["total"], 0, "{other}: {found}");
        }
        // A subject spelled as an ordinal resolves to the export too.
        let index = match session.functions(0, 1).unwrap() {
            Ok(index) => index,
            Err(response) => panic!("{response}"),
        };
        match resolve(&session, &index, &Subject::Name("#270".to_owned())) {
            Resolution::Found(resolved) => {
                assert_eq!(resolved.targets[0].0, 0x1_4000_1000);
            }
            Resolution::Response(response) => panic!("{response}"),
        }
    }

    #[test]
    fn an_ordinal_query_keeps_the_image_it_names() {
        assert_eq!(ordinal_spelling("Ordinal_270"), Some((None, 270)));
        assert_eq!(ordinal_spelling("#7"), Some((None, 7)));
        assert_eq!(
            ordinal_spelling("USER32_ordinal_2005"),
            Some((Some("user32".to_owned()), 2005))
        );
        assert_eq!(
            ordinal_spelling("shell32.dll!Ordinal_270"),
            Some((Some("shell32.dll".to_owned()), 270))
        );
        // A separator with no image before it is no spelling.
        assert_eq!(ordinal_spelling("_ordinal_3"), None);
        assert!(names_own_image("shell32", "SHELL32.dll"));
        assert!(names_own_image("shell32.dll", "SHELL32.dll"));
        assert!(!names_own_image("user32", "SHELL32.dll"));
        assert!(!names_own_image("shell", "SHELL32.dll"));
    }

    #[test]
    fn subjects_parse_addresses_and_names() {
        assert!(matches!(
            parse_subject("0x401000").unwrap(),
            Subject::Address(0x401000)
        ));
        assert!(matches!(
            parse_subject("0X10").unwrap(),
            Subject::Address(0x10)
        ));
        // Hexadecimal-looking text without a prefix is a name.
        assert!(matches!(parse_subject("add").unwrap(), Subject::Name(name) if name == "add"));
        assert!(parse_subject("").is_err());
        assert!(parse_subject("0x").is_err());
        assert!(parse_subject("0xg").is_err());
        assert!(parse_subject("0x11112222333344445").is_err());
        assert!(parse_subject(&"n".repeat(MAX_QUERY_BYTES + 1)).is_err());
        assert!(is_binary_id(&"a".repeat(64)));
        assert!(!is_binary_id(&"a".repeat(63)));
        assert!(!is_binary_id(&"g".repeat(64)));
    }

    #[test]
    fn a_path_is_imported_once_and_a_changed_file_gets_a_new_id() {
        let scratch = fixtures::Scratch::new("onecall-path");
        let store = scratch.0.join("store");
        let file = scratch.0.join("input.bin");
        fs::write(&file, fixtures::elf64()).unwrap();
        let expected = format!("{:x}", Sha256::digest(fixtures::elf64()));

        let first = resolve_cli_target(&store, file.to_str().unwrap(), 1 << 20).unwrap();
        assert_eq!(first.binary_id, expected);
        assert!(first.imported);
        assert_eq!(first.path_check, Some("full_digest"));
        let second = resolve_cli_target(&store, file.to_str().unwrap(), 1 << 20).unwrap();
        assert_eq!(second.binary_id, expected);
        assert!(!second.imported);
        assert_eq!(
            second.path_check,
            Some(if cfg!(windows) {
                "full_digest"
            } else {
                "sampled"
            })
        );

        // Same size, different content gets a new ID. Unix detects this
        // sampled change; Windows always hashes the full source.
        let mut changed = fixtures::elf64();
        changed[0x200] ^= 0x20;
        fs::write(&file, &changed).unwrap();
        let third = resolve_cli_target(&store, file.to_str().unwrap(), 1 << 20).unwrap();
        assert_eq!(third.binary_id, format!("{:x}", Sha256::digest(&changed)));
        assert_ne!(third.binary_id, expected);
        assert_eq!(third.path_check, Some("full_digest"));

        // An ID is passed through. A missing path and an oversize file fail.
        let by_id = resolve_cli_target(&store, &expected.to_uppercase(), 1 << 20).unwrap();
        assert_eq!(by_id.binary_id, expected);
        assert!(by_id.path.is_none());
        assert!(resolve_cli_target(&store, "no-such-file.bin", 1 << 20).is_err());
        assert!(resolve_cli_target(&store, file.to_str().unwrap(), 16).is_err());
        assert!(resolve_cli_target(&store, "", 1 << 20).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn an_open_import_keeps_its_admitted_bytes_after_a_path_swap() {
        use std::os::unix::fs::symlink;

        let scratch = fixtures::Scratch::new("onecall-open-import-swap");
        let imports = scratch.0.join("imports");
        let store = scratch.0.join("store");
        fs::create_dir(&imports).unwrap();
        let inside = imports.join("inside.bin");
        let outside = scratch.0.join("outside.bin");
        fs::write(&inside, b"admitted bytes").unwrap();
        fs::write(&outside, b"outside bytes!").unwrap();
        let root = imports.canonicalize().unwrap();
        let canonical = inside.canonicalize().unwrap();
        let admitted = store::open_import_root_file(&root, &canonical).unwrap();
        fs::rename(&inside, imports.join("old.bin")).unwrap();
        symlink(&outside, &inside).unwrap();

        assert!(store::open_import_root_file(&root, &canonical).is_err());
        let target = import_open_file(&store, &canonical, admitted, 1024).unwrap();
        assert_eq!(
            target.binary_id,
            format!("{:x}", Sha256::digest(b"admitted bytes"))
        );
        assert_eq!(
            fs::read(store::open_snapshot(&store, &target.binary_id).unwrap()).unwrap(),
            b"admitted bytes"
        );

        let alias = imports.join("alias.bin");
        symlink(imports.join("old.bin"), &alias).unwrap();
        let allowed = alias.canonicalize().unwrap();
        let mut handle = store::open_import_root_file(&root, &allowed).unwrap();
        let mut bytes = Vec::new();
        handle.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes, b"admitted bytes");

        let nested = imports.join("nested");
        fs::create_dir(&nested).unwrap();
        let nested_file = nested.join("piece.bin");
        fs::write(&nested_file, b"inside nested").unwrap();
        let checked_nested = nested_file.canonicalize().unwrap();
        fs::rename(&nested, imports.join("saved-nested")).unwrap();
        let outside_dir = scratch.0.join("outside-directory");
        fs::create_dir(&outside_dir).unwrap();
        fs::write(outside_dir.join("piece.bin"), b"outside nested").unwrap();
        symlink(&outside_dir, &nested).unwrap();
        assert!(store::open_import_root_file(&root, &checked_nested).is_err());
    }

    #[test]
    fn streaming_import_keeps_content_ids_and_published_counts() {
        let scratch = fixtures::Scratch::new("onecall-streaming-import");
        let store = scratch.0.join("store");
        let first = scratch.0.join("first.bin");
        let duplicate = scratch.0.join("duplicate.bin");
        let different = scratch.0.join("different.bin");
        fs::write(&first, b"same cache bytes").unwrap();
        fs::write(&duplicate, b"same cache bytes").unwrap();
        fs::write(&different, b"other cache bytes").unwrap();

        let import = |path: &Path| {
            import_open_file_streaming(&store, path, File::open(path).unwrap(), 1024).unwrap()
        };
        let a = import(&first);
        assert!(a.imported);
        let b = import(&duplicate);
        assert_eq!(b.binary_id, a.binary_id);
        assert!(
            !b.imported,
            "a copied duplicate must not count as published"
        );
        assert_eq!(b.path_check, Some("full_digest"));
        let warm = import(&duplicate);
        assert_eq!(warm.binary_id, a.binary_id);
        assert!(!warm.imported);
        assert_eq!(
            warm.path_check,
            Some(if cfg!(windows) {
                "full_digest"
            } else {
                "sampled"
            })
        );
        let c = import(&different);
        assert_ne!(c.binary_id, a.binary_id);
        assert!(c.imported);
        assert_eq!(
            fs::read(store::open_snapshot(&store, &c.binary_id).unwrap()).unwrap(),
            b"other cache bytes"
        );
    }

    #[test]
    fn streaming_import_reuses_a_different_path_without_staging_when_size_matches() {
        let scratch = fixtures::Scratch::new("onecall-streaming-duplicate-no-stage");
        let store = scratch.0.join("store");
        let first = scratch.0.join("first.bin");
        let different = scratch.0.join("different.bin");
        let duplicate = scratch.0.join("duplicate.bin");
        fs::write(&first, b"same bytes").unwrap();
        fs::write(&different, b"otherbytes").unwrap();
        fs::write(&duplicate, b"same bytes").unwrap();
        let import = |path: &Path| {
            import_open_file_streaming(&store, path, File::open(path).unwrap(), 1024).unwrap()
        };
        let original = import(&first);
        assert!(original.imported);
        // A same-size candidate with different bytes must still publish a
        // distinct object after the digest check.
        let distinct = import(&different);
        assert!(distinct.imported);
        assert_ne!(distinct.binary_id, original.binary_id);

        // If a copied duplicate were staged, this non-directory staging
        // path would make the import fail. Reusing the verified object does
        // not need temporary storage on the volume.
        fs::remove_dir(store.join("staging")).unwrap();
        fs::write(store.join("staging"), b"blocked").unwrap();
        let reused = import(&duplicate);
        assert_eq!(reused.binary_id, original.binary_id);
        assert!(!reused.imported);
        assert_eq!(reused.path_check, Some("full_digest"));
        assert_eq!(
            fs::read(store::open_snapshot(&store, &reused.binary_id).unwrap()).unwrap(),
            b"same bytes"
        );
    }

    #[cfg(not(windows))]
    #[test]
    fn a_saved_path_record_is_reused_only_for_the_same_version_of_the_file() {
        let scratch = fixtures::Scratch::new("onecall-path-identity");
        let store = scratch.0.join("store");
        let file = scratch.0.join("large.bin");
        // One mebibyte. The sample reads the first and last 64 KiB and 4 KiB
        // at each multiple of 69905 (the size / 15), so byte 100000 is not
        // sampled: it lies between 69905 + 4096 and 2 * 69905.
        let mut bytes = fixtures::elf64();
        bytes.resize(1 << 20, 0);
        fs::write(&file, &bytes).unwrap();
        let path = file.to_str().unwrap();
        let resolve = || resolve_cli_target(&store, path, 4 << 20).unwrap();
        let original = format!("{:x}", Sha256::digest(&bytes));

        assert_eq!(resolve().path_check, Some("full_digest"));
        let reused = resolve();
        assert_eq!(reused.path_check, Some("sampled"));
        assert_eq!(reused.binary_id, original);

        // The record names the file system identity of this file version.
        let records: Vec<PathBuf> = fs::read_dir(store.join(PATH_CACHE_DIRECTORY))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        assert_eq!(records.len(), 1);
        let mut record: Value = serde_json::from_slice(&fs::read(&records[0]).unwrap()).unwrap();
        assert_eq!(
            record["identity"],
            file_identity(&fs::metadata(&file).unwrap()).as_str()
        );
        assert!(!record["identity"].as_str().unwrap().is_empty());
        // A record without an identity, or with another one, is not reused:
        // the file is hashed again and the record is replaced.
        for identity in [None, Some("unix:0:0:0:0")] {
            match identity {
                None => drop(record.as_object_mut().unwrap().remove("identity")),
                Some(other) => record["identity"] = json!(other),
            }
            fs::write(&records[0], serde_json::to_vec(&record).unwrap()).unwrap();
            let hashed = resolve();
            assert_eq!(hashed.path_check, Some("full_digest"), "{identity:?}");
            assert_eq!(hashed.binary_id, original);
            assert!(!hashed.imported);
            assert_eq!(resolve().path_check, Some("sampled"));
            record = serde_json::from_slice(&fs::read(&records[0]).unwrap()).unwrap();
        }

        // On Unix the inode change time moves when the content is rewritten,
        // even when the size is the same, no sampled byte differs, and the
        // modification time is put back.
        #[cfg(unix)]
        {
            let modified = fs::metadata(&file).unwrap().modified().unwrap();
            std::thread::sleep(Duration::from_millis(20));
            bytes[100_000] ^= 1;
            fs::write(&file, &bytes).unwrap();
            File::options()
                .write(true)
                .open(&file)
                .unwrap()
                .set_modified(modified)
                .unwrap();
            assert_eq!(fs::metadata(&file).unwrap().modified().unwrap(), modified);
            let changed = resolve();
            assert_eq!(changed.path_check, Some("full_digest"));
            assert_eq!(changed.binary_id, format!("{:x}", Sha256::digest(&bytes)));
            assert_ne!(changed.binary_id, original);
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_path_reuse_hashes_an_unsampled_edit_with_restored_mtime() {
        let scratch = fixtures::Scratch::new("onecall-windows-unsampled-edit");
        let store = scratch.0.join("store");
        let file = scratch.0.join("large.bin");
        let mut bytes = fixtures::elf64();
        bytes.resize(1 << 20, 0);
        fs::write(&file, &bytes).unwrap();
        let original = resolve_cli_target(&store, file.to_str().unwrap(), 4 << 20).unwrap();
        let modified = fs::metadata(&file).unwrap().modified().unwrap();

        // Offset 100000 is outside the path-record sample. Windows creation
        // time and a restored mtime cannot establish that it stayed intact.
        bytes[100_000] ^= 1;
        fs::write(&file, &bytes).unwrap();
        File::options()
            .write(true)
            .open(&file)
            .unwrap()
            .set_modified(modified)
            .unwrap();
        let changed = resolve_cli_target(&store, file.to_str().unwrap(), 4 << 20).unwrap();
        assert_eq!(changed.path_check, Some("full_digest"));
        assert_eq!(changed.binary_id, format!("{:x}", Sha256::digest(&bytes)));
        assert_ne!(changed.binary_id, original.binary_id);
    }

    #[test]
    fn a_zero_budget_returns_preparing_then_finishes_with_the_same_answer() {
        let scratch = fixtures::Scratch::new("onecall-budget");
        let root = &scratch.0;
        let binary_id = import_fixture(root, &fixtures::elf64());
        let open = opener(root, &binary_id);
        let subject = Subject::Name("main".to_owned());
        let mut statuses = Vec::new();
        let mut progress = Vec::new();
        let finished = loop {
            let mut session = Session::new(root, &binary_id, &open);
            session.budget = Budget::new(Some(0));
            session.retry = json!({"tool": "xrefs"});
            let result = xrefs(&session, &subject, 0, 8).unwrap();
            let status = result["status"].as_str().unwrap().to_owned();
            statuses.push(status.clone());
            assert!(statuses.len() < 8, "{statuses:?}");
            if status != "preparing" {
                break result;
            }
            assert_eq!(result["retryable"], true);
            assert_eq!(result["retry"]["tool"], "xrefs");
            assert_eq!(result["preparing"]["budget_ms"], 0);
            // What is known is returned: the function the name denotes.
            assert_eq!(
                result["known"]["subject"]["function"]["address"],
                "0x400100"
            );
            progress.push(result["preparing"]["progress"].as_f64().unwrap());
        };
        // The first call builds the function index and stops before the scan.
        assert_eq!(statuses[0], "preparing");
        assert!(
            progress.windows(2).all(|pair| pair[0] <= pair[1]),
            "{progress:?}"
        );
        assert_eq!(finished["subject"]["function"]["address"], "0x400100");
        // `main` in this fixture is `lea; ret`: nothing calls it.
        assert_eq!(finished["total"], 0);

        // An unbounded call on a fresh store gives the same answer at once.
        let other = fixtures::Scratch::new("onecall-budget-direct");
        let other_id = import_fixture(&other.0, &fixtures::elf64());
        let other_open = opener(&other.0, &other_id);
        let mut session = Session::new(&other.0, &other_id, &other_open);
        session.budget = Budget::unbounded();
        let direct = xrefs(&session, &subject, 0, 8).unwrap();
        assert_eq!(direct["status"], finished["status"]);
        assert_eq!(direct["total"], finished["total"]);
        assert_eq!(
            direct["reference_index"]["index_id"],
            finished["reference_index"]["index_id"]
        );
    }

    #[test]
    fn unsupported_inputs_are_explicit_for_every_task() {
        let scratch = fixtures::Scratch::new("onecall-unsupported");
        let root = &scratch.0;
        let zip = import_fixture(root, b"PK\x05\x06\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0");
        let open = opener(root, &zip);
        let session = || Session::new(root, &zip, &open);
        let name = NameQuery {
            text: "main".to_owned(),
            ..NameQuery::default()
        };
        let subject = Subject::Address(0x1000);
        for result in [
            find_function(&session(), &name, 0, 8).unwrap(),
            function_at(&session(), 0x1000).unwrap(),
            xrefs(&session(), &subject, 0, 8).unwrap(),
            call_graph(&session(), &subject, false, 0, 8).unwrap(),
            decompile(&session(), &subject, DecompileOptions::default()).unwrap(),
            find_string(
                &session(),
                &StringSearch {
                    text: "text".to_owned(),
                    ..StringSearch::default()
                },
                0,
                8,
                8,
            )
            .unwrap(),
        ] {
            assert_eq!(result["status"], "unsupported", "{result}");
            assert!(
                result["message"]
                    .as_str()
                    .unwrap()
                    .contains("ELF, PE, or Mach-O")
            );
        }
    }
    #[test]
    fn a_process_cache_gives_the_same_answers_as_reading_the_store() {
        let scratch = fixtures::Scratch::new("onecall-cache");
        let root = &scratch.0;
        let binary_id = import_fixture(root, &fixtures::elf64());
        let open = opener(root, &binary_id);
        let cache = IndexCache::default();
        assert!(!cache.is_warm(&binary_id, false, false));
        let search = StringSearch {
            text: "Hello, zword!".to_owned(),
            ..StringSearch::default()
        };
        let uncached =
            find_string(&Session::new(root, &binary_id, &open), &search, 0, 8, 8).unwrap();
        let mut session = Session::new(root, &binary_id, &open);
        session.cache = Some(&cache);
        let first = find_string(&session, &search, 0, 8, 8).unwrap();
        assert!(cache.is_warm(&binary_id, true, true));
        // The second call must not open the image or build anything.
        let closed =
            || -> Result<(PathBuf, OpenedImage)> { bail!("a warm call must not open the image") };
        let mut warm = Session::new(root, &binary_id, &closed);
        warm.cache = Some(&cache);
        let second = find_string(&warm, &search, 0, 8, 8).unwrap();
        assert_eq!(first, uncached);
        assert_eq!(second, uncached);
        // `main` is `lea rax, [rip+0x2000f9]` at 0x400100, which addresses
        // the string at 0x600200 (file offset 0x200).
        assert_eq!(second["total"], 1);
        let string = &second["strings"][0];
        assert_eq!(string["address"], "0x600200");
        assert_eq!(string["file_offset"], 0x200);
        assert_eq!(
            string["functions"],
            json!([{
                "address": "0x400100", "name": "main", "end": "0x400108",
                "extent": "declared", "confidence": "image_entry",
                "evidence": ["image_entry", "symbol"], "sites": ["0x400100"],
            }])
        );
        // In-memory rows page and filter like the file: "zword" without
        // case matches the ASCII and the UTF-16 string.
        let folded = StringSearch {
            text: "ZWORD".to_owned(),
            ignore_case: true,
            exact: false,
        };
        let from_memory = find_string(&warm, &folded, 0, 1, 8).unwrap();
        let from_file =
            find_string(&Session::new(root, &binary_id, &open), &folded, 0, 1, 8).unwrap();
        assert_eq!(from_memory, from_file);
        assert_eq!(from_memory["total"], 2);
        assert_eq!(from_memory["next_offset"], 1);
        // Interior ownership can be checked without input once the graph is saved.
        decompile(
            &Session::new(root, &binary_id, &open),
            &Subject::Address(0x400100),
            DecompileOptions::default(),
        )
        .unwrap();
        let at = function_at(&warm, 0x400107).unwrap();
        assert_eq!(at["function"]["address"], "0x400100");
        let callers = call_graph(&warm, &Subject::Name("main".to_owned()), false, 0, 8).unwrap();
        assert_eq!(callers["total"], 0);
    }

    #[test]
    fn decompile_replies_keep_saved_call_assumptions() {
        let scratch = fixtures::Scratch::new("onecall-decompile-confidence");
        let root = &scratch.0;
        let mut bytes = fixtures::elf64();
        // xor edi, edi; call helper at 0x400110; ret.
        bytes[0x100..0x108].copy_from_slice(&[0x31, 0xff, 0xe8, 0x09, 0, 0, 0, 0xc3]);
        let binary_id = import_fixture(root, &bytes);
        let open = opener(root, &binary_id);
        let session = Session::new(root, &binary_id, &open);
        let full = decompile(
            &session,
            &Subject::Name("main".to_owned()),
            DecompileOptions::default(),
        )
        .unwrap();
        let metadata = &full["decompilation"];
        assert_eq!(full["status"], "complete", "{full}");
        assert_eq!(full["analysis_status"], "partial", "{full}");
        assert_eq!(metadata["ir_status"], "partial");
        let pin = metadata["artifact_id"].as_str().unwrap();
        let saved =
            decomp_store::read_decompilation_page(root, &binary_id, 0x400100, pin, 0, 1).unwrap();
        let confidence = saved.artifact.confidence.unwrap();
        assert_eq!(confidence.abi_assumed_calls, 1);
        assert_eq!(confidence.heuristic_arity_calls, 1);
        assert_eq!(metadata["confidence"], json!(confidence));
        assert!(
            metadata["note"]
                .as_str()
                .unwrap()
                .contains("pseudocode coverage")
        );
        let brief = shaped(Tool::Decompile, Detail::Brief, full.clone(), false);
        assert_eq!(brief["status"], "complete");
        assert_eq!(brief["analysis_status"], "partial");
        for field in ["ir_status", "confidence", "note"] {
            assert_eq!(brief["decompilation"][field], metadata[field]);
        }

        let helper = decompile(
            &session,
            &Subject::Address(0x400110),
            DecompileOptions::default(),
        )
        .unwrap();
        assert_eq!(
            helper["decompilation"]["confidence"]["abi_assumed_calls"],
            0
        );
        assert!(helper["decompilation"].get("note").is_none());
    }

    #[test]
    fn analysis_status_keeps_failure_severity_distinct_from_partial() {
        use crate::analysis::AnalysisStatus;
        use crate::decompile::DecompilationStatus;
        use crate::ssa::SsaStatus;

        let status = |decompilation, ir, ssa, graph| {
            combined_analysis_status(decompilation, ir, ssa, &json!(graph))
        };
        assert_eq!(
            status(
                DecompilationStatus::Complete,
                AnalysisStatus::Complete,
                SsaStatus::Complete,
                "complete",
            ),
            "complete"
        );
        assert_eq!(
            status(
                DecompilationStatus::Complete,
                AnalysisStatus::Partial,
                SsaStatus::Complete,
                "complete",
            ),
            "partial"
        );
        assert_eq!(
            status(
                DecompilationStatus::Complete,
                AnalysisStatus::Complete,
                SsaStatus::Unsupported,
                "complete",
            ),
            "unsupported"
        );
        assert_eq!(
            status(
                DecompilationStatus::Failed,
                AnalysisStatus::Partial,
                SsaStatus::Unsupported,
                "partial",
            ),
            "failed"
        );
    }

    #[test]
    fn declared_extent_requires_instruction_coverage_for_body_ownership() {
        let scratch = fixtures::Scratch::new("onecall-declared-extent");
        let root = &scratch.0;
        let mut bytes = fixtures::elf64();
        let size = 0x300 + 2 * 24 + 16;
        bytes[size..size + 8].copy_from_slice(&16_u64.to_le_bytes());
        // The original function returns at 0x400107. Neither the following
        // pad nor an unnamed function inside the enlarged range is reachable.
        bytes[0x108..0x10a].fill(0x90);
        bytes[0x10a..0x110].copy_from_slice(&[0xb8, 41, 0, 0, 0, 0xc3]);
        let binary_id = import_fixture(root, &bytes);
        let open = opener(root, &binary_id);
        let session = Session::new(root, &binary_id, &open);
        let interior = function_at(&session, 0x400107).unwrap();
        assert_eq!(interior["match"], "body", "{interior}");
        assert_eq!(interior["function"]["extent"], "declared");

        let callee = decompile(
            &session,
            &Subject::Address(0x400107),
            DecompileOptions::default(),
        )
        .unwrap();
        assert_eq!(callee["address"], "0x400100", "{callee}");
        assert_eq!(callee["address_match"], "body");

        for address in [0x400108, 0x40010a] {
            let at = function_at(&session, address).unwrap();
            assert_eq!(at["match"], "unresolved", "{at}");
            assert_eq!(at["candidate_function"]["address"], "0x400100");
            let subject = Subject::Address(address);
            let result = decompile(&session, &subject, DecompileOptions::default()).unwrap();
            assert_eq!(result["address_match"], "unresolved", "{result}");
            assert_eq!(result["address"], hex(address));
            assert!(result.get("pseudocode").is_none());
            let refs = xrefs(&session, &subject, 0, 8).unwrap();
            assert_eq!(refs["subject"]["address_match"], "unresolved", "{refs}");
            assert_eq!(
                refs["subject"]["targets"],
                json!([{"address": hex(address), "kind": "address"}])
            );
            let callees = call_graph(&session, &subject, true, 0, 8).unwrap();
            assert_eq!(callees["status"], "partial", "{callees}");
            assert_eq!(callees["callees"], json!([]));
        }

        let explicit = decompile(
            &session,
            &Subject::Address(0x40010a),
            DecompileOptions {
                assume_entry: true,
                ..DecompileOptions::default()
            },
        )
        .unwrap();
        assert_eq!(explicit["address"], "0x40010a", "{explicit}");
        assert_eq!(explicit["address_match"], "assumed_entry");
        assert!(explicit["pseudocode"].as_str().unwrap().contains("0x29"));
    }
    /// `main` is `lea rax, [rip+...]` addressing 0x600200, then `mov ebx, 5`
    /// (Go ABIInternal: pointer in RAX, length in RBX), then `ret`. The
    /// bytes at 0x600200 are "Hello, zword!\0", so the Go-style string is
    /// the five bytes "Hello" and the string index holds the whole run.
    #[test]
    fn find_string_answers_and_pages_reference_anchored_strings() {
        let scratch = fixtures::Scratch::new("onecall-anchored");
        let root = &scratch.0;
        let bytes = crate::quick_refs::tests::elf_with_go_string(0x600200, 5);
        let binary_id = import_fixture(root, &bytes);
        let open = opener(root, &binary_id);
        let session = || Session::new(root, &binary_id, &open);
        let search = |text: &str, exact: bool| StringSearch {
            text: text.to_owned(),
            ignore_case: false,
            exact,
        };
        let main = json!([{
            "address": "0x400100", "name": "main", "end": "0x40010d",
            "extent": "declared", "confidence": "image_entry",
            "evidence": ["image_entry", "symbol"], "sites": ["0x400100"],
        }]);
        // "Hello": the indexed run first, then the anchored five bytes.
        let first = find_string(&session(), &search("Hello", false), 0, 1, 8).unwrap();
        assert_eq!(first["total"], 2, "{first}");
        assert_eq!(
            (
                first["indexed_total"].clone(),
                first["anchored_total"].clone()
            ),
            (json!(1), json!(1))
        );
        assert_eq!(first["next_offset"], 1);
        assert_eq!(first["strings"][0]["text"], "Hello, zword!");
        assert_eq!(first["strings"][0]["functions"], main);
        let second = find_string(&session(), &search("Hello", false), 1, 1, 8).unwrap();
        assert_eq!(second["total"], 2, "{second}");
        assert_eq!(second["next_offset"], Value::Null);
        let anchored = &second["strings"][0];
        assert_eq!(anchored["text"], "Hello");
        assert_eq!(anchored["address"], "0x600200");
        assert_eq!(anchored["byte_length"], 5);
        assert_eq!(anchored["evidence"], "reference_anchored");
        assert_eq!(anchored["extent"], "length_operand");
        assert_eq!(anchored["functions"], main);
        // Both on one page.
        let both = find_string(&session(), &search("Hello", false), 0, 8, 8).unwrap();
        assert_eq!(both["strings"].as_array().unwrap().len(), 2);
        assert_eq!(both["strings"][1], *anchored);
        // Exact: only the anchored text equals "Hello".
        let exact = find_string(&session(), &search("Hello", true), 0, 8, 8).unwrap();
        assert_eq!(exact["total"], 1, "{exact}");
        assert_eq!(exact["strings"][0]["evidence"], "reference_anchored");
        let mcp_exact =
            find_string_with_substrings(&session(), &search("Hello", true), 0, 8, 8).unwrap();
        assert_eq!(mcp_exact, exact);
        let brief = shaped(Tool::FindString, Detail::Brief, mcp_exact, false);
        let holder = &brief["strings"][0]["functions"][0];
        assert_eq!(holder["sites"], json!(["0x400100"]));
        assert_eq!(
            holder["sites"],
            exact["strings"][0]["functions"][0]["sites"]
        );
        assert_eq!(brief["inferred"], json!(["strings.functions"]));
        let mut truncated = exact.clone();
        truncated["strings"][0]["references_total"] = json!(2);
        truncated["strings"][0]["references_truncated"] = json!(true);
        let brief = shaped(Tool::FindString, Detail::Brief, truncated, false);
        assert!(brief["strings"][0]["functions"][0].get("sites").is_none());
        let mut via_fragment = exact.clone();
        via_fragment["strings"][0]["functions"][0]["via_fragment"] = json!("0x400100");
        let brief = shaped(Tool::FindString, Detail::Brief, via_fragment, false);
        assert!(brief["strings"][0]["functions"][0].get("sites").is_none());
        let mcp_end =
            find_string_with_substrings(&session(), &search("Hello", true), 1, 8, 8).unwrap();
        assert_eq!(mcp_end["total"], 1);
        assert_eq!(mcp_end["strings"], json!([]));
        assert!(mcp_end.get("substring_candidates").is_none());
        assert!(find_string_with_substrings(&session(), &search("Hello", true), 2, 8, 8).is_err());
        // The length bounds the text: "zword" past the fifth byte is not
        // attributed to the anchored string.
        let past = find_string(&session(), &search("zword!", false), 0, 8, 8).unwrap();
        assert_eq!(past["anchored_total"], 0, "{past}");
        // Past the end is an error, at the end an empty page.
        assert!(find_string(&session(), &search("Hello", false), 3, 1, 8).is_err());
        let end = find_string(&session(), &search("Hello", false), 2, 1, 8).unwrap();
        assert_eq!(end["strings"], json!([]));
    }

    #[test]
    fn find_string_exact_finds_directly_referenced_one_character_literal() {
        let scratch = fixtures::Scratch::new("onecall-short-anchored");
        let root = &scratch.0;
        let mut bytes = crate::quick_refs::tests::elf_with_go_string(0x600200, 0);
        bytes[0x200] = b'/';
        bytes[0x201] = 0;
        let binary_id = import_fixture(root, &bytes);
        let open = opener(root, &binary_id);
        let session = Session::new(root, &binary_id, &open);
        let answer = find_string(
            &session,
            &StringSearch {
                text: "/".to_owned(),
                ignore_case: false,
                exact: true,
            },
            0,
            8,
            8,
        )
        .unwrap();
        assert_eq!(answer["total"], 1, "{answer}");
        assert_eq!(answer["indexed_total"], 0);
        assert_eq!(answer["anchored_total"], 1);
        assert_eq!(answer["strings"][0]["address"], "0x600200");
        assert_eq!(answer["strings"][0]["text"], "/");
        assert_eq!(answer["strings"][0]["evidence"], "reference_anchored");
        assert_eq!(answer["strings"][0]["functions"][0]["name"], "main");
    }

    #[test]
    fn exact_string_clue_lists_bounded_direct_callers_of_its_reference_holder() {
        let scratch = fixtures::Scratch::new("onecall-string-caller-navigation");
        let root = &scratch.0;
        let mut bytes = crate::quick_refs::tests::elf_with_go_string(0x600200, 13);
        // Two distinct functions call main (the string holder) and 0x400130.
        // The latter is the only target shared by these diagnostic callers.
        bytes[0x110..0x11b].copy_from_slice(&[
            0xe8, 0xeb, 0xff, 0xff, 0xff, // 0x400110: call main
            0xe8, 0x16, 0x00, 0x00, 0x00, // 0x400115: call 0x400130
            0xc3,
        ]);
        bytes[0x120..0x12b].copy_from_slice(&[
            0xe8, 0xdb, 0xff, 0xff, 0xff, // 0x400120: call main
            0xe8, 0x06, 0x00, 0x00, 0x00, // 0x400125: call 0x400130
            0xc3,
        ]);
        bytes[0x130] = 0xc3;
        bytes[0x300 + 24 + 16..0x300 + 24 + 24].copy_from_slice(&11_u64.to_le_bytes());
        bytes[0x300 + 48 + 16..0x300 + 48 + 24].copy_from_slice(&13_u64.to_le_bytes());
        bytes[0x300 + 72 + 8..0x300 + 72 + 16].copy_from_slice(&0x400120_u64.to_le_bytes());
        bytes[0x300 + 72 + 16..0x300 + 72 + 24].copy_from_slice(&11_u64.to_le_bytes());
        bytes[0x3c0 + 48 + 8..0x3c0 + 48 + 16].copy_from_slice(&0x400130_u64.to_le_bytes());
        bytes[0x3c0 + 48 + 16..0x3c0 + 48 + 24].copy_from_slice(&1_u64.to_le_bytes());
        let binary_id = import_fixture(root, &bytes);
        let open = opener(root, &binary_id);
        let session = Session::new(root, &binary_id, &open);
        let answer = find_string(
            &session,
            &StringSearch {
                text: "Hello, zword!".to_owned(),
                ignore_case: false,
                exact: true,
            },
            0,
            8,
            8,
        )
        .unwrap();
        assert_eq!(answer["total"], 1, "{answer}");
        let holder = &answer["strings"][0]["functions"][0];
        assert_eq!(holder["address"], "0x400100");
        assert_eq!(holder["direct_callers"][0]["address"], "0x400110");
        assert_eq!(
            holder["direct_callers"][0]["call_sites"],
            json!(["0x400110"])
        );
        assert_eq!(holder["direct_callers"][0]["via"], json!(["call"]));
        assert_eq!(holder["direct_callers"][0]["inferred"], true);
        assert_eq!(holder["direct_callers"][1]["address"], "0x400120");
        assert_eq!(holder["direct_callers_truncated"], false);
        let shared = &holder["shared_direct_callees"];
        assert_eq!(shared["status"], "partial", "{shared}");
        assert_eq!(shared["total_found"], 1, "{shared}");
        assert_eq!(shared["callers_scanned"], 2);
        assert_eq!(shared["rows"][0]["address"], "0x400130");
        assert_eq!(shared["rows"][0]["shared_by"], 2);
        assert_eq!(
            shared["rows"][0]["callers"][0]["call_sites"],
            json!(["0x400115"])
        );
        assert_eq!(
            shared["rows"][0]["callers"][1]["call_sites"],
            json!(["0x400125"])
        );
        assert_eq!(shared["rows"][0]["inferred"], true);
        assert_eq!(shared["index_complete"], false);
        let index = session.functions(0, 1).unwrap().unwrap();
        let refs = session
            .references(&index, 0, 1, &|_| json!({}))
            .unwrap()
            .unwrap();
        let complete_preview = shared_direct_callees(
            &index,
            refs.as_ref(),
            0x400100,
            holder["direct_callers"].as_array().unwrap(),
            false,
            true,
        );
        assert_eq!(complete_preview["status"], "complete", "{complete_preview}");
        assert_eq!(complete_preview["index_complete"], true);
        assert_eq!(complete_preview["rows"][0]["address"], "0x400130");
        assert!(answer["next"].as_str().unwrap().contains("callers"));
        let brief = brief::answer(Tool::FindString, answer.clone(), false);
        assert_eq!(
            brief["strings"][0]["functions"][0]["direct_callers"][0]["address"],
            "0x400110"
        );
        assert_eq!(
            brief["strings"][0]["functions"][0]["shared_direct_callees"]["rows"][0]["address"],
            "0x400130"
        );
        assert!(brief["next"].as_str().unwrap().contains("direct_callers"));

        // A broad string search keeps its established bounded row shape.
        let broad = find_string(
            &session,
            &StringSearch {
                text: "Hello".to_owned(),
                ignore_case: false,
                exact: false,
            },
            0,
            8,
            8,
        )
        .unwrap();
        assert!(
            broad["strings"][0]["functions"][0]
                .get("direct_callers")
                .is_none()
        );
        let broad_brief = brief::answer(Tool::FindString, broad, false);
        assert!(broad_brief.get("next").is_none());
    }

    const SELECTOR_HOLDER: u64 = 0x1040;
    const SELECTOR_TABLE: u64 = 0x10a0;
    const SELECTOR_CALLER_A: u64 = 0x1100;
    const SELECTOR_CALLER_B: u64 = 0x1120;
    const SELECTOR_CHAIN: u64 = 0x1140;
    const SELECTOR_LEAF: u64 = 0x11c0;
    const SELECTOR_OTHER: u64 = 0x11d0;
    const SELECTOR_DECOY: u64 = 0x11e0;
    const SELECTOR_STRINGS: u64 = 0x1200;

    /// A sectionless x86-64 ELF (`fixtures::elf64_code`, code at 0x1000)
    /// whose function at 0x1040 maps a code to a message through a
    /// four-entry jump table at 0x10a0. Case index 2 returns
    /// "selector message two".
    ///
    /// | address | function                                                |
    /// |---------|---------------------------------------------------------|
    /// | 0x1000  | start: calls both callers, the decoy and every hop      |
    /// | 0x1040  | holder: `cmp edi, 3; ja; mov eax, edi; lea rdx, [table]`|
    /// |         | `movsxd rax, [rdx+rax*4]; add rax, rdx; jmp rax`        |
    /// | 0x1100  | caller A: `call hop 0; call holder; ret`                |
    /// | 0x1120  | caller B: the same                                      |
    /// | 0x1140  | hop 0, then one hop every 16 bytes: `call next; ret`;   |
    /// |         | hop 1 is `jmp next`. The last hop calls the leaf and    |
    /// |         | the other store.                                        |
    /// | 0x11c0  | leaf: `mov dword ptr [rdi+30h], K; ret`                 |
    /// | 0x11d0  | other: `mov dword ptr [rdi+30h], K-1; ret`              |
    /// | 0x11e0  | decoy: the leaf's store, called only from start         |
    ///
    /// K is the selector value of case index 2: 2, or 3 when `biased`
    /// makes the holder start with `lea eax, [rdi-1]; cmp eax, 3`.
    fn selector_fixture(hops: u64, biased: bool) -> Vec<u8> {
        const BASE: u64 = 0x1000;
        fn put(code: &mut [u8], at: u64, bytes: &[u8]) -> u64 {
            let offset = (at - BASE) as usize;
            code[offset..offset + bytes.len()].copy_from_slice(bytes);
            at + bytes.len() as u64
        }
        // An instruction that ends in a rel32 to `target`.
        fn relative(code: &mut [u8], at: u64, opcode: &[u8], target: u64) -> u64 {
            let next = at + opcode.len() as u64 + 4;
            put(code, at, opcode);
            put(
                code,
                at + opcode.len() as u64,
                &(target.wrapping_sub(next) as u32).to_le_bytes(),
            )
        }
        assert!((2..=8).contains(&hops));
        let mut code = vec![0xcc_u8; 0x300];
        let c = &mut code;
        let hop = |index: u64| SELECTOR_CHAIN + 0x10 * index;

        // start
        let mut at = relative(c, BASE, &[0xe8], SELECTOR_CALLER_A);
        at = relative(c, at, &[0xe8], SELECTOR_CALLER_B);
        at = relative(c, at, &[0xe8], SELECTOR_DECOY);
        for index in 0..hops {
            at = relative(c, at, &[0xe8], hop(index));
        }
        put(c, at, &[0xc3]);

        // holder
        let mut at = SELECTOR_HOLDER;
        let default_branch;
        if biased {
            at = put(c, at, &[0x8d, 0x47, 0xff]); // lea eax, [rdi-1]
            at = put(c, at, &[0x83, 0xf8, 0x03]); // cmp eax, 3
            default_branch = at;
            at = put(c, at, &[0x77, 0x00]); // ja default
        } else {
            at = put(c, at, &[0x83, 0xff, 0x03]); // cmp edi, 3
            default_branch = at;
            at = put(c, at, &[0x77, 0x00]); // ja default
            at = put(c, at, &[0x89, 0xf8]); // mov eax, edi
        }
        at = relative(c, at, &[0x48, 0x8d, 0x15], SELECTOR_TABLE); // lea rdx, [table]
        at = put(c, at, &[0x48, 0x63, 0x04, 0x82]); // movsxd rax, [rdx+rax*4]
        at = put(c, at, &[0x48, 0x01, 0xd0]); // add rax, rdx
        at = put(c, at, &[0xff, 0xe0]); // jmp rax
        for case in 0..4_u64 {
            put(
                c,
                SELECTOR_TABLE + 4 * case,
                &(at.wrapping_sub(SELECTOR_TABLE) as u32).to_le_bytes(),
            );
            // lea rax, [message]; ret
            at = relative(c, at, &[0x48, 0x8d, 0x05], SELECTOR_STRINGS + 0x20 * case);
            at = put(c, at, &[0xc3]);
        }
        put(c, default_branch + 1, &[(at - (default_branch + 2)) as u8]);
        put(c, at, &[0x31, 0xc0, 0xc3]); // xor eax, eax; ret

        // callers
        for caller in [SELECTOR_CALLER_A, SELECTOR_CALLER_B] {
            let at = relative(c, caller, &[0xe8], hop(0));
            let at = relative(c, at, &[0xe8], SELECTOR_HOLDER);
            put(c, at, &[0xc3]);
        }
        // hops
        for index in 0..hops {
            let at = hop(index);
            if index + 1 == hops {
                let at = relative(c, at, &[0xe8], SELECTOR_LEAF);
                let at = relative(c, at, &[0xe8], SELECTOR_OTHER);
                put(c, at, &[0xc3]);
            } else if index == 1 {
                relative(c, at, &[0xe9], hop(index + 1));
            } else {
                let at = relative(c, at, &[0xe8], hop(index + 1));
                put(c, at, &[0xc3]);
            }
        }
        let value: u8 = if biased { 3 } else { 2 };
        // mov dword ptr [rdi+30h], imm32; ret
        for (function, stored) in [
            (SELECTOR_LEAF, value),
            (SELECTOR_OTHER, value - 1),
            (SELECTOR_DECOY, value),
        ] {
            let at = put(c, function, &[0xc7, 0x47, 0x30, stored, 0, 0, 0]);
            put(c, at, &[0xc3]);
        }
        for (case, text) in ["zero", "one", "two", "three"].into_iter().enumerate() {
            let at = SELECTOR_STRINGS + 0x20 * case as u64;
            let at = put(c, at, format!("selector message {text}").as_bytes());
            put(c, at, &[0]);
        }
        fixtures::elf64_code(&code)
    }

    fn selector_answer(root: &Path, bytes: &[u8]) -> (String, Value) {
        let binary_id = import_fixture(root, bytes);
        let answer = {
            let open = opener(root, &binary_id);
            let session = Session::new(root, &binary_id, &open);
            find_string(
                &session,
                &StringSearch {
                    text: "selector message two".to_owned(),
                    ignore_case: false,
                    exact: true,
                },
                0,
                8,
                8,
            )
            .unwrap()
        };
        (binary_id, answer)
    }

    #[test]
    fn exact_string_selected_by_a_switch_case_lists_reachable_selector_stores() {
        let scratch = fixtures::Scratch::new("onecall-selector-stores");
        let root = &scratch.0;
        // Callers reach the leaf over three hops, the second a tail jump.
        let (binary_id, answer) = selector_answer(root, &selector_fixture(3, false));
        assert_eq!(answer["total"], 1, "{answer}");
        let holder = &answer["strings"][0]["functions"][0];
        assert_eq!(holder["address"], "0x1040", "{answer}");
        let selector = &holder["selector"];
        assert_eq!(selector["status"], "detected", "{selector}");
        assert_eq!(selector["values"], json!(["0x2"]));
        assert_eq!(selector["basis"], "jump_table_entry");
        assert_eq!(selector["table_entries"][0]["index"], 2);
        assert_eq!(selector["table_entries"][0]["entry_address"], "0x10a8");
        assert_eq!(
            selector["table_entries"][0]["selects"],
            selector["sites"][0]
        );
        assert_eq!(selector["value_minus_index"], 0);
        assert_eq!(selector["origin"]["kind"], "register_at_function_entry");
        assert_eq!(selector["origin"]["register"], "rdi");
        assert_eq!(selector["cases_in_switch"], 4);

        let stores = &holder["selector_stores"];
        assert_eq!(stores["status"], "partial", "{stores}");
        assert_eq!(stores["total_found"], 1, "{stores}");
        assert_eq!(stores["functions_found"], 1);
        // Two callers, three hops, the leaf and the other store.
        assert_eq!(stores["functions_visited"], 7);
        assert_eq!(stores["callers_walked"], 2);
        let row = &stores["rows"][0];
        assert_eq!(row["address"], "0x11c0", "{stores}");
        assert_eq!(row["stores"][0]["address"], "0x11c0");
        assert_eq!(row["stores"][0]["bytes"], "c7473002000000");
        assert_eq!(row["stores"][0]["text"], "mov dword ptr [rdi+30h],2");
        assert_eq!(row["stores"][0]["width_bits"], 32);
        assert_eq!(row["stores"][0]["displacement"], "0x30");
        assert_eq!(row["stores"][0]["base"], "rdi");
        // The sibling function stores case 1 to the same field.
        assert_eq!(row["other_switch_values_at_field"], 1);
        let linkage = &row["linkage"];
        assert_eq!(linkage["inferred"], true);
        assert_eq!(linkage["depth"], 4);
        assert_eq!(linkage["reached_from"], 2);
        assert_eq!(
            linkage["path"],
            json!([
                {"from": "0x1100", "site": "0x1100", "to": "0x1140", "via": "call"},
                {"from": "0x1140", "site": "0x1140", "to": "0x1150", "via": "call"},
                {"from": "0x1150", "site": "0x1150", "to": "0x1160", "via": "tail_jump"},
                {"from": "0x1160", "site": "0x1160", "to": "0x11c0", "via": "call"},
            ])
        );
        // The decoy holds the same store but no caller of the holder
        // reaches it: it is not listed.
        assert!(!stores.to_string().contains("0x11e0"), "{stores}");
        assert!(
            stores["note"]
                .as_str()
                .unwrap()
                .contains("may be unrelated")
        );
        assert!(
            answer["next"]
                .as_str()
                .unwrap()
                .starts_with("functions[].selector")
        );

        // With complete indexes and nothing cut the trace is complete.
        let open = opener(root, &binary_id);
        let session = Session::new(root, &binary_id, &open);
        let index = session.functions(0, 1).unwrap().unwrap();
        let refs = session
            .references(&index, 0, 1, &|_| json!({}))
            .unwrap()
            .unwrap();
        let (_, image) = session.image().unwrap().as_ref().unwrap();
        let crate::selector_trace::Detection::Found(selector) =
            crate::selector_trace::detect(image, SELECTOR_HOLDER, &[0x1067])
        else {
            panic!("the case selects the site");
        };
        let walk = |callers: &[u64], stop: &dyn Fn() -> bool| {
            crate::selector_trace::walk(&crate::selector_trace::Walk {
                index: &index,
                refs: refs.as_ref(),
                image,
                holder: SELECTOR_HOLDER,
                callers,
                callers_truncated: false,
                index_complete: true,
                selector: &selector,
                stop,
                brief: &|function| brief(&index, function),
            })
        };
        let complete = walk(&[SELECTOR_CALLER_A, SELECTOR_CALLER_B], &|| false);
        assert_eq!(complete["status"], "complete", "{complete}");
        assert!(complete.get("partial_reasons").is_none());
        assert_eq!(complete["rows"][0]["address"], "0x11c0");
        // A spent budget stops before any function is read, and says so.
        let stopped = walk(&[SELECTOR_CALLER_A], &|| true);
        assert_eq!(stopped["status"], "partial", "{stopped}");
        assert_eq!(stopped["partial_reasons"], json!(["budget"]));
        assert_eq!(stopped["functions_visited"], 0);
        assert_eq!(stopped["rows"], json!([]));

        // The brief answer keeps the selector, the store and its path.
        let brief = brief::answer(Tool::FindString, answer.clone(), false);
        let function = &brief["strings"][0]["functions"][0];
        assert_eq!(function["selector"]["values"], json!(["0x2"]));
        assert_eq!(
            function["selector"]["table_entries"],
            json!([{"value": "0x2", "entry_address": "0x10a8"}])
        );
        let brief_row = &function["selector_stores"]["rows"][0];
        assert_eq!(brief_row["address"], "0x11c0", "{brief}");
        assert_eq!(
            brief_row["stores"],
            json!([{
                "address": "0x11c0",
                "bytes": "c7473002000000",
                "text": "mov dword ptr [rdi+30h],2",
            }])
        );
        assert_eq!(brief_row["linkage"]["path"], linkage["path"]);
        assert_eq!(brief_row["linkage"]["inferred"], true);
        assert!(function["selector_stores"].get("note").is_none());
        assert!(function["selector_stores"].get("limits").is_none());
        assert!(
            brief["next"]
                .as_str()
                .unwrap()
                .contains("selector_stores lists observed instructions")
        );
        assert_eq!(function["direct_callers"][0]["address"], "0x1100");
    }

    #[test]
    fn selector_value_follows_a_constant_adjustment_before_the_guard() {
        let scratch = fixtures::Scratch::new("onecall-selector-bias");
        let (_, answer) = selector_answer(&scratch.0, &selector_fixture(2, true));
        let holder = &answer["strings"][0]["functions"][0];
        let selector = &holder["selector"];
        // `lea eax, [rdi-1]`: table index 2 is the value 3 of rdi.
        assert_eq!(selector["status"], "detected", "{answer}");
        assert_eq!(selector["values"], json!(["0x3"]));
        assert_eq!(selector["table_entries"][0]["index"], 2);
        assert_eq!(selector["value_minus_index"], 1);
        assert_eq!(selector["origin"]["register"], "rdi");
        assert_eq!(selector["origin"]["adjusted_at"], json!(["0x1040"]));
        let stores = &holder["selector_stores"];
        assert_eq!(stores["rows"][0]["address"], "0x11c0", "{stores}");
        assert_eq!(stores["rows"][0]["stores"][0]["value"], "0x3");
        assert_eq!(stores["rows"][0]["linkage"]["depth"], 3);
        assert_eq!(stores["total_found"], 1);
    }

    #[test]
    fn every_switch_case_that_selects_the_string_site_is_reported() {
        let scratch = fixtures::Scratch::new("onecall-selector-alias");
        let mut bytes = selector_fixture(3, false);
        // The code is at file offset 0x100 for address 0x1000. Table entry
        // 3 (0x10ac) repeats entry 2 (0x10a8): both cases return the string.
        let entry = bytes[0x1a8..0x1ac].to_vec();
        bytes[0x1ac..0x1b0].copy_from_slice(&entry);
        let (_, answer) = selector_answer(&scratch.0, &bytes);
        let holder = &answer["strings"][0]["functions"][0];
        let selector = &holder["selector"];
        assert_eq!(selector["values"], json!(["0x2", "0x3"]), "{answer}");
        assert_eq!(selector["table_entries"][1]["entry_address"], "0x10ac");
        assert_eq!(
            selector["table_entries"][0]["selects"],
            selector["table_entries"][1]["selects"]
        );
        let stores = &holder["selector_stores"];
        assert_eq!(stores["values"], json!(["0x2", "0x3"]));
        assert_eq!(stores["rows"][0]["address"], "0x11c0", "{stores}");
        assert_eq!(stores["rows"][0]["stores"][0]["value"], "0x2");
    }

    #[test]
    fn selector_store_walk_stops_at_its_depth_limit_and_reports_it() {
        let scratch = fixtures::Scratch::new("onecall-selector-depth");
        // Eight hops put the leaf nine edges below a caller.
        let (_, answer) = selector_answer(&scratch.0, &selector_fixture(8, false));
        let holder = &answer["strings"][0]["functions"][0];
        assert_eq!(holder["selector"]["values"], json!(["0x2"]), "{answer}");
        let stores = &holder["selector_stores"];
        assert_eq!(stores["status"], "partial", "{stores}");
        assert_eq!(stores["rows"], json!([]));
        assert_eq!(stores["total_found"], 0);
        assert!(
            stores["partial_reasons"]
                .as_array()
                .unwrap()
                .contains(&json!("depth")),
            "{stores}"
        );
        assert_eq!(stores["limits"]["depth"], 6);
        // Two callers and the six hops within the limit.
        assert_eq!(stores["functions_visited"], 8);
        // No store is listed, so the hint does not point at any.
        assert!(!answer["next"].as_str().unwrap().contains("selector_stores"));
        let brief = brief::answer(Tool::FindString, answer.clone(), false);
        assert!(brief["next"].as_str().unwrap().starts_with("Inspect"));
    }

    /// `find_string` of a string no instruction addresses, in a fixture
    /// of `crate::data_refs::fixtures`. Returns the answer and its row.
    fn data_record_answer(root: &Path, bytes: &[u8], text: &str) -> (Value, String) {
        let binary_id = import_fixture(root, bytes);
        let open = opener(root, &binary_id);
        let session = Session::new(root, &binary_id, &open);
        let answer = find_string(
            &session,
            &StringSearch {
                text: text.to_owned(),
                ignore_case: false,
                exact: true,
            },
            0,
            8,
            8,
        )
        .unwrap();
        drop(session);
        drop(open);
        (answer, binary_id)
    }

    fn field<'a>(row: &'a Value, offset: i64) -> &'a Value {
        row["record_fields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|field| field["offset"] == offset)
            .unwrap_or_else(|| panic!("no field at {offset}: {row}"))
    }

    #[test]
    fn find_string_lists_the_data_record_of_an_elf_string_no_code_addresses() {
        let scratch = fixtures::Scratch::new("onecall-data-record-elf");
        let root = &scratch.0;
        let (answer, binary_id) = data_record_answer(
            root,
            &crate::data_refs::fixtures::elf_record(),
            "table_entry",
        );
        let string = &answer["strings"][0];
        assert_eq!(string["address"], "0x600240", "{answer}");
        assert_eq!(string["references_state"], "none");
        // The record word only: the unaligned copy in .rodata and the copy
        // in the unloaded .comment are not pointers.
        assert_eq!(string["data_references_state"], "found", "{answer}");
        assert_eq!(string["data_references_total"], 1);
        assert_eq!(string["data_references_truncated"], false);
        let row = &string["data_references"][0];
        assert_eq!(row["address"], "0x7002a0");
        assert_eq!(row["section"], ".data");
        assert_eq!(row["file_offset"], 0x2a0);
        // ET_EXEC carries no relocation evidence for data words.
        assert_eq!(row["evidence"], "value_equality");
        let code = field(row, 8);
        assert_eq!(code["kind"], "code_pointer");
        assert_eq!(code["value"], "0x400110");
        assert_eq!(code["function_match"], "entry");
        assert_eq!(code["function"]["address"], "0x400110");
        assert!(code["function"]["name"].is_string(), "{code}");
        assert_eq!(field(row, 16)["kind"], "integer");
        assert_eq!(field(row, 16)["value"], "0x4");
        let doc = field(row, 24);
        assert_eq!(doc["kind"], "string_pointer");
        assert_eq!(doc["text"], "entry documentation");
        assert_eq!(field(row, -8)["kind"], "zero");
        // .data ends at 0x7002c0: no field past it; three words before.
        assert_eq!(row["record_fields"].as_array().unwrap().len(), 6, "{row}");
        let scan = &answer["data_reference_scan"];
        assert_eq!(scan["status"], "complete", "{scan}");
        assert_eq!(scan["relocation_filter"], "not_applicable");
        assert_eq!(scan["pointer_width"], 8);
        assert!(scan["note"].as_str().unwrap().contains("inferred"));
        assert!(
            answer["next"]
                .as_str()
                .unwrap()
                .starts_with("A string with data_references"),
            "{answer}"
        );

        // The brief answer keeps the record, its function and the hint.
        let brief = shaped(Tool::FindString, Detail::Brief, answer.clone(), false);
        let brief_row = &brief["strings"][0]["data_references"][0];
        assert_eq!(brief_row["address"], "0x7002a0", "{brief}");
        assert_eq!(field(brief_row, 8)["function"]["address"], "0x400110");
        assert_eq!(field(brief_row, 24)["text"], "entry documentation");
        assert!(brief["next"].as_str().unwrap().contains("record_fields"));

        // xrefs of the string address lists the same word.
        let open = opener(root, &binary_id);
        let session = Session::new(root, &binary_id, &open);
        let refs = xrefs(&session, &Subject::Address(0x600240), 0, 16).unwrap();
        assert_eq!(refs["data_references_state"], "found", "{refs}");
        assert_eq!(refs["data_references"][0]["address"], "0x7002a0");
        let brief = shaped(Tool::Xrefs, Detail::Brief, refs, false);
        assert_eq!(
            brief["data_references"][0]["address"], "0x7002a0",
            "{brief}"
        );

        // A string that code addresses is not scanned.
        let (hello, _) = data_record_answer(
            root,
            &crate::data_refs::fixtures::elf_record(),
            "Hello, zword!",
        );
        assert_eq!(hello["strings"][0]["references_state"], "found");
        assert!(hello["strings"][0].get("data_references").is_none());
        assert!(hello.get("data_reference_scan").is_none());
    }

    #[test]
    fn find_string_requires_pe_base_relocations_and_bounds_the_listed_words() {
        let scratch = fixtures::Scratch::new("onecall-data-record-pe");
        let root = &scratch.0;
        let bytes = crate::data_refs::fixtures::pe_record();
        let (answer, _) = data_record_answer(root, &bytes, "Hello from PE");
        let string = &answer["strings"][0];
        assert_eq!(string["references_state"], "none", "{answer}");
        assert_eq!(string["data_references_total"], 1, "{answer}");
        let row = &string["data_references"][0];
        assert_eq!(row["address"], "0x140002080");
        assert_eq!(row["section"], ".rdata");
        assert_eq!(row["evidence"], "relocation");
        assert_eq!(row["relocation"], "pe_base_relocation");
        let code = field(row, 8);
        assert_eq!(code["kind"], "code_pointer");
        assert_eq!(code["value"], "0x140001000");
        assert_eq!(code["relocation"], "pe_base_relocation");
        assert_eq!(field(row, 16)["kind"], "integer");
        assert_eq!(field(row, 24)["text"], "entry documentation");
        // The word at +32 equals the string's address but no base
        // relocation names it: an integer, and rejected as a reference.
        assert_eq!(field(row, 32)["kind"], "integer");
        assert_eq!(field(row, 32)["value"], "0x140002000");
        let scan = &answer["data_reference_scan"];
        assert_eq!(scan["relocation_filter"], "required", "{scan}");
        assert_eq!(scan["rejected_without_relocation"], 1);

        // Six relocated words: four listed, all counted.
        let mut many = bytes.clone();
        for (index, at) in [0x4b0_usize, 0x4b8, 0x4c0, 0x4c8, 0x4d0]
            .into_iter()
            .enumerate()
        {
            many[at..at + 8].copy_from_slice(&0x1_4000_2000_u64.to_le_bytes());
            let entry = (10_u16 << 12) | (at as u16 - 0x400);
            many[0x60e + index * 2..0x610 + index * 2].copy_from_slice(&entry.to_le_bytes());
        }
        many[0x604..0x608].copy_from_slice(&24_u32.to_le_bytes());
        many[0x98 + 112 + 44..0x98 + 112 + 48].copy_from_slice(&24_u32.to_le_bytes());
        let (answer, binary_id) = data_record_answer(root, &many, "Hello from PE");
        let string = &answer["strings"][0];
        assert_eq!(string["data_references_total"], 6, "{answer}");
        assert_eq!(
            string["data_references"].as_array().unwrap().len(),
            FIND_STRING_DATA_REFERENCES
        );
        assert_eq!(string["data_references_truncated"], true);

        // A spent budget stops the scan between ranges and says so.
        let snapshot = store::open_snapshot(root, &binary_id).unwrap();
        let image = Image::open(&snapshot).unwrap();
        let scan = crate::data_refs::scan(root, &snapshot, &image, &[0x1_4000_2000], &|| true);
        assert!(scan.stopped && !scan.complete());
        assert_eq!(data_scan_json(&scan)["status"], "partial");
    }

    #[test]
    fn find_string_reads_mach_o_chained_rebases_for_data_records() {
        use crate::data_refs::fixtures::{MACHO_BASE, macho_record};
        let scratch = fixtures::Scratch::new("onecall-data-record-macho");
        let root = &scratch.0;
        let (answer, _) = data_record_answer(root, &macho_record(), "table_entry");
        let string = &answer["strings"][0];
        assert_eq!(string["address"], hex(MACHO_BASE + 0x2000), "{answer}");
        assert_eq!(string["data_references_total"], 1, "{answer}");
        let row = &string["data_references"][0];
        assert_eq!(row["address"], hex(MACHO_BASE + 0x4000));
        assert_eq!(row["section"], "__DATA_CONST,__const");
        assert_eq!(row["relocation"], "macho_rebase");
        // The record starts its section: no field before it.
        assert!(
            row["record_fields"]
                .as_array()
                .unwrap()
                .iter()
                .all(|field| field["offset"].as_i64().unwrap() > 0),
            "{row}"
        );
        let code = field(row, 8);
        assert_eq!(code["kind"], "code_pointer");
        assert_eq!(code["value"], hex(MACHO_BASE + 0x1000));
        assert_eq!(code["section"], "__TEXT,__text");
        assert_eq!(field(row, 16)["value"], "0x4");
        assert_eq!(field(row, 24)["text"], "entry documentation");
        // A plain word equal to the address, which no fixup writes.
        assert_eq!(field(row, 32)["kind"], "integer");
        assert_eq!(
            answer["data_reference_scan"]["rejected_without_relocation"],
            1
        );
        assert_eq!(
            answer["data_reference_scan"]["relocation_filter"],
            "required"
        );
    }

    #[test]
    fn string_holder_without_a_switch_emits_no_selector() {
        let scratch = fixtures::Scratch::new("onecall-selector-absent");
        let root = &scratch.0;
        let bytes = crate::quick_refs::tests::elf_with_go_string(0x600200, 13);
        let binary_id = import_fixture(root, &bytes);
        let open = opener(root, &binary_id);
        let session = Session::new(root, &binary_id, &open);
        let answer = find_string(
            &session,
            &StringSearch {
                text: "Hello, zword!".to_owned(),
                ignore_case: false,
                exact: true,
            },
            0,
            8,
            8,
        )
        .unwrap();
        let holder = &answer["strings"][0]["functions"][0];
        assert_eq!(holder["address"], "0x400100", "{answer}");
        assert_eq!(holder["selector"]["status"], "not_detected");
        assert_eq!(holder["selector"]["reason"], "no_jump_table");
        assert!(holder.get("selector_stores").is_none());
        let brief = brief::answer(Tool::FindString, answer, false);
        let function = &brief["strings"][0]["functions"][0];
        assert!(function.get("selector").is_none(), "{brief}");
        assert!(function.get("selector_stores").is_none());
    }

    /// The fixture's `.data` moved to file 0x800 (address 0x700800, 0x400
    /// bytes) holds a Go-style run longer than the index's 256-byte prefix:
    /// "GODEBUG: value \"", 300 `y`, "allowmultiplevcs", 20 `z`. `main`
    /// addresses its first piece (length 16). A table slot at 0x700b00 holds
    /// the address of "allowmultiple", a slice header at 0x700b10 holds the
    /// slot's address, and `helper` (0x400110, `lea rax, [rip+...]; ret`)
    /// addresses the slice header.
    fn elf_with_long_go_run() -> (Vec<u8>, u64) {
        let mut b = crate::quick_refs::tests::elf_with_go_string(0x700800, 16);
        b.resize(0xc00, 0);
        let put64 = |b: &mut Vec<u8>, at: usize, value: u64| {
            b[at..at + 8].copy_from_slice(&value.to_le_bytes())
        };
        let run = format!(
            "GODEBUG: value \"{}allowmultiplevcs{}",
            "y".repeat(300),
            "z".repeat(20)
        );
        b[0x800..0x800 + run.len()].copy_from_slice(run.as_bytes());
        let found = 0x700800 + 16 + 300;
        put64(&mut b, 0xb00, found);
        put64(&mut b, 0xb10, 0x700b00);
        let disp = (0x700b10_u64 - 0x400117) as u32;
        let mut helper = vec![0x48, 0x8d, 0x05];
        helper.extend_from_slice(&disp.to_le_bytes());
        helper.push(0xc3);
        b[0x110..0x118].copy_from_slice(&helper);
        // st_size of helper, the Rust name and exported_fn.
        for at in [0x300 + 24 + 16, 0x300 + 72 + 16, 0x3c0 + 48 + 16] {
            put64(&mut b, at, 8);
        }
        // The R+W PT_LOAD and the .data header.
        let phdr = 0x40 + 2 * 56;
        put64(&mut b, phdr + 8, 0x800);
        for field in [16, 24] {
            put64(&mut b, phdr + field, 0x700800);
        }
        for field in [32, 40] {
            put64(&mut b, phdr + field, 0x400);
        }
        let data = 0x500 + 3 * 64;
        put64(&mut b, data + 16, 0x700800);
        put64(&mut b, data + 24, 0x800);
        put64(&mut b, data + 32, 0x400);
        (b, found)
    }

    #[test]
    fn find_string_matches_inside_long_runs_and_follows_pointer_slots() {
        let scratch = fixtures::Scratch::new("onecall-inside-run");
        let root = &scratch.0;
        let (bytes, found) = elf_with_long_go_run();
        let binary_id = import_fixture(root, &bytes);
        let open = opener(root, &binary_id);
        let session = || Session::new(root, &binary_id, &open);
        let search = |text: &str, ignore_case: bool, exact: bool| StringSearch {
            text: text.to_owned(),
            ignore_case,
            exact,
        };
        let answer =
            find_string(&session(), &search("allowmultiple", false, false), 0, 8, 8).unwrap();
        assert_eq!(
            (
                answer["total"].clone(),
                answer["indexed_total"].clone(),
                answer["inside_run_total"].clone()
            ),
            (json!(1), json!(0), json!(1)),
            "{answer}"
        );
        assert_eq!(answer["inside_runs"]["status"], "complete", "{answer}");
        let row = &answer["strings"][0];
        assert_eq!(row["evidence"], "inside_run");
        assert_eq!(row["address"], hex(found));
        assert_eq!(row["text"], format!("allowmultiplevcs{}", "z".repeat(20)));
        assert_eq!(row["extent"], "run_end");
        assert_eq!(row["text_truncated"], false);
        assert_eq!(row["match"]["offset_in_run"], 316);
        assert_eq!(row["match"]["bytes"], 13);
        assert_eq!(row["run"]["address"], "0x700800");
        assert_eq!(row["run"]["referenced_addresses"], 1);
        assert_eq!(row["run"]["concatenated_blob"], false);
        assert_eq!(row["piece"]["start"], "0x700800");
        assert_eq!(row["references_state"], "none");
        assert_eq!(
            row["pointer_slots"],
            json!([
                {"slot": "0x700b00", "level": 1, "holds": hex(found), "references_total": 0},
                {"slot": "0x700b10", "level": 2, "holds": "0x700b00", "references_total": 1},
            ])
        );
        let functions = row["functions"].as_array().unwrap();
        assert_eq!(functions.len(), 1, "{row}");
        assert_eq!(functions[0]["address"], "0x400110");
        assert_eq!(functions[0]["via"], "pointer");
        assert_eq!(
            functions[0]["pointer_chain"],
            json!(["0x700b00", "0x700b10"])
        );
        assert_eq!(functions[0]["sites"], json!(["0x400110"]));

        let compact = shaped(Tool::FindString, Detail::Brief, answer.clone(), true);
        let compact_row = &compact["strings"][0];
        assert_eq!(compact_row["references_total"], 0);
        assert_eq!(
            compact_row["functions_by_basis"],
            json!({
                "holding_references": 0, "via_pointer": 1,
            })
        );
        assert_eq!(
            compact_row["pointer_slots"],
            json!([
                {"slot": "0x700b00", "level": 1, "references_total": 0},
                {"slot": "0x700b10", "level": 2, "references_total": 1},
            ]),
        );
        assert_eq!(compact_row["functions"][0]["via"], "pointer");
        assert!(compact_row["functions"][0].get("sites").is_none());
        assert_eq!(
            compact_row["functions"][0]["pointer_chain"],
            json!(["0x700b00", "0x700b10"])
        );

        // Letters compare without ASCII case on request.
        let folded =
            find_string(&session(), &search("ALLOWMULTIPLE", true, false), 0, 8, 8).unwrap();
        assert_eq!(folded["strings"][0]["address"], hex(found), "{folded}");
        // An exact match is a whole string, never a piece of a run.
        let exact =
            find_string(&session(), &search("allowmultiple", false, true), 0, 8, 8).unwrap();
        assert_eq!(exact["total"], 0, "{exact}");
        assert!(exact.get("substring_candidates").is_none());
        let mcp =
            find_string_with_substrings(&session(), &search("allowmultiple", false, true), 0, 8, 8)
                .unwrap();
        assert_eq!(mcp["strings"], json!([]));
        assert_eq!(mcp["next_offset"], Value::Null);
        assert_eq!(mcp["total"], 0);
        assert_eq!(mcp["status"], exact["status"]);
        let preview = &mcp["substring_candidates"];
        assert_eq!(preview["match"], "substring");
        assert_eq!(preview["strings"], answer["strings"]);
        assert_eq!(preview["inside_runs"], answer["inside_runs"]);
        let compact = shaped(Tool::FindString, Detail::Brief, mcp, true);
        let preview = &compact["substring_candidates"];
        assert_eq!(preview["match"], "substring");
        assert_eq!(&preview["strings"][0], compact_row);
        // Text inside the stored prefix is the index row's own: no second row.
        let prefix = find_string(&session(), &search("GODEBUG", false, false), 0, 8, 8).unwrap();
        assert_eq!(prefix["inside_run_total"], 0, "{prefix}");
        assert_eq!(prefix["indexed_total"], 1);
        // A repeated letter counts once per query length, from the prefix on:
        // `y` runs over bytes 16..316, the prefix ends at 256.
        let ys = find_string(&session(), &search("yyyyyyyyyy", false, false), 0, 2, 8).unwrap();
        assert_eq!(ys["inside_run_total"], 6, "{ys}");
        assert_eq!(ys["strings"][1]["match"]["offset_in_run"], 256);
        assert_eq!(ys["next_offset"], 2);
        let preview =
            find_string_with_substrings(&session(), &search("yyyyyyyyyy", false, true), 0, 2, 8)
                .unwrap();
        assert_eq!(preview["next_offset"], Value::Null);
        assert_eq!(preview["substring_candidates"]["strings"], ys["strings"]);
        assert_eq!(preview["substring_candidates"]["next_offset"], 2);
        assert_eq!(preview["substring_candidates"]["total"], 7);
        let capped =
            find_string_with_substrings(&session(), &search("yyyyyyyyyy", false, true), 0, 8, 8)
                .unwrap();
        assert_eq!(
            capped["substring_candidates"]["strings"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
        assert_eq!(capped["substring_candidates"]["next_offset"], 3);
        let last = find_string(&session(), &search("yyyyyyyyyy", false, false), 6, 2, 8).unwrap();
        assert_eq!(last["strings"].as_array().unwrap().len(), 1, "{last}");
        assert_eq!(last["next_offset"], Value::Null);
        assert!(find_string(&session(), &search("yyyyyyyyyy", false, false), 8, 2, 8).is_err());
    }

    #[test]
    fn a_name_that_is_also_hexadecimal_is_never_taken_as_an_address() {
        // The image maps code at 0x1000..0x1010: an entry that calls a
        // second function at 0x100a, `call 0x100a; ret; (4 nop); ret; ...`.
        // `add` is the number 0xadd and `1005` is an address inside the
        // entry, but neither is the name of anything in this image.
        let code = [
            0xe8, 0x05, 0x00, 0x00, 0x00, 0xc3, 0x90, 0x90, 0x90, 0x90, 0xc3, 0x90, 0x90, 0x90,
            0x90, 0x90,
        ];
        let scratch = fixtures::Scratch::new("onecall-hexname");
        let root = &scratch.0;
        let binary_id = import_fixture(root, &fixtures::elf64_code(&code));
        let open = opener(root, &binary_id);
        let session = || Session::new(root, &binary_id, &open);
        for text in ["add", "1005", "dead"] {
            let subject = parse_subject(text).unwrap();
            assert!(matches!(&subject, Subject::Name(name) if name == text));
            let address = format!("0x{text}");
            for result in [
                decompile(&session(), &subject, DecompileOptions::default()).unwrap(),
                xrefs(&session(), &subject, 0, 8).unwrap(),
                call_graph(&session(), &subject, false, 0, 8).unwrap(),
                call_graph(&session(), &subject, true, 0, 8).unwrap(),
            ] {
                assert_eq!(result["status"], "not_found", "{text}: {result}");
                assert_eq!(result["name"], text);
                assert_eq!(result["if_address"]["address"], address.as_str());
                assert!(result.get("pseudocode").is_none());
                assert!(result.get("references").is_none());
            }
        }
        // Text that is not a number carries no address reading.
        let other = xrefs(&session(), &Subject::Name("ghost".to_owned()), 0, 8).unwrap();
        assert_eq!(other["status"], "not_found");
        assert!(other.get("if_address").is_none());
        // Written with 0x, the same digits are an address inside the entry.
        let inside = decompile(
            &session(),
            &parse_subject("0x1005").unwrap(),
            DecompileOptions::default(),
        )
        .unwrap();
        assert_eq!(inside["address"], "0x1000");
        assert_eq!(inside["address_match"], "body");
    }

    /// Issue #48: an address inside an x64 unwind fragment
    /// (`UNW_FLAG_CHAININFO`) is decompiled as the function its chained
    /// record names, from that function's entry, and the answer names the
    /// fragment. The fragment's own start still answers for the fragment.
    #[test]
    fn an_address_in_a_chained_unwind_fragment_decompiles_the_primary_function() {
        let mut pe = fixtures::pe64();
        let put32 = |bytes: &mut Vec<u8>, at: usize, value: u32| {
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        // .text (section header 0 at 0x188) grows to 0x20 bytes and .rdata
        // (header 1 at 0x1b0) to 0x200, so RVA 0x2100 is file offset 0x500.
        put32(&mut pe, 0x188 + 8, 0x20);
        put32(&mut pe, 0x1b0 + 8, 0x200);
        // Primary 0x1000..0x1006: mov eax, ecx; test edx, edx; je 0x100c.
        // Fragment 0x1006..0x100d: add eax, edx; imul eax, edx; nop; ret.
        pe[0x200..0x20d].copy_from_slice(&[
            0x89, 0xc8, 0x85, 0xd2, 0x74, 0x06, 0x01, 0xd0, 0x0f, 0xaf, 0xc2, 0x90, 0xc3,
        ]);
        // UNWIND_INFO version 1 without codes. The fragment's has flag 4
        // (UNW_FLAG_CHAININFO) in bits 3..8, and the primary's
        // RUNTIME_FUNCTION (begin, end, unwind RVA) follows it.
        pe[0x500..0x504].copy_from_slice(&[0x01, 0, 0, 0]);
        pe[0x510..0x514].copy_from_slice(&[0x01 | (4 << 3), 0, 0, 0]);
        for (at, value) in [(0x514, 0x1000), (0x518, 0x1006), (0x51c, 0x2100)] {
            put32(&mut pe, at, value);
        }
        // .pdata at RVA 0x2180 (data directory 3) with the two rows.
        for (at, value) in [
            (0x580, 0x1000),
            (0x584, 0x1006),
            (0x588, 0x2100),
            (0x58c, 0x1006),
            (0x590, 0x100d),
            (0x594, 0x2110),
        ] {
            put32(&mut pe, at, value);
        }
        put32(&mut pe, 0x98 + 112 + 24, 0x2180);
        put32(&mut pe, 0x98 + 112 + 28, 24);
        let scratch = fixtures::Scratch::new("onecall-chained-fragment");
        let root = &scratch.0;
        let binary_id = import_fixture(root, &pe);
        let open = opener(root, &binary_id);
        let session = || Session::new(root, &binary_id, &open);
        let decompiled = |address| {
            decompile(
                &session(),
                &Subject::Address(address),
                DecompileOptions::default(),
            )
            .unwrap()
        };
        let inside = decompiled(0x1_4000_1008);
        assert_eq!(inside["address"], "0x140001000", "{inside}");
        assert_eq!(inside["address_match"], "body", "{inside}");
        assert_eq!(inside["function"]["address"], "0x140001000", "{inside}");
        assert_eq!(inside["unwind_fragment"]["address"], "0x140001006");
        assert_eq!(inside["unwind_fragment"]["basis"], "pe_chained_unwind");
        // The brief answer keeps why the address moved.
        let brief = shaped(Tool::Decompile, Detail::Brief, inside.clone(), false);
        assert_eq!(brief["unwind_fragment"], inside["unwind_fragment"]);
        // The fragment's start is its own entry: it is decompiled alone.
        let start = decompiled(0x1_4000_1006);
        assert_eq!(start["address"], "0x140001006", "{start}");
        assert_eq!(start["address_match"], "entry", "{start}");
        assert!(start.get("unwind_fragment").is_none(), "{start}");
        // An address in the primary function is unchanged.
        let primary = decompiled(0x1_4000_1002);
        assert_eq!(primary["address"], "0x140001000", "{primary}");
        assert!(primary.get("unwind_fragment").is_none(), "{primary}");
    }

    #[test]
    fn the_largest_address_is_accepted_while_the_scan_is_unfinished() {
        // 600 calls to 600 one-byte functions, so the reference scan needs
        // three batches and a spent budget leaves it unfinished.
        let targets = 600_usize;
        let mut code = Vec::new();
        for index in 0..targets {
            let next = 5 * (index + 1);
            let target = 5 * targets + 1 + index;
            code.push(0xe8);
            code.extend_from_slice(&((target - next) as u32).to_le_bytes());
        }
        code.push(0xc3);
        code.extend(std::iter::repeat_n(0xc3, targets));
        let scratch = fixtures::Scratch::new("onecall-top-address");
        let root = &scratch.0;
        let binary_id = import_fixture(root, &fixtures::elf64_code(&code));
        let open = opener(root, &binary_id);
        let mut stages = Vec::new();
        for _ in 0..2 {
            let mut session = Session::new(root, &binary_id, &open);
            session.budget = Budget::new(Some(0));
            let result = xrefs(&session, &Subject::Address(u64::MAX), 0, 8).unwrap();
            assert_eq!(result["status"], "preparing", "{result}");
            assert_eq!(result["known"]["references_so_far"], json!([]));
            assert_eq!(
                result["known"]["subject"]["targets"][0]["address"],
                "0xffffffffffffffff"
            );
            stages.push(result["preparing"]["stage_progress"].as_f64().unwrap());
        }
        // The second call scanned one batch and searched its rows.
        assert_eq!(stages[0], 0.0);
        assert!(stages[1] > 0.0 && stages[1] < 1.0, "{stages:?}");
    }

    #[test]
    fn two_names_of_one_function_are_not_an_ambiguity() {
        use crate::discovery::{
            CandidateConfidence, CandidateEvidence, Discovery, DiscoveryStatus, FunctionCandidate,
        };
        // `helper` at 0x400110 carries the legacy Rust name
        // `_ZN4core3fmt5write17h0123456789abcdefE` in the fixture's symbol
        // table. Discovery reports the same address under a second mangled
        // name that differs only in its hash, as identical code folding
        // leaves it. Both demangle to `core::fmt::write`.
        let scratch = fixtures::Scratch::new("onecall-folded-names");
        let root = &scratch.0;
        let binary_id = import_fixture(root, &fixtures::elf64());
        let snapshot = store::open_snapshot(root, &binary_id).unwrap();
        let image = crate::native_view::ImageSource::resolve_in_store(root, &snapshot)
            .unwrap()
            .open()
            .unwrap();
        let symbol = |address: u64, name: &str| FunctionCandidate {
            address,
            arm_mode: None,
            code_architecture: None,
            name: Some(name.to_owned()),
            confidence: CandidateConfidence::SymbolTable,
            evidence: vec![CandidateEvidence::ElfSymbol {
                declared_size: None,
                dynamic: false,
            }],
            extent: None,
        };
        let discovery = Discovery {
            status: DiscoveryStatus::Complete,
            scope: None,
            limits: function_index::DISCOVERY_LIMITS,
            candidates: vec![
                symbol(0x400100, "main"),
                symbol(0x400110, "_ZN4core3fmt5write17hfedcba9876543210E"),
            ],
            inferred_macho_data: Vec::new(),
            unexplored_ranges: Vec::new(),
            limits_reached: Vec::new(),
            decoded_instructions: 0,
            decoded_bytes: 0,
            scanned_bytes: 0,
            warnings: Vec::new(),
        };
        let index =
            function_index::build_from_discovery(root, &binary_id, &snapshot, &image, discovery)
                .unwrap();
        let both = index.search(&NameQuery {
            text: "core::fmt::write".to_owned(),
            ..NameQuery::default()
        });
        assert_eq!(both.len(), 2, "two mangled names share the demangled form");
        let open = opener(root, &binary_id);
        let session = Session::new(root, &binary_id, &open);
        let subject = Subject::Name("core::fmt::write".to_owned());
        let Resolution::Found(resolved) = resolve(&session, &index, &subject) else {
            panic!("both names denote the function at 0x400110");
        };
        assert_eq!(resolved.function.unwrap().address, 0x400110);
        assert_eq!(resolved.targets, [(0x400110, NameKind::Function)]);
    }

    /// Reference rows supplied by a test instead of a scan.
    struct Rows(Vec<Row>);

    impl ReferenceSource for Rows {
        fn references_to(
            &self,
            start: u64,
            end: u64,
            offset: usize,
            limit: usize,
        ) -> (usize, Vec<Row>) {
            let hits: Vec<Row> = self
                .0
                .iter()
                .filter(|row| row.target >= start && row.target < end)
                .copied()
                .collect();
            (
                hits.len(),
                hits.into_iter().skip(offset).take(limit).collect(),
            )
        }

        fn references_from(&self, function: u32) -> Vec<Row> {
            self.0
                .iter()
                .filter(|row| row.function == Some(function))
                .copied()
                .collect()
        }
    }

    #[test]
    fn a_fragment_is_attributed_only_when_one_function_branches_into_it() {
        // An entry at 0x1000 that calls three unnamed 4-byte functions:
        //   0x1000 call 0x1010; 0x1005 call 0x1014; 0x100a call 0x1018;
        //   0x100f ret; then `nop; nop; nop; ret` at 0x1010, 0x1014, 0x1018.
        let mut code = vec![
            0xe8, 0x0b, 0x00, 0x00, 0x00, 0xe8, 0x0a, 0x00, 0x00, 0x00, 0xe8, 0x09, 0x00, 0x00,
            0x00, 0xc3,
        ];
        for _ in 0..3 {
            code.extend_from_slice(&[0x90, 0x90, 0x90, 0xc3]);
        }
        let scratch = fixtures::Scratch::new("onecall-fragment");
        let root = &scratch.0;
        let binary_id = import_fixture(root, &fixtures::elf64_code(&code));
        let open = opener(root, &binary_id);
        let session = Session::new(root, &binary_id, &open);
        let index = session.functions(0, 1).unwrap().unwrap();
        let entry = index.at_entry(0x1000).unwrap();
        let (first, second, third) = (
            index.at_entry(0x1010).unwrap(),
            index.at_entry(0x1014).unwrap(),
            index.at_entry(0x1018).unwrap(),
        );
        assert_eq!((first.end, second.end), (0x1014, 0x1018));
        let row = |kind: RefKind, source: u64, target: u64, function: &Function| Row {
            target,
            source,
            function: Some(function.ordinal as u32),
            kind,
            size: 5,
        };
        let parent = |rows: Vec<Row>, function: &Function| {
            fragment_parent(&index, &Rows(rows), function).map(|parent| parent.address)
        };
        use RefKind::*;
        // A conditional branch from one function: its fragment.
        assert_eq!(
            parent(vec![row(ConditionalBranch, 0x1002, 0x1010, &entry)], &first),
            Some(0x1000)
        );
        // A jump past the first instruction from one function: its fragment.
        assert_eq!(
            parent(vec![row(Jump, 0x1002, 0x1012, &entry)], &first),
            Some(0x1000)
        );
        // A jump to the start alone is how a tail call looks: not a fragment.
        assert_eq!(
            parent(vec![row(Jump, 0x1002, 0x1010, &entry)], &first),
            None
        );
        // Called, address taken, or stored in data: a function.
        for kind in [Call, DataAddress, ImmediateAddress, DataPointer] {
            assert_eq!(
                parent(
                    vec![
                        row(ConditionalBranch, 0x1002, 0x1010, &entry),
                        row(kind, 0x1005, 0x1010, &entry)
                    ],
                    &first
                ),
                None,
                "{kind:?}"
            );
        }
        // Branched into from two functions: no single owner.
        assert_eq!(
            parent(
                vec![
                    row(ConditionalBranch, 0x1002, 0x1010, &entry),
                    row(ConditionalBranch, 0x1015, 0x1010, &second)
                ],
                &first
            ),
            None
        );
        // No reference at all, or a reference to the next function only.
        assert_eq!(parent(Vec::new(), &first), None);
        assert_eq!(
            parent(vec![row(ConditionalBranch, 0x1002, 0x1014, &entry)], &first),
            None
        );
        assert_eq!(
            parent(
                vec![row(ConditionalBranch, 0x1002, 0x1014, &entry)],
                &second
            ),
            Some(0x1000)
        );
        // More inbound rows than the bound examines: undecided, so no owner.
        let many: Vec<Row> = (0..=MAX_FRAGMENT_ROWS as u64)
            .map(|site| row(ConditionalBranch, 0x2000 + site, 0x1018, &entry))
            .collect();
        assert_eq!(parent(many, &third), None);
    }

    /// x86-64 code for `fixtures::elf64_code` (mapped at 0x1000) with every
    /// kind of direct transfer between functions:
    ///
    /// ```text
    /// 0x1000 parent:  test edi, edi; jne 0x1020; call 0x1030; ret
    /// 0x1010 jumper:  jmp 0x1030
    /// 0x1020 (cold):  xor eax, eax; ret        entered only by parent's jne
    /// 0x1030 callee:  nop; ret
    /// 0x1040 both:    call 0x1030; jmp 0x1030
    /// ```
    fn transfer_code() -> Vec<u8> {
        let mut code = vec![0x90_u8; 0x50];
        let mut put = |at: usize, bytes: &[u8]| code[at..at + bytes.len()].copy_from_slice(bytes);
        put(0x00, &[0x85, 0xff]);
        put(0x02, &[0x0f, 0x85, 0x18, 0x00, 0x00, 0x00]);
        put(0x08, &[0xe8, 0x23, 0x00, 0x00, 0x00]);
        put(0x0d, &[0xc3]);
        put(0x10, &[0xe9, 0x1b, 0x00, 0x00, 0x00]);
        put(0x20, &[0x31, 0xc0, 0xc3]);
        put(0x30, &[0x90, 0xc3]);
        put(0x40, &[0xe8, 0xeb, 0xff, 0xff, 0xff]);
        put(0x45, &[0xe9, 0xe6, 0xff, 0xff, 0xff]);
        code
    }

    /// A store with [`transfer_code`] and a function index that names the
    /// four functions by symbol and gives the cold block an unwind row.
    fn transfer_fixture(name: &str) -> (fixtures::Scratch, String) {
        use crate::discovery::{
            CandidateConfidence, CandidateEvidence, Discovery, DiscoveryStatus, FunctionCandidate,
        };
        let scratch = fixtures::Scratch::new(name);
        let root = &scratch.0;
        let binary_id = import_fixture(root, &fixtures::elf64_code(&transfer_code()));
        let snapshot = store::open_snapshot(root, &binary_id).unwrap();
        let image = crate::native_view::ImageSource::resolve_in_store(root, &snapshot)
            .unwrap()
            .open()
            .unwrap();
        let symbol = |address: u64, name: &str, size: u64| FunctionCandidate {
            address,
            arm_mode: None,
            code_architecture: None,
            name: Some(name.to_owned()),
            confidence: CandidateConfidence::SymbolTable,
            evidence: vec![CandidateEvidence::ElfSymbol {
                declared_size: Some(size),
                dynamic: false,
            }],
            extent: None,
        };
        let discovery = Discovery {
            status: DiscoveryStatus::Complete,
            scope: None,
            limits: function_index::DISCOVERY_LIMITS,
            candidates: vec![
                symbol(0x1000, "pkg.(*T).parent", 0x0e),
                symbol(0x1010, "jumper", 5),
                FunctionCandidate {
                    address: 0x1020,
                    arm_mode: None,
                    code_architecture: None,
                    name: None,
                    confidence: CandidateConfidence::UnwindTable,
                    evidence: vec![CandidateEvidence::UnwindTable],
                    extent: None,
                },
                symbol(0x1030, "callee", 2),
                symbol(0x1040, "both", 10),
            ],
            inferred_macho_data: Vec::new(),
            unexplored_ranges: Vec::new(),
            limits_reached: Vec::new(),
            decoded_instructions: 0,
            decoded_bytes: 0,
            scanned_bytes: 0,
            warnings: Vec::new(),
        };
        function_index::build_from_discovery(root, &binary_id, &snapshot, &image, discovery)
            .unwrap();
        (scratch, binary_id)
    }

    #[test]
    fn folded_condition_exposes_branch_address_without_changing_saved_line_source() {
        let (scratch, binary_id) = transfer_fixture("onecall-control-source");
        let root = &scratch.0;
        let open = opener(root, &binary_id);
        let options = DecompileOptions {
            with_evidence: true,
            max_bytes: MAX_DECOMPILE_BYTES,
            ..DecompileOptions::default()
        };
        let answer = decompile(
            &Session::new(root, &binary_id, &open),
            &Subject::Address(0x1000),
            options,
        )
        .unwrap();
        let line = answer["lines"]
            .as_array()
            .unwrap()
            .iter()
            .find(|line| {
                line["text"]
                    .as_str()
                    .is_some_and(|text| text.contains("if ("))
            })
            .expect("the folded condition");
        assert_eq!(line["source"]["address"], "0x1000", "{line}");
        assert_eq!(line["source"]["bytes"], "85ff", "{line}");
        assert_eq!(line["control_address"], "0x1002", "{line}");
        assert!(line.get("control_source").is_none(), "{line}");
        // The span is the compare, not the branch the line shows.
        assert_eq!(line["source_is"], "lowest_cited_instruction", "{line}");
        // A line whose span is its own call, or that shows no transfer,
        // is not labelled.
        for other in answer["lines"].as_array().unwrap() {
            let own_call = other["call_sites"].as_array().is_some_and(|sites| {
                sites
                    .iter()
                    .any(|site| site["address"] == other["source"]["address"])
            });
            let shows_transfer =
                other.get("call_sites").is_some() || other.get("control_address").is_some();
            if own_call || !shows_transfer {
                assert!(other.get("source_is").is_none(), "{other}");
            }
        }

        let compact = decompile(
            &Session::new(root, &binary_id, &open),
            &Subject::Address(0x1000),
            DecompileOptions {
                compact_evidence: true,
                with_evidence: false,
                ..options
            },
        )
        .unwrap();
        let branch = compact["lines"]
            .as_array()
            .unwrap()
            .iter()
            .find_map(|line| line.get("control_source"))
            .expect("original branch bytes");
        assert_eq!(
            branch,
            &json!({"address": "0x1002", "size": 6, "bytes": "0f8518000000"})
        );

        let pin = answer["decompilation"]["artifact_id"].as_str().unwrap();
        assert_eq!(compact["decompilation"]["artifact_id"], pin);
        let saved = decomp_store::read_decompilation_page_with_tokens(
            root, &binary_id, 0x1000, pin, 0, 128, true,
        )
        .unwrap();
        assert!(
            saved_control_sources(root, &saved)
                .unwrap()
                .into_iter()
                .flatten()
                .any(|span| span.address == 0x1002
                    && span.size == 6
                    && span.bytes == "0f8518000000")
        );
        let stored =
            decomp_store::read_decompilation_page(root, &binary_id, 0x1000, pin, 0, 128).unwrap();
        assert_eq!(stored.artifact.artifact_id, pin);
        assert!(
            stored
                .lines
                .iter()
                .any(|line| line.text == answer["lines"][0]["text"])
        );
        let reopened = decompile(
            &Session::new(root, &binary_id, &open),
            &Subject::Address(0x1000),
            options,
        )
        .unwrap();
        assert_eq!(reopened["decompilation"]["artifact_id"], pin);
        assert_eq!(reopened["lines"], answer["lines"]);
    }

    /// `caller` at 0x1000 has ten direct calls to `target` at 0x1100.
    fn many_calls_fixture(name: &str) -> (fixtures::Scratch, String) {
        use crate::discovery::{
            CandidateConfidence, CandidateEvidence, Discovery, DiscoveryStatus, FunctionCandidate,
        };
        let scratch = fixtures::Scratch::new(name);
        let root = &scratch.0;
        let mut code = vec![0x90_u8; 0x105];
        for index in 0..10u64 {
            let at = index as usize * 5;
            code[at] = 0xe8;
            let displacement = 0x1100_i64 - (0x1000 + at as i64 + 5);
            code[at + 1..at + 5].copy_from_slice(&(displacement as i32).to_le_bytes());
        }
        code[0x32] = 0xc3;
        code[0x100] = 0xc3;
        let binary_id = import_fixture(root, &fixtures::elf64_code(&code));
        let snapshot = store::open_snapshot(root, &binary_id).unwrap();
        let image = crate::native_view::ImageSource::resolve_in_store(root, &snapshot)
            .unwrap()
            .open()
            .unwrap();
        let symbol = |address: u64, name: &str, size: u64| FunctionCandidate {
            address,
            arm_mode: None,
            code_architecture: None,
            name: Some(name.to_owned()),
            confidence: CandidateConfidence::SymbolTable,
            evidence: vec![CandidateEvidence::ElfSymbol {
                declared_size: Some(size),
                dynamic: false,
            }],
            extent: None,
        };
        let discovery = Discovery {
            status: DiscoveryStatus::Complete,
            scope: None,
            limits: function_index::DISCOVERY_LIMITS,
            candidates: vec![symbol(0x1000, "caller", 0x33), symbol(0x1100, "target", 1)],
            inferred_macho_data: Vec::new(),
            unexplored_ranges: Vec::new(),
            limits_reached: Vec::new(),
            decoded_instructions: 0,
            decoded_bytes: 0,
            scanned_bytes: 0,
            warnings: Vec::new(),
        };
        function_index::build_from_discovery(root, &binary_id, &snapshot, &image, discovery)
            .unwrap();
        (scratch, binary_id)
    }

    #[test]
    fn a_row_with_more_sites_than_the_list_marks_the_truncation() {
        let (scratch, binary_id) = many_calls_fixture("onecall-many-sites");
        let root = &scratch.0;
        let open = opener(root, &binary_id);
        let session = Session::new(root, &binary_id, &open);
        let answer = call_graph(&session, &Subject::Address(0x1000), true, 0, 32).unwrap();
        let [row] = answer["callees"].as_array().unwrap().as_slice() else {
            panic!("{answer}")
        };
        assert_eq!(row["call_site_count"], 10, "{answer}");
        assert_eq!(row["call_sites"].as_array().unwrap().len(), 8, "{answer}");
        assert_eq!(row["call_sites_truncated"], true, "{answer}");
        assert_eq!(row["call_sites_listed"], 8, "{answer}");
        assert!(
            answer["note"]
                .as_str()
                .is_some_and(|note| note.contains("call_sites_truncated")),
            "{answer}"
        );
        // The brief answer keeps the marking and says what it means.
        let brief = shaped(Tool::Callees, Detail::Brief, answer.clone(), false);
        let [row] = brief["callees"].as_array().unwrap().as_slice() else {
            panic!("{brief}")
        };
        assert_eq!(row["call_sites_truncated"], true, "{brief}");
        assert_eq!(row["call_site_count"], 10, "{brief}");
        assert_eq!(brief["note"], answer["note"], "{brief}");
        assert!(
            brief["note"]
                .as_str()
                .is_some_and(|note| note.contains("call_sites_truncated")),
            "{brief}"
        );
    }

    /// `callers` lists every function with a direct transfer to the entry
    /// and says how it transfers; a block split out of a function names
    /// that function on the subject. `callees` is the mirror.
    #[test]
    fn callers_and_callees_list_calls_jumps_and_branches_and_say_which() {
        let (scratch, binary_id) = transfer_fixture("onecall-transfers");
        let root = &scratch.0;
        let open = opener(root, &binary_id);
        let session = Session::new(root, &binary_id, &open);
        let rows = |answer: &Value, key: &str| -> Vec<(String, String, Value)> {
            answer[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| {
                    (
                        row["address"].as_str().unwrap().to_owned(),
                        row["via"].as_str().unwrap().to_owned(),
                        row["call_sites"].clone(),
                    )
                })
                .collect()
        };
        let own =
            |address: &str, via: &str, sites: Value| (address.to_owned(), via.to_owned(), sites);

        // The cold block: nothing calls it, and its function branches into it.
        let cold = call_graph(&session, &Subject::Address(0x1020), false, 0, 32).unwrap();
        assert_eq!(cold["total"], 1, "{cold}");
        assert_eq!(
            rows(&cold, "callers"),
            [own("0x1000", "conditional_branch", json!(["0x1002"]))]
        );
        assert_eq!(cold["callers"][0]["name"], "pkg.(*T).parent");
        assert_eq!(
            cold["subject"]["fragment_of"],
            json!({"address": "0x1000", "name": "pkg.(*T).parent",
                   "basis": "single_branching_function"})
        );
        let brief = shaped(Tool::Callers, Detail::Brief, cold.clone(), false);
        assert_eq!(
            brief["subject"]["fragment_of"],
            cold["subject"]["fragment_of"]
        );
        assert_eq!(brief["callers"][0]["via"], "conditional_branch");

        // A called function: a call, a tail jump, and one caller that does
        // both, whose row counts each kind.
        let callee = call_graph(&session, &Subject::Name("callee".into()), false, 0, 32).unwrap();
        assert_eq!(
            rows(&callee, "callers"),
            [
                own("0x1000", "call", json!(["0x1008"])),
                own("0x1010", "tail_jump", json!(["0x1010"])),
                own("0x1040", "call", json!(["0x1040", "0x1045"])),
            ],
            "{callee}"
        );
        assert!(callee["subject"].get("fragment_of").is_none(), "{callee}");
        assert!(callee["callers"][0].get("via_counts").is_none());
        assert_eq!(
            callee["callers"][2]["via_counts"],
            json!({"call": 1, "tail_jump": 1})
        );
        let brief = shaped(Tool::Callers, Detail::Brief, callee.clone(), false);
        assert_eq!(
            brief["callers"][2]["via_counts"],
            callee["callers"][2]["via_counts"]
        );

        // The mirror: the branch into the cold block and the call.
        let parent = call_graph(&session, &Subject::Address(0x1000), true, 0, 32).unwrap();
        assert_eq!(
            rows(&parent, "callees"),
            [
                own("0x1020", "conditional_branch", json!(["0x1002"])),
                own("0x1030", "call", json!(["0x1008"])),
            ],
            "{parent}"
        );
        let jumper = call_graph(&session, &Subject::Name("jumper".into()), true, 0, 32).unwrap();
        assert_eq!(
            rows(&jumper, "callees"),
            [own("0x1030", "tail_jump", json!(["0x1010"]))]
        );

        // Nothing transfers to the entry of `both`: the note says what an
        // empty list covers.
        let none = call_graph(&session, &Subject::Name("both".into()), false, 0, 32).unwrap();
        assert_eq!(none["total"], 0);
        let note = none["note"].as_str().unwrap();
        assert!(
            note.contains("call, jump, or conditional branch") && note.contains("not evidence"),
            "{note}"
        );
    }

    /// A row of `find_function` says which table of the file names it, and
    /// a name spelled as pseudocode prints it is found.
    #[test]
    fn names_say_which_table_gives_them_and_pseudocode_spellings_are_found() {
        let (scratch, binary_id) = transfer_fixture("onecall-named-by");
        let root = &scratch.0;
        let open = opener(root, &binary_id);
        let session = Session::new(root, &binary_id, &open);
        let find = |text: &str| {
            let query = NameQuery {
                text: text.to_owned(),
                ..NameQuery::default()
            };
            find_function(&session, &query, 0, 8).unwrap()
        };
        let exact = find("callee");
        assert_eq!(exact["match"], "exact");
        let row = &exact["matches"][0];
        assert_eq!(row["named_by"], json!(["symbol"]), "{exact}");
        assert_eq!(row["evidence"], json!(["symbol"]), "{exact}");
        assert!(row.get("name_inferred_from").is_none());
        // The brief row keeps the tag, the kind and whether it is code, and
        // leaves the evidence out.
        let brief = shaped(Tool::FindFunction, Detail::Brief, exact.clone(), false);
        let mut expected = json!({"address": "0x1030", "confidence": "symbol_table",
                   "name": "callee", "named_by": ["symbol"], "kind": "function",
                   "decompilable": true});
        if let Some(section) = row["section"].as_str() {
            expected["section"] = json!(section);
        }
        assert_eq!(brief["matches"][0], expected, "{brief}");

        // `pkg.(*T).parent` prints as `pkg___T__parent` in pseudocode.
        let spelled = find("pkg___T__parent");
        assert_eq!(spelled["match"], "pseudocode_spelling", "{spelled}");
        assert_eq!(spelled["total"], 1);
        assert_eq!(spelled["matches"][0]["name"], "pkg.(*T).parent");
        assert_eq!(spelled["matches"][0]["address"], "0x1000");
        let index = session.functions(0, 1).unwrap().unwrap();
        let subject = Subject::Name("pkg___T__parent".to_owned());
        let Resolution::Found(resolved) = resolve(&session, &index, &subject) else {
            panic!("the pseudocode spelling denotes the function at 0x1000");
        };
        assert_eq!(resolved.function.unwrap().address, 0x1000);
        // Text that is no identifier, and an identifier nothing spells, find
        // nothing this way.
        assert!(names_spelled(&index, "pkg.(*T).parent").is_empty());
        // Both printers' spellings are found: Go's and the C identifier.
        assert_eq!(names_spelled(&index, "pkg_T_parent").len(), 1);
        assert!(names_spelled(&index, "pkg_parent").is_empty());

        // The tags follow the evidence of the start: an export table, Go's
        // function table, Objective-C metadata; an inferred name has none.
        use function_index::evidence as bit;
        let function = |bits: u32| {
            let mut function = index.at_entry(0x1030).unwrap();
            function.flags = bits << 8;
            function
        };
        let name = |kind: NameKind, inferred_from: Option<&'static str>| Name {
            ordinal: 0,
            name: "f",
            detail: None,
            inferred_from,
            address: 0x1030,
            kind,
            function: Some(0),
        };
        let plain = name(NameKind::Function, None);
        assert_eq!(
            named_by(Some(&function(bit::EXPORT)), &plain),
            ["pe_export"]
        );
        assert_eq!(
            named_by(Some(&function(bit::SYMBOL | bit::GO_RUNTIME)), &plain),
            ["symbol", "go_runtime_function"]
        );
        assert_eq!(
            named_by(Some(&function(bit::OBJC_METADATA)), &plain),
            ["objc_metadata"]
        );
        assert_eq!(
            named_by(Some(&function(bit::DIRECT_CALL)), &plain),
            ["symbol"]
        );
        assert_eq!(named_by(None, &name(NameKind::Data, None)), ["symbol"]);
        assert_eq!(
            named_by(None, &name(NameKind::Import, None)),
            ["import_table"]
        );
        let none: [&str; 0] = [];
        assert_eq!(
            named_by(
                Some(&function(bit::SYMBOL)),
                &name(NameKind::Function, Some("inferred_high; sysent"))
            ),
            none
        );
        assert_eq!(
            named_by(Some(&function(bit::HELPER_SIGNATURE)), &plain),
            none
        );
        assert_eq!(
            named_by(
                Some(&function(bit::IMPORT_THUNK)),
                &name(NameKind::ImportThunk, None)
            ),
            none
        );
    }

    /// A brief answer keeps the mark of an inferred name wherever the name
    /// is shown: the subject, the rows of a list, the functions that use a
    /// string, and the function a decompilation is of.
    #[test]
    fn brief_answers_keep_the_mark_of_an_inferred_name_where_it_is_shown() {
        let inferred = json!({"address": "0x10", "name": "_open", "name_inferred_from": "sysent",
                              "name_confidence": "inferred_high", "end": "0x20"});
        let callers = shaped(
            Tool::Callers,
            Detail::Brief,
            json!({
                "status": "complete", "total": 1,
                "subject": {"function": inferred.clone(), "targets": []},
                "callers": [{"address": "0x30", "name": "_read", "via": "call",
                             "name_inferred_from": "sysent", "call_sites": ["0x34"]}],
            }),
            false,
        );
        assert_eq!(
            callers["subject"]["function"],
            json!({"address": "0x10", "name": "_open", "name_inferred_from": "sysent"})
        );
        assert_eq!(callers["callers"][0]["name_inferred_from"], "sysent");
        let strings = shaped(
            Tool::FindString,
            Detail::Brief,
            json!({
                "status": "complete", "total": 1,
                "strings": [{"text": "x", "address": "0x40", "functions": [
                    {"address": "0x10", "name": "_open", "name_inferred_from": "sysent",
                     "sites": ["0x14"]},
                    {"address": "0x50", "name": "puts", "import_thunk": true, "sites": []},
                ]}],
            }),
            false,
        );
        assert_eq!(
            strings["strings"][0]["functions"],
            json!([
                {"address": "0x10", "name": "_open", "name_inferred_from": "sysent"},
                {"address": "0x50", "name": "puts", "import_thunk": true},
            ])
        );
        let decompiled = shaped(
            Tool::Decompile,
            Detail::Brief,
            json!({
                "status": "partial", "binary_id": "member", "address": "0x10", "function": inferred,
                "pseudocode": "void sub_10() {}\n", "complete_text": false, "next_offset": 1,
                "next_call": {"tool": "decompile", "arguments": {"address": "0x10", "offset": 1}},
                "decompilation": {"status": "partial", "line_count": 2, "artifact_id": "a",
                    "graph_artifact_id": "b",
                    "unmodeled_instructions": [{"address": "0x14", "text": "mrs x8, tpidr_el0"}],
                    "unmodeled_instruction_count": 9},
                "graph": {"status": "partial", "artifact_id": "b"},
            }),
            false,
        );
        assert_eq!(
            decompiled["function"],
            json!({"name": "_open", "name_inferred_from": "sysent",
                   "name_confidence": "inferred_high"})
        );
        assert_eq!(decompiled["next_call"]["arguments"]["offset"], 1);
        assert_eq!(decompiled["binary_id"], "member");
        assert_eq!(decompiled["graph"], json!({"status": "partial"}));
        assert_eq!(
            decompiled["decompilation"],
            json!({"status": "partial", "line_count": 2, "artifact_id": "a", "graph_artifact_id": "b",
                   "unmodeled_instructions": [{"address": "0x14", "text": "mrs x8, tpidr_el0"}],
                   "unmodeled_instruction_count": 9})
        );
        // An observed name is shown with the tables that give it.
        let observed = shaped(
            Tool::Decompile,
            Detail::Brief,
            json!({
                "status": "complete", "address": "0x10", "pseudocode": "",
                "function": {"address": "0x10", "name": "main", "named_by": ["symbol"],
                             "evidence": ["symbol"], "size": 4},
            }),
            false,
        );
        assert_eq!(
            observed["function"],
            json!({"name": "main", "named_by": ["symbol"]})
        );
    }

    /// A decompilation that is cut says with which call it continues, an
    /// instruction the lifter does not model is named, and attachments
    /// share one byte budget.
    #[test]
    fn cut_text_names_the_next_call_and_attachments_share_a_budget() {
        let (scratch, binary_id) = transfer_fixture("onecall-next-call");
        let root = &scratch.0;
        let open = opener(root, &binary_id);
        let session = Session::new(root, &binary_id, &open);
        let whole = decompile(
            &session,
            &Subject::Address(0x1000),
            DecompileOptions::default(),
        )
        .unwrap();
        assert_eq!(whole["complete_text"], true, "{whole}");
        assert!(whole.get("next_call").is_none());
        assert_eq!(whole["function"]["named_by"], json!(["symbol"]));
        let text = whole["pseudocode"].as_str().unwrap();
        let lines = whole["decompilation"]["line_count"].as_u64().unwrap();
        assert!(lines > 1, "{text}");

        // One byte of budget returns one line and the call for the next.
        let mut paged = String::new();
        let mut options = DecompileOptions {
            max_bytes: 1,
            ..DecompileOptions::default()
        };
        loop {
            let page = decompile(&session, &Subject::Address(0x1000), options).unwrap();
            paged.push_str(page["pseudocode"].as_str().unwrap());
            let Some(next) = page["next_offset"].as_u64() else {
                assert!(page.get("next_call").is_none(), "{page}");
                break;
            };
            assert_eq!(page["complete_text"], false);
            assert_eq!(
                page["next_call"],
                json!({"tool": "decompile", "arguments": {
                    "binary_id": binary_id, "address": "0x1000", "offset": next}})
            );
            options.offset = next as usize;
        }
        assert_eq!(paged, text);

        // Three attachments with bytes for one line in all: the first is
        // cut after its first line, the others are left out, and each says
        // how to get its text.
        let mut answer = json!({"status": "complete"});
        attach_decompilations(
            &session,
            &mut answer,
            None,
            &[0x1000, 0x1030, 0x1040],
            4096,
            1,
        )
        .unwrap();
        let attached = answer["decompiled"].as_array().unwrap();
        assert_eq!(attached.len(), 3);
        assert_eq!(attached[0]["complete_text"], false, "{answer}");
        assert_eq!(
            attached[0]["pseudocode"].as_str().unwrap().lines().count(),
            1
        );
        assert_eq!(
            attached[0]["next_call"],
            json!({"tool": "decompile", "arguments": {
                "binary_id": binary_id, "address": "0x1000", "offset": 1, "assume_entry": true}})
        );
        for (row, address) in [(&attached[1], "0x1030"), (&attached[2], "0x1040")] {
            assert_eq!(
                *row,
                json!({"address": address, "complete_text": false, "next_offset": 0,
                       "next_call": {"tool": "decompile", "arguments": {
                           "binary_id": binary_id, "address": address, "assume_entry": true}}}),
                "{answer}"
            );
        }
        let brief = shaped(Tool::Callers, Detail::Brief, answer.clone(), false);
        assert_eq!(brief["decompiled"][1], attached[1]);
        assert_eq!(
            brief["decompiled"][0]["next_call"],
            attached[0]["next_call"]
        );
        // With room for all of them every attachment is whole.
        let mut answer = json!({"status": "complete"});
        attach_decompilations(&session, &mut answer, None, &[0x1000, 0x1030], 4096, 8192).unwrap();
        for row in answer["decompiled"].as_array().unwrap() {
            assert_eq!(row["complete_text"], true, "{answer}");
            assert!(row.get("next_call").is_none());
        }
    }

    /// The instructions behind the `__opaque` lines of a decompilation are
    /// named, at most four with the count of all.
    #[test]
    fn a_decompilation_names_the_instructions_it_does_not_model() {
        // `xsetbv` switches processor state the lifter does not bound: six
        // of them, three bytes each, then `ret`.
        let mut code = Vec::new();
        for _ in 0..6 {
            code.extend_from_slice(&[0x0f, 0x01, 0xd1]);
        }
        code.push(0xc3);
        let scratch = fixtures::Scratch::new("onecall-unmodeled");
        let root = &scratch.0;
        let binary_id = import_fixture(root, &fixtures::elf64_code(&code));
        let open = opener(root, &binary_id);
        let session = Session::new(root, &binary_id, &open);
        let answer = decompile(
            &session,
            &Subject::Address(0x1000),
            DecompileOptions::default(),
        )
        .unwrap();
        assert_eq!(answer["status"], "partial", "{answer}");
        assert!(
            answer["pseudocode"].as_str().unwrap().contains("__opaque("),
            "{answer}"
        );
        assert_eq!(
            answer["decompilation"]["unmodeled_instructions"],
            json!([
                {"address": "0x1000", "text": "xsetbv"},
                {"address": "0x1003", "text": "xsetbv"},
                {"address": "0x1006", "text": "xsetbv"},
                {"address": "0x1009", "text": "xsetbv"},
            ]),
            "{answer}"
        );
        assert_eq!(answer["decompilation"]["unmodeled_instruction_count"], 6);
        // A function with every instruction modeled has neither key.
        let (scratch, binary_id) = transfer_fixture("onecall-modeled");
        let open = opener(&scratch.0, &binary_id);
        let session = Session::new(&scratch.0, &binary_id, &open);
        let answer = decompile(
            &session,
            &Subject::Address(0x1030),
            DecompileOptions::default(),
        )
        .unwrap();
        assert!(
            answer["decompilation"]
                .get("unmodeled_instructions")
                .is_none(),
            "{answer}"
        );
    }

    /// One unmodeled instruction: the count is present even though the list
    /// shows every instruction (the old reply omitted it in that case).
    #[test]
    fn a_single_unmodeled_instruction_is_counted() {
        // `xsetbv; ret`: one instruction the lifter does not model.
        let scratch = fixtures::Scratch::new("onecall-unmodeled-one");
        let root = &scratch.0;
        let binary_id = import_fixture(root, &fixtures::elf64_code(&[0x0f, 0x01, 0xd1, 0xc3]));
        let open = opener(root, &binary_id);
        let session = Session::new(root, &binary_id, &open);
        let answer = decompile(
            &session,
            &Subject::Address(0x1000),
            DecompileOptions::default(),
        )
        .unwrap();
        assert_eq!(
            answer["decompilation"]["unmodeled_instructions"],
            json!([{"address": "0x1000", "text": "xsetbv"}]),
            "{answer}"
        );
        assert_eq!(
            answer["decompilation"]["unmodeled_instruction_count"], 1,
            "{answer}"
        );
    }

    /// Synthetic and compiler-built images of three formats.
    fn ownership_fixtures() -> Vec<(&'static str, Vec<u8>)> {
        let built = |name: &str| {
            std::fs::read(
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/fixtures/classes")
                    .join(name),
            )
            .unwrap()
        };
        vec![
            ("elf64", fixtures::elf64()),
            ("pe64", fixtures::pe64()),
            ("macho64", fixtures::macho64()),
            ("elf-x64-gcc", built("hier-gcc-O2")),
            ("macho-arm64-clang", built("hier-macho-O2.dylib")),
            ("pe-x64-mingw", built("hier-mingw-O2.exe")),
        ]
    }

    /// A long-lived process keeps the probed image and each probed
    /// function's instruction coverage. Its answers are those of a process
    /// that opens the image and analyzes the function for every call.
    #[test]
    fn function_at_answers_from_kept_state_as_from_a_fresh_probe() {
        for (name, bytes) in ownership_fixtures() {
            let scratch = fixtures::Scratch::new(&format!("onecall-owner-parity-{name}"));
            let root = &scratch.0;
            let binary_id = import_fixture(root, &bytes);
            let open_fresh = opener(root, &binary_id);
            let fresh = || Session::new(root, &binary_id, &open_fresh);
            let opens = Cell::new(0_usize);
            let open_counted = || {
                opens.set(opens.get() + 1);
                open_fresh()
            };
            let cache = IndexCache::default();
            let kept = || {
                let mut session = Session::new(root, &binary_id, &open_counted);
                session.cache = Some(&cache);
                session
            };
            let index = fresh().functions(0, 1).unwrap().unwrap();
            assert!(!index.is_empty(), "{name}");
            let mut addresses = Vec::new();
            for ordinal in 0..index.len().min(256) {
                let function = index.function(ordinal);
                let size = function.end.saturating_sub(function.address);
                addresses.extend([
                    function.address,
                    function.address + 1,
                    function.address + 4,
                    function.address + size / 2,
                    function.end.saturating_sub(1),
                    function.end,
                ]);
            }
            addresses.sort_unstable();
            addresses.dedup();
            let expected: Vec<Value> = addresses
                .iter()
                .map(|&address| function_at(&fresh(), address).unwrap())
                .collect();
            let count = |kind: &str| expected.iter().filter(|row| row["match"] == kind).count();
            let (bodies, unresolved) = (count("body"), count("unresolved"));
            assert!(count("entry") > 0, "{name}");
            if name != "elf64" && name != "pe64" && name != "macho64" {
                assert!(bodies > 0, "{name}");
            }
            for round in 0..2 {
                for (&address, expected) in addresses.iter().zip(&expected) {
                    let answer = function_at(&kept(), address).unwrap();
                    assert_eq!(&answer, expected, "{name} {address:#x} round {round}");
                }
                // The image is opened once for every probe and PE import
                // lookup of both rounds.
                assert!(
                    opens.get() <= 1,
                    "{name} round {round}: {} opens",
                    opens.get()
                );
            }
            // A graph saved later replaces the kept coverage of a graph
            // that was analyzed for a probe: the answers still agree.
            let Some(owner) = expected
                .iter()
                .find(|row| row["match"] == "body")
                .and_then(|row| row["function"]["address"].as_str())
                .and_then(|text| u64::from_str_radix(text.trim_start_matches("0x"), 16).ok())
            else {
                continue;
            };
            decompile(
                &fresh(),
                &Subject::Address(owner),
                DecompileOptions::default(),
            )
            .unwrap();
            let function = index.at_entry(owner).unwrap();
            for address in function.address..function.end.min(function.address + 64) {
                assert_eq!(
                    function_at(&kept(), address).unwrap(),
                    function_at(&fresh(), address).unwrap(),
                    "{name} {address:#x} after a saved graph"
                );
            }
            eprintln!(
                "{name}: {} addresses, {} entry, {bodies} body, {unresolved} unresolved, {} gap, {} image opens with kept state",
                addresses.len(),
                count("entry"),
                count("gap"),
                opens.get()
            );
        }
    }

    /// A function row of a string answer states the end, extent and start
    /// basis `function_at` states for that function, in both details.
    #[test]
    fn find_string_function_rows_carry_what_function_at_reports() {
        for (name, bytes, text) in [
            (
                "elf64",
                navigation_fixtures::elf(fixtures::elf64()),
                "Hello, zword!",
            ),
            (
                "pe64",
                navigation_fixtures::pe(fixtures::pe64()),
                "Hello from PE",
            ),
            (
                "macho64",
                navigation_fixtures::macho(fixtures::macho64()),
                "Hello Mach-O",
            ),
        ] {
            let scratch = fixtures::Scratch::new(&format!("onecall-string-rows-{name}"));
            let root = &scratch.0;
            let binary_id = import_fixture(root, &bytes);
            let open = opener(root, &binary_id);
            let session = || Session::new(root, &binary_id, &open);
            let search = StringSearch {
                text: text.to_owned(),
                ..StringSearch::default()
            };
            let answer = find_string(&session(), &search, 0, 8, 8).unwrap();
            let next = answer["next"].as_str().unwrap();
            assert!(next.starts_with("Pass a functions[].address to decompile for pseudocode"));
            assert!(
                next.contains("sites[] address to instructions_at"),
                "{next}"
            );
            let brief = shaped(Tool::FindString, Detail::Brief, answer.clone(), false);
            let mut rows = 0;
            for (string, brief_string) in answer["strings"]
                .as_array()
                .unwrap()
                .iter()
                .zip(brief["strings"].as_array().unwrap())
            {
                for (row, brief_row) in string["functions"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .zip(brief_string["functions"].as_array().unwrap())
                {
                    let address = row["address"].as_str().unwrap();
                    let address =
                        u64::from_str_radix(address.trim_start_matches("0x"), 16).unwrap();
                    let at = function_at(&session(), address).unwrap();
                    assert_eq!(at["match"], "entry", "{name} {at}");
                    for key in ["end", "extent", "confidence", "evidence"] {
                        assert!(!row[key].is_null(), "{name} {key} {row}");
                        assert_eq!(row[key], at["function"][key], "{name} {key}");
                    }
                    let at = shaped(Tool::FunctionAt, Detail::Brief, at, false);
                    for key in ["end", "extent", "confidence"] {
                        assert_eq!(brief_row[key], at["function"][key], "{name} {key}");
                    }
                    assert!(brief_row.get("evidence").is_none(), "{brief_row}");
                    if let Some(sites) = brief_row.get("sites") {
                        assert_eq!(sites, &row["sites"], "{brief_row}");
                        assert_eq!(sites.as_array().unwrap().len(), 1, "{brief_row}");
                        assert_eq!(string["references_total"], 1, "{string}");
                        assert_eq!(string["references_state"], "found", "{string}");
                        assert_ne!(string["references_truncated"], true, "{string}");
                        for key in ["via", "via_fragment", "pointer_chain"] {
                            assert!(row.get(key).is_none(), "{row}");
                        }
                    }
                    rows += 1;
                }
            }
            assert!(rows > 0, "{name}: {answer}");
        }
    }
}

/// Function index access for tools in other modules (code search).
impl Session<'_> {
    /// The function index when one is cached or stored. Never builds it.
    pub fn stored_function_index(&self) -> Result<Option<Arc<FunctionIndex>>> {
        if let Some(index) = self.loaded.get() {
            return Ok(Some(index.clone()));
        }
        let cache_key = self.index_cache_key()?;
        if let Some(cache) = self.cache
            && let Some(index) = IndexCache::get(&cache.functions, &cache_key)
            && function_index::definitions_current(self.root, self.binary_id, &index.header)?
        {
            return Ok(Some(index));
        }
        match function_index::load(self.root, self.binary_id)? {
            function_index::Stored::Ready(index) => {
                let index = Arc::new(index);
                if let Some(cache) = self.cache {
                    IndexCache::put(&cache.functions, &cache_key, index.clone());
                }
                Ok(Some(index))
            }
            function_index::Stored::Absent | function_index::Stored::Damaged(_) => Ok(None),
        }
    }

    /// Which indexes of the binary are ready, without building or opening
    /// the image: `status` is `ready` when the function, reference and
    /// string indexes are all stored, `preparing` while this process builds
    /// the function index, otherwise `not_ready`. Each index summary carries
    /// its `completeness`.
    pub fn preparation_state(&self) -> Result<Value> {
        let cache_key = self.index_cache_key()?;
        let building = index_build_running(self.root, self.binary_id);
        let functions = self.stored_function_index()?;
        let references = match &functions {
            Some(index) => match self
                .cache
                .and_then(|cache| IndexCache::get(&cache.references, &cache_key))
                .filter(|refs| refs.header.function_index_id == index.index_id())
            {
                Some(refs) => Some(refs),
                None => match quick_refs::load(self.root, self.binary_id, index.index_id())? {
                    quick_refs::Stored::Ready(refs) => Some(Arc::new(refs)),
                    _ => None,
                },
            },
            None => None,
        };
        let string_index_id = strings::find_index(self.root, self.binary_id)?.map(|s| s.index_id);
        let ready = functions.is_some() && references.is_some() && string_index_id.is_some();
        Ok(json!({
            "status": if ready { "ready" } else if building { "preparing" } else { "not_ready" },
            "binary_id": self.binary_id,
            "function_index": functions.as_deref().map(index_summary),
            "function_index_building": building,
            "reference_index": references.as_deref().map(refs_summary),
            "string_index_id": string_index_id,
        }))
    }

    /// The function index, built within the call's budget when absent.
    /// `Err` holds the `preparing` or `unsupported` answer to return.
    pub fn function_index(&self) -> Result<std::result::Result<Arc<FunctionIndex>, Value>> {
        self.functions(0, 1)
    }
}
