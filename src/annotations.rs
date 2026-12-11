//! Saved annotations: what a user or an agent stated about one binary.
//!
//! An annotation is never observed (bytes, tables) and never inferred by
//! zword. The set of a binary is keyed by its binary ID, so every import of
//! the same bytes, from any client or process, shares it.
//!
//! # Storage
//!
//! `objects/<aa>/<binary id>/annotations/v1/` holds
//!
//! - `log/<revision, 10 digits>.json`: one immutable file per revision. A
//!   revision is one atomic batch of edits with its author and time.
//! - `snapshot-<revision>.json`: the whole set at a revision. A cache: it is
//!   a function of the log and readers fall back to the log without it.
//! - `tmp/`: staging files.
//!
//! Every file is one JSON object, a newline, and the SHA-256 of the object's
//! bytes in hex. A file is staged, synced, and published with a hard link to
//! its final name, which fails when the name exists. The revision number is
//! therefore the lock: a writer that loaded revision N publishes N+1, and
//! when another writer got there first it loads again and applies its batch
//! to the new state. No update is lost, no batch is half applied, and a
//! crashed writer leaves only an unused staging file.
//!
//! # Kinds
//!
//! An entry is addressed by `(kind, key)`. The kinds of this module are
//! validated strictly ([`FUNCTION_NAME`] and the constants beside it). Any
//! other kind is stored, listed, exported and imported unchanged within the
//! generic bounds, so other modules (types, interchange) add kinds without a
//! format change.

use std::{
    collections::{BTreeMap, HashMap},
    fs::{self, File},
    io::{ErrorKind, Read, Write},
    ops::Bound,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::store;

#[cfg(windows)]
use crate::windows_path_trust::windows_profile;

#[cfg(all(not(target_os = "macos"), not(windows)))]
use std::fs::OpenOptions;

#[cfg(target_os = "macos")]
use crate::macos_path_trust::{self, ObjectKind};
#[cfg(target_os = "macos")]
use std::os::fd::AsRawFd;
#[cfg(target_os = "macos")]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
fn annotation_euid() -> u32 {
    unsafe { libc::geteuid() }
}

#[cfg(target_os = "macos")]
fn private_annotation_directory(path: &Path) -> Result<File> {
    let file = macos_path_trust::admit_open_path(path, ObjectKind::ContainerForConfidentialFile)
        .with_context(|| macos_path_trust::refusal("annotation directory", path))?;
    let metadata = file.metadata()?;
    ensure!(
        metadata.uid() == annotation_euid() && metadata.mode() & 0o077 == 0,
        "annotation directory {} is not owner-only",
        path.display()
    );
    Ok(file)
}

#[cfg(target_os = "macos")]
fn private_annotation_file(file: &File) -> Result<()> {
    macos_path_trust::admit_fd(file.as_raw_fd(), ObjectKind::ConfidentialFile)
        .context("annotation file failed the macOS path trust check")?;
    let metadata = file.metadata()?;
    ensure!(
        metadata.uid() == annotation_euid() && metadata.mode() & 0o077 == 0,
        "annotation file is not owner-only"
    );
    Ok(())
}

#[cfg(target_os = "macos")]
fn verify_annotation_directory(path: &Path, held: &File) -> Result<()> {
    macos_path_trust::admit_fd(held.as_raw_fd(), ObjectKind::ContainerForConfidentialFile)
        .with_context(|| macos_path_trust::refusal("annotation directory", path))?;
    let named = fs::symlink_metadata(path)?;
    let opened = held.metadata()?;
    ensure!(
        named.is_dir()
            && !named.file_type().is_symlink()
            && named.dev() == opened.dev()
            && named.ino() == opened.ino(),
        "annotation directory changed before publication"
    );
    ensure!(
        opened.uid() == annotation_euid() && opened.mode() & 0o077 == 0,
        "annotation directory is not owner-only"
    );
    Ok(())
}

pub mod cli;
pub mod present;
pub mod tools;

/// A name for the function that starts at the key's address.
pub const FUNCTION_NAME: &str = "function_name";
/// A comment on the function that starts at the key's address.
pub const FUNCTION_COMMENT: &str = "function_comment";
/// A comment on any address.
pub const ADDRESS_COMMENT: &str = "address_comment";
/// A name for a global or data address.
pub const GLOBAL_NAME: &str = "global_name";
/// A name for a parameter or local variable. Key `0x<entry>/<identifier>`,
/// value `{"name": ..., "pin": <decompilation artifact ID or null>}`.
pub const VARIABLE_NAME: &str = "variable_name";
/// Free-form text about the binary. The key is an identifier of the note.
pub const NOTE: &str = "note";
/// A label on the binary. The key is the label, the value is `true`.
pub const TAG: &str = "tag";
/// A function start the user defined (crate::function_definitions). Key the
/// instruction address, value `{}` or `{"arm_mode": "arm" | "thumb"}`.
/// Written by define-function, which checks the address against the image.
pub const FUNCTION_DEFINITION: &str = "function_definition";

pub const FORMAT_VERSION: u32 = 1;
const REVISION_FORMAT: &str = "zword-annotations-revision";
const SNAPSHOT_FORMAT: &str = "zword-annotations-snapshot";

pub const MAX_ENTRIES: usize = 1_000_000;
/// Bytes of kinds, keys and serialized values one set may hold.
pub const MAX_SET_BYTES: usize = 256 * 1024 * 1024;
/// Bytes of one revision, snapshot excluded.
pub const MAX_REVISION_BYTES: u64 = 64 * 1024 * 1024;
const MAX_SNAPSHOT_BYTES: u64 = 2 * MAX_SET_BYTES as u64;
pub const MAX_KIND_BYTES: usize = 48;
pub const MAX_KEY_BYTES: usize = 512;
pub const MAX_VALUE_BYTES: usize = 64 * 1024;
pub const MAX_NAME_BYTES: usize = 128;
pub const MAX_COMMENT_BYTES: usize = 4096;
pub const MAX_NOTE_BYTES: usize = 16 * 1024;
pub const MAX_AUTHOR_BYTES: usize = 64;
const MAX_IDENTIFIER_BYTES: usize = 64;
/// A snapshot is written when the revision is a multiple of this.
const SNAPSHOT_INTERVAL: u64 = 32;
/// Times a writer applies its batch again after losing the revision to
/// another writer. Each round one writer wins, so this bounds the number
/// of writers that can overtake one batch.
const MAX_PUBLISH_ATTEMPTS: usize = 1024;
const MAX_CACHED_SETS: usize = 16;
/// Staging files older than this were left by a crashed writer.
const STALE_STAGING_SECONDS: u64 = 3600;

/// Who stated an annotation: a person (the CLI's default) or an agent
/// (the MCP server's default). The caller says which; zword cannot check.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    #[default]
    Agent,
    User,
}

impl Source {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Agent => "agent",
            Self::User => "user",
        }
    }
}

impl std::str::FromStr for Source {
    type Err = anyhow::Error;

    fn from_str(text: &str) -> Result<Self> {
        match text {
            "agent" => Ok(Self::Agent),
            "user" => Ok(Self::User),
            _ => bail!("by must be agent or user"),
        }
    }
}

/// One annotation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub value: Value,
    /// A user or an agent annotation.
    #[serde(default)]
    pub by: Source,
    /// The label the caller that set the entry gave itself, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
    /// When the entry was set: milliseconds since the Unix epoch.
    pub time_ms: u64,
    /// The revision of the set that last changed the entry.
    pub revision: u64,
}

type Entries = BTreeMap<String, BTreeMap<String, Entry>>;

/// The annotations of one binary at one revision. Immutable.
#[derive(Debug, Clone, Default)]
pub struct AnnotationSet {
    revision: u64,
    entries: Entries,
    count: usize,
    bytes: usize,
    derived: OnceLock<Derived>,
    /// Values other layers derive from this (immutable) set, by key.
    memo: Memo,
}

/// Bounded store of values derived from a set. A clone starts empty.
#[derive(Default)]
struct Memo(Mutex<HashMap<String, Arc<dyn std::any::Any + Send + Sync>>>);

impl Clone for Memo {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for Memo {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("Memo")
    }
}

/// Values kept per set by [`AnnotationSet::memo`].
const MAX_MEMO: usize = 4096;

/// Lookups by address and by name, built on first use.
#[derive(Debug, Clone, Default)]
struct Derived {
    function_names: HashMap<u64, String>,
    global_names: HashMap<u64, String>,
    /// Annotated name to its address and whether it names a function.
    by_name: HashMap<String, (u64, bool)>,
}

fn entry_bytes(kind: &str, key: &str, value: &Value) -> usize {
    kind.len() + key.len() + serde_json::to_vec(value).map_or(0, |bytes| bytes.len())
}

impl AnnotationSet {
    /// The change counter: 0 for a binary without annotations. Every
    /// applied batch adds one.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn len(&self) -> usize {
        self.count
    }

    /// A value derived from this set (which never changes), built once and
    /// kept with the set under `key` (at most [`MAX_MEMO`] keys; beyond
    /// that it is built each time).
    pub fn memo<T: std::any::Any + Send + Sync>(
        &self,
        key: &str,
        build: impl FnOnce() -> T,
    ) -> Arc<T> {
        if let Ok(memo) = self.memo.0.lock()
            && let Some(known) = memo.get(key)
            && let Ok(known) = known.clone().downcast::<T>()
        {
            return known;
        }
        let value = Arc::new(build());
        if let Ok(mut memo) = self.memo.0.lock()
            && memo.len() < MAX_MEMO
        {
            memo.insert(key.to_owned(), value.clone());
        }
        value
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn get(&self, kind: &str, key: &str) -> Option<&Entry> {
        self.entries.get(kind)?.get(key)
    }

    /// The entries of one kind, in key order.
    pub fn kind<'a>(&'a self, kind: &str) -> impl Iterator<Item = (&'a str, &'a Entry)> + 'a {
        self.entries
            .get(kind)
            .into_iter()
            .flat_map(|entries| entries.iter().map(|(key, entry)| (key.as_str(), entry)))
    }

    /// The entries of one kind whose key starts with `prefix`, in key order.
    pub fn prefixed<'a>(
        &'a self,
        kind: &str,
        prefix: &'a str,
    ) -> impl Iterator<Item = (&'a str, &'a Entry)> + 'a {
        self.entries.get(kind).into_iter().flat_map(move |entries| {
            entries
                .range::<str, _>((Bound::Included(prefix), Bound::Unbounded))
                .take_while(move |(key, _)| key.starts_with(prefix))
                .map(|(key, entry)| (key.as_str(), entry))
        })
    }

    /// Every entry as `(kind, key, entry)`, in kind and key order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &str, &Entry)> + '_ {
        self.entries.iter().flat_map(|(kind, entries)| {
            entries
                .iter()
                .map(move |(key, entry)| (kind.as_str(), key.as_str(), entry))
        })
    }

    /// The kinds present, with their entry counts.
    pub fn kinds(&self) -> impl Iterator<Item = (&str, usize)> + '_ {
        self.entries
            .iter()
            .map(|(kind, entries)| (kind.as_str(), entries.len()))
    }

    fn derived(&self) -> &Derived {
        self.derived.get_or_init(|| {
            let mut derived = Derived::default();
            for (kind, function) in [(FUNCTION_NAME, true), (GLOBAL_NAME, false)] {
                for (key, entry) in self.kind(kind) {
                    let (Some(address), Some(name)) =
                        (parse_address_key(key), entry.value.as_str())
                    else {
                        continue;
                    };
                    let names = if function {
                        &mut derived.function_names
                    } else {
                        &mut derived.global_names
                    };
                    names.insert(address, name.to_owned());
                    derived.by_name.insert(name.to_owned(), (address, function));
                }
            }
            derived
        })
    }

    /// The annotated name of the function that starts at `address`.
    pub fn function_name(&self, address: u64) -> Option<&str> {
        self.derived()
            .function_names
            .get(&address)
            .map(String::as_str)
    }

    /// The annotated name of the global or data address.
    pub fn global_name(&self, address: u64) -> Option<&str> {
        self.derived()
            .global_names
            .get(&address)
            .map(String::as_str)
    }

    /// The address an annotated function or global name denotes, and
    /// whether the name is a function's.
    pub fn named(&self, name: &str) -> Option<(u64, bool)> {
        self.derived().by_name.get(name).copied()
    }

    /// Annotated function and global names that match, as
    /// `(address, name, names a function)`, in address order.
    pub fn search_names(
        &self,
        text: &str,
        contains: bool,
        ignore_case: bool,
    ) -> Vec<(u64, &str, bool)> {
        let needle = if ignore_case {
            text.to_lowercase()
        } else {
            text.to_owned()
        };
        let mut found: Vec<(u64, &str, bool)> = self
            .derived()
            .by_name
            .iter()
            .filter(|(name, _)| {
                let folded;
                let name = if ignore_case {
                    folded = name.to_lowercase();
                    folded.as_str()
                } else {
                    name.as_str()
                };
                if contains {
                    name.contains(&needle)
                } else {
                    name == needle
                }
            })
            .map(|(name, &(address, function))| (address, name.as_str(), function))
            .collect();
        found.sort_unstable();
        found
    }

    /// A comment of `kind` ([`FUNCTION_COMMENT`] or [`ADDRESS_COMMENT`]).
    pub fn comment(&self, kind: &str, address: u64) -> Option<&str> {
        // Most sets hold no comment of a kind: skip the key allocation.
        let entries = self.entries.get(kind)?;
        entries.get(&address_key(address))?.value.as_str()
    }

    /// Insert an entry into an in-memory set (tests of other modules).
    #[cfg(test)]
    pub(crate) fn insert_for_tests(&mut self, kind: &str, key: &str, entry: Entry) {
        self.insert(kind, key, entry);
    }

    fn insert(&mut self, kind: &str, key: &str, entry: Entry) {
        let added = entry_bytes(kind, key, &entry.value);
        let kind_entries = match self.entries.get_mut(kind) {
            Some(entries) => entries,
            None => self.entries.entry(kind.to_owned()).or_default(),
        };
        match kind_entries.insert(key.to_owned(), entry) {
            Some(old) => self.bytes -= entry_bytes(kind, key, &old.value),
            None => self.count += 1,
        }
        self.bytes += added;
    }

    fn remove(&mut self, kind: &str, key: &str) -> Option<Entry> {
        let entries = self.entries.get_mut(kind)?;
        let old = entries.remove(key)?;
        if entries.is_empty() {
            self.entries.remove(kind);
        }
        self.count -= 1;
        self.bytes -= entry_bytes(kind, key, &old.value);
        Some(old)
    }
}

/// The key of an address-keyed kind: `0x` and lowercase hexadecimal digits
/// without leading zeros.
pub fn address_key(address: u64) -> String {
    format!("0x{address:x}")
}

/// The address of a canonical address key.
pub fn parse_address_key(key: &str) -> Option<u64> {
    let digits = key.strip_prefix("0x")?;
    if digits.is_empty()
        || digits.len() > 16
        || (digits.len() > 1 && digits.starts_with('0'))
        || !digits
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return None;
    }
    u64::from_str_radix(digits, 16).ok()
}

/// The key of a [`VARIABLE_NAME`] entry.
pub fn variable_key(function: u64, identifier: &str) -> String {
    format!("0x{function:x}/{identifier}")
}

/// The function entry and identifier of a [`VARIABLE_NAME`] key.
pub fn parse_variable_key(key: &str) -> Option<(u64, &str)> {
    let (address, identifier) = key.split_once('/')?;
    let address = parse_address_key(address)?;
    is_identifier(identifier, MAX_IDENTIFIER_BYTES).then_some((address, identifier))
}

fn is_identifier(text: &str, max: usize) -> bool {
    !text.is_empty()
        && text.len() <= max
        && !text.as_bytes()[0].is_ascii_digit()
        && text
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

/// Names the pseudocode printer makes itself. An annotation that used one
/// would read as zword's own statement about another address or variable.
fn is_generated_name(name: &str) -> bool {
    let digits = |text: &str, hex: bool| {
        !text.is_empty()
            && text.bytes().all(|byte| {
                if hex {
                    byte.is_ascii_hexdigit()
                } else {
                    byte.is_ascii_digit()
                }
            })
    };
    name.strip_prefix("sub_")
        .is_some_and(|rest| digits(rest, true))
        || name
            .strip_prefix('v')
            .is_some_and(|rest| digits(rest, false))
        || name
            .strip_prefix("stack_")
            .is_some_and(|rest| digits(rest, true))
        || name.starts_with("unknown_")
        || name.starts_with("undefined_")
        || name.starts_with("__")
}

const RESERVED_WORDS: &[&str] = &[
    "auto",
    "bool",
    "break",
    "case",
    "char",
    "const",
    "continue",
    "default",
    "do",
    "double",
    "else",
    "enum",
    "extern",
    "false",
    "float",
    "for",
    "goto",
    "if",
    "inline",
    "int",
    "long",
    "register",
    "return",
    "short",
    "signed",
    "sizeof",
    "static",
    "struct",
    "switch",
    "true",
    "typedef",
    "union",
    "unsigned",
    "void",
    "volatile",
    "while",
    "int8_t",
    "int16_t",
    "int32_t",
    "int64_t",
    "uint8_t",
    "uint16_t",
    "uint32_t",
    "uint64_t",
    "uint128_t",
    "flags",
];

/// Check an annotated function or global name: 1 to 128 bytes of letters,
/// digits and `_ $ . : @ ? ~ < >`, not starting with a digit, and not a
/// name zword generates.
pub fn validate_name(name: &str) -> std::result::Result<(), String> {
    if name.is_empty() || name.len() > MAX_NAME_BYTES {
        return Err(format!("a name must be 1 to {MAX_NAME_BYTES} bytes"));
    }
    if name
        .chars()
        .next()
        .is_some_and(|first| first.is_ascii_digit())
    {
        return Err("a name must not start with a digit".to_owned());
    }
    if let Some(bad) = name
        .chars()
        .find(|&c| !(c.is_alphanumeric() || "_$.:@?~<>".contains(c)))
    {
        return Err(format!(
            "a name holds letters, digits and _ $ . : @ ? ~ < > only, not {bad:?}"
        ));
    }
    if is_generated_name(name) {
        return Err(format!(
            "{name} has the form of a name zword generates (sub_<hex>, v<n>, stack_<hex>, unknown_, undefined_, __)"
        ));
    }
    Ok(())
}

/// Check an annotated variable name: a C identifier of at most 128 bytes
/// that is neither a C keyword, a fixed-width type, nor a generated name.
pub fn validate_variable_name(name: &str) -> std::result::Result<(), String> {
    if !is_identifier(name, MAX_NAME_BYTES) {
        return Err(format!(
            "a variable name is a C identifier of 1 to {MAX_NAME_BYTES} bytes"
        ));
    }
    if RESERVED_WORDS.contains(&name) {
        return Err(format!("{name} is a keyword or a type of the pseudocode"));
    }
    if is_generated_name(name) {
        return Err(format!(
            "{name} has the form of a name zword generates (sub_<hex>, v<n>, stack_<hex>, unknown_, undefined_, __)"
        ));
    }
    Ok(())
}

fn validate_text(text: &str, max: usize, what: &str) -> std::result::Result<(), String> {
    if text.is_empty() || text.len() > max {
        return Err(format!("{what} must be 1 to {max} bytes"));
    }
    if text
        .chars()
        .any(|c| c.is_control() && c != '\n' && c != '\t')
    {
        return Err(format!(
            "{what} must not hold control characters other than newline and tab"
        ));
    }
    Ok(())
}

fn validate_kind(kind: &str) -> std::result::Result<(), String> {
    if kind.is_empty()
        || kind.len() > MAX_KIND_BYTES
        || !kind.as_bytes()[0].is_ascii_lowercase()
        || !kind
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || b"_.".contains(&byte))
    {
        return Err(format!(
            "kind must be 1 to {MAX_KIND_BYTES} bytes of a-z, 0-9, _ and ., starting with a letter"
        ));
    }
    Ok(())
}

fn validate_key(kind: &str, key: &str) -> std::result::Result<(), String> {
    validate_kind(kind)?;
    if key.is_empty() || key.len() > MAX_KEY_BYTES || key.chars().any(char::is_control) {
        return Err(format!(
            "key must be 1 to {MAX_KEY_BYTES} bytes without control characters"
        ));
    }
    match kind {
        FUNCTION_NAME | FUNCTION_COMMENT | ADDRESS_COMMENT | GLOBAL_NAME | FUNCTION_DEFINITION => {
            if parse_address_key(key).is_none() {
                return Err(format!(
                    "the key of {kind} is an address: 0x and lowercase hexadecimal digits without leading zeros"
                ));
            }
        }
        VARIABLE_NAME => {
            if parse_variable_key(key).is_none() {
                return Err(
                    "the key of variable_name is 0x<function entry>/<identifier in the pseudocode>"
                        .to_owned(),
                );
            }
        }
        NOTE => {
            if key.len() > 64
                || !key
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"_.-".contains(&byte))
            {
                return Err(
                    "the key of a note is 1 to 64 bytes of letters, digits, _ . and -".to_owned(),
                );
            }
        }
        TAG => {
            if key.len() > 64 || key.trim() != key {
                return Err("a tag is 1 to 64 bytes without leading or trailing spaces".to_owned());
            }
        }
        _ => {}
    }
    Ok(())
}

fn validate_value(kind: &str, value: &Value) -> std::result::Result<(), String> {
    let size = serde_json::to_vec(value).map_or(usize::MAX, |bytes| bytes.len());
    if size > MAX_VALUE_BYTES {
        return Err(format!(
            "a value must serialize to at most {MAX_VALUE_BYTES} bytes"
        ));
    }
    if value.is_null() {
        return Err("a value must not be null; remove the entry instead".to_owned());
    }
    let text = |what: &str| {
        value
            .as_str()
            .ok_or_else(|| format!("the value of {kind} is {what}, a string"))
    };
    match kind {
        FUNCTION_NAME | GLOBAL_NAME => validate_name(text("a name")?),
        FUNCTION_COMMENT | ADDRESS_COMMENT => {
            validate_text(text("a comment")?, MAX_COMMENT_BYTES, "a comment")
        }
        NOTE => validate_text(text("text")?, MAX_NOTE_BYTES, "a note"),
        TAG => {
            if value == &Value::Bool(true) {
                Ok(())
            } else {
                Err("the value of a tag is true".to_owned())
            }
        }
        FUNCTION_DEFINITION => match value.as_object() {
            Some(object)
                if object.iter().all(|(key, mode)| {
                    key == "arm_mode" && matches!(mode.as_str(), Some("arm" | "thumb"))
                }) =>
            {
                Ok(())
            }
            _ => Err(
                "the value of function_definition is {} or {\"arm_mode\": \"arm\" | \"thumb\"}"
                    .to_owned(),
            ),
        },
        VARIABLE_NAME => {
            let object = value
                .as_object()
                .ok_or("the value of variable_name is an object with name and pin")?;
            if object.keys().any(|key| key != "name" && key != "pin") {
                return Err("a variable_name value holds name and pin only".to_owned());
            }
            let name = object
                .get("name")
                .and_then(Value::as_str)
                .ok_or("a variable_name value needs a name string")?;
            validate_variable_name(name)?;
            match object.get("pin") {
                None | Some(Value::Null) => Ok(()),
                Some(Value::String(pin))
                    if pin.len() == 64 && pin.bytes().all(|byte| byte.is_ascii_hexdigit()) =>
                {
                    Ok(())
                }
                Some(_) => Err("pin is a 64-digit decompilation artifact ID or null".to_owned()),
            }
        }
        _ => Ok(()),
    }
}

fn validate_author(author: Option<&str>) -> std::result::Result<(), String> {
    match author {
        Some(author)
            if author.is_empty()
                || author.len() > MAX_AUTHOR_BYTES
                || author.chars().any(char::is_control) =>
        {
            Err(format!(
                "author must be 1 to {MAX_AUTHOR_BYTES} bytes without control characters"
            ))
        }
        _ => Ok(()),
    }
}

/// One change to a set.
#[derive(Debug, Clone, PartialEq)]
pub enum Edit {
    /// Create or replace the entry. Author and time are the batch's.
    Set {
        kind: String,
        key: String,
        value: Value,
    },
    /// As `Set`, keeping the source, author and time an entry had
    /// elsewhere (an import of an exported set).
    Restore {
        kind: String,
        key: String,
        value: Value,
        by: Option<Source>,
        author: Option<String>,
        time_ms: Option<u64>,
    },
    /// Delete the entry. Removing an absent entry changes nothing.
    Remove { kind: String, key: String },
}

impl Edit {
    pub fn set(kind: &str, key: impl Into<String>, value: impl Into<Value>) -> Self {
        Self::Set {
            kind: kind.to_owned(),
            key: key.into(),
            value: value.into(),
        }
    }

    pub fn remove(kind: &str, key: impl Into<String>) -> Self {
        Self::Remove {
            kind: kind.to_owned(),
            key: key.into(),
        }
    }

    pub fn kind(&self) -> &str {
        match self {
            Self::Set { kind, .. } | Self::Restore { kind, .. } | Self::Remove { kind, .. } => kind,
        }
    }

    pub fn key(&self) -> &str {
        match self {
            Self::Set { key, .. } | Self::Restore { key, .. } | Self::Remove { key, .. } => key,
        }
    }
}

/// Who writes a batch and on which state.
#[derive(Debug, Clone, Copy, Default)]
pub struct WriteOptions<'a> {
    /// A user or an agent batch, kept with every entry the batch sets.
    pub by: Source,
    /// A label for the writer, kept with every entry the batch sets.
    pub author: Option<&'a str>,
    /// Apply only when the set is at this revision; otherwise the result is
    /// [`Applied::Conflict`].
    pub expected_revision: Option<u64>,
}

/// What one edit of an applied batch did.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Created,
    /// The entry had this value, author and time before.
    Changed(Entry),
    /// The entry already had the value.
    Unchanged,
    /// The removed entry.
    Removed(Entry),
    /// Nothing to remove.
    Absent,
}

impl Outcome {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Created => "created",
            Self::Changed(_) => "changed",
            Self::Unchanged => "unchanged",
            Self::Removed(_) => "removed",
            Self::Absent => "absent",
        }
    }

    pub fn previous(&self) -> Option<&Entry> {
        match self {
            Self::Changed(entry) | Self::Removed(entry) => Some(entry),
            _ => None,
        }
    }
}

/// Why an edit was refused. `index` counts the edits of the batch from 0.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EditError {
    pub index: usize,
    pub message: String,
}

/// The result of [`apply`].
#[derive(Debug, Clone, PartialEq)]
pub enum Applied {
    /// The batch is revision `revision`. `outcomes` has one item per edit.
    Applied {
        revision: u64,
        outcomes: Vec<Outcome>,
    },
    /// Every edit was already true. No revision was written.
    Unchanged {
        revision: u64,
        outcomes: Vec<Outcome>,
    },
    /// At least one edit is invalid. Nothing was applied.
    Rejected {
        revision: u64,
        errors: Vec<EditError>,
    },
    /// The set is not at the expected revision. Nothing was applied.
    Conflict { revision: u64, expected: u64 },
}

#[derive(Serialize, Deserialize)]
struct StoredEdit {
    op: String,
    kind: String,
    key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    value: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    by: Option<Source>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    author: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    time_ms: Option<u64>,
}

#[derive(Serialize, Deserialize)]
struct StoredRevision {
    format: String,
    version: u32,
    binary_id: String,
    revision: u64,
    time_ms: u64,
    #[serde(default)]
    by: Source,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    author: Option<String>,
    edits: Vec<StoredEdit>,
}

#[derive(Serialize, Deserialize)]
struct StoredEntry {
    kind: String,
    key: String,
    #[serde(flatten)]
    entry: Entry,
}

#[derive(Serialize, Deserialize)]
struct StoredSnapshot {
    format: String,
    version: u32,
    binary_id: String,
    revision: u64,
    entries: Vec<StoredEntry>,
}

/// One batch of the log, as history shows it.
#[derive(Debug, Clone)]
pub struct Revision {
    pub revision: u64,
    pub time_ms: u64,
    pub by: Source,
    pub author: Option<String>,
    pub edits: Vec<LoggedEdit>,
}

/// One edit of a logged batch.
#[derive(Debug, Clone)]
pub struct LoggedEdit {
    pub kind: String,
    pub key: String,
    /// The value set, or `None` for a removal.
    pub value: Option<Value>,
    pub by: Source,
    pub author: Option<String>,
    pub time_ms: u64,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_millis() as u64)
}

/// The directory of a binary's annotation set. `Ok(None)` when the set does
/// not exist and `create` is false.
fn set_directory(root: &Path, binary_id: &str, create: bool) -> Result<Option<PathBuf>> {
    set_directory_in(root, root, binary_id, create)
}

fn set_directory_in(
    storage_root: &Path,
    object_root: &Path,
    binary_id: &str,
    create: bool,
) -> Result<Option<PathBuf>> {
    store::validate_binary_id(binary_id)?;
    let binary_id = binary_id.to_ascii_lowercase();
    let names = [
        "objects",
        &binary_id[..2],
        binary_id.as_str(),
        "annotations",
        "v1",
    ];
    let mut requested = storage_root.to_owned();
    for name in names.iter().copied() {
        requested.push(name);
    }
    if !create {
        match fs::symlink_metadata(&requested) {
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error).context("opening the annotation set"),
            Ok(_) => {}
        }
        #[cfg(target_os = "macos")]
        macos_path_trust::admit_original_path(
            &requested,
            ObjectKind::ContainerForConfidentialFile,
            false,
        )
        .with_context(|| macos_path_trust::refusal("annotation set directory", &requested))?;
        let directory = store::store_directory(storage_root, &names, false)?;
        #[cfg(windows)]
        {
            store::trust::admit_local_cached_directory(storage_root, &directory)?;
            store::trust::admit_local_cached_directory(storage_root, &directory.join("log"))?;
        }
        #[cfg(target_os = "macos")]
        let directory = admitted_set_directory(directory)?;
        return Ok(Some(directory));
    }
    #[cfg(target_os = "macos")]
    macos_path_trust::admit_original_path(
        &requested,
        ObjectKind::ContainerForConfidentialFile,
        true,
    )
    .with_context(|| macos_path_trust::refusal("annotation set directory", &requested))?;
    // Annotations belong to a binary of the backing object store.
    let object = store::object_directory(object_root, &binary_id, false)
        .ok()
        .with_context(|| format!("binary {binary_id} is not in this store: import it first"))?;
    ensure!(object.is_dir(), "binary {binary_id} is not in this store");
    let directory = store::store_directory(storage_root, &names, true)?;
    #[cfg(target_os = "macos")]
    let directory = admitted_set_directory(directory)?;
    #[cfg(target_os = "macos")]
    let _directory_handle = private_annotation_directory(&directory)?;
    for child in ["log", "tmp"] {
        #[cfg(target_os = "macos")]
        let created = store::private_directory_builder(false).create(directory.join(child));
        #[cfg(all(not(target_os = "macos"), not(windows)))]
        let created = fs::create_dir(directory.join(child));
        #[cfg(not(windows))]
        match created {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error).context("creating the annotation set"),
        }
        #[cfg(windows)]
        store::ensure_store_directory(storage_root, &directory.join(child))?;
        #[cfg(target_os = "macos")]
        let _child_handle = private_annotation_directory(&directory.join(child))?;
    }
    Ok(Some(directory))
}

pub(crate) fn has_set_in(storage_root: &Path, binary_id: &str) -> Result<bool> {
    store::validate_binary_id(binary_id)?;
    let binary_id = binary_id.to_ascii_lowercase();
    let mut requested = storage_root.to_owned();
    for name in ["objects", &binary_id[..2], &binary_id, "annotations", "v1"] {
        requested.push(name);
    }
    Ok(fs::symlink_metadata(&requested).is_ok())
}

pub(crate) fn forget_root(storage_root: &Path) {
    let canon = storage_root.canonicalize().ok();
    if let Ok(mut map) = cache().lock() {
        map.retain(|(root, _), _| {
            root != storage_root && canon.as_ref().is_none_or(|resolved| root != resolved)
        });
    }
}

#[cfg(target_os = "macos")]
fn admitted_set_directory(directory: PathBuf) -> Result<PathBuf> {
    let resolved = directory.canonicalize()?;
    macos_path_trust::admit_original_path(
        &resolved,
        ObjectKind::ContainerForConfidentialFile,
        false,
    )
    .with_context(|| macos_path_trust::refusal("annotation set directory", &resolved))?;
    let _held = private_annotation_directory(&resolved)?;
    Ok(resolved)
}

fn log_path(directory: &Path, revision: u64) -> PathBuf {
    directory.join("log").join(format!("{revision:010}.json"))
}

fn snapshot_path(directory: &Path, revision: u64) -> PathBuf {
    directory.join(format!("snapshot-{revision:010}.json"))
}

/// Read a framed file: a JSON object, a newline, the SHA-256 of the object.
/// `Ok(None)` when the file does not exist.
fn read_framed(directory: &Path, path: &Path, max_bytes: u64) -> Result<Option<Vec<u8>>> {
    #[cfg(not(windows))]
    let _ = directory;
    #[cfg(target_os = "macos")]
    let opened = macos_path_trust::admit_open_path(path, ObjectKind::ConfidentialFile);
    #[cfg(not(target_os = "macos"))]
    let opened = File::open(path);
    let file = match opened {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).with_context(|| format!("opening {}", path.display())),
    };
    #[cfg(target_os = "macos")]
    private_annotation_file(&file)?;
    #[cfg(windows)]
    store::trust::admit_local_cached_file(annotation_store_root(directory)?, path, &file)?;
    let metadata = file.metadata()?;
    ensure!(metadata.is_file(), "{} is not a file", path.display());
    ensure!(
        metadata.len() <= max_bytes + 66,
        "{} exceeds {max_bytes} bytes",
        path.display()
    );
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.take(max_bytes + 67).read_to_end(&mut bytes)?;
    // body, '\n', 64 hex digits, '\n'
    ensure!(
        bytes.len() >= 66 && bytes.len() as u64 <= max_bytes + 66,
        "{} is truncated",
        path.display()
    );
    let split = bytes.len() - 66;
    let (body, trailer) = bytes.split_at(split);
    ensure!(
        trailer[0] == b'\n' && trailer[65] == b'\n',
        "{} has no digest line",
        path.display()
    );
    let digest = format!("{:x}", Sha256::digest(body));
    ensure!(
        digest.as_bytes() == &trailer[1..65],
        "{} does not match its digest",
        path.display()
    );
    bytes.truncate(split);
    Ok(Some(bytes))
}

#[cfg(windows)]
fn annotation_store_root(directory: &Path) -> Result<&Path> {
    let annotations = directory
        .parent()
        .context("annotation directory has no parent")?;
    let object = annotations
        .parent()
        .context("annotation directory has no object")?;
    let shard = object.parent().context("annotation object has no shard")?;
    let objects = shard
        .parent()
        .context("annotation shard has no objects directory")?;
    let root = objects
        .parent()
        .context("annotation set has no store root")?;
    let binary_id = object
        .file_name()
        .and_then(|name| name.to_str())
        .context("annotation object has no binary ID")?;
    ensure!(
        directory.file_name().and_then(|name| name.to_str()) == Some("v1")
            && annotations.file_name().and_then(|name| name.to_str()) == Some("annotations")
            && objects.file_name().and_then(|name| name.to_str()) == Some("objects")
            && store::validate_binary_id(binary_id).is_ok()
            && shard.file_name().and_then(|name| name.to_str()) == Some(&binary_id[..2]),
        "annotation set is not below a store object"
    );
    Ok(root)
}

fn framed(body: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(body.len() + 66);
    bytes.extend_from_slice(body);
    bytes.push(b'\n');
    bytes.extend_from_slice(format!("{:x}", Sha256::digest(body)).as_bytes());
    bytes.push(b'\n');
    bytes
}

fn staging_path(directory: &Path) -> PathBuf {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    directory.join("tmp").join(format!(
        "{}-{nanos}-{}.tmp",
        std::process::id(),
        SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ))
}

/// Stage `bytes` and publish them under `target`, which must not exist.
/// `Ok(false)` when it exists: another writer published first.
#[cfg(all(not(target_os = "macos"), not(windows)))]
fn publish(directory: &Path, target: &Path, bytes: &[u8]) -> Result<bool> {
    let staged = staging_path(directory);
    let write = || -> Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&staged)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    };
    if let Err(error) = write() {
        let _ = fs::remove_file(&staged);
        return Err(error).context("staging an annotation file");
    }
    let linked = fs::hard_link(&staged, target);
    let _ = fs::remove_file(&staged);
    match linked {
        Ok(()) => {
            if let Some(parent) = target.parent() {
                store::sync_directory(parent)?;
            }
            Ok(true)
        }
        Err(error) if error.kind() == ErrorKind::AlreadyExists => Ok(false),
        Err(error) => Err(error).with_context(|| {
            format!(
                "publishing {} (the store's file system must support hard links)",
                target.display()
            )
        }),
    }
}

#[cfg(windows)]
fn publish(directory: &Path, target: &Path, bytes: &[u8]) -> Result<bool> {
    let temporary_directory = directory.join("tmp");
    let parent = target.parent().context("annotation target has no parent")?;
    for path in [directory, &temporary_directory, parent] {
        windows_profile::verify_confidential_directory(path)?;
    }
    let staged = staging_path(directory);
    let mut file = windows_profile::create_private_generated_file(&staged)
        .context("creating a private annotation staging file")?;
    let result = (|| -> Result<bool> {
        for path in [directory, &temporary_directory, parent] {
            windows_profile::verify_confidential_directory(path)?;
        }
        file.write_all(bytes)?;
        file.sync_all()?;
        windows_profile::verify_private_file(&file)?;
        ensure!(
            file.metadata()?.len() == bytes.len() as u64,
            "annotation staging length changed"
        );
        for path in [directory, &temporary_directory, parent] {
            windows_profile::verify_confidential_directory(path)?;
        }
        match fs::hard_link(&staged, target) {
            Ok(()) => {
                let published = File::open(target)?;
                windows_profile::verify_private_file(&published)?;
                ensure!(
                    published.metadata()?.len() == bytes.len() as u64,
                    "published annotation length changed"
                );
                store::sync_directory(parent)?;
                Ok(true)
            }
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                let existing = File::open(target)?;
                windows_profile::verify_private_file(&existing)?;
                Ok(false)
            }
            Err(error) => Err(error).with_context(|| {
                format!(
                    "publishing {} (the store's file system must support hard links)",
                    target.display()
                )
            }),
        }
    })();
    drop(file);
    let _ = fs::remove_file(&staged);
    result
}

#[cfg(target_os = "macos")]
fn publish(directory: &Path, target: &Path, bytes: &[u8]) -> Result<bool> {
    let directory_handle = private_annotation_directory(directory)?;
    let temporary_directory = directory.join("tmp");
    let temporary_handle = private_annotation_directory(&temporary_directory)?;
    let parent = target.parent().context("annotation target has no parent")?;
    let parent_handle = private_annotation_directory(parent)?;
    let staged = staging_path(directory);
    let mut options = store::private_file_options();
    options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    let mut file = options
        .open(&staged)
        .context("creating a private annotation staging file")?;
    let result = (|| -> Result<bool> {
        private_annotation_file(&file)?;
        verify_annotation_directory(directory, &directory_handle)?;
        verify_annotation_directory(&temporary_directory, &temporary_handle)?;
        verify_annotation_directory(parent, &parent_handle)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        private_annotation_file(&file)?;
        let opened = file.metadata()?;
        let named = fs::symlink_metadata(&staged)?;
        ensure!(
            named.is_file()
                && !named.file_type().is_symlink()
                && named.dev() == opened.dev()
                && named.ino() == opened.ino(),
            "annotation staging file changed before publication"
        );
        verify_annotation_directory(directory, &directory_handle)?;
        verify_annotation_directory(&temporary_directory, &temporary_handle)?;
        verify_annotation_directory(parent, &parent_handle)?;
        match fs::hard_link(&staged, target) {
            Ok(()) => {
                let published =
                    macos_path_trust::admit_open_path(target, ObjectKind::ConfidentialFile)
                        .with_context(|| {
                            macos_path_trust::refusal("published annotation file", target)
                        })?;
                private_annotation_file(&published)?;
                let metadata = published.metadata()?;
                ensure!(
                    metadata.dev() == opened.dev()
                        && metadata.ino() == opened.ino()
                        && metadata.len() == bytes.len() as u64,
                    "published annotation is not the staged file"
                );
                store::sync_directory(parent)?;
                Ok(true)
            }
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                let existing =
                    macos_path_trust::admit_open_path(target, ObjectKind::ConfidentialFile)
                        .with_context(|| {
                            macos_path_trust::refusal("existing annotation file", target)
                        })?;
                private_annotation_file(&existing)?;
                Ok(false)
            }
            Err(error) => Err(error).with_context(|| {
                format!(
                    "publishing {} (the store's file system must support hard links)",
                    target.display()
                )
            }),
        }
    })();
    drop(file);
    let _ = fs::remove_file(&staged);
    result
}

fn parse_revision(bytes: &[u8], binary_id: &str, revision: u64) -> Result<Revision> {
    let stored: StoredRevision = serde_json::from_slice(bytes)?;
    ensure!(
        stored.format == REVISION_FORMAT && stored.version == FORMAT_VERSION,
        "unknown revision format {} version {}",
        stored.format,
        stored.version
    );
    ensure!(
        stored.binary_id.eq_ignore_ascii_case(binary_id),
        "the revision belongs to another binary"
    );
    ensure!(
        stored.revision == revision,
        "the file holds revision {}",
        stored.revision
    );
    ensure!(
        stored.edits.len() <= MAX_ENTRIES,
        "the revision holds too many edits"
    );
    validate_author(stored.author.as_deref()).map_err(anyhow::Error::msg)?;
    let mut edits = Vec::with_capacity(stored.edits.len());
    for edit in stored.edits {
        // The log is this module's own output, but a damaged or foreign
        // file must not put an unbounded or malformed entry into a set.
        validate_key(&edit.kind, &edit.key).map_err(anyhow::Error::msg)?;
        validate_author(edit.author.as_deref()).map_err(anyhow::Error::msg)?;
        let value = match (edit.op.as_str(), edit.value) {
            ("set", Some(value)) => {
                validate_value(&edit.kind, &value).map_err(anyhow::Error::msg)?;
                Some(value)
            }
            ("remove", None) => None,
            (op, _) => bail!("malformed {op} edit"),
        };
        edits.push(LoggedEdit {
            kind: edit.kind,
            key: edit.key,
            value,
            by: edit.by.unwrap_or(stored.by),
            author: edit.author.or_else(|| stored.author.clone()),
            time_ms: edit.time_ms.unwrap_or(stored.time_ms),
        });
    }
    Ok(Revision {
        revision,
        time_ms: stored.time_ms,
        by: stored.by,
        author: stored.author,
        edits,
    })
}

/// Read one revision of the log. `Ok(None)` when it was never published.
pub fn read_revision(root: &Path, binary_id: &str, revision: u64) -> Result<Option<Revision>> {
    if let Some(ov) = crate::overlay::overlay_for(root)
        && let Some(ov_dir) = set_directory_in(&ov, root, binary_id, false)?
    {
        if let Some(found) = read_log(&ov_dir, binary_id, revision)? {
            return Ok(Some(found));
        }
        let current = load_from_storage(&ov, root, binary_id)?;
        if revision > current.revision() {
            return Ok(None);
        }
    }
    let Some(directory) = set_directory(root, binary_id, false)? else {
        return Ok(None);
    };
    read_log(&directory, binary_id, revision)
}

fn read_log(directory: &Path, binary_id: &str, revision: u64) -> Result<Option<Revision>> {
    let path = log_path(directory, revision);
    let Some(bytes) = read_framed(directory, &path, MAX_REVISION_BYTES)
        .with_context(|| format!("annotation revision {revision} is damaged"))?
    else {
        return Ok(None);
    };
    parse_revision(&bytes, binary_id, revision)
        .with_context(|| format!("annotation revision {revision} is damaged"))
        .map(Some)
}

fn replay(set: &mut AnnotationSet, revision: Revision) -> Result<()> {
    for edit in revision.edits {
        match edit.value {
            Some(value) => set.insert(
                &edit.kind,
                &edit.key,
                Entry {
                    value,
                    by: edit.by,
                    author: edit.author,
                    time_ms: edit.time_ms,
                    revision: revision.revision,
                },
            ),
            None => {
                set.remove(&edit.kind, &edit.key);
            }
        }
    }
    ensure!(
        set.count <= MAX_ENTRIES && set.bytes <= MAX_SET_BYTES,
        "the annotation set exceeds its bounds at revision {}",
        revision.revision
    );
    set.revision = revision.revision;
    set.derived = OnceLock::new();
    set.memo = Memo::default();
    Ok(())
}

fn read_snapshot(directory: &Path, binary_id: &str, revision: u64) -> Result<AnnotationSet> {
    let bytes = read_framed(
        directory,
        &snapshot_path(directory, revision),
        MAX_SNAPSHOT_BYTES,
    )?
    .context("the snapshot is gone")?;
    let stored: StoredSnapshot = serde_json::from_slice(&bytes)?;
    ensure!(
        stored.format == SNAPSHOT_FORMAT
            && stored.version == FORMAT_VERSION
            && stored.binary_id.eq_ignore_ascii_case(binary_id)
            && stored.revision == revision
            && stored.entries.len() <= MAX_ENTRIES,
        "the snapshot header does not match"
    );
    let mut set = AnnotationSet::default();
    for stored in stored.entries {
        validate_key(&stored.kind, &stored.key).map_err(anyhow::Error::msg)?;
        validate_value(&stored.kind, &stored.entry.value).map_err(anyhow::Error::msg)?;
        ensure!(
            stored.entry.revision <= revision,
            "an entry is from the future"
        );
        set.insert(&stored.kind, &stored.key, stored.entry);
    }
    ensure!(
        set.bytes <= MAX_SET_BYTES,
        "the snapshot exceeds the set bound"
    );
    set.revision = revision;
    Ok(set)
}

/// Snapshot revisions present, newest first.
fn snapshot_revisions(directory: &Path) -> Vec<u64> {
    let mut revisions: Vec<u64> = fs::read_dir(directory)
        .into_iter()
        .flatten()
        .flatten()
        .take(4096)
        .filter_map(|entry| {
            let name = entry.file_name();
            let digits = name
                .to_str()?
                .strip_prefix("snapshot-")?
                .strip_suffix(".json")?;
            (digits.len() == 10).then(|| digits.parse().ok()).flatten()
        })
        .collect();
    revisions.sort_unstable_by(|left, right| right.cmp(left));
    revisions
}

/// Bring `set` up to the newest published revision.
fn catch_up(directory: &Path, binary_id: &str, set: &mut AnnotationSet) -> Result<()> {
    while let Some(revision) = read_log(directory, binary_id, set.revision + 1)? {
        replay(set, revision)?;
    }
    Ok(())
}

fn load_from_disk(directory: &Path, binary_id: &str) -> Result<AnnotationSet> {
    #[cfg(windows)]
    let mut unsafe_snapshot_revision = 0;
    let mut selected = None;
    for revision in snapshot_revisions(directory) {
        match read_snapshot(directory, binary_id, revision) {
            Ok(set) => {
                selected = Some(set);
                break;
            }
            #[cfg(windows)]
            Err(error)
                if error
                    .downcast_ref::<store::trust::UnsafeLocalCache>()
                    .is_some() =>
            {
                unsafe_snapshot_revision = unsafe_snapshot_revision.max(revision);
            }
            Err(_) => {}
        }
    }
    let mut set = selected.unwrap_or_default();
    catch_up(directory, binary_id, &mut set)?;
    #[cfg(windows)]
    if set.revision < unsafe_snapshot_revision {
        return Err(store::trust::UnsafeLocalCache.into());
    }
    Ok(set)
}

type Cache = Mutex<HashMap<(PathBuf, String), Arc<AnnotationSet>>>;

fn cache() -> &'static Cache {
    static CACHE: OnceLock<Cache> = OnceLock::new();
    CACHE.get_or_init(Cache::default)
}

fn cached(root: &Path, binary_id: &str) -> Option<Arc<AnnotationSet>> {
    cache()
        .lock()
        .ok()?
        .get(&(root.to_owned(), binary_id.to_owned()))
        .cloned()
}

#[cfg(windows)]
fn admit_cached_set(root: &Path, directory: &Path, revision: u64) -> Result<()> {
    if store::trust::origin(root) != store::trust::Origin::Local {
        return Ok(());
    }
    store::trust::admit_local_cached_directory(root, directory)?;
    store::trust::admit_local_cached_directory(root, &directory.join("log"))?;
    if revision > 0 {
        let path = log_path(directory, revision);
        let file = File::open(&path).map_err(|_| store::trust::UnsafeLocalCache)?;
        store::trust::admit_local_cached_file(root, &path, &file)?;
    }
    Ok(())
}

fn remember(root: &Path, binary_id: &str, set: &Arc<AnnotationSet>) {
    if let Ok(mut map) = cache().lock() {
        let key = (root.to_owned(), binary_id.to_owned());
        // Never put an older state over a newer one a racing thread stored.
        if map
            .get(&key)
            .is_some_and(|known| known.revision >= set.revision)
        {
            return;
        }
        if map.len() >= MAX_CACHED_SETS && !map.contains_key(&key) {
            map.clear();
        }
        map.insert(key, set.clone());
    }
}

/// The current annotation set of a binary. A binary without annotations has
/// an empty set at revision 0. A set this process loaded before is checked
/// with one file lookup and extended by the revisions published since.
pub fn load(root: &Path, binary_id: &str) -> Result<Arc<AnnotationSet>> {
    if let Some(ov) = crate::overlay::overlay_for(root) {
        let lowered = binary_id.to_ascii_lowercase();
        if cached(&ov, &lowered).is_some() || has_set_in(&ov, &lowered)? {
            return load_from_storage(&ov, root, &lowered);
        }
    }
    load_from_storage(root, root, binary_id)
}

fn load_from_storage(
    storage_root: &Path,
    object_root: &Path,
    binary_id: &str,
) -> Result<Arc<AnnotationSet>> {
    let binary_id = binary_id.to_ascii_lowercase();
    // A set this process holds is current when its directory is still a
    // directory and the next revision is not published: two lookups. Any
    // other state (and every read of a file) goes through the checked
    // directory walk below.
    if let Some(known) = cached(storage_root, &binary_id) {
        store::validate_binary_id(&binary_id)?;
        let mut path = storage_root.to_owned();
        for name in ["objects", &binary_id[..2], &binary_id, "annotations", "v1"] {
            path.push(name);
        }
        if fs::symlink_metadata(&path)
            .is_ok_and(|metadata| metadata.is_dir() && !store::is_redirect(&metadata))
            && fs::symlink_metadata(log_path(&path, known.revision + 1))
                .is_err_and(|error| error.kind() == ErrorKind::NotFound)
        {
            #[cfg(windows)]
            admit_cached_set(storage_root, &path, known.revision)?;
            return Ok(known);
        }
    }
    let Some(directory) = set_directory_in(storage_root, object_root, &binary_id, false)? else {
        return Ok(empty());
    };
    let set = match cached(storage_root, &binary_id) {
        Some(known) => {
            #[cfg(windows)]
            admit_cached_set(storage_root, &directory, known.revision)?;
            match read_log(&directory, &binary_id, known.revision + 1)? {
                None => return Ok(known),
                Some(revision) => {
                    let mut set = (*known).clone();
                    replay(&mut set, revision)?;
                    catch_up(&directory, &binary_id, &mut set)?;
                    set
                }
            }
        }
        None => load_from_disk(&directory, &binary_id)?,
    };
    let set = Arc::new(set);
    remember(storage_root, &binary_id, &set);
    Ok(set)
}

fn empty() -> Arc<AnnotationSet> {
    static EMPTY: OnceLock<Arc<AnnotationSet>> = OnceLock::new();
    EMPTY.get_or_init(Arc::default).clone()
}

/// The change counter of a binary's annotations: 0 when it has none.
pub fn revision(root: &Path, binary_id: &str) -> Result<u64> {
    Ok(load(root, binary_id)?.revision())
}

/// Whether a key is plain text: letters, digits and printable ASCII other
/// than `\` and `"`. No line end of any kind, no invisible or
/// direction-changing character, no escape another tool could read.
pub fn is_plain_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= MAX_KEY_BYTES
        && key.chars().all(|c| match c {
            '\\' | '"' => false,
            ' '..='~' => true,
            c => !c.is_ascii() && c.is_alphanumeric(),
        })
}

/// A rule for new edits only: the key of a kind without a key rule of its
/// own is plain text. Keys of such kinds are printed by exports and shown
/// to agents. The loader does not apply it, so a store written before the
/// rule still opens; the exports encode whatever they find. The types
/// track (`type.*`) is left out: its keys are type names read from debug
/// information, which the exports never print.
fn validate_written_key(kind: &str, key: &str) -> std::result::Result<(), String> {
    match kind {
        FUNCTION_NAME | FUNCTION_COMMENT | ADDRESS_COMMENT | GLOBAL_NAME | VARIABLE_NAME | NOTE
        | TAG => Ok(()),
        kind if kind.starts_with("type.") => Ok(()),
        _ if is_plain_key(key) => Ok(()),
        _ => Err(format!(
            "the key of {kind} is 1 to {MAX_KEY_BYTES} bytes of letters, digits and printable ASCII other than \\ and \""
        )),
    }
}

/// A character that changes how the text around it is shown (bidirectional
/// overrides and isolates, the line and paragraph separators, a byte-order
/// mark) rather than standing for itself. Joiners stay allowed: scripts
/// need them.
fn hides_text(c: char) -> bool {
    matches!(
        c,
        '\u{61c}' | '\u{200e}' | '\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}' | '\u{feff}'
    )
}

/// A rule for new edits only: the comment and note texts, and the shape of
/// a structure entry of the
/// interop track, whose fields an export lists.
fn validate_written_value(kind: &str, value: &Value) -> std::result::Result<(), String> {
    if matches!(kind, FUNCTION_COMMENT | ADDRESS_COMMENT | NOTE)
        && let Some(text) = value.as_str()
        && text.chars().any(hides_text)
    {
        return Err(format!(
            "the text of {kind} must not hold direction-changing, line or paragraph separator or byte-order characters (U+061C, U+200E, U+200F, U+2028 to U+202E, U+2066 to U+2069, U+FEFF): they make the text read differently from what it holds"
        ));
    }
    if kind != crate::interop::STRUCT {
        return Ok(());
    }
    let object = value
        .as_object()
        .ok_or("the value of interop.struct is an object with kind, size and members")?;
    match object.get("kind") {
        None => {}
        Some(Value::String(kind)) if ["struct", "union", "enum"].contains(&kind.as_str()) => {}
        Some(_) => {
            return Err("kind of an interop.struct value is struct, union or enum".to_owned());
        }
    }
    match object.get("size") {
        None | Some(Value::Null) => {}
        Some(size) if size.is_u64() => {}
        Some(_) => return Err("size of an interop.struct value is a byte count".to_owned()),
    }
    match object.get("members") {
        None | Some(Value::Array(_)) => Ok(()),
        Some(_) => Err("members of an interop.struct value is an array".to_owned()),
    }
}

/// Check one edit on its own. The state-dependent rules (unique names)
/// are checked on the state after the whole batch.
fn validate_edit(edit: &Edit) -> std::result::Result<(), String> {
    validate_key(edit.kind(), edit.key())?;
    validate_written_key(edit.kind(), edit.key())?;
    if let Edit::Set { kind, value, .. } | Edit::Restore { kind, value, .. } = edit {
        validate_written_value(kind, value)?;
    }
    match edit {
        Edit::Set { kind, value, .. } => validate_value(kind, value),
        Edit::Restore {
            kind,
            value,
            author,
            ..
        } => {
            validate_author(author.as_deref())?;
            validate_value(kind, value)
        }
        Edit::Remove { .. } => Ok(()),
    }
}

struct Staged<'a> {
    next: AnnotationSet,
    outcomes: Vec<Outcome>,
    stored: Vec<WrittenEdit<'a>>,
}

/// A [`StoredEdit`] as written: it borrows the batch's values instead of
/// copying them (the same fields in the same order, so the same bytes).
#[derive(Serialize)]
struct WrittenEdit<'a> {
    op: &'static str,
    kind: &'a str,
    key: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    value: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    by: Option<Source>,
    #[serde(skip_serializing_if = "Option::is_none")]
    author: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    time_ms: Option<u64>,
}

/// A [`StoredRevision`] as written.
#[derive(Serialize)]
struct WrittenRevision<'a> {
    format: &'static str,
    version: u32,
    binary_id: &'a str,
    revision: u64,
    time_ms: u64,
    by: Source,
    #[serde(skip_serializing_if = "Option::is_none")]
    author: Option<&'a str>,
    edits: Vec<WrittenEdit<'a>>,
}

/// Apply a batch to a copy of `current`. Errors list every refused edit.
fn stage<'a>(
    current: &AnnotationSet,
    edits: &'a [Edit],
    options: &WriteOptions<'_>,
    time_ms: u64,
) -> std::result::Result<Staged<'a>, Vec<EditError>> {
    let mut errors: Vec<EditError> = edits
        .iter()
        .enumerate()
        .filter_map(|(index, edit)| {
            validate_edit(edit)
                .err()
                .map(|message| EditError { index, message })
        })
        .collect();
    if !errors.is_empty() {
        return Err(errors);
    }
    let revision = current.revision + 1;
    let mut next = current.clone();
    next.derived = OnceLock::new();
    let mut outcomes = Vec::with_capacity(edits.len());
    let mut stored = Vec::new();
    for edit in edits {
        let (kind, key) = (edit.kind(), edit.key());
        match edit {
            Edit::Remove { .. } => match next.remove(kind, key) {
                Some(old) => {
                    stored.push(WrittenEdit {
                        op: "remove",
                        kind,
                        key,
                        value: None,
                        by: None,
                        author: None,
                        time_ms: None,
                    });
                    outcomes.push(Outcome::Removed(old));
                }
                None => outcomes.push(Outcome::Absent),
            },
            Edit::Set { value, .. } | Edit::Restore { value, .. } => {
                let (own_by, own_author, own_time) = match edit {
                    Edit::Restore {
                        by,
                        author,
                        time_ms,
                        ..
                    } => (*by, author.as_deref(), *time_ms),
                    _ => (None, None, None),
                };
                let old = next.get(kind, key).cloned();
                if old.as_ref().is_some_and(|old| &old.value == value) {
                    outcomes.push(Outcome::Unchanged);
                    continue;
                }
                next.insert(
                    kind,
                    key,
                    Entry {
                        value: value.clone(),
                        by: own_by.unwrap_or(options.by),
                        author: own_author.or(options.author).map(str::to_owned),
                        time_ms: own_time.unwrap_or(time_ms),
                        revision,
                    },
                );
                stored.push(WrittenEdit {
                    op: "set",
                    kind,
                    key,
                    value: Some(value),
                    by: own_by,
                    author: own_author,
                    time_ms: own_time,
                });
                outcomes.push(match old {
                    Some(old) => Outcome::Changed(old),
                    None => Outcome::Created,
                });
            }
        }
    }
    // Rules of the state after the batch, so a batch may swap two names.
    let mut names: HashMap<&str, (&str, &str)> = HashMap::new();
    let mut clashes: HashMap<(String, String), String> = HashMap::new();
    for kind in [FUNCTION_NAME, GLOBAL_NAME] {
        for (key, entry) in next.kind(kind) {
            let Some(name) = entry.value.as_str() else {
                continue;
            };
            if let Some((other_kind, other_key)) = names.insert(name, (kind, key)) {
                let message = |kind: &str, key: &str| {
                    format!(
                        "the name {name} is already the {kind} of {key}: names of functions and globals are unique in a binary"
                    )
                };
                clashes.insert(
                    (kind.to_owned(), key.to_owned()),
                    message(other_kind, other_key),
                );
                clashes.insert(
                    (other_kind.to_owned(), other_key.to_owned()),
                    message(kind, key),
                );
            }
        }
    }
    for (index, edit) in edits.iter().enumerate() {
        if matches!(edit, Edit::Remove { .. }) {
            continue;
        }
        if let Some(message) = clashes.get(&(edit.kind().to_owned(), edit.key().to_owned())) {
            errors.push(EditError {
                index,
                message: message.clone(),
            });
        }
        if edit.kind() == VARIABLE_NAME
            && let Some((function, identifier)) = parse_variable_key(edit.key())
            && let Some(name) = next
                .get(VARIABLE_NAME, edit.key())
                .and_then(|entry| entry.value["name"].as_str())
        {
            let prefix = format!("0x{function:x}/");
            if let Some((other, _)) = next.prefixed(VARIABLE_NAME, &prefix).find(|(key, entry)| {
                *key != edit.key() && entry.value["name"].as_str() == Some(name)
            }) {
                errors.push(EditError {
                    index,
                    message: format!(
                        "the name {name} is already given to {} in this function ({identifier} would share it)",
                        &other[prefix.len()..]
                    ),
                });
            }
        }
    }
    if next.count > MAX_ENTRIES {
        errors.push(EditError {
            index: edits.len().saturating_sub(1),
            message: format!("the set would exceed {MAX_ENTRIES} entries"),
        });
    }
    if next.bytes > MAX_SET_BYTES {
        errors.push(EditError {
            index: edits.len().saturating_sub(1),
            message: format!("the set would exceed {MAX_SET_BYTES} bytes"),
        });
    }
    if !errors.is_empty() {
        errors.sort_by_key(|error| error.index);
        return Err(errors);
    }
    next.revision = revision;
    Ok(Staged {
        next,
        outcomes,
        stored,
    })
}

/// Write the snapshot of `set` and drop snapshots older than the previous
/// one. A snapshot is a cache: failures are not errors.
fn write_snapshot(directory: &Path, binary_id: &str, set: &AnnotationSet) {
    let stored = StoredSnapshot {
        format: SNAPSHOT_FORMAT.to_owned(),
        version: FORMAT_VERSION,
        binary_id: binary_id.to_owned(),
        revision: set.revision,
        entries: set
            .iter()
            .map(|(kind, key, entry)| StoredEntry {
                kind: kind.to_owned(),
                key: key.to_owned(),
                entry: entry.clone(),
            })
            .collect(),
    };
    let Ok(body) = serde_json::to_vec(&stored) else {
        return;
    };
    if publish(
        directory,
        &snapshot_path(directory, set.revision),
        &framed(&body),
    )
    .is_err()
    {
        return;
    }
    for old in snapshot_revisions(directory)
        .into_iter()
        .filter(|&revision| revision + SNAPSHOT_INTERVAL < set.revision)
    {
        let _ = fs::remove_file(snapshot_path(directory, old));
    }
    // Staging files of writers that died: only regular files named as
    // `staging_path` names them (`<pid>-<nanos>-<sequence>.tmp`); anything
    // else in the directory is left alone.
    let staging_name = |name: &str| {
        name.strip_suffix(".tmp").is_some_and(|stem| {
            let parts: Vec<&str> = stem.split('-').collect();
            parts.len() == 3
                && parts
                    .iter()
                    .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()))
        })
    };
    if let Ok(entries) = fs::read_dir(directory.join("tmp")) {
        for entry in entries.flatten().take(4096) {
            let ours = entry.file_name().to_str().is_some_and(staging_name)
                && entry.file_type().is_ok_and(|kind| kind.is_file());
            let stale = ours
                && entry
                    .metadata()
                    .and_then(|metadata| metadata.modified())
                    .ok()
                    .and_then(|modified| modified.elapsed().ok())
                    .is_some_and(|age| age.as_secs() > STALE_STAGING_SECONDS);
            if stale {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}

fn seed_snapshot(directory: &Path, binary_id: &str, set: &AnnotationSet) -> Result<()> {
    let stored = StoredSnapshot {
        format: SNAPSHOT_FORMAT.to_owned(),
        version: FORMAT_VERSION,
        binary_id: binary_id.to_owned(),
        revision: set.revision,
        entries: set
            .iter()
            .map(|(kind, key, entry)| StoredEntry {
                kind: kind.to_owned(),
                key: key.to_owned(),
                entry: entry.clone(),
            })
            .collect(),
    };
    let body = serde_json::to_vec(&stored)?;
    let _ = publish(
        directory,
        &snapshot_path(directory, set.revision),
        &framed(&body),
    )?;
    Ok(())
}

/// Apply a batch of edits as one revision: all of them or none. Safe to
/// call from several threads and processes on one store at once.
pub fn apply(
    root: &Path,
    binary_id: &str,
    edits: &[Edit],
    options: &WriteOptions<'_>,
) -> Result<Applied> {
    apply_at(root, binary_id, edits, options, now_ms())
}

/// [`apply`] with the batch's time given by the caller.
pub fn apply_at(
    root: &Path,
    binary_id: &str,
    edits: &[Edit],
    options: &WriteOptions<'_>,
    time_ms: u64,
) -> Result<Applied> {
    store::validate_binary_id(binary_id)?;
    let binary_id = binary_id.to_ascii_lowercase();
    validate_author(options.author).map_err(anyhow::Error::msg)?;
    ensure!(
        edits.len() <= MAX_ENTRIES,
        "a batch holds at most {MAX_ENTRIES} edits"
    );
    let overlay_root = crate::overlay::overlay_for(root);
    let mut directory = None;
    for _ in 0..MAX_PUBLISH_ATTEMPTS {
        let current = load(root, &binary_id)?;
        if let Some(expected) = options.expected_revision
            && expected != current.revision
        {
            return Ok(Applied::Conflict {
                revision: current.revision,
                expected,
            });
        }
        let staged = match stage(&current, edits, options, time_ms) {
            Ok(staged) => staged,
            Err(errors) => {
                return Ok(Applied::Rejected {
                    revision: current.revision,
                    errors,
                });
            }
        };
        if staged.stored.is_empty() {
            return Ok(Applied::Unchanged {
                revision: current.revision,
                outcomes: staged.outcomes,
            });
        }
        let revision = staged.next.revision;
        let body = serde_json::to_vec(&WrittenRevision {
            format: REVISION_FORMAT,
            version: FORMAT_VERSION,
            binary_id: &binary_id,
            revision,
            time_ms,
            by: options.by,
            author: options.author,
            edits: staged.stored,
        })?;
        ensure!(
            body.len() as u64 <= MAX_REVISION_BYTES,
            "the batch serializes to more than {MAX_REVISION_BYTES} bytes"
        );
        let directory = match &directory {
            Some(directory) => directory,
            None => {
                let created = if let Some(ref ov) = overlay_root {
                    store::trust::prepare_scratch_root(ov)?;
                    let existed = set_directory_in(ov, root, &binary_id, false)?.is_some();
                    let dir = set_directory_in(ov, root, &binary_id, true)?
                        .context("creating the overlay annotation set")?;
                    if !existed && current.revision > 0 {
                        seed_snapshot(&dir, &binary_id, &current)?;
                    }
                    dir
                } else {
                    set_directory(root, &binary_id, true)?.context("creating the annotation set")?
                };
                directory.insert(created)
            }
        };
        // Framed in place: a large revision is not copied.
        let mut body = body;
        let digest = format!("{:x}", Sha256::digest(&body));
        body.push(b'\n');
        body.extend_from_slice(digest.as_bytes());
        body.push(b'\n');
        if !publish(directory, &log_path(directory, revision), &body)? {
            // Another writer published this revision. Apply on its state.
            continue;
        }
        let next = Arc::new(staged.next);
        let storage_key = overlay_root.as_deref().unwrap_or(root);
        remember(storage_key, &binary_id, &next);
        if revision % SNAPSHOT_INTERVAL == 0 {
            write_snapshot(directory, &binary_id, &next);
        }
        return Ok(Applied::Applied {
            revision,
            outcomes: staged.outcomes,
        });
    }
    bail!("the annotation set changed {MAX_PUBLISH_ATTEMPTS} times while this batch waited")
}

/// The JSON form of an entry in listings and in the interchange document.
pub fn entry_json(kind: &str, key: &str, entry: &Entry) -> Value {
    let mut row = json!({
        "kind": kind,
        "key": key,
        "value": entry.value,
        "by": entry.by,
        "time_ms": entry.time_ms,
        "revision": entry.revision,
    });
    if let Some(author) = &entry.author {
        row["author"] = json!(author);
    }
    row
}

#[cfg(test)]
mod tests;

#[cfg(all(test, windows))]
mod private_windows_output_tests {
    use super::*;

    fn grant_world_read(path: &Path) -> Result<()> {
        let output = std::process::Command::new("icacls")
            .arg(path)
            .arg("/grant")
            .arg(if path.is_dir() {
                "*S-1-1-0:(OI)(CI)(R)"
            } else {
                "*S-1-1-0:(R)"
            })
            .output()?;
        ensure!(
            output.status.success(),
            "icacls failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    }

    fn set(name: &str) -> Result<(PathBuf, String, PathBuf)> {
        let root = store::trust::tests::scratch(name);
        let binary_id = "a".repeat(64);
        store::object_directory(&root, &binary_id, true)?;
        let directory = set_directory(&root, &binary_id, true)?.context("annotation set")?;
        Ok((root, binary_id, directory))
    }

    #[test]
    fn nonempty_public_annotation_tmp_refuses_private_revision_bytes() -> Result<()> {
        let (root, binary_id, directory) = set("windows-public-annotation-tmp")?;
        let temporary = directory.join("tmp");
        fs::write(temporary.join("existing"), b"fixture")?;
        grant_world_read(&temporary)?;
        assert!(set_directory(&root, &binary_id, false)?.is_some());
        assert!(set_directory(&root, &binary_id, true).is_err());
        let target = log_path(&directory, 1);
        assert!(publish(&directory, &target, b"private annotation").is_err());
        assert!(!target.exists());
        assert_eq!(fs::read_dir(&temporary)?.count(), 1);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn nonempty_public_annotation_log_refuses_publication() -> Result<()> {
        let (root, binary_id, directory) = set("windows-public-annotation-log")?;
        let log = directory.join("log");
        fs::write(log.join("existing"), b"fixture")?;
        grant_world_read(&log)?;
        let error = set_directory(&root, &binary_id, false).unwrap_err();
        ensure!(
            error
                .downcast_ref::<store::trust::UnsafeLocalCache>()
                .is_some(),
            "unexpected error: {error:#}"
        );
        assert!(set_directory(&root, &binary_id, true).is_err());
        let target = log_path(&directory, 1);
        assert!(publish(&directory, &target, b"private annotation").is_err());
        assert!(!target.exists());
        assert_eq!(fs::read_dir(directory.join("tmp"))?.count(), 0);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn empty_public_annotation_tmp_is_repaired_before_publication() -> Result<()> {
        let (root, binary_id, directory) = set("windows-empty-public-annotation-tmp")?;
        let temporary = directory.join("tmp");
        grant_world_read(&temporary)?;
        set_directory(&root, &binary_id, true)?;
        windows_profile::verify_confidential_directory(&temporary)?;
        let target = log_path(&directory, 1);
        assert!(publish(&directory, &target, b"private annotation")?);
        let file = File::open(&target)?;
        windows_profile::verify_private_file(&file)?;
        assert_eq!(fs::read(&target)?, b"private annotation");
        drop(file);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    fn seed_revision(root: &Path, binary_id: &str) -> Result<()> {
        let applied = apply_at(
            root,
            binary_id,
            &[Edit::set(NOTE, "research", "private finding")],
            &WriteOptions::default(),
            1_000,
        )?;
        ensure!(
            matches!(applied, Applied::Applied { revision: 1, .. }),
            "annotation revision was not written"
        );
        Ok(())
    }

    #[test]
    fn cached_local_set_refuses_public_log_directory() -> Result<()> {
        let (root, binary_id, directory) = set("windows-public-annotation-read-dir")?;
        seed_revision(&root, &binary_id)?;
        assert_eq!(load(&root, &binary_id)?.revision(), 1);
        grant_world_read(&directory.join("log"))?;
        let error = load(&root, &binary_id).unwrap_err();
        ensure!(
            error
                .downcast_ref::<store::trust::UnsafeLocalCache>()
                .is_some(),
            "unexpected error: {error:#}"
        );
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn empty_local_set_refuses_public_log_absence_claim() -> Result<()> {
        let (root, binary_id, directory) = set("windows-public-empty-annotation-log")?;
        grant_world_read(&directory.join("log"))?;
        let error = load(&root, &binary_id).unwrap_err();
        ensure!(
            error
                .downcast_ref::<store::trust::UnsafeLocalCache>()
                .is_some(),
            "unexpected error: {error:#}"
        );
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn cached_local_set_refuses_public_revision_file() -> Result<()> {
        let (root, binary_id, directory) = set("windows-public-annotation-read-file")?;
        seed_revision(&root, &binary_id)?;
        assert_eq!(load(&root, &binary_id)?.revision(), 1);
        grant_world_read(&log_path(&directory, 1))?;
        let error = load(&root, &binary_id).unwrap_err();
        ensure!(
            error
                .downcast_ref::<store::trust::UnsafeLocalCache>()
                .is_some(),
            "unexpected error: {error:#}"
        );
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn received_annotation_set_can_be_read_without_local_acl_attestation() -> Result<()> {
        let (root, binary_id, directory) = set("windows-received-annotation-read")?;
        seed_revision(&root, &binary_id)?;
        grant_world_read(&directory.join("log"))?;
        store::trust::declare_scratch(&root, store::trust::Origin::Received);
        ensure!(
            store::trust::origin(&root) == store::trust::Origin::Received,
            "received store was not marked"
        );
        assert_eq!(load(&root, &binary_id)?.revision(), 1);
        fs::remove_dir_all(root)?;
        Ok(())
    }
}

#[cfg(all(test, target_os = "macos"))]
mod private_output_tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn publication_is_private_and_refuses_public_existing_file() -> Result<()> {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let root = std::env::temp_dir().join(format!(
            "zword-annotation-private-{}-{stamp}",
            std::process::id()
        ));
        store::private_directory_builder(false).create(&root)?;
        store::private_directory_builder(false).create(root.join("log"))?;
        store::private_directory_builder(false).create(root.join("tmp"))?;
        let target = root.join("log").join("0000000001.json");
        assert!(publish(&root, &target, b"private annotation")?);
        let file = File::open(&target)?;
        private_annotation_file(&file)?;
        assert_eq!(fs::read(&target)?, b"private annotation");
        assert!(!publish(&root, &target, b"second writer")?);
        fs::set_permissions(&target, fs::Permissions::from_mode(0o644))?;
        assert!(publish(&root, &target, b"must not publish").is_err());
        assert_eq!(fs::read(&target)?, b"private annotation");
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn publication_refuses_shared_writable_directory_before_bytes() -> Result<()> {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let root = std::env::temp_dir().join(format!(
            "zword-annotation-shared-{}-{stamp}",
            std::process::id()
        ));
        store::private_directory_builder(false).create(&root)?;
        store::private_directory_builder(false).create(root.join("log"))?;
        store::private_directory_builder(false).create(root.join("tmp"))?;
        fs::set_permissions(&root, fs::Permissions::from_mode(0o777))?;
        let target = root.join("log").join("0000000001.json");
        assert!(publish(&root, &target, b"confidential").is_err());
        assert!(!target.exists());
        assert_eq!(fs::read_dir(root.join("tmp"))?.count(), 0);
        fs::remove_dir_all(root)?;
        Ok(())
    }
}
