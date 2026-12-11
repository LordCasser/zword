//! Installation trust: which stores and capsules this installation produced.
//!
//! Every integrity check inside a store or a capsule is a hash kept in or
//! beside the data it covers (a file name, an index, a manifest, a seal).
//! Those checks detect corruption and the substitution of one part of a
//! record. They cannot detect an author: whoever writes a whole store can
//! make all of it agree, including fabricated analysis filed under the
//! SHA-256 of a genuine binary. This module therefore keeps the one fact a
//! hash cannot carry, outside anything that can be shared:
//!
//! * a per-user installation key (32 random bytes in the per-user state
//!   directory, readable by the user only), and
//! * a registry in the same directory of the store roots this installation
//!   created and of the capsule seals it produced. Entry names and states
//!   are HMAC-SHA-256 values under that key, so a copied registry entry
//!   means nothing under another key.
//!
//! A store root is identified by its resolved path together with the
//! directory's file-system identity (device and inode, or volume serial and
//! file index, and the creation time where the host reports one). Nothing
//! inside a store can assert trust for it.
//!
//! [`origin`] reports one of three states. `Local`: this installation
//! created that directory. `Received`: this installation created the
//! directory but filled it from content it did not produce (a capsule from
//! elsewhere). `Unknown`: no entry, which covers a store copied, moved,
//! restored from a backup or written by a release without this registry, and
//! every store when the key cannot be read. Records of a store that is not
//! `Local` are "cached, unauthenticated: integrity-checked only".
//!
//! Limits, stated plainly:
//!
//! * The entry vouches for the directory, not for each file in it. Anyone
//!   who can write into a `Local` store in place (the same user, a shared or
//!   network directory, a removable disk edited elsewhere) is trusted as the
//!   user. Merging received files into a `Local` store makes them `Local`.
//! * The key is symmetric and per user. It says nothing to another
//!   installation: a capsule or store from a colleague is always `Received`
//!   or `Unknown` here, however honest. A process running as the same user
//!   can read the key.
//! * `Local` means "written by this installation", not "correct".
//! * A moved or restored store is `Unknown` until [`adopt_store`] is called
//!   for it, which is a decision only the user can make.
//! * Stores that hold derived records outside the graph and semantic packs
//!   and the function index (sweep rows, string and reference indexes, the
//!   search index) are labelled by the same store state, but the recompute
//!   policy below gates only the readers named there.
//!
//! [`CachePolicy::RecomputeUnauthenticated`] makes the cached readers of a
//! store that is not `Local` behave as if the store held no derived records:
//! an unpinned lookup misses, so the caller analyses the input bytes again,
//! and a pinned read is served only for an artifact ID this process computed
//! itself. An artifact ID is the SHA-256 of a manifest that lists the
//! digests of its payload, and readers check both, so an ID computed here
//! authenticates the bytes read back whoever wrote the file. The set of
//! such IDs lives in memory, holds at most [`MAX_ATTESTED`] entries and is
//! lost at exit: under this policy a later process recomputes.

// Three foreign calls with no library equivalent in the dependency set: the
// effective user ID, the Windows random generator and the Windows file ID.
#![allow(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
#[cfg(target_os = "macos")]
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result, ensure};
use hmac::{Hmac, Mac};
use serde::Serialize;
use sha2::{Digest, Sha256};

const KEY_BYTES: usize = 32;
const KEY_FILE: &str = "installation.key";
const STORES: &str = "stores";
const CAPSULES: &str = "capsules";
/// Registry sizes above which a registration removes entries. A store entry
/// is stale when its directory is gone or is another directory now. Capsule
/// entries carry no path, so the oldest are dropped: a capsule produced
/// longer ago than this many others reads as `Received`.
const MAX_STORE_ENTRIES: usize = 1024;
const MAX_CAPSULE_ENTRIES: usize = 65_536;
const MAX_ENTRY_BYTES: u64 = 16 * 1024;
/// The most artifact IDs one process attests under the recompute policy.
/// Later IDs are not recorded, and reads of them are refused with
/// [`UnauthenticatedCache`].
pub const MAX_ATTESTED: usize = 1 << 20;
const MAX_REMEMBERED_ROOTS: usize = 256;

/// Who produced a store or a capsule, as far as this installation can tell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    /// Created and filled by this installation.
    Local,
    /// Created here from content this installation did not produce.
    Received,
    /// No record: copied, moved, older than the registry, or no key.
    Unknown,
}

impl Origin {
    /// Whether cached analysis from here is more than internally consistent.
    pub fn authenticated(self) -> bool {
        self == Self::Local
    }

    /// The words a reply should use for a cached record from such a store.
    /// Never "verified": a hash check is not authentication.
    pub fn cache_label(self) -> &'static str {
        match self {
            Self::Local => "cached, produced by this installation",
            Self::Received | Self::Unknown => "cached, unauthenticated: integrity-checked only",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Received => "received",
            Self::Unknown => "unknown",
        }
    }
}

impl std::fmt::Display for Origin {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.write_str(self.name())
    }
}

/// The trust state of a store or capsule, in the form a reply can carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Provenance {
    pub origin: Origin,
    pub authenticated: bool,
    pub cache_label: &'static str,
}

impl From<Origin> for Provenance {
    fn from(origin: Origin) -> Self {
        Self {
            origin,
            authenticated: origin.authenticated(),
            cache_label: origin.cache_label(),
        }
    }
}

/// What the cached readers do with a store that is not [`Origin::Local`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CachePolicy {
    /// Serve cached records. Callers label them with [`provenance`].
    ServeLabelled = 0,
    /// Serve only what this process computed; see the module notes.
    RecomputeUnauthenticated = 1,
}

static POLICY: AtomicU8 = AtomicU8::new(0);

/// Choose the policy for this process. Set it before the first analysis:
/// artifact IDs are attested only while the recompute policy is in force.
pub fn set_cache_policy(policy: CachePolicy) {
    POLICY.store(policy as u8, Ordering::SeqCst);
}

pub fn cache_policy() -> CachePolicy {
    // A test chooses the policy for its own thread, so tests that run
    // beside it in the same process keep the default.
    #[cfg(test)]
    if let Some(policy) = tests::THREAD_POLICY.with(|policy| policy.get()) {
        return policy;
    }
    if POLICY.load(Ordering::Relaxed) == CachePolicy::RecomputeUnauthenticated as u8 {
        CachePolicy::RecomputeUnauthenticated
    } else {
        CachePolicy::ServeLabelled
    }
}

/// A cached record was refused because its store is not authenticated and
/// the policy asks for recomputation. Not a damaged-store error.
#[derive(Debug)]
pub struct UnauthenticatedCache {
    pub origin: Origin,
    pub record: String,
}

impl std::fmt::Display for UnauthenticatedCache {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            out,
            "refusing cached {}: the store's origin is {} (integrity-checked only, not authenticated) and this process was not the one that computed the record; analyse the input again",
            self.record, self.origin
        )
    }
}

impl std::error::Error for UnauthenticatedCache {}

#[derive(Debug)]
pub(crate) struct UnsafeLocalCache;

impl std::fmt::Display for UnsafeLocalCache {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.write_str(
            "local cached file could not be privately admitted; analyze the verified input again",
        )
    }
}

impl std::error::Error for UnsafeLocalCache {}

#[cfg(windows)]
fn local_cached_directory_is_private(root: &Path, directory: &Path) -> Result<()> {
    use std::path::Component;

    let relative = directory.strip_prefix(root)?;
    ensure!(
        relative
            .components()
            .all(|component| matches!(component, Component::Normal(_))),
        "cached directory is not a plain store descendant"
    );
    crate::windows_path_trust::windows_profile::verify_confidential_directory(directory)
}

#[cfg(windows)]
pub(crate) fn admit_local_cached_directory(root: &Path, directory: &Path) -> Result<()> {
    if origin(root) != Origin::Local {
        return Ok(());
    }
    local_cached_directory_is_private(root, directory).map_err(|_| UnsafeLocalCache.into())
}

#[cfg(not(windows))]
pub(crate) fn admit_local_cached_directory(root: &Path, directory: &Path) -> Result<()> {
    let _ = (root, directory);
    Ok(())
}

#[cfg(windows)]
pub(crate) fn admit_local_cached_file(root: &Path, path: &Path, opened: &File) -> Result<()> {
    if origin(root) != Origin::Local {
        return Ok(());
    }
    let admitted = || -> Result<()> {
        let parent = path.parent().context("cached file has no parent")?;
        local_cached_directory_is_private(root, parent)?;
        local_cached_file_is_private(root, path, opened)
    };
    admitted().map_err(|_| UnsafeLocalCache.into())
}

/// [`admit_local_cached_directory`] for a caller about to list `directory`
/// and admit files in it with [`admit_local_cached_listed_file`]. Returns
/// whether the store is [`Origin::Local`], which is when the directory was
/// checked and its files need their checks.
#[cfg(windows)]
pub(crate) fn admit_local_cached_listing(root: &Path, directory: &Path) -> Result<bool> {
    if origin(root) != Origin::Local {
        return Ok(false);
    }
    local_cached_directory_is_private(root, directory)
        .map_err(|_| anyhow::Error::from(UnsafeLocalCache))?;
    Ok(true)
}

/// [`admit_local_cached_file`] for a file directly in a directory for which
/// [`admit_local_cached_listing`] just returned true, opened under a name
/// of the listing made after that call. The origin of the store and the
/// check of the directory and its ancestors are that one call's for the
/// whole listing instead of one more of each per file; every check of the
/// file itself is made.
#[cfg(windows)]
pub(crate) fn admit_local_cached_listed_file(
    root: &Path,
    path: &Path,
    opened: &File,
) -> Result<()> {
    local_cached_file_is_private(root, path, opened).map_err(|_| UnsafeLocalCache.into())
}

#[cfg(windows)]
fn local_cached_file_is_private(root: &Path, path: &Path, opened: &File) -> Result<()> {
    use std::path::Component;

    {
        let relative = path.strip_prefix(root)?;
        ensure!(
            relative.components().count() > 0
                && relative
                    .components()
                    .all(|component| matches!(component, Component::Normal(_))),
            "cached file path is not a plain store descendant"
        );
        let metadata = fs::symlink_metadata(path)?;
        ensure!(
            metadata.is_file() && !crate::store::is_redirect(&metadata),
            "cached file path is redirected or not regular"
        );
        ensure!(opened.metadata()?.is_file(), "cached file is not regular");
        crate::windows_path_trust::windows_profile::verify_private_file(opened)?;
        let current = File::open(path)?;
        let original_identity = object_identity(opened)?;
        let current_identity = object_identity(&current)?;
        ensure!(
            (original_identity.device, original_identity.inode)
                == (current_identity.device, current_identity.inode),
            "cached file changed while it was admitted"
        );
        Ok(())
    }
}

#[cfg(not(windows))]
pub(crate) fn admit_local_cached_file(root: &Path, path: &Path, opened: &File) -> Result<()> {
    let _ = (root, path, opened);
    Ok(())
}

static ATTESTED: Mutex<Option<HashSet<[u8; 32]>>> = Mutex::new(None);

fn attest_digest(digest: [u8; 32]) {
    if cache_policy() != CachePolicy::RecomputeUnauthenticated {
        return;
    }
    if let Ok(mut attested) = ATTESTED.lock() {
        let set = attested.get_or_insert_with(HashSet::new);
        if set.len() < MAX_ATTESTED {
            set.insert(digest);
        }
    }
}

fn is_attested(digest: &[u8; 32]) -> bool {
    ATTESTED
        .lock()
        .is_ok_and(|attested| attested.as_ref().is_some_and(|set| set.contains(digest)))
}

fn parse_id(text: &str) -> Option<[u8; 32]> {
    let bytes = text.as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    let digit = |byte: u8| match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    };
    let mut out = [0; 32];
    for (slot, pair) in out.iter_mut().zip(bytes.chunks_exact(2)) {
        *slot = digit(pair[0])? << 4 | digit(pair[1])?;
    }
    Some(out)
}

fn named_digest(kind: &str, name: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(kind.as_bytes());
    hasher.update([0]);
    hasher.update(name);
    hasher.finalize().into()
}

/// Record that this process computed the artifact with this ID (the SHA-256
/// of its manifest). Does nothing under the default policy.
pub(crate) fn attest(artifact_id: &str) {
    if let Some(digest) = parse_id(artifact_id) {
        attest_digest(digest);
    }
}

/// [`attest`] for a record that has no content ID of its own, such as the
/// function index: `name` is the path this process published it under. The
/// file is not bound by content, so this covers a store nobody else writes
/// while the process runs, which is the case the policy is for.
pub(crate) fn attest_named(kind: &str, name: &Path) {
    attest_digest(named_digest(kind, name.as_os_str().as_encoded_bytes()));
}

/// Whether a cached record with this artifact ID may be served from `root`.
pub(crate) fn admits(root: &Path, artifact_id: &str) -> bool {
    cache_policy() == CachePolicy::ServeLabelled
        || parse_id(artifact_id).is_some_and(|digest| is_attested(&digest))
        || origin(root) == Origin::Local
}

pub(crate) fn admits_named(root: &Path, kind: &str, name: &Path) -> bool {
    cache_policy() == CachePolicy::ServeLabelled
        || is_attested(&named_digest(kind, name.as_os_str().as_encoded_bytes()))
        || origin(root) == Origin::Local
}

/// [`admits`] as an error for a read that names its record.
pub(crate) fn require(root: &Path, artifact_id: &str, record: &str) -> Result<()> {
    if admits(root, artifact_id) {
        return Ok(());
    }
    Err(UnauthenticatedCache {
        origin: origin(root),
        record: format!("{record} {artifact_id}"),
    }
    .into())
}

struct Installation {
    directory: PathBuf,
    key: [u8; KEY_BYTES],
}

static STATE_DIRECTORY: Mutex<Option<PathBuf>> = Mutex::new(None);
static INSTALLATION: OnceLock<Result<Installation, String>> = OnceLock::new();

/// Keep the installation key and registry in `directory` instead of the
/// per-user default. For tests and embedders; fails once the key was read.
#[doc(hidden)]
pub fn use_state_directory(directory: &Path) -> Result<()> {
    let mut chosen = STATE_DIRECTORY
        .lock()
        .map_err(|_| anyhow::anyhow!("trust state lock is poisoned"))?;
    ensure!(
        INSTALLATION.get().is_none() || chosen.as_deref() == Some(directory),
        "the installation key was already read from another directory"
    );
    *chosen = Some(directory.to_owned());
    Ok(())
}

fn default_state_directory() -> Option<PathBuf> {
    // Unit tests never touch the user's own key or registry.
    #[cfg(test)]
    {
        #[cfg(windows)]
        let base = std::env::var_os("LOCALAPPDATA").map(PathBuf::from)?;
        #[cfg(not(windows))]
        let base = std::env::temp_dir();
        Some(base.join(format!("zword-test-trust-{}", std::process::id())))
    }
    #[cfg(not(test))]
    {
        let variable = |name: &str| {
            std::env::var_os(name)
                .map(PathBuf::from)
                .filter(|path| path.is_absolute())
        };
        if let Some(directory) = variable("ZWORD_STATE_DIR") {
            return Some(directory);
        }
        if cfg!(windows) {
            variable("LOCALAPPDATA").map(|base| base.join("zword"))
        } else if cfg!(target_os = "macos") {
            variable("HOME").map(|home| home.join("Library/Application Support/zword"))
        } else {
            variable("XDG_STATE_HOME")
                .or_else(|| variable("HOME").map(|home| home.join(".local/state")))
                .map(|base| base.join("zword"))
        }
    }
}

#[cfg(unix)]
fn effective_user() -> u32 {
    unsafe extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: geteuid takes no arguments, has no preconditions and cannot fail.
    unsafe { geteuid() }
}

/// Whether a directory or file belongs to the current user and nobody else
/// may write it (`exclusive` also forbids reading by others). On hosts
/// without Unix permission bits this checks only what the metadata shows;
/// see [`crate::store::private_directory_builder`] for the Windows ACL note.
pub(crate) fn owned_private(metadata: &fs::Metadata, exclusive: bool) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let forbidden = if exclusive { 0o077 } else { 0o022 };
        metadata.uid() == effective_user() && metadata.mode() & forbidden == 0
    }
    #[cfg(not(unix))]
    {
        let _ = (metadata, exclusive);
        true
    }
}

#[cfg(windows)]
fn windows_confidential_directory(path: &Path) -> io::Result<()> {
    crate::windows_path_trust::windows_profile::verify_confidential_directory(path)
        .map_err(|error| io::Error::new(io::ErrorKind::PermissionDenied, format!("{error:#}")))
}

#[cfg(windows)]
fn windows_preflight_confidential_directory(path: &Path) -> io::Result<()> {
    crate::windows_path_trust::windows_profile::preflight_confidential_directory(path)
        .map_err(|error| io::Error::new(io::ErrorKind::PermissionDenied, format!("{error:#}")))
}

#[cfg(windows)]
fn windows_prepare_confidential_directory(path: &Path) -> io::Result<()> {
    crate::windows_path_trust::windows_profile::admit_or_protect_empty_confidential_directory(path)
        .map_err(|error| io::Error::new(io::ErrorKind::PermissionDenied, format!("{error:#}")))
}

#[cfg(windows)]
fn windows_private_file(file: &File) -> io::Result<()> {
    crate::windows_path_trust::windows_profile::verify_private_file(file)
        .map_err(|error| io::Error::new(io::ErrorKind::PermissionDenied, format!("{error:#}")))
}

#[cfg(windows)]
fn windows_create_private_file(path: &Path) -> io::Result<File> {
    crate::windows_path_trust::windows_profile::create_private_generated_file(path)
        .map_err(|error| io::Error::new(io::ErrorKind::PermissionDenied, format!("{error:#}")))
}

fn random_bytes(out: &mut [u8]) -> io::Result<()> {
    #[cfg(unix)]
    {
        File::open("/dev/urandom")?.read_exact(out)
    }
    #[cfg(windows)]
    {
        #[link(name = "advapi32")]
        unsafe extern "system" {
            // RtlGenRandom, the documented export name.
            #[link_name = "SystemFunction036"]
            fn rtl_gen_random(buffer: *mut u8, length: u32) -> u8;
        }
        // SAFETY: the pointer and length describe `out`, which is writable
        // for the whole call.
        if unsafe { rtl_gen_random(out.as_mut_ptr(), out.len() as u32) } == 0 {
            return Err(io::Error::other("the system random generator failed"));
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = out;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "no system random generator on this host",
        ))
    }
}

fn read_key(path: &Path) -> Result<Option<[u8; KEY_BYTES]>, String> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(format!("reading {}: {error}", path.display())),
    };
    if !metadata.is_file()
        || crate::store::is_redirect(&metadata)
        || metadata.len() != KEY_BYTES as u64
        || !owned_private(&metadata, true)
    {
        return Err(format!(
            "{} is not a private {KEY_BYTES}-byte key file of this user",
            path.display()
        ));
    }
    #[cfg(target_os = "macos")]
    let mut file = {
        use crate::macos_path_trust::{self, ObjectKind};

        macos_path_trust::admit_original_path(path, ObjectKind::ConfidentialFile, false)
            .map_err(|error| format!("admitting {}: {error}", path.display()))?;
        let file = macos_path_trust::admit_open_path(path, ObjectKind::ConfidentialFile)
            .map_err(|error| format!("opening {}: {error}", path.display()))?;
        let opened = file
            .metadata()
            .map_err(|error| format!("reading {}: {error}", path.display()))?;
        if !opened.is_file() || opened.len() != KEY_BYTES as u64 || !owned_private(&opened, true) {
            return Err(format!(
                "{} is not a private {KEY_BYTES}-byte key file of this user",
                path.display()
            ));
        }
        file
    };
    #[cfg(windows)]
    let mut file = {
        let file =
            File::open(path).map_err(|error| format!("reading {}: {error}", path.display()))?;
        windows_private_file(&file)
            .map_err(|error| format!("admitting {}: {error}", path.display()))?;
        file
    };
    #[cfg(all(not(target_os = "macos"), not(windows)))]
    let mut file =
        File::open(path).map_err(|error| format!("reading {}: {error}", path.display()))?;
    let mut key = [0; KEY_BYTES];
    file.read_exact(&mut key)
        .map_err(|error| format!("reading {}: {error}", path.display()))?;
    Ok(Some(key))
}

fn load_installation() -> Result<Installation, String> {
    let chosen = STATE_DIRECTORY
        .lock()
        .ok()
        .and_then(|chosen| chosen.clone());
    let directory = chosen
        .or_else(default_state_directory)
        .ok_or("no per-user state directory is known (set ZWORD_STATE_DIR)")?;
    load_installation_at(directory)
}

fn load_installation_at(directory: PathBuf) -> Result<Installation, String> {
    #[cfg(windows)]
    windows_preflight_confidential_directory(&directory)
        .map_err(|error| format!("admitting {}: {error}", directory.display()))?;
    crate::store::create_private_directory_all(&directory)
        .map_err(|error| format!("creating {}: {error}", directory.display()))?;
    let metadata = fs::symlink_metadata(&directory)
        .map_err(|error| format!("opening {}: {error}", directory.display()))?;
    if !metadata.is_dir()
        || crate::store::is_redirect(&metadata)
        || !owned_private(&metadata, false)
    {
        return Err(format!(
            "{} is not a directory only this user can write",
            directory.display()
        ));
    }
    #[cfg(windows)]
    windows_prepare_confidential_directory(&directory)
        .map_err(|error| format!("admitting {}: {error}", directory.display()))?;
    #[cfg(target_os = "macos")]
    {
        use crate::macos_path_trust::{self, ObjectKind};

        macos_path_trust::admit_original_path(&directory, ObjectKind::ConfidentialDirectory, false)
            .map_err(|error| format!("admitting {}: {error}", directory.display()))?;
        let held = macos_path_trust::admit_open_path(&directory, ObjectKind::ConfidentialDirectory)
            .map_err(|error| format!("opening {}: {error}", directory.display()))?;
        let opened = held
            .metadata()
            .map_err(|error| format!("reading {}: {error}", directory.display()))?;
        if !opened.is_dir() || !owned_private(&opened, true) {
            return Err(format!(
                "{} is not a directory private to this user",
                directory.display()
            ));
        }
    }
    let path = directory.join(KEY_FILE);
    for _ in 0..3 {
        if let Some(key) = read_key(&path)? {
            return Ok(Installation { directory, key });
        }
        let mut key = [0; KEY_BYTES];
        random_bytes(&mut key).map_err(|error| format!("generating a key: {error}"))?;
        let temporary = directory.join(format!(
            ".key-{}-{}.tmp",
            std::process::id(),
            NEXT_TEMPORARY.fetch_add(1, Ordering::Relaxed)
        ));
        #[cfg(windows)]
        let opened = windows_create_private_file(&temporary);
        #[cfg(not(windows))]
        let opened = crate::store::private_file_options().open(&temporary);
        let written = opened
            .and_then(|mut file| {
                #[cfg(target_os = "macos")]
                {
                    use std::os::fd::AsRawFd;

                    let metadata = file.metadata()?;
                    if !metadata.is_file() || !owned_private(&metadata, true) {
                        return Err(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            "new installation key file is not private",
                        ));
                    }
                    crate::macos_path_trust::admit_fd(
                        file.as_raw_fd(),
                        crate::macos_path_trust::ObjectKind::ConfidentialFile,
                    )
                    .map_err(|error| {
                        crate::macos_path_trust::named(
                            error,
                            "new installation key file",
                            &temporary,
                        )
                    })?;
                }
                file.write_all(&key)?;
                file.sync_all()
            })
            // Never replaces a key another process published first.
            .and_then(|()| fs::hard_link(&temporary, &path));
        let _ = fs::remove_file(&temporary);
        match written {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(format!("writing {}: {error}", path.display())),
        }
    }
    Err(format!("{} could not be created", path.display()))
}

static NEXT_TEMPORARY: AtomicU64 = AtomicU64::new(0);

fn installation() -> Option<&'static Installation> {
    INSTALLATION.get_or_init(load_installation).as_ref().ok()
}

/// Why this process has no installation key, if it has none. Without a key
/// every store is `Unknown` and no snapshot verification record is accepted.
pub fn key_unavailable() -> Option<String> {
    INSTALLATION
        .get_or_init(load_installation)
        .as_ref()
        .err()
        .cloned()
}

fn keyed(key: &[u8; KEY_BYTES], domain: &str, parts: &[&[u8]]) -> Hmac<Sha256> {
    let mut mac = <Hmac<Sha256> as Mac>::new_from_slice(key).expect("HMAC takes any key size");
    mac.update(domain.as_bytes());
    mac.update(&[0]);
    for part in parts {
        // Length-prefixed, so no two part lists share an encoding.
        mac.update(&(part.len() as u64).to_le_bytes());
        mac.update(part);
    }
    mac
}

/// HMAC-SHA-256 of `parts` under the installation key, or `None` without one.
pub(crate) fn mac(domain: &str, parts: &[&[u8]]) -> Option<[u8; 32]> {
    let installation = installation()?;
    Some(
        keyed(&installation.key, domain, parts)
            .finalize()
            .into_bytes()
            .into(),
    )
}

/// Whether `tag` is the MAC of `parts`, compared in constant time.
pub(crate) fn mac_matches(domain: &str, parts: &[&[u8]], tag: &[u8]) -> bool {
    installation().is_some_and(|installation| {
        keyed(&installation.key, domain, parts)
            .verify_slice(tag)
            .is_ok()
    })
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        text.push(DIGITS[usize::from(byte >> 4)] as char);
        text.push(DIGITS[usize::from(byte & 15)] as char);
    }
    text
}

pub(crate) fn unhex(text: &str) -> Option<Vec<u8>> {
    let bytes = text.as_bytes();
    if !bytes.len().is_multiple_of(2) {
        return None;
    }
    let digit = |byte: u8| match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    };
    bytes
        .chunks_exact(2)
        .map(|pair| Some(digit(pair[0])? << 4 | digit(pair[1])?))
        .collect()
}

/// What the file system reports about an open file or directory beyond
/// what `std` exposes on every host.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ObjectIdentity {
    pub(crate) device: u64,
    pub(crate) inode: u64,
    /// Nanoseconds since the Unix epoch, or 0 where it is not reported.
    pub(crate) changed_ns: u64,
}

/// Device and inode (Unix) or volume serial and file index (Windows) of an
/// open handle, with its change time.
pub(crate) fn object_identity(file: &File) -> io::Result<ObjectIdentity> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let metadata = file.metadata()?;
        Ok(ObjectIdentity {
            device: metadata.dev(),
            inode: metadata.ino(),
            changed_ns: (metadata.ctime() as u64)
                .wrapping_mul(1_000_000_000)
                .wrapping_add(metadata.ctime_nsec() as u64),
        })
    }
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;

        #[repr(C)]
        #[derive(Default)]
        struct ByHandleFileInformation {
            attributes: u32,
            creation_time: [u32; 2],
            last_access_time: [u32; 2],
            last_write_time: [u32; 2],
            volume_serial_number: u32,
            file_size_high: u32,
            file_size_low: u32,
            number_of_links: u32,
            file_index_high: u32,
            file_index_low: u32,
        }
        #[repr(C)]
        #[derive(Default)]
        struct FileBasicInfo {
            creation_time: i64,
            last_access_time: i64,
            last_write_time: i64,
            change_time: i64,
            attributes: u32,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetFileInformationByHandle(
                handle: *mut std::ffi::c_void,
                information: *mut ByHandleFileInformation,
            ) -> i32;
            fn GetFileInformationByHandleEx(
                handle: *mut std::ffi::c_void,
                class: u32,
                information: *mut std::ffi::c_void,
                size: u32,
            ) -> i32;
        }
        const FILE_BASIC_INFO_CLASS: u32 = 0;
        /// 100 ns intervals between 1601-01-01 and 1970-01-01.
        const EPOCH_DIFFERENCE: i64 = 116_444_736_000_000_000;

        let handle = file.as_raw_handle();
        let mut information = ByHandleFileInformation::default();
        // SAFETY: `handle` is open for the duration of the call and
        // `information` is a writable structure of the documented layout.
        if unsafe { GetFileInformationByHandle(handle, &mut information) } == 0 {
            return Err(io::Error::last_os_error());
        }
        let mut basic = FileBasicInfo::default();
        // SAFETY: as above; the size passed is that of `basic`.
        let changed = unsafe {
            GetFileInformationByHandleEx(
                handle,
                FILE_BASIC_INFO_CLASS,
                (&raw mut basic).cast(),
                size_of::<FileBasicInfo>() as u32,
            )
        } != 0;
        let changed_ns = if changed && basic.change_time > EPOCH_DIFFERENCE {
            ((basic.change_time - EPOCH_DIFFERENCE) as u64).wrapping_mul(100)
        } else {
            0
        };
        Ok(ObjectIdentity {
            device: u64::from(information.volume_serial_number),
            inode: u64::from(information.file_index_high) << 32
                | u64::from(information.file_index_low),
            changed_ns,
        })
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = file;
        Ok(ObjectIdentity::default())
    }
}

fn open_directory(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
        options.custom_flags(FILE_FLAG_BACKUP_SEMANTICS);
    }
    options.open(path)
}

/// The bytes that name one directory in the registry: its resolved path and
/// its file-system identity. A directory created again under the same path
/// (an archive extracted over a removed store) has another identity.
fn directory_identity(root: &Path) -> io::Result<(PathBuf, Vec<u8>)> {
    let resolved = root.canonicalize()?;
    let identity = identity_named(&resolved, &resolved)?;
    Ok((resolved, identity))
}

/// The identity the directory now at `current` has, or will have, under
/// the resolved name `name`. The two differ only for a directory that is
/// about to be renamed into place.
fn identity_named(name: &Path, current: &Path) -> io::Result<Vec<u8>> {
    let directory = open_directory(current)?;
    let metadata = directory.metadata()?;
    if !metadata.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::NotADirectory,
            "a store root must be a directory",
        ));
    }
    let object = object_identity(&directory)?;
    let created = metadata
        .created()
        .ok()
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |elapsed| elapsed.as_nanos() as u64);
    let mut identity = name.as_os_str().as_encoded_bytes().to_vec();
    identity.push(0);
    for value in [object.device, object.inode, created] {
        identity.extend_from_slice(&value.to_le_bytes());
    }
    Ok(identity)
}

const STORE_NAME_DOMAIN: &str = "zword.trust.store.v1";
const STORE_STATE_DOMAIN: &str = "zword.trust.store-state.v1";
const CAPSULE_DOMAIN: &str = "zword.trust.capsule.v1";

fn registry(kind: &str) -> Option<PathBuf> {
    Some(installation()?.directory.join(kind))
}

fn store_entry(root: &Path) -> Option<(PathBuf, String, PathBuf)> {
    let (resolved, identity) = directory_identity(root).ok()?;
    let name = hex(&mac(STORE_NAME_DOMAIN, &[&identity])?);
    Some((registry(STORES)?.join(&name), name, resolved))
}

/// [`register_store`] for a directory that this installation built under a
/// private name and is about to rename to `final_path` (resolved, with no
/// link in it). Recording the origin first means a process stopped right
/// after the rename leaves a generation the next one can recognise as its
/// own; an entry whose rename never happened names nothing.
#[cfg_attr(not(zword_linux), allow(dead_code))]
pub(crate) fn register_store_before_rename(
    staged: &Path,
    final_path: &Path,
    origin: Origin,
) -> Result<()> {
    ensure!(
        origin != Origin::Unknown,
        "an unknown origin is not recorded"
    );
    ensure!(
        final_path.is_absolute(),
        "the final store path is not resolved"
    );
    #[cfg(target_os = "macos")]
    if origin == Origin::Local {
        admitted_macos_store_root(staged, true)
            .with_context(|| format!("admitting staged store root {}", staged.display()))?;
        crate::macos_path_trust::admit_original_path(
            final_path,
            crate::macos_path_trust::ObjectKind::ConfidentialDirectory,
            true,
        )
        .with_context(|| format!("admitting final store path {}", final_path.display()))?;
    }
    let identity = identity_named(final_path, staged)
        .with_context(|| format!("identifying {}", staged.display()))?;
    let name = hex(&mac(STORE_NAME_DOMAIN, &[&identity]).with_context(|| {
        format!(
            "no installation key: {}",
            key_unavailable().unwrap_or_default()
        )
    })?);
    let state = origin.name();
    let tag = mac(STORE_STATE_DOMAIN, &[name.as_bytes(), state.as_bytes()])
        .context("no installation key")?;
    let directory = registry(STORES).context("no installation key")?;
    let content = format!("{state}\n{}\n{}\n", hex(&tag), final_path.display());
    publish_entry(&directory, &name, content.as_bytes())
        .with_context(|| format!("recording the origin of {}", final_path.display()))?;
    Ok(())
}

fn read_entry(path: &Path) -> Option<String> {
    let metadata = fs::symlink_metadata(path).ok()?;
    if !metadata.is_file()
        || crate::store::is_redirect(&metadata)
        || metadata.len() > MAX_ENTRY_BYTES
    {
        return None;
    }
    fs::read_to_string(path).ok()
}

fn registered_origin(root: &Path) -> Origin {
    let Some((path, name, _)) = store_entry(root) else {
        return Origin::Unknown;
    };
    let Some(text) = read_entry(&path) else {
        return Origin::Unknown;
    };
    let mut lines = text.lines();
    let (Some(state), Some(tag)) = (lines.next(), lines.next()) else {
        return Origin::Unknown;
    };
    let origin = match state {
        "local" => Origin::Local,
        "received" => Origin::Received,
        _ => return Origin::Unknown,
    };
    let vouched = unhex(tag).is_some_and(|tag| {
        mac_matches(
            STORE_STATE_DOMAIN,
            &[name.as_bytes(), state.as_bytes()],
            &tag,
        )
    });
    if vouched { origin } else { Origin::Unknown }
}

fn publish_entry(directory: &Path, name: &str, content: &[u8]) -> io::Result<()> {
    #[cfg(windows)]
    windows_preflight_confidential_directory(directory)?;
    crate::store::private_directory_builder(true).create(directory)?;
    #[cfg(windows)]
    windows_prepare_confidential_directory(directory)?;
    let temporary = directory.join(format!(
        ".entry-{}-{}.tmp",
        std::process::id(),
        NEXT_TEMPORARY.fetch_add(1, Ordering::Relaxed)
    ));
    #[cfg(windows)]
    let opened = windows_create_private_file(&temporary);
    #[cfg(not(windows))]
    let opened = crate::store::private_file_options().open(&temporary);
    let written = opened
        .and_then(|mut file| file.write_all(content))
        .and_then(|()| fs::rename(&temporary, directory.join(name)));
    if written.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    written
}

/// Remove store entries whose directory is gone or is another directory.
fn prune_store_entries(directory: &Path) {
    let Ok(entries) = fs::read_dir(directory) else {
        return;
    };
    let entries: Vec<_> = entries.flatten().collect();
    if entries.len() <= MAX_STORE_ENTRIES {
        return;
    }
    for entry in entries {
        let path = entry.path();
        let current = read_entry(&path)
            .and_then(|text| text.lines().nth(2).map(PathBuf::from))
            .and_then(|root| store_entry(&root))
            .is_some_and(|(expected, _, _)| expected == path);
        if !current {
            let _ = fs::remove_file(path);
        }
    }
}

/// Remove the oldest quarter of the capsule entries.
fn prune_capsule_entries(directory: &Path) {
    let Ok(entries) = fs::read_dir(directory) else {
        return;
    };
    let mut aged: Vec<_> = entries
        .flatten()
        .filter_map(|entry| Some((entry.metadata().ok()?.modified().ok()?, entry.path())))
        .collect();
    if aged.len() <= MAX_CAPSULE_ENTRIES {
        return;
    }
    aged.sort();
    for (_, path) in aged.iter().take(aged.len() / 4) {
        let _ = fs::remove_file(path);
    }
}

/// Roots whose origin this process declared or already resolved to a
/// registered state, with the identity they had then.
static ROOTS: Mutex<Option<HashMap<PathBuf, (Origin, Option<Vec<u8>>)>>> = Mutex::new(None);

fn remember(root: &Path, origin: Origin, identity: Option<Vec<u8>>) {
    if let Ok(mut roots) = ROOTS.lock() {
        let roots = roots.get_or_insert_with(HashMap::new);
        if roots.len() >= MAX_REMEMBERED_ROOTS && !roots.contains_key(root) {
            // Declared roots are scratch directories of this process; one
            // that is forgotten reads as `Unknown`, the cautious state.
            roots.clear();
        }
        roots.insert(root.to_owned(), (origin, identity));
    }
}

/// Record that this installation created the store at `root`, with content
/// of the given origin. Best effort: a failure leaves the store `Unknown`.
pub(crate) fn register_store(root: &Path, origin: Origin) -> Result<()> {
    ensure!(
        origin != Origin::Unknown,
        "an unknown origin is not recorded"
    );
    #[cfg(target_os = "macos")]
    if origin == Origin::Local {
        admitted_macos_store_root(root, true)
            .with_context(|| format!("admitting store root {}", root.display()))?;
    }
    let (path, name, resolved) = store_entry(root).with_context(|| match key_unavailable() {
        Some(reason) => format!("no installation key: {reason}"),
        None => format!("resolving store root {}", root.display()),
    })?;
    let state = origin.name();
    let tag = mac(STORE_STATE_DOMAIN, &[name.as_bytes(), state.as_bytes()])
        .context("no installation key")?;
    let directory = path.parent().context("registry entry has no directory")?;
    let content = format!("{state}\n{}\n{}\n", hex(&tag), resolved.display());
    publish_entry(directory, &name, content.as_bytes())
        .with_context(|| format!("recording the origin of {}", root.display()))?;
    // One registration in sixteen checks the registry size.
    if name.as_bytes()[0] == b'0' {
        prune_store_entries(directory);
    }
    if let Ok(mut roots) = ROOTS.lock()
        && let Some(roots) = roots.as_mut()
    {
        roots.remove(root);
    }
    Ok(())
}

/// Declare the origin of a scratch root this process created and will
/// remove (a capsule read cache, a private draft store). Not written to the
/// registry.
pub(crate) fn declare_scratch(root: &Path, origin: Origin) {
    #[cfg(target_os = "macos")]
    if origin == Origin::Local && admitted_macos_store_root(root, true).is_err() {
        return;
    }
    let identity = directory_identity(root).ok().map(|(_, identity)| identity);
    remember(root, origin, identity);
}

/// Mark an existing store as produced by this installation. This is the
/// user's decision, for a store they moved, restored, or wrote with a
/// release that kept no registry: the library cannot tell such a store from
/// one somebody else prepared.
pub fn adopt_store(root: &Path) -> Result<()> {
    #[cfg(windows)]
    windows_preflight_confidential_directory(root)
        .with_context(|| format!("admitting store root {}", root.display()))?;
    let metadata = fs::symlink_metadata(root)
        .with_context(|| format!("opening store root {}", root.display()))?;
    ensure!(
        metadata.is_dir() && owned_private(&fs::metadata(root)?, false),
        "{} is not a directory that only this user can write",
        root.display()
    );
    #[cfg(target_os = "macos")]
    admitted_macos_store_root(root, true)
        .with_context(|| format!("admitting store root {}", root.display()))?;
    #[cfg(windows)]
    windows_confidential_directory(root)
        .with_context(|| format!("admitting store root {}", root.display()))?;
    register_store(root, Origin::Local)
}

/// The origin of the store at `root`. Never `Local` on hearsay: the answer
/// comes from the registry outside the store, or from a declaration this
/// process made for a scratch directory it created.
pub fn origin(root: &Path) -> Origin {
    #[cfg(target_os = "macos")]
    if admitted_macos_store_root(root, false).is_err() {
        return Origin::Unknown;
    }
    let declared = ROOTS
        .lock()
        .ok()
        .and_then(|roots| roots.as_ref().and_then(|roots| roots.get(root).cloned()));
    if let Some((origin, identity)) = declared {
        // The directory under this name must still be the one declared.
        let current = directory_identity(root).ok().map(|(_, identity)| identity);
        if current.is_some() && current == identity {
            return origin;
        }
    }
    registered_origin(root)
}

/// [`origin`] in the form a reply can carry.
pub fn provenance(root: &Path) -> Provenance {
    origin(root).into()
}

#[cfg(not(target_os = "macos"))]
static PREPARED: Mutex<Option<HashSet<PathBuf>>> = Mutex::new(None);
#[cfg(target_os = "macos")]
struct PreparedMacRoot {
    file: Arc<File>,
    last_used: u64,
}

#[cfg(target_os = "macos")]
#[derive(Default)]
struct PreparedMacRoots {
    roots: HashMap<PathBuf, PreparedMacRoot>,
    clock: u64,
}

#[cfg(target_os = "macos")]
impl PreparedMacRoots {
    fn next_use(&mut self) -> u64 {
        if self.clock == u64::MAX {
            self.roots.clear();
            self.clock = 0;
        }
        self.clock += 1;
        self.clock
    }
}

#[cfg(target_os = "macos")]
static PREPARED: Mutex<Option<PreparedMacRoots>> = Mutex::new(None);

#[cfg(target_os = "macos")]
fn admitted_macos_store_root(root: &Path, check_ancestry: bool) -> io::Result<File> {
    use crate::macos_path_trust::{self, ObjectKind};

    if check_ancestry {
        macos_path_trust::admit_original_path(root, ObjectKind::ConfidentialDirectory, false)
            .map_err(|error| macos_path_trust::named(error, "store root", root))?;
    }
    let file = macos_path_trust::admit_open_path(root, ObjectKind::ConfidentialDirectory)
        .map_err(|error| macos_path_trust::named(error, "store root", root))?;
    let metadata = file.metadata()?;
    if !metadata.is_dir() || !owned_private(&metadata, true) {
        return Err(macos_path_trust::named(
            io::Error::new(
                io::ErrorKind::PermissionDenied,
                "store root is not private to this user",
            ),
            "store root",
            root,
        ));
    }
    Ok(file)
}

#[cfg(target_os = "macos")]
fn same_macos_directory(first: &File, second: &File) -> io::Result<bool> {
    use std::os::unix::fs::MetadataExt;

    let first = first.metadata()?;
    let second = second.metadata()?;
    Ok(first.is_dir()
        && second.is_dir()
        && first.dev() == second.dev()
        && first.ino() == second.ino())
}

/// Create a store root that does not exist, private to the user, and record
/// its origin. A root this call creates, or finds empty and owned by the
/// user, is registered `Local`: there is nothing in it to distrust. A root
/// that already holds entries and has no registry entry stays `Unknown`.
pub fn prepare_store_root(root: &Path) -> io::Result<()> {
    #[cfg(target_os = "macos")]
    {
        let held = {
            let mut prepared = PREPARED
                .lock()
                .map_err(|_| io::Error::other("prepared store root lock is poisoned"))?;
            prepared.as_mut().and_then(|roots| {
                let last_used = roots.next_use();
                roots.roots.get_mut(root).map(|entry| {
                    entry.last_used = last_used;
                    Arc::clone(&entry.file)
                })
            })
        };
        if let Some(held) = held {
            let current = admitted_macos_store_root(root, false)?;
            if !same_macos_directory(&held, &current)? {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "prepared store root was replaced",
                ));
            }
            return Ok(());
        }
        crate::macos_path_trust::admit_original_path(
            root,
            crate::macos_path_trust::ObjectKind::ConfidentialDirectory,
            true,
        )
        .map_err(|error| crate::macos_path_trust::named(error, "store root", root))?;
    }
    #[cfg(not(target_os = "macos"))]
    {
        let prepared = PREPARED
            .lock()
            .is_ok_and(|prepared| prepared.as_ref().is_some_and(|set| set.contains(root)));
        if prepared {
            // The root may have been removed since; creating it again keeps the
            // behaviour writers had before, and the origin is resolved by
            // identity, so a directory made again is not mistaken for the old.
            #[cfg(windows)]
            match fs::symlink_metadata(root) {
                Ok(_) => return windows_confidential_directory(root),
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    windows_preflight_confidential_directory(root)?;
                }
                Err(error) => return Err(error),
            }
            crate::store::private_directory_builder(true).create(root)?;
            #[cfg(windows)]
            windows_prepare_confidential_directory(root)?;
            return Ok(());
        }
    }
    #[cfg(windows)]
    windows_preflight_confidential_directory(root)?;
    if let Some(parent) = root
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        crate::store::private_directory_builder(true).create(parent)?;
    }
    let created = match crate::store::create_private_directory(root) {
        Ok(()) => true,
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => false,
        // An empty path names the current directory.
        Err(_) if root.as_os_str().is_empty() => false,
        // A volume root and the like: it exists although it cannot be made.
        Err(_) if fs::metadata(root).is_ok_and(|metadata| metadata.is_dir()) => false,
        Err(error) => return Err(error),
    };
    #[cfg(windows)]
    windows_prepare_confidential_directory(root)?;
    #[cfg(windows)]
    bind_windows_store_root(root, created, true)
        .map_err(|error| io::Error::new(io::ErrorKind::PermissionDenied, format!("{error:#}")))?;
    #[cfg(target_os = "macos")]
    let admitted_root = admitted_macos_store_root(root, true)?;
    if crate::capsule::owns_draft_store(root) || crate::overlay::is_scratch_root(root) {
        crate::overlay::remember_scratch_root(root);
        declare_scratch(root, Origin::Local);
    } else if created {
        let _ = register_store(root, Origin::Local);
    } else if registered_origin(root) == Origin::Unknown {
        let empty = fs::read_dir(root).is_ok_and(|mut entries| entries.next().is_none());
        let owned = fs::symlink_metadata(root)
            .is_ok_and(|metadata| metadata.is_dir() && owned_private(&metadata, false));
        if empty && owned {
            let _ = register_store(root, Origin::Local);
        }
    }
    #[cfg(not(target_os = "macos"))]
    if let Ok(mut prepared) = PREPARED.lock() {
        let set = prepared.get_or_insert_with(HashSet::new);
        if set.len() >= MAX_REMEMBERED_ROOTS {
            set.clear();
        }
        set.insert(root.to_owned());
    }
    #[cfg(target_os = "macos")]
    {
        let current = admitted_macos_store_root(root, false)?;
        if !same_macos_directory(&admitted_root, &current)? {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "store root changed during preparation",
            ));
        }
        let mut prepared = PREPARED
            .lock()
            .map_err(|_| io::Error::other("prepared store root lock is poisoned"))?;
        let roots = prepared.get_or_insert_with(PreparedMacRoots::default);
        let last_used = roots.next_use();
        if let Some(held) = roots.roots.get_mut(root) {
            if !same_macos_directory(&held.file, &admitted_root)? {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "store root changed during concurrent preparation",
                ));
            }
            held.last_used = last_used;
        } else {
            if roots.roots.len() >= MAX_REMEMBERED_ROOTS {
                let oldest = roots
                    .roots
                    .iter()
                    .min_by_key(|(_, entry)| entry.last_used)
                    .map(|(path, _)| path.clone())
                    .ok_or_else(|| io::Error::other("prepared store root cache is empty"))?;
                roots.roots.remove(&oldest);
            }
            roots.roots.insert(
                root.to_owned(),
                PreparedMacRoot {
                    file: Arc::new(admitted_root),
                    last_used,
                },
            );
        }
    }
    Ok(())
}

/// Prepare an ephemeral session overlay root, recording its origin in memory
/// without writing an entry to the persistent store registry.
pub fn prepare_scratch_root(root: &Path) -> io::Result<()> {
    crate::overlay::remember_scratch_root(root);
    prepare_store_root(root)?;
    if let Ok(canon) = root.canonicalize() {
        crate::overlay::remember_scratch_root(&canon);
    }
    Ok(())
}

/// Release any held directory descriptor and in-memory origin entry for an
/// ephemeral scratch root before deleting it from disk.
pub fn forget_scratch_root(root: &Path) {
    let canon = root.canonicalize().ok();
    crate::overlay::forget_scratch_root_entry(root);
    #[cfg(target_os = "macos")]
    if let Ok(mut prepared) = PREPARED.lock()
        && let Some(ref mut roots) = *prepared
    {
        roots.roots.remove(root);
        if let Some(ref canon) = canon {
            roots.roots.remove(canon);
        }
    }
    #[cfg(not(target_os = "macos"))]
    if let Ok(mut prepared) = PREPARED.lock()
        && let Some(ref mut set) = *prepared
    {
        set.remove(root);
        if let Some(ref canon) = canon {
            set.remove(canon);
        }
    }
    if let Ok(mut roots) = ROOTS.lock()
        && let Some(ref mut roots) = *roots
    {
        roots.remove(root);
        if let Some(ref canon) = canon {
            roots.remove(canon);
        }
    }
}

#[cfg(windows)]
const STORE_ROOTS: &str = "store-roots";
#[cfg(windows)]
const STORE_ROOT_NAME_DOMAIN: &str = "zword.trust.store-root.v1";
#[cfg(windows)]
const STORE_ROOT_STATE_DOMAIN: &str = "zword.trust.store-root-identity.v1";

/// Whether this process keeps the store roots it binds open.
static HOLD_ROOTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Keep every store root this process binds open, without sharing
/// deletion, until the process ends (Windows; see
/// `bind_windows_store_root`). `zword` and `zword-mcp` call this at
/// start-up. A program that embeds the library decides for itself: while a
/// root is held, the program cannot remove or rename that folder either.
pub fn hold_store_roots() {
    HOLD_ROOTS.store(true, Ordering::Relaxed);
}

/// Store roots this process bound, held open without sharing deletion.
#[cfg(windows)]
static HELD_ROOTS: Mutex<
    Option<HashMap<PathBuf, crate::windows_path_trust::windows_profile::HeldFolder>>,
> = Mutex::new(None);

/// The registry entry that records which folder is the store at a path:
/// its file and its name. Named by the path alone, so the entry is found
/// whatever folder is there now.
#[cfg(windows)]
fn store_root_record(resolved: &Path) -> Option<(PathBuf, String)> {
    let path = resolved.as_os_str().as_encoded_bytes().to_ascii_lowercase();
    let name = hex(&mac(STORE_ROOT_NAME_DOMAIN, &[&path])?);
    Some((registry(STORE_ROOTS)?.join(&name), name))
}

/// The identity a record vouches for, or `None` when there is no record or
/// it was not written under this installation's key.
#[cfg(windows)]
fn recorded_store_root(record: &Path, name: &str) -> Option<Vec<u8>> {
    let text = read_entry(record)?;
    let mut lines = text.lines();
    let (identity, owner, tag) = (lines.next()?, lines.next()?, lines.next()?);
    let vouched = mac_matches(
        STORE_ROOT_STATE_DOMAIN,
        &[name.as_bytes(), identity.as_bytes(), owner.as_bytes()],
        &unhex(tag)?,
    );
    if vouched { unhex(identity) } else { None }
}

/// Remove records of store roots whose folder is gone, once there are many.
#[cfg(windows)]
fn prune_store_root_records(directory: &Path) {
    let Ok(entries) = fs::read_dir(directory) else {
        return;
    };
    let entries: Vec<_> = entries.flatten().collect();
    if entries.len() <= MAX_STORE_ENTRIES {
        return;
    }
    for entry in entries {
        let path = entry.path();
        let present = read_entry(&path)
            .and_then(|text| text.lines().nth(3).map(PathBuf::from))
            .is_some_and(|root| fs::symlink_metadata(root).is_ok());
        if !present {
            let _ = fs::remove_file(path);
        }
    }
}

/// Windows, default path trust: defend a store whose parents other
/// accounts can change against a swap of the whole folder.
///
/// Such an account cannot write inside the store, whose own owner and
/// access list are checked, but it may be able to rename the store or a
/// parent away and put another folder under the same name. So, for a store
/// with such a parent:
///
/// * the folder's identity (volume serial number and file ID) is recorded
///   in the per-user state directory when Zword creates the store or first
///   writes to it (`record`), under the installation key;
/// * on every later call in any process, the folder at that path must be
///   the recorded one, and its owner and access list must still pass;
///   otherwise the call is refused;
/// * in a process that called [`hold_store_roots`] (`zword`, `zword-mcp`
///   and its workers), the folder is held open without sharing deletion
///   until the process ends, so it and its parents cannot be renamed or
///   deleted meanwhile.
///
/// A store with no such parent is left as it was: nobody else can swap it.
/// A store Zword just made (`created`) replaces an older record of the
/// same path. Without an installation key nothing is recorded and a note
/// says so. In strict mode this does nothing: such parents are refused.
#[cfg(windows)]
fn bind_windows_store_root(root: &Path, created: bool, record: bool) -> Result<()> {
    use crate::windows_path_trust::{self as path_trust, principal, windows_profile};

    if path_trust::strict_path_trust() {
        return Ok(());
    }
    let resolved = root.canonicalize()?;
    let shown = resolved.display().to_string();
    let shown = shown.strip_prefix(r"\\?\").unwrap_or(&shown).to_owned();
    let bound = HELD_ROOTS
        .lock()
        .ok()
        .and_then(|held| Some(held.as_ref()?.get(&resolved)?.identity()));
    let record_file = store_root_record(&resolved);
    let substituted = || {
        anyhow::Error::msg(principal::substituted_store(
            &shown,
            &record_file
                .as_ref()
                .map(|(path, _)| path.display().to_string())
                .unwrap_or_default(),
        ))
    };
    if let Some(bound) = bound {
        // The handle forbids a rename, so this holds unless it was lost.
        ensure!(
            windows_profile::folder_identity(&resolved)? == bound,
            substituted()
        );
        return Ok(());
    }
    if windows_profile::exposed_parent(&resolved)?.is_none() {
        return Ok(());
    }
    let identity = windows_profile::folder_identity(&resolved)?;
    let recorded = record_file
        .as_ref()
        .and_then(|(path, name)| recorded_store_root(path, name));
    let write = match recorded {
        Some(known) if known == identity => false,
        Some(_) if !created => return Err(substituted()),
        // Nothing recorded and nothing to be written: a store this
        // installation did not make, read as such and not held.
        _ if !record => return Ok(()),
        _ => true,
    };
    let hold = HOLD_ROOTS.load(Ordering::Relaxed);
    let held = if hold {
        windows_profile::HeldFolder::open(&resolved)?
    } else {
        windows_profile::HeldFolder::inspect(&resolved)?
    };
    ensure!(
        held.identity() == identity,
        "the store folder {shown} was replaced while it was admitted"
    );
    held.verify_private()?;
    match &record_file {
        Some((path, name)) if write => {
            let identity = hex(&identity);
            let owner = held.owner()?;
            let tag = mac(
                STORE_ROOT_STATE_DOMAIN,
                &[name.as_bytes(), identity.as_bytes(), owner.as_bytes()],
            )
            .context("no installation key")?;
            let directory = path.parent().context("registry entry has no directory")?;
            let content = format!("{identity}\n{owner}\n{}\n{shown}\n", hex(&tag));
            publish_entry(directory, name, content.as_bytes())
                .with_context(|| format!("recording the identity of {shown}"))?;
            if name.as_bytes()[0] == b'0' {
                prune_store_root_records(directory);
            }
        }
        Some(_) => {}
        None => {
            static NOTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !NOTED.swap(true, Ordering::Relaxed) {
                path_trust::push_note(principal::unrecorded_store(
                    &shown,
                    &key_unavailable().unwrap_or_else(|| "no installation key".to_owned()),
                ));
            }
        }
    }
    if hold && let Ok(mut roots) = HELD_ROOTS.lock() {
        let roots = roots.get_or_insert_with(HashMap::new);
        if roots.len() < MAX_REMEMBERED_ROOTS {
            roots.insert(resolved, held);
        }
    }
    Ok(())
}

/// Check, before a command or a server uses the store at `root`, that the
/// folder there is the one this installation recorded for that path, and
/// hold it open for the rest of the process when [`hold_store_roots`] was
/// called (Windows, default path trust, a store whose parents other
/// accounts can change; see `bind_windows_store_root`). A path with no folder passes: the store is
/// bound when it is created. Does nothing on other platforms.
pub fn admit_store_location(root: &Path) -> Result<()> {
    #[cfg(windows)]
    if fs::symlink_metadata(root).is_ok_and(|metadata| metadata.is_dir()) {
        bind_windows_store_root(root, false, false)?;
    }
    let _ = root;
    Ok(())
}

/// A directory for scratch trees of this process that only this user can
/// enter: `scratch` in the per-user state directory, created 0700 and
/// checked for owner and mode on every call. `None` when this installation
/// has no state directory or the directory is not private.
pub(crate) fn private_scratch_directory() -> Option<PathBuf> {
    private_scratch_directory_at(installation()?)
}

fn private_scratch_directory_at(installation: &Installation) -> Option<PathBuf> {
    let directory = installation.directory.join("scratch");
    #[cfg(windows)]
    windows_preflight_confidential_directory(&directory).ok()?;
    crate::store::private_directory_builder(false)
        .create(&directory)
        .or_else(|error| match error.kind() {
            io::ErrorKind::AlreadyExists => Ok(()),
            _ => Err(error),
        })
        .ok()?;
    let metadata = fs::symlink_metadata(&directory).ok()?;
    if !metadata.is_dir() || crate::store::is_redirect(&metadata) || !owned_private(&metadata, true)
    {
        return None;
    }
    #[cfg(windows)]
    windows_prepare_confidential_directory(&directory).ok()?;
    #[cfg(target_os = "macos")]
    {
        use crate::macos_path_trust::{self, ObjectKind};

        let held = macos_path_trust::admit_open_path(&directory, ObjectKind::ConfidentialDirectory)
            .ok()?;
        let opened = held.metadata().ok()?;
        if !opened.is_dir() || !owned_private(&opened, true) {
            return None;
        }
    }
    Some(directory)
}

fn capsule_entry(seal: &str) -> Option<PathBuf> {
    let name = hex(&mac(CAPSULE_DOMAIN, &[seal.as_bytes()])?);
    Some(registry(CAPSULES)?.join(name))
}

/// Record that this installation produced the capsule with this seal (the
/// SHA-256 of its bytes). Best effort.
pub(crate) fn register_capsule(seal: &str) {
    let Some(path) = capsule_entry(seal) else {
        return;
    };
    let (Some(directory), Some(name)) = (path.parent(), path.file_name().and_then(|n| n.to_str()))
    else {
        return;
    };
    if publish_entry(directory, name, b"").is_ok() && name.starts_with("00") {
        prune_capsule_entries(directory);
    }
}

/// `Local` when this installation produced the capsule with this seal,
/// otherwise `Received`. The seal is the hash of the capsule's bytes, so an
/// entry covers exactly the bytes that were produced.
pub fn capsule_origin(seal: &str) -> Origin {
    let registered = capsule_entry(seal).is_some_and(|path| {
        fs::symlink_metadata(path)
            .is_ok_and(|metadata| metadata.is_file() && !crate::store::is_redirect(&metadata))
    });
    if registered {
        Origin::Local
    } else {
        Origin::Received
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    thread_local! {
        /// The policy of the test on this thread, when it chose one.
        pub(crate) static THREAD_POLICY: std::cell::Cell<Option<CachePolicy>> =
            const { std::cell::Cell::new(None) };
    }

    /// Restores the default policy for the thread when dropped.
    pub(crate) struct PolicyGuard(());

    impl Drop for PolicyGuard {
        fn drop(&mut self) {
            THREAD_POLICY.with(|policy| policy.set(None));
        }
    }

    /// Put the calling test thread under the recompute policy.
    pub(crate) fn recompute_policy() -> PolicyGuard {
        THREAD_POLICY.with(|policy| policy.set(Some(CachePolicy::RecomputeUnauthenticated)));
        PolicyGuard(())
    }

    pub(crate) fn scratch(name: &str) -> PathBuf {
        #[cfg(windows)]
        let base = PathBuf::from(std::env::var_os("LOCALAPPDATA").unwrap());
        #[cfg(not(windows))]
        let base = std::env::temp_dir();
        let path = base.join(format!(
            "zword-trust-{name}-{}-{}",
            std::process::id(),
            NEXT_TEMPORARY.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        path
    }

    #[cfg(windows)]
    fn grant_world_read(path: &Path) {
        let grant = std::process::Command::new("icacls")
            .arg(path)
            .arg("/grant")
            .arg(if path.is_dir() {
                "*S-1-1-0:(OI)(CI)(R)"
            } else {
                "*S-1-1-0:(R)"
            })
            .output()
            .unwrap();
        assert!(
            grant.status.success(),
            "icacls failed: {}",
            String::from_utf8_lossy(&grant.stderr)
        );
    }

    #[cfg(windows)]
    #[test]
    fn empty_shared_windows_store_root_is_protected_before_data() {
        let parent = scratch("windows-shared-store-parent");
        fs::create_dir(&parent).unwrap();
        grant_world_read(&parent);
        let root = parent.join("store");
        prepare_store_root(&root).unwrap();
        assert!(root.is_dir());
        assert!(fs::read_dir(&root).unwrap().next().is_none());
        windows_confidential_directory(&root).unwrap();
        let record = root.join("record");
        crate::store::private_file_options()
            .open(&record)
            .unwrap()
            .write_all(b"private")
            .unwrap();
        prepare_store_root(&root).unwrap();
        windows_private_file(&File::open(&record).unwrap()).unwrap();
        fs::remove_dir_all(parent).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn nonempty_shared_windows_store_root_is_refused() {
        let parent = scratch("windows-nonempty-store-parent");
        fs::create_dir(&parent).unwrap();
        grant_world_read(&parent);
        let root = parent.join("store");
        fs::create_dir(&root).unwrap();
        fs::write(root.join("existing"), b"existing").unwrap();
        assert!(prepare_store_root(&root).is_err());
        assert!(adopt_store(&root).is_err());
        fs::remove_dir_all(parent).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn empty_shared_windows_state_is_protected_before_key_creation() {
        let directory = scratch("windows-shared-state");
        fs::create_dir(&directory).unwrap();
        grant_world_read(&directory);
        let installation = load_installation_at(directory.clone()).unwrap();
        windows_confidential_directory(&directory).unwrap();
        let key = directory.join(KEY_FILE);
        assert_eq!(read_key(&key).unwrap(), Some(installation.key));
        windows_private_file(&File::open(&key).unwrap()).unwrap();
        grant_world_read(&key);
        assert!(read_key(&key).is_err());
        fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn shared_windows_scratch_is_refused() {
        let directory = scratch("windows-scratch-state");
        let installation = load_installation_at(directory.clone()).unwrap();
        let scratch = private_scratch_directory_at(&installation).unwrap();
        fs::write(scratch.join("held"), b"existing").unwrap();
        grant_world_read(&scratch);
        assert!(private_scratch_directory_at(&installation).is_none());
        fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn local_cached_reads_require_private_nested_directory_and_file() {
        let root = scratch("windows-local-cached-read");
        prepare_store_root(&root).unwrap();
        assert_eq!(origin(&root), Origin::Local);

        let private = root.join("private");
        fs::create_dir(&private).unwrap();
        let private_record = private.join("record");
        fs::write(&private_record, b"private cache record").unwrap();
        admit_local_cached_directory(&root, &private).unwrap();
        {
            let opened = File::open(&private_record).unwrap();
            admit_local_cached_file(&root, &private_record, &opened).unwrap();
        }
        grant_world_read(&private_record);
        {
            let opened = File::open(&private_record).unwrap();
            let error = admit_local_cached_file(&root, &private_record, &opened).unwrap_err();
            assert!(error.is::<UnsafeLocalCache>(), "{error:#}");
        }

        let public = root.join("public");
        fs::create_dir(&public).unwrap();
        let public_record = public.join("record");
        fs::write(&public_record, b"forged cache record").unwrap();
        grant_world_read(&public);
        let error = admit_local_cached_directory(&root, &public).unwrap_err();
        assert!(error.is::<UnsafeLocalCache>(), "{error:#}");
        {
            let opened = File::open(&public_record).unwrap();
            let error = admit_local_cached_file(&root, &public_record, &opened).unwrap_err();
            assert!(error.is::<UnsafeLocalCache>(), "{error:#}");
        }

        register_store(&root, Origin::Received).unwrap();
        assert_eq!(origin(&root), Origin::Received);
        admit_local_cached_directory(&root, &public).unwrap();
        {
            let opened = File::open(&public_record).unwrap();
            admit_local_cached_file(&root, &public_record, &opened).unwrap();
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_created_root_is_local_and_a_prepared_one_is_unknown() {
        let created = scratch("created");
        prepare_store_root(&created).unwrap();
        assert_eq!(origin(&created), Origin::Local);
        assert!(provenance(&created).authenticated);

        // A store somebody else filled before this installation saw it.
        let received = scratch("received");
        #[cfg(not(windows))]
        fs::create_dir_all(received.join("objects")).unwrap();
        #[cfg(windows)]
        {
            fs::create_dir(&received).unwrap();
            windows_prepare_confidential_directory(&received).unwrap();
            fs::create_dir(received.join("objects")).unwrap();
        }
        #[cfg(target_os = "macos")]
        private_macos_fixture_at(&received);
        prepare_store_root(&received).unwrap();
        assert_eq!(origin(&received), Origin::Unknown);
        let label = provenance(&received);
        assert!(!label.authenticated);
        assert_eq!(
            label.cache_label,
            "cached, unauthenticated: integrity-checked only"
        );
        // Only an explicit decision changes that.
        adopt_store(&received).unwrap();
        assert_eq!(origin(&received), Origin::Local);

        // An empty directory the user made holds nothing to distrust.
        let empty = scratch("empty");
        fs::create_dir_all(&empty).unwrap();
        #[cfg(target_os = "macos")]
        private_macos_fixture_at(&empty);
        prepare_store_root(&empty).unwrap();
        assert_eq!(origin(&empty), Origin::Local);
        for root in [created, received, empty] {
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn a_store_made_again_under_the_same_name_is_not_the_registered_one() {
        let root = scratch("replaced");
        prepare_store_root(&root).unwrap();
        assert_eq!(origin(&root), Origin::Local);
        let (entry, _, _) = store_entry(&root).unwrap();
        // The directory is removed and another one is extracted in its
        // place, keeping the old one alive so the inode cannot be reused.
        let aside = scratch("replaced-aside");
        fs::rename(&root, &aside).unwrap();
        fs::create_dir_all(root.join("objects")).unwrap();
        assert_eq!(origin(&root), Origin::Unknown);
        assert_eq!(
            origin(&aside),
            Origin::Unknown,
            "the path is part of the identity"
        );
        // A registry entry copied under the new directory's name does not
        // carry its state: the state is bound to the entry name.
        let (forged, _, _) = store_entry(&root).unwrap();
        fs::copy(&entry, &forged).unwrap();
        assert_eq!(origin(&root), Origin::Unknown);
        fs::write(&forged, "local\n\n").unwrap();
        assert_eq!(origin(&root), Origin::Unknown);
        for root in [root, aside] {
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn capsule_seals_are_local_only_when_registered_here() {
        let seal = hex(&Sha256::digest(
            scratch("seal").as_os_str().as_encoded_bytes(),
        ));
        assert_eq!(capsule_origin(&seal), Origin::Received);
        register_capsule(&seal);
        assert_eq!(capsule_origin(&seal), Origin::Local);
        let other = hex(&Sha256::digest(seal.as_bytes()));
        assert_eq!(capsule_origin(&other), Origin::Received);
    }

    #[test]
    fn the_recompute_policy_admits_only_local_stores_and_attested_ids() {
        let local = scratch("policy-local");
        prepare_store_root(&local).unwrap();
        let unknown = scratch("policy-unknown");
        fs::create_dir_all(unknown.join("objects")).unwrap();
        let id = hex(&Sha256::digest(b"an artifact this process never computed"));
        assert!(
            admits(&unknown, &id),
            "the default policy serves and labels"
        );
        let _guard = recompute_policy();
        assert!(admits(&local, &id));
        assert!(!admits(&unknown, &id));
        let refusal = require(&unknown, &id, "graph").unwrap_err();
        let refusal = refusal.downcast_ref::<UnauthenticatedCache>().unwrap();
        assert_eq!(refusal.origin, Origin::Unknown);
        attest(&id);
        assert!(admits(&unknown, &id));
        let index = unknown.join("function-index");
        assert!(!admits_named(&unknown, "function-index", &index));
        attest_named("function-index", &index);
        assert!(admits_named(&unknown, "function-index", &index));
        for root in [local, unknown] {
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn macs_depend_on_the_domain_and_on_every_part() {
        let tag = mac("zword.test", &[b"ab", b"c"]).unwrap();
        assert!(mac_matches("zword.test", &[b"ab", b"c"], &tag));
        assert!(!mac_matches("zword.test", &[b"a", b"bc"], &tag));
        assert!(!mac_matches("zword.other", &[b"ab", b"c"], &tag));
        assert!(!mac_matches("zword.test", &[b"ab", b"c"], &tag[..31]));
        assert_eq!(unhex(&hex(&tag)).as_deref(), Some(&tag[..]));
    }

    #[cfg(unix)]
    #[test]
    fn the_key_and_the_registry_are_private_to_the_user() {
        use std::os::unix::fs::MetadataExt;
        let installation = installation().unwrap();
        let mode = |path: &Path| fs::metadata(path).unwrap().mode() & 0o777;
        assert_eq!(mode(&installation.directory), 0o700);
        assert_eq!(mode(&installation.directory.join(KEY_FILE)), 0o600);
        // A key file others can read is not used.
        let exposed = scratch("exposed-key");
        fs::create_dir_all(&exposed).unwrap();
        let path = exposed.join(KEY_FILE);
        fs::write(&path, [7; KEY_BYTES]).unwrap();
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(read_key(&path).is_err());
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(read_key(&path).unwrap(), Some([7; KEY_BYTES]));
        let _ = fs::remove_dir_all(exposed);
    }

    #[cfg(target_os = "macos")]
    fn add_macos_acl(path: &Path, rule: &str) {
        let output = std::process::Command::new("chmod")
            .arg("+a")
            .arg(format!("_www {rule}"))
            .arg(path)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[cfg(target_os = "macos")]
    fn private_macos_fixture_at(directory: &Path) {
        use std::os::unix::fs::PermissionsExt;

        fs::create_dir_all(directory).unwrap();
        fs::set_permissions(directory, fs::Permissions::from_mode(0o700)).unwrap();
    }

    #[cfg(target_os = "macos")]
    fn private_macos_fixture(name: &str) -> PathBuf {
        let directory = scratch(name);
        private_macos_fixture_at(&directory);
        directory
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_inherited_read_acl_refuses_key_creation() {
        let directory = private_macos_fixture("macos-inherited-key");
        add_macos_acl(&directory, "allow read,file_inherit");
        assert!(load_installation_at(directory.clone()).is_err());
        assert!(!directory.join(KEY_FILE).exists());
        assert!(fs::read_dir(&directory).unwrap().all(|entry| {
            !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".key-")
        }));
        fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_world_readable_state_directory_refuses_key_creation() {
        use std::os::unix::fs::PermissionsExt;

        let directory = private_macos_fixture("macos-world-readable-state");
        fs::set_permissions(&directory, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(load_installation_at(directory.clone()).is_err());
        assert!(!directory.join(KEY_FILE).exists());
        fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_named_read_acl_refuses_existing_key() {
        let directory = private_macos_fixture("macos-readable-key");
        let installation = load_installation_at(directory.clone()).unwrap();
        let key = installation.directory.join(KEY_FILE);
        add_macos_acl(&key, "allow read");
        assert!(read_key(&key).is_err());
        assert!(load_installation_at(directory.clone()).is_err());
        fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_scratch_requires_an_acl_safe_directory() {
        let directory = private_macos_fixture("macos-scratch-acl");
        let installation = load_installation_at(directory.clone()).unwrap();
        let scratch = private_scratch_directory_at(&installation).unwrap();
        add_macos_acl(&scratch, "allow add_file,delete_child");
        assert!(private_scratch_directory_at(&installation).is_none());
        fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_private_state_and_scratch_admit() {
        let directory = private_macos_fixture("macos-private-state");
        let installation = load_installation_at(directory.clone()).unwrap();
        assert_eq!(
            read_key(&directory.join(KEY_FILE)).unwrap(),
            Some(installation.key)
        );
        assert!(private_scratch_directory_at(&installation).is_some());
        fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_prepared_store_root_rejects_replacement_and_acl_change() {
        let root = scratch("macos-pinned-store");
        prepare_store_root(&root).unwrap();
        let aside = scratch("macos-pinned-store-aside");
        fs::rename(&root, &aside).unwrap();
        private_macos_fixture_at(&root);
        assert!(prepare_store_root(&root).is_err());
        fs::remove_dir_all(&root).unwrap();
        fs::rename(&aside, &root).unwrap();
        add_macos_acl(&root, "allow read");
        assert!(prepare_store_root(&root).is_err());
        assert!(adopt_store(&root).is_err());
        declare_scratch(&root, Origin::Local);
        assert_eq!(origin(&root), Origin::Unknown);
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_prepared_roots_evict_and_readmit_original_ancestry() {
        let directory = private_macos_fixture("macos-prepared-root-eviction");
        let first = directory.join("store-0");
        for index in 0..=MAX_REMEMBERED_ROOTS {
            prepare_store_root(&directory.join(format!("store-{index}"))).unwrap();
        }
        {
            let prepared = PREPARED.lock().unwrap();
            let roots = prepared.as_ref().unwrap();
            assert!(roots.roots.len() <= MAX_REMEMBERED_ROOTS);
            assert!(!roots.roots.contains_key(&first));
        }
        add_macos_acl(&directory, "allow add_file,delete_child");
        assert!(prepare_store_root(&first).is_err());
        fs::remove_dir_all(directory).unwrap();
    }

    /// What the end of a process does to a bound root: the handle is
    /// closed and nothing is remembered.
    #[cfg(windows)]
    fn forget_bound_root(root: &Path) {
        if let Ok(resolved) = root.canonicalize()
            && let Ok(mut held) = HELD_ROOTS.lock()
            && let Some(held) = held.as_mut()
        {
            held.remove(&resolved);
        }
        if let Ok(mut prepared) = PREPARED.lock()
            && let Some(prepared) = prepared.as_mut()
        {
            prepared.remove(root);
        }
    }

    /// A folder below which Authenticated Users hold modify rights, as
    /// below the root of a second drive of a stock Windows installation.
    #[cfg(windows)]
    fn stock_drive(name: &str) -> PathBuf {
        let parent = scratch(name);
        fs::create_dir(&parent).unwrap();
        let grant = std::process::Command::new("icacls")
            .arg(&parent)
            .arg("/grant")
            .arg("*S-1-5-11:(OI)(CI)(M)")
            .output()
            .unwrap();
        assert!(
            grant.status.success(),
            "icacls failed: {}",
            String::from_utf8_lossy(&grant.stderr)
        );
        parent
    }

    #[cfg(windows)]
    #[test]
    fn swapped_windows_store_root_below_a_shared_parent_is_refused() {
        use crate::windows_path_trust::{principal, windows_profile, with_strict_path_trust};

        let parent = stock_drive("swap");
        let root = parent.join(".zword");
        with_strict_path_trust(false, || {
            prepare_store_root(&root).unwrap();
            // Owner-only although the parent hands modify rights down.
            windows_profile::verify_confidential_directory(&root).unwrap();
            // (The executables also hold the folder open; that is shown
            // through them, in tests/windows_store_trust.rs.)
            admit_store_location(&root).unwrap();
            prepare_store_root(&root).unwrap();
            // A later process finds the folder it recorded.
            forget_bound_root(&root);
            admit_store_location(&root).unwrap();
            forget_bound_root(&root);
            // Another private folder of the same user under the name.
            fs::rename(&root, parent.join("away")).unwrap();
            windows_profile::create_private_directory(&root).unwrap();
            let refused = format!("{:#}", admit_store_location(&root).unwrap_err());
            assert!(refused.starts_with(principal::REFUSAL_MARKER), "{refused}");
            assert!(
                refused.contains("not the folder Zword recorded"),
                "{refused}"
            );
            let refused = prepare_store_root(&root).unwrap_err().to_string();
            assert!(
                refused.contains("not the folder Zword recorded"),
                "{refused}"
            );
            // A refusal holds nothing and records nothing.
            fs::remove_dir(&root).unwrap();
            fs::rename(parent.join("away"), &root).unwrap();
            admit_store_location(&root).unwrap();
            forget_bound_root(&root);
            // A store Zword makes again under the name is the new record.
            fs::remove_dir_all(&root).unwrap();
            prepare_store_root(&root).unwrap();
            forget_bound_root(&root);
            admit_store_location(&root).unwrap();
            forget_bound_root(&root);
        });
        // Strict mode refuses the location itself, as before.
        let other = parent.join("other");
        let refused = with_strict_path_trust(true, || prepare_store_root(&other))
            .unwrap_err()
            .to_string();
        assert!(refused.contains(principal::REFUSAL_MARKER), "{refused}");
        assert!(!other.exists());
        fs::remove_dir_all(&parent).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn windows_store_root_below_private_parents_is_neither_held_nor_recorded() {
        use crate::windows_path_trust::{windows_profile, with_strict_path_trust};

        let parent = scratch("private-parent");
        windows_profile::create_private_directory(&parent).unwrap();
        let root = parent.join(".zword");
        let resolved = parent.canonicalize().unwrap().join(".zword");
        if windows_profile::exposed_parent(&resolved)
            .unwrap()
            .is_some()
        {
            // This computer's own profile lets others in: nothing to show.
            fs::remove_dir_all(&parent).unwrap();
            return;
        }
        with_strict_path_trust(false, || {
            prepare_store_root(&root).unwrap();
            let (record, name) = store_root_record(&resolved).unwrap();
            assert!(recorded_store_root(&record, &name).is_none());
            fs::rename(&root, parent.join("moved")).unwrap();
        });
        fs::remove_dir_all(&parent).unwrap();
    }
}
