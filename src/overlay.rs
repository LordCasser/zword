//! Thread-scoped Copy-on-Write session overlays over an immutable global store.
//!
//! Host multi-session engines (such as `reverse-engine`) share one canonical
//! `<store_root>` for immutable binary snapshots (`input.bin`), decompilation
//! packs, string indexes, and baseline navigation indexes, while binding each
//! concurrent session to an isolated scratch `<overlay_root>`.
//!
//! Within [`with_overlay`]:
//! - Reads of annotations and applied library signatures inherit from
//!   `store_root` until the session performs its first write for a binary, at
//!   which point the current state is seeded into `overlay_root` (Copy-on-Write)
//!   and subsequent mutations stay isolated to `overlay_root`.
//! - Navigation indexes (`function-index-*.zwi` and `quick-references-*.zwi`)
//!   continue sharing `store_root` zero-copy unless the session defines or
//!   removes user function starts (`function_definition`) whose digest diverges
//!   from `store_root`, in which case [`effective_index_root`] routes index
//!   loads and builds to `overlay_root`.
//! - [`commit_annotations`] promotes a session's diverged annotations for one
//!   binary atomically back into `store_root`.
//! - [`cleanup_overlay`] evicts in-memory caches, releases macOS held directory
//!   descriptors, and deletes `overlay_root`.

use std::{
    cell::RefCell,
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};

use anyhow::{Result, bail};
use serde::Serialize;

use crate::{
    annotations::{self, Applied, Edit, Source, WriteOptions},
    onecall::IndexCache,
    store,
};

/// One thread-scoped binding from a global store root to a session overlay root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OverlayBinding {
    store_root: PathBuf,
    canonical_store_root: Option<PathBuf>,
    overlay_root: PathBuf,
}

impl OverlayBinding {
    /// Construct a binding from `store_root` to `overlay_root`.
    pub fn new(store_root: &Path, overlay_root: &Path) -> Self {
        Self {
            store_root: store_root.to_path_buf(),
            canonical_store_root: store_root.canonicalize().ok(),
            overlay_root: overlay_root.to_path_buf(),
        }
    }

    pub fn store_root(&self) -> &Path {
        &self.store_root
    }

    pub fn overlay_root(&self) -> &Path {
        &self.overlay_root
    }

    fn matches_store(&self, candidate: &Path) -> bool {
        if self.store_root == candidate {
            return true;
        }
        let Some(ref expected) = self.canonical_store_root else {
            return false;
        };
        if expected == candidate {
            return true;
        }
        candidate
            .canonicalize()
            .ok()
            .is_some_and(|resolved| &resolved == expected)
    }
}

thread_local! {
    static ACTIVE_OVERLAY: RefCell<Option<OverlayBinding>> = const { RefCell::new(None) };
}

fn scratch_roots() -> &'static Mutex<HashSet<PathBuf>> {
    static SCRATCH: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
    SCRATCH.get_or_init(Mutex::default)
}

/// Record that `root` is an ephemeral session overlay root so `store::trust`
/// declares it `Origin::Local` in memory without polluting the persistent user
/// store registry on disk.
pub fn remember_scratch_root(root: &Path) {
    if let Ok(mut set) = scratch_roots().lock() {
        set.insert(root.to_path_buf());
        if let Ok(canon) = root.canonicalize() {
            set.insert(canon);
        }
    }
}

/// Remove `root` from the in-memory scratch root set.
pub fn forget_scratch_root_entry(root: &Path) {
    let canon = root.canonicalize().ok();
    if let Ok(mut set) = scratch_roots().lock() {
        set.remove(root);
        if let Some(ref canon) = canon {
            set.remove(canon);
        }
    }
}

/// True when `root` was registered as a scratch overlay root by this process.
pub fn is_scratch_root(root: &Path) -> bool {
    let Ok(set) = scratch_roots().lock() else {
        return false;
    };
    if set.contains(root) {
        return true;
    }
    root.canonicalize()
        .ok()
        .is_some_and(|canon| set.contains(&canon))
}

struct BindingGuard {
    previous: Option<OverlayBinding>,
}

impl Drop for BindingGuard {
    fn drop(&mut self) {
        let previous = self.previous.take();
        ACTIVE_OVERLAY.with(|slot| {
            *slot.borrow_mut() = previous;
        });
    }
}

/// The active overlay binding on the current thread, if any.
pub fn current() -> Option<OverlayBinding> {
    ACTIVE_OVERLAY.with(|slot| slot.borrow().clone())
}

/// Run `f` with an explicit optional overlay binding (used to propagate the
/// caller's overlay context onto helper threads).
pub fn with_binding<R>(binding: Option<OverlayBinding>, f: impl FnOnce() -> R) -> R {
    if let Some(ref active) = binding {
        remember_scratch_root(&active.overlay_root);
    }
    let previous = ACTIVE_OVERLAY.with(|slot| slot.replace(binding));
    let _guard = BindingGuard { previous };
    f()
}

/// Run `f` with `overlay_root` bound as the Copy-on-Write session overlay for
/// `store_root` on the current thread.
pub fn with_overlay<R>(store_root: &Path, overlay_root: &Path, f: impl FnOnce() -> R) -> R {
    let binding = OverlayBinding::new(store_root, overlay_root);
    with_binding(Some(binding), f)
}

/// Run `f` directly against the underlying global store, temporarily bypassing
/// any active thread-local overlay binding.
pub fn without_overlay<R>(f: impl FnOnce() -> R) -> R {
    with_binding(None, f)
}

/// Return the active session `overlay_root` when `root` matches the bound
/// global `store_root` on this thread.
pub fn overlay_for(root: &Path) -> Option<PathBuf> {
    ACTIVE_OVERLAY.with(|slot| {
        slot.borrow()
            .as_ref()
            .filter(|binding| binding.matches_store(root))
            .map(|binding| binding.overlay_root.clone())
    })
}

/// Return the store root that should hold `function-index` and
/// `quick-references` for `(store_root, binary_id)` on the current thread.
///
/// Shares `store_root` unless an active overlay has diverged in
/// `function_definition` annotations from `store_root`.
pub fn effective_index_root(store_root: &Path, binary_id: &str) -> Result<PathBuf> {
    let Some(ov) = overlay_for(store_root) else {
        return Ok(store_root.to_path_buf());
    };
    if !annotations::has_set_in(&ov, binary_id)? {
        return Ok(store_root.to_path_buf());
    }
    let overlay_digest = crate::function_definitions::load(store_root, binary_id)?
        .digest
        .clone();
    let global_digest =
        without_overlay(|| crate::function_definitions::load(store_root, binary_id))?
            .digest
            .clone();
    if overlay_digest != global_digest {
        Ok(ov)
    } else {
        Ok(store_root.to_path_buf())
    }
}

/// Outcome of promoting a session overlay's annotations for one binary into
/// the global store root.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CommitOutcome {
    pub status: &'static str,
    pub committed_edits: usize,
    pub global_revision: u64,
}

/// Atomically promote any diverged annotations for `binary_id` from
/// `overlay_root` into `store_root`.
pub fn commit_annotations(
    store_root: &Path,
    overlay_root: &Path,
    binary_id: &str,
    by: Source,
    author: Option<&str>,
) -> Result<CommitOutcome> {
    store::validate_binary_id(binary_id)?;
    let binary_id = binary_id.to_ascii_lowercase();
    let global_set = without_overlay(|| annotations::load(store_root, &binary_id))?;
    if !annotations::has_set_in(overlay_root, &binary_id)? {
        return Ok(CommitOutcome {
            status: "unchanged",
            committed_edits: 0,
            global_revision: global_set.revision(),
        });
    }
    let overlay_set = with_overlay(store_root, overlay_root, || {
        annotations::load(store_root, &binary_id)
    })?;
    let mut edits = Vec::new();
    for (kind, key, entry) in overlay_set.iter() {
        let changed = match global_set.get(kind, key) {
            None => true,
            Some(existing) => existing.value != entry.value,
        };
        if changed {
            edits.push(Edit::Restore {
                kind: kind.to_owned(),
                key: key.to_owned(),
                value: entry.value.clone(),
                by: Some(entry.by),
                author: entry.author.clone(),
                time_ms: Some(entry.time_ms),
            });
        }
    }
    for (kind, key, _) in global_set.iter() {
        if overlay_set.get(kind, key).is_none() {
            edits.push(Edit::Remove {
                kind: kind.to_owned(),
                key: key.to_owned(),
            });
        }
    }
    if edits.is_empty() {
        return Ok(CommitOutcome {
            status: "unchanged",
            committed_edits: 0,
            global_revision: global_set.revision(),
        });
    }
    let edit_count = edits.len();
    let applied = without_overlay(|| {
        annotations::apply(
            store_root,
            &binary_id,
            &edits,
            &WriteOptions {
                by,
                author,
                expected_revision: None,
            },
        )
    })?;
    match applied {
        Applied::Applied { revision, .. } => Ok(CommitOutcome {
            status: "committed",
            committed_edits: edit_count,
            global_revision: revision,
        }),
        Applied::Unchanged { revision, .. } => Ok(CommitOutcome {
            status: "unchanged",
            committed_edits: 0,
            global_revision: revision,
        }),
        Applied::Rejected { errors, .. } => {
            bail!(
                "global annotation commit rejected: {}",
                errors
                    .into_iter()
                    .map(|err| format!("#{} {}", err.index, err.message))
                    .collect::<Vec<_>>()
                    .join("; ")
            )
        }
        Applied::Conflict { revision, expected } => {
            bail!(
                "global annotation commit conflict (expected revision {expected}, found {revision})"
            )
        }
    }
}

/// Evict all process-level caches for `overlay_root`, close held trust
/// directory descriptors, and remove `overlay_root` from disk.
pub fn cleanup_overlay(overlay_root: &Path, cache: Option<&IndexCache>) -> std::io::Result<()> {
    annotations::forget_root(overlay_root);
    crate::libsig::stored::forget_root(overlay_root);
    store::forget_checked_directories_under(overlay_root);
    if let Some(cache) = cache {
        cache.evict_overlay(overlay_root);
    }
    store::trust::forget_scratch_root(overlay_root);
    match fs::remove_dir_all(overlay_root) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        annotations::{ADDRESS_COMMENT, FUNCTION_DEFINITION, FUNCTION_NAME, address_key},
        function_index,
        image::Image,
        strings::{fixtures, import_fixture},
    };
    use serde_json::json;

    #[test]
    fn cow_annotations_isolate_sessions_and_commit_cleanly() -> Result<()> {
        let scratch = fixtures::Scratch::new("overlay-cow-annotations");
        let store_root = scratch.0.join("store");
        let overlay_a = scratch.0.join("session_a").join("overlays");
        let overlay_b = scratch.0.join("session_b").join("overlays");
        store::create_private_directory_all(&store_root)?;

        let binary_id = import_fixture(&store_root, &fixtures::elf64());
        let key_main = address_key(0x401000);
        let key_helper = address_key(0x401020);

        // Seed global baseline annotations (rev 1 and rev 2).
        annotations::apply(
            &store_root,
            &binary_id,
            &[Edit::set(FUNCTION_NAME, &key_main, "global_main")],
            &WriteOptions {
                by: Source::User,
                author: Some("baseline"),
                expected_revision: None,
            },
        )?;
        annotations::apply(
            &store_root,
            &binary_id,
            &[Edit::set(ADDRESS_COMMENT, &key_helper, "global helper note")],
            &WriteOptions {
                by: Source::User,
                author: Some("baseline"),
                expected_revision: None,
            },
        )?;

        // Before writing, Session A sees global annotations without creating overlay_a.
        with_overlay(&store_root, &overlay_a, || -> Result<()> {
            let loaded = annotations::load(&store_root, &binary_id)?;
            assert_eq!(loaded.revision(), 2);
            assert_eq!(
                loaded
                    .get(FUNCTION_NAME, &key_main)
                    .and_then(|e| e.value.as_str()),
                Some("global_main")
            );
            assert!(!overlay_a.exists());
            Ok(())
        })?;

        // First write in Session A triggers Copy-on-Write snapshot seeding at rev 2 -> rev 3.
        with_overlay(&store_root, &overlay_a, || -> Result<()> {
            annotations::apply(
                &store_root,
                &binary_id,
                &[
                    Edit::set(FUNCTION_NAME, &key_main, "session_a_main"),
                    Edit::remove(ADDRESS_COMMENT, &key_helper),
                ],
                &WriteOptions {
                    by: Source::Agent,
                    author: Some("agent-a"),
                    expected_revision: None,
                },
            )?;
            let loaded = annotations::load(&store_root, &binary_id)?;
            assert_eq!(loaded.revision(), 3);
            assert_eq!(
                loaded
                    .get(FUNCTION_NAME, &key_main)
                    .and_then(|e| e.value.as_str()),
                Some("session_a_main")
            );
            assert!(loaded.get(ADDRESS_COMMENT, &key_helper).is_none());
            // Revision 1 inherited prior to CoW branch remains readable.
            assert!(annotations::read_revision(&store_root, &binary_id, 1)?.is_some());
            assert!(annotations::read_revision(&store_root, &binary_id, 3)?.is_some());
            Ok(())
        })?;

        // Global store and Session B remain untouched at rev 2.
        let global = annotations::load(&store_root, &binary_id)?;
        assert_eq!(global.revision(), 2);
        assert_eq!(
            global
                .get(FUNCTION_NAME, &key_main)
                .and_then(|e| e.value.as_str()),
            Some("global_main")
        );
        assert!(global.get(ADDRESS_COMMENT, &key_helper).is_some());

        with_overlay(&store_root, &overlay_b, || -> Result<()> {
            let b_set = annotations::load(&store_root, &binary_id)?;
            assert_eq!(b_set.revision(), 2);
            assert_eq!(
                b_set
                    .get(FUNCTION_NAME, &key_main)
                    .and_then(|e| e.value.as_str()),
                Some("global_main")
            );
            Ok(())
        })?;

        // If global advances independently, Session A does not leak global's rev 4+.
        annotations::apply(
            &store_root,
            &binary_id,
            &[Edit::set(
                ADDRESS_COMMENT,
                address_key(0x401040),
                "later global",
            )],
            &WriteOptions::default(),
        )?;
        annotations::apply(
            &store_root,
            &binary_id,
            &[Edit::set(
                ADDRESS_COMMENT,
                address_key(0x401050),
                "later global 4",
            )],
            &WriteOptions::default(),
        )?;
        with_overlay(&store_root, &overlay_a, || -> Result<()> {
            assert!(annotations::read_revision(&store_root, &binary_id, 4)?.is_none());
            Ok(())
        })?;

        // Commit Session A's annotations back to global store.
        let outcome = commit_annotations(
            &store_root,
            &overlay_a,
            &binary_id,
            Source::User,
            Some("commit-a"),
        )?;
        assert_eq!(outcome.status, "committed");
        let after = annotations::load(&store_root, &binary_id)?;
        assert_eq!(
            after
                .get(FUNCTION_NAME, &key_main)
                .and_then(|e| e.value.as_str()),
            Some("session_a_main")
        );
        assert!(after.get(ADDRESS_COMMENT, &key_helper).is_none());

        // Cleanup overlay directory cleanly (verifies macOS held fd release).
        let cache = IndexCache::default();
        cleanup_overlay(&overlay_a, Some(&cache))?;
        assert!(!overlay_a.exists());
        Ok(())
    }

    #[test]
    fn custom_function_definitions_route_indexes_to_overlay() -> Result<()> {
        let scratch = fixtures::Scratch::new("overlay-index-isolation");
        let store_root = scratch.0.join("store");
        let overlay_a = scratch.0.join("session_a").join("overlays");
        store::create_private_directory_all(&store_root)?;

        let binary_id = import_fixture(&store_root, &fixtures::elf64());
        let snapshot = store::open_snapshot(&store_root, &binary_id)?;
        let image = Image::open(&snapshot)?;
        let global_idx = function_index::build(&store_root, &binary_id, &snapshot, &image)?;
        let global_id = global_idx.index_id().to_owned();

        // Ordinary rename in Session A keeps sharing global function index.
        with_overlay(&store_root, &overlay_a, || -> Result<()> {
            annotations::apply(
                &store_root,
                &binary_id,
                &[Edit::set(
                    FUNCTION_NAME,
                    address_key(0x401000),
                    "renamed_only",
                )],
                &WriteOptions::default(),
            )?;
            assert_eq!(effective_index_root(&store_root, &binary_id)?, store_root);

            // Defining a custom function start switches index root to overlay_a.
            annotations::apply(
                &store_root,
                &binary_id,
                &[Edit::set(
                    FUNCTION_DEFINITION,
                    address_key(0x401001),
                    json!({}),
                )],
                &WriteOptions::default(),
            )?;
            assert_eq!(effective_index_root(&store_root, &binary_id)?, overlay_a);

            let ov_idx = function_index::build(&store_root, &binary_id, &snapshot, &image)?;
            assert_ne!(ov_idx.index_id(), global_id);
            match function_index::load(&store_root, &binary_id)? {
                function_index::Stored::Ready(loaded) => {
                    assert_eq!(loaded.index_id(), ov_idx.index_id());
                }
                _ => panic!("expected overlay function index to be ready"),
            }
            Ok(())
        })?;

        // Global store index is untouched and still Ready with its original index_id.
        match function_index::load(&store_root, &binary_id)? {
            function_index::Stored::Ready(loaded) => {
                assert_eq!(loaded.index_id(), global_id);
            }
            _ => panic!("expected global function index to remain untouched"),
        }

        cleanup_overlay(&overlay_a, None)?;
        assert!(!overlay_a.exists());
        Ok(())
    }
}
