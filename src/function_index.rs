//! A persisted function and name index for one native image.
//!
//! The index is built once per binary from function discovery and from the
//! image's own name tables, then answers "which function has this name" and
//! "which function contains this address" with a binary search.
//!
//! What is observed and what is inferred:
//! - Names, symbol addresses, declared sizes, export and import slots are
//!   observed table entries.
//! - Function starts found by decoding (call targets, prologue patterns) and
//!   every extent that has no declared size are inferred. A function without
//!   a declared size is taken to end where the next function starts.
//!
//! The file is a [`nav_file`] container named by profile, so it is found
//! without a directory scan. Its content digest is the `index_id`.

use std::{
    cell::OnceCell,
    collections::{BTreeMap, HashMap},
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    sync::OnceLock,
};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::{
    analysis::InstructionSet,
    arm32::ArmMode,
    discovery::{
        CandidateConfidence, CandidateEvidence, Discovery, DiscoveryLimits, DiscoveryScope,
        DiscoveryStatus, discover,
    },
    image::{FunctionSymbols, Image},
    nav_file::{self, Loaded, ReadOutcome, u32_at, u64_at},
    nav_format::{self, Opened},
    store::{object_directory, open_snapshot},
    symbols::{self, SymbolRole},
};

pub const FUNCTION_INDEX_SCHEMA_VERSION: u32 = 1;
/// Names the discovery rules and name sources this index was built with. A
/// change to either is a new profile and a new file; older files stay valid.
///
/// v2 discovers with the sweep's default bounds instead of v1's 20,000
/// candidates, 250,000 instructions, and 8 MiB of pattern scan, so the
/// one-call tools see the functions a sweep sees.
///
/// v3 adds the Mach-O loader-fixup name and start sources (arm64e-fixups
/// track) and the Objective-C / Swift metadata names (objc-swift track), so
/// a v2 file built without them is not reused.
///
/// v4 keeps a kernelcache name's confidence and source apart from its
/// detail (flag byte 25 of the name record), so name queries no longer
/// match them as demangled text; a v3 file stored them as the detail.
///
/// v5 infers `main` of an ELF executable without a symbol for it from the
/// entry point's call to `__libc_start_main` (a name marked inferred).
///
/// v6 uses discovery's inline data evidence to avoid indexing Mach-O data
/// records as function entries.
pub const FUNCTION_INDEX_PROFILE: &str = "function-index-v6";
const XBE_FUNCTION_INDEX_PROFILE: &str = "function-index-v7-xbe-exports";
const ORBIS_FUNCTION_INDEX_PROFILE: &str = "function-index-v8-orbis-plt";
const CELL_FUNCTION_INDEX_PROFILE: &str = "function-index-v9-cell";
const R5900_ABI2_FUNCTION_INDEX_PROFILE: &str = "function-index-v10-r5900-abi2-frames";
const MACHO_SELECTOR_TAIL_FUNCTION_INDEX_PROFILE: &str = "function-index-v11-macho-selector-tails";
const AARCH64_ELF_FUNCTION_INDEX_PROFILE: &str = "function-index-v12-aarch64-elf-names";
/// v13 names the import slots of a PE32 i386 image (its 4-byte import
/// address table, ordinary and delay-load rows), which v6 left unnamed
/// (tester report H6). A v6 file of such an image is not reused.
const PE_I386_FUNCTION_INDEX_PROFILE: &str = "function-index-v13-pe-i386-imports";
/// A PE32+ x64 image whose exception directory is larger than the readers of
/// sweep v124 read in full (`Image::pe_x64_large_exception_directory`):
/// discovery reads every row of it, as sweep v129 does, under the discovery
/// ceiling of candidates. An index such an image was given under
/// `FUNCTION_INDEX_PROFILE` left the table out, so it is built again.
const LARGE_PE_X64_FUNCTION_INDEX_PROFILE: &str = "function-index-v14-pe-x64-any-size-directory";
/// v15 discovers a linked ARM32 ELF with the Thumb-only core the ELF
/// declares in its own metadata as mode evidence
/// (`Image::arm32_elf_core_mode`), so a stripped Cortex-M image indexes the
/// functions its Thumb entry calls. A v6 file of such an image is not
/// reused. (v14 names another branch's profile.) Superseded by v18.
const ARM32_ELF_CORE_FUNCTION_INDEX_PROFILE: &str = "function-index-v15-arm32-elf-core";
/// v18 is v15 with one more kind of start: a direct branch of decoded code
/// that leaves the function it lies in starts a function at its target, in
/// the branch's mode (`CandidateEvidence::TailJump`). An ARM32 index under
/// v15 lacks those starts, so it is built again.
const ARM32_ELF_FUNCTION_INDEX_PROFILE: &str = "function-index-v18-arm32-elf-branch-starts";
/// An ELF image with PLT stubs that discovery named `<symbol>@plt`
/// (x86-64 `.plt.sec` and `.plt.got` entries, Orbis PLT entries): each stub
/// also answers to the bare `<symbol>`, as an import thunk (PR #35). An
/// index of such an image built under an earlier profile lacks those names,
/// so it is built again (`FunctionIndex::lacks_plt_stub_aliases`); the
/// index of any other image keeps its profile and stays valid. An ARM32
/// ELF image with such stubs takes v19, which has both v18's and v16's
/// rules.
const ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE: &str = "function-index-v16-elf-plt-aliases";
/// v15 and v16 together: a linked ARM32 ELF discovered with its declared
/// Thumb-only core (v15) whose `<symbol>@plt` stubs also answer to the bare
/// `<symbol>` (v16). An ARM32 index under v15 or v6 with such stubs is
/// built again under v17; one without them keeps v15's rule. Superseded by
/// v19.
const ARM32_ELF_CORE_PLT_ALIAS_FUNCTION_INDEX_PROFILE: &str =
    "function-index-v17-arm32-elf-core-plt-aliases";
/// v18 and v16 together, as v17 was v15 and v16: an ARM32 ELF with branch
/// starts whose `<symbol>@plt` stubs also answer to the bare `<symbol>`.
const ARM32_ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE: &str =
    "function-index-v19-arm32-elf-branch-starts-plt-aliases";
/// The name the PLT-alias profile had on the branch of PR #35 before it was
/// merged with the ARM32 one, which also took v15. An index saved under it
/// is built again: under v16, or under v17 with v15's ARM32 rule, which
/// that build did not have.
const UNMERGED_ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE: &str = "function-index-v15-elf-plt-aliases";
const MAGIC: &[u8; 8] = b"ZWFNIX01";
/// The name under which a published index is attested (see `store::trust`).
const TRUST_KIND: &str = "function-index";
pub(crate) const FILE_NAME: &str = "function-index-v6.zwi";
const MAX_INDEX_BYTES: u64 = 512 * 1024 * 1024;
const MAX_SYMBOL_ROWS: usize = 1_000_000;
/// Name text kept in all. Many table entries can name one long string, so
/// this, not the row bound, is what bounds the index of a hostile image.
const MAX_NAME_TEXT_BYTES: usize = 64 * 1024 * 1024;
const MAX_EXPORTS: usize = 65_536;
const MAX_NAME_BYTES: usize = 1024;
const MAX_WARNINGS: usize = 16;
const FUNCTION_BYTES: usize = 24;
const NAME_BYTES: usize = 32;
const NONE: u32 = u32::MAX;
/// Functions before the nearest preceding start that are checked for a
/// declared extent holding an address.
const MAX_ENCLOSING_LOOKBACK: usize = 16;

/// Discovery bounds used for the index. This is the one place to raise when
/// a later discovery profile lifts its candidate bound.
/// These equal `DiscoveryLimits::default()`, the bounds a sweep uses.
pub const DISCOVERY_LIMITS: DiscoveryLimits = DiscoveryLimits {
    max_candidates: 1 << 20,
    max_instructions: 1 << 27,
    max_scan_bytes: 512 * 1024 * 1024,
};

/// The discovery limits of an image's index: [`DISCOVERY_LIMITS`], with the
/// discovery ceiling of candidates for an image whose exception directory
/// can declare more functions than that bound (the limits a sweep v129 plan
/// asked for with the defaults is made under).
pub(crate) fn discovery_limits(image: &Image) -> DiscoveryLimits {
    if image.pe_x64_large_exception_directory() {
        DiscoveryLimits {
            max_candidates: crate::discovery::MAX_DISCOVERY_CANDIDATES,
            ..DISCOVERY_LIMITS
        }
    } else {
        DISCOVERY_LIMITS
    }
}

/// Evidence bits kept per function. One bit per discovery evidence kind.
pub mod evidence {
    pub const IMAGE_ENTRY: u32 = 1 << 0;
    pub const UNWIND_TABLE: u32 = 1 << 1;
    pub const SYMBOL: u32 = 1 << 2;
    pub const LIFECYCLE: u32 = 1 << 3;
    pub const FUNCTION_STARTS: u32 = 1 << 4;
    pub const GO_RUNTIME: u32 = 1 << 5;
    pub const EXPORT: u32 = 1 << 6;
    pub const DIRECT_CALL: u32 = 1 << 7;
    pub const RANGE_START: u32 = 1 << 8;
    pub const PROLOGUE_PATTERN: u32 = 1 << 9;
    pub const PLT_PATTERN: u32 = 1 << 10;
    /// A chained PE unwind entry: a fragment of another function.
    pub const FRAGMENT: u32 = 1 << 11;
    /// The body is one indirect jump through an import slot.
    pub const IMPORT_THUNK: u32 = 1 << 12;
    /// The name is inferred: the leading bytes equal a known compiler
    /// runtime helper. No table in the image names the function.
    pub const HELPER_SIGNATURE: u32 = 1 << 13;
    /// An aligned code pointer in a data section names the entry. Inferred.
    pub const DATA_POINTER: u32 = 1 << 14;
    /// A row of the PE control-flow guard function table names the entry.
    pub const GUARD_TABLE: u32 = 1 << 15;
    /// The entry follows INT3 padding at a 16-byte boundary in a PE gap. Speculative.
    pub const PADDING_START: u32 = 1 << 16;
    /// A RIP-relative `lea` in decoded PE code computes the entry. Inferred.
    pub const CODE_REFERENCE: u32 = 1 << 17;
    /// A direct jump leaves the declared range of its PE function for the
    /// entry; in an ARM32 ELF (v134 discovery), a direct branch after a pop
    /// of LR or one that leaves the extent of the function it lies in, whose
    /// mode the entry takes. Inferred.
    pub const TAIL_JUMP: u32 = 1 << 18;
    /// A Mach-O chained fixup or rebase opcode stores this code address in
    /// a pointer slot (the pointer is observed; a function start there is
    /// inferred). See `macho_fixups`.
    pub const FIXUP_POINTER: u32 = 1 << 19;
    /// An Objective-C method list or `__objc_stubs` names the entry
    /// (objc-swift track: see `crate::objc`).
    pub const OBJC_METADATA: u32 = 1 << 20;
    /// A Swift type descriptor's access function or `__swift5_entry` names
    /// the entry (objc-swift track: see `crate::swift`).
    pub const SWIFT_METADATA: u32 = 1 << 21;
    /// The user defined a function start here (crate::function_definitions).
    /// Neither observed nor inferred.
    pub const USER_DEFINITION: u32 = 1 << 22;
    /// An ARM32 `LDR PC, [PC, #imm]` in decoded code loads the entry from
    /// its literal (v134 discovery of an ARM32 ELF). Inferred.
    pub const LITERAL_BRANCH: u32 = 1 << 23;

    pub(super) const NAMES: [(u32, &str); 24] = [
        (IMAGE_ENTRY, "image_entry"),
        (UNWIND_TABLE, "unwind_table"),
        (SYMBOL, "symbol"),
        (LIFECYCLE, "elf_lifecycle"),
        (FUNCTION_STARTS, "macho_function_starts"),
        (GO_RUNTIME, "go_runtime_function"),
        (EXPORT, "pe_export"),
        (DIRECT_CALL, "direct_call"),
        (RANGE_START, "executable_range_start"),
        (PROLOGUE_PATTERN, "prologue_pattern"),
        (PLT_PATTERN, "plt_resolver_pattern"),
        (FRAGMENT, "unwind_fragment"),
        (IMPORT_THUNK, "import_thunk"),
        (HELPER_SIGNATURE, "helper_signature"),
        (DATA_POINTER, "data_pointer"),
        (GUARD_TABLE, "pe_guard_cf_table"),
        (PADDING_START, "padding_aligned_start"),
        (CODE_REFERENCE, "code_reference"),
        (TAIL_JUMP, "tail_jump"),
        (FIXUP_POINTER, "macho_fixup_pointer"),
        (OBJC_METADATA, "objc_metadata"),
        (SWIFT_METADATA, "swift_metadata"),
        (USER_DEFINITION, "user_definition"),
        (LITERAL_BRANCH, "arm32_literal_branch"),
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndexStatus {
    /// Discovery covered every executable byte, no bound was reached, and
    /// every name table was read.
    Complete,
    /// Some code was not decoded, a bound was reached, or a table was
    /// unreadable. A missing function is then not evidence of absence.
    Partial,
    /// The instruction set has no decoder. Functions come from symbols only.
    Unsupported,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionIndexHeader {
    pub schema_version: u32,
    pub profile: String,
    pub binary_id: String,
    pub format: String,
    pub architecture: String,
    pub status: IndexStatus,
    pub function_count: usize,
    pub named_function_count: usize,
    pub name_count: usize,
    pub import_count: usize,
    pub discovery_status: DiscoveryStatus,
    pub discovery_limits: DiscoveryLimits,
    /// Discovery stopped at its candidate bound, so functions are missing.
    pub candidates_truncated: bool,
    pub decoded_instructions: usize,
    /// Executable bytes discovery did not decode.
    pub unexplored_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discovery_scope: Option<DiscoveryScope>,
    /// Address coverage by indexed function extents, not decoded instructions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extent_coverage: Option<FunctionExtentCoverage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extent_coverage_unsupported: Option<String>,
    /// `read`, `partial`, `truncated`, or `not_applicable`.
    pub symbol_tables: String,
    pub warnings: Vec<String>,
    /// Name sources this index does not read for the format.
    pub not_read: Vec<String>,
    /// The digest of the user's function definitions this index was built
    /// with (crate::function_definitions), absent when there were none. An
    /// index whose digest differs from the binary's current definitions is
    /// not reused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_definitions: Option<String>,
}

/// Union sizes within the image's file-backed executable virtual mappings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionExtentCoverage {
    pub file_backed_executable_bytes: u64,
    pub attributed_bytes: u64,
    pub declared_extent_bytes: u64,
}

#[derive(Default)]
struct ExtentUnion {
    end: u64,
    bytes: u64,
    range: usize,
}

impl ExtentUnion {
    // Extents arrive by start address. Intersect only the newly added suffix
    // with the disjoint, sorted mappings, so overlaps never count twice.
    fn add(&mut self, ranges: &[(u64, u64)], start: u64, end: u64) {
        let start = start.max(self.end);
        if start >= end {
            return;
        }
        self.end = end;
        while let Some(&(low, high)) = ranges.get(self.range) {
            if low >= end {
                break;
            }
            self.bytes += high.min(end).saturating_sub(low.max(start));
            if high > end {
                break;
            }
            self.range += 1;
        }
    }
}

#[derive(Default)]
struct ExtentCoverageBuilder {
    attributed: ExtentUnion,
    declared: ExtentUnion,
}

impl ExtentCoverageBuilder {
    fn add(&mut self, ranges: &[(u64, u64)], start: u64, end: u64, declared: bool) {
        self.attributed.add(ranges, start, end);
        if declared {
            self.declared.add(ranges, start, end);
        }
    }

    fn finish(self, ranges: &[(u64, u64)]) -> FunctionExtentCoverage {
        FunctionExtentCoverage {
            file_backed_executable_bytes: ranges.iter().map(|&(start, end)| end - start).sum(),
            attributed_bytes: self.attributed.bytes,
            declared_extent_bytes: self.declared.bytes,
        }
    }
}

/// How a function's end was established.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtentKind {
    /// No end is known.
    Unknown,
    /// A symbol, unwind, or runtime table entry declares the size.
    Declared,
    /// Inferred: the next function start or the end of the mapping.
    NextStart,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NameKind {
    /// Names a function start.
    Function,
    /// Names an import slot (PE IAT entry or ELF relocation slot).
    Import,
    /// Names a function whose body jumps through the import slot of this name.
    ImportThunk,
    /// Names a defined address that is not a known function start.
    Data,
}

impl NameKind {
    fn from_byte(byte: u8) -> Self {
        match byte {
            0 => Self::Function,
            1 => Self::Import,
            2 => Self::ImportThunk,
            _ => Self::Data,
        }
    }
}

/// One function, borrowed from the loaded index.
#[derive(Debug, Clone, Copy)]
pub struct Function {
    pub ordinal: usize,
    pub address: u64,
    /// Exclusive end. Equal to `address` when unknown.
    pub end: u64,
    pub flags: u32,
    name: u32,
}

impl Function {
    pub fn extent_kind(&self) -> ExtentKind {
        match (self.flags >> 3) & 3 {
            1 => ExtentKind::Declared,
            2 => ExtentKind::NextStart,
            _ => ExtentKind::Unknown,
        }
    }

    pub fn confidence(&self) -> CandidateConfidence {
        match self.flags & 7 {
            0 => CandidateConfidence::Speculative,
            1 => CandidateConfidence::Inferred,
            2 => CandidateConfidence::UnwindTable,
            3 => CandidateConfidence::RuntimeTable,
            4 => CandidateConfidence::SymbolTable,
            5 => CandidateConfidence::ImageEntry,
            _ => CandidateConfidence::User,
        }
    }

    pub fn arm_mode(&self) -> Option<ArmMode> {
        match (self.flags >> 5) & 3 {
            1 => Some(ArmMode::Arm),
            2 => Some(ArmMode::Thumb),
            _ => None,
        }
    }

    pub fn evidence(&self) -> Vec<&'static str> {
        evidence::NAMES
            .iter()
            .filter(|(bit, _)| (self.flags >> 8) & bit != 0)
            .map(|(_, name)| *name)
            .collect()
    }

    pub fn has_evidence(&self, bit: u32) -> bool {
        (self.flags >> 8) & bit != 0
    }

    pub fn contains(&self, address: u64) -> bool {
        address >= self.address && address < self.end
    }
}

/// One name, borrowed from the loaded index.
#[derive(Debug, Clone, Copy)]
pub struct Name<'a> {
    pub ordinal: usize,
    pub name: &'a str,
    /// Demangled text for a function or data name, library for an import.
    pub detail: Option<&'a str>,
    /// How an inferred name was found, as `<confidence>; <source>` (for
    /// example `inferred_low; panic_string`): kernelcache names. Never
    /// matched by name queries.
    pub inferred_from: Option<&'a str>,
    pub address: u64,
    pub kind: NameKind,
    /// Ordinal of the function this name is attached to.
    pub function: Option<usize>,
}

/// Where an address falls relative to the indexed functions.
#[derive(Debug, Clone, Copy)]
pub enum Containing {
    /// Inside the extent of this function.
    Inside(Function),
    /// Past the declared end of the nearest preceding function and before
    /// the next start: padding, data, or code no function claims.
    Gap { preceding: Function },
    /// Below every indexed function, or the index is empty.
    None,
}

/// A loaded, verified function index.
pub struct FunctionIndex {
    loaded: Loaded,
    pub header: FunctionIndexHeader,
    function_count: usize,
    name_count: usize,
    // Presentation overrides by function ordinal. The saved aliases and index
    // identity remain valid for callers using an index from an earlier build.
    aarch64_elf_names: Vec<(usize, Option<usize>)>,
    legacy_extent_coverage: OnceLock<FunctionExtentCoverage>,
}

impl std::fmt::Debug for FunctionIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FunctionIndex")
            .field("index_id", &self.loaded.id)
            .field("functions", &self.function_count)
            .field("names", &self.name_count)
            .finish()
    }
}

/// How a name query compares.
#[derive(Debug, Clone, Default)]
pub struct NameQuery {
    pub text: String,
    /// Match a substring instead of the whole name.
    pub contains: bool,
    pub ignore_case: bool,
}

impl FunctionIndex {
    pub fn index_id(&self) -> &str {
        &self.loaded.id
    }

    /// Whether this index was built before profile v15 for an ELF image
    /// whose PLT stubs carry `<symbol>@plt` names, so that a stub does not
    /// answer to the bare `<symbol>`. It is then built again: the same test
    /// as `build_index` applies, so the new index is a v15 index.
    fn lacks_plt_stub_aliases(&self) -> bool {
        if self.header.format != "elf" || is_plt_alias_profile(&self.header.profile) {
            return false;
        }
        // Most indexes have no thunk at all: one bit test per function.
        if !(0..self.len())
            .any(|ordinal| self.function(ordinal).has_evidence(evidence::IMPORT_THUNK))
        {
            return false;
        }
        (0..self.name_count).any(|ordinal| {
            let name = self.name(ordinal);
            name.function.is_some_and(|function| {
                let thunk = self.function(function).has_evidence(evidence::IMPORT_THUNK);
                plt_stub_symbol(name.name, name.kind, thunk).is_some()
            })
        })
    }

    pub fn len(&self) -> usize {
        self.function_count
    }

    pub fn is_empty(&self) -> bool {
        self.function_count == 0
    }

    pub fn name_count(&self) -> usize {
        self.name_count
    }

    pub fn byte_len(&self) -> usize {
        self.loaded.byte_len()
    }

    pub(crate) fn extent_coverage(&self) -> Option<FunctionExtentCoverage> {
        self.header
            .extent_coverage
            .or_else(|| self.legacy_extent_coverage.get().copied())
    }

    pub(crate) fn measure_legacy_extent_coverage(&self, image: &Image) -> FunctionExtentCoverage {
        *self.legacy_extent_coverage.get_or_init(|| {
            let ranges = executable_ranges(image);
            let mut coverage = ExtentCoverageBuilder::default();
            for ordinal in 0..self.len() {
                let function = self.function(ordinal);
                coverage.add(
                    &ranges,
                    function.address,
                    function.end,
                    function.extent_kind() == ExtentKind::Declared,
                );
            }
            coverage.finish(&ranges)
        })
    }

    pub fn function(&self, ordinal: usize) -> Function {
        let bytes = self.loaded.section(1);
        let at = ordinal * FUNCTION_BYTES;
        Function {
            ordinal,
            address: u64_at(bytes, at),
            end: u64_at(bytes, at + 8),
            name: u32_at(bytes, at + 16),
            flags: u32_at(bytes, at + 20),
        }
    }

    pub fn name(&self, ordinal: usize) -> Name<'_> {
        let bytes = self.loaded.section(2);
        let blob = self.loaded.section(3);
        let at = ordinal * NAME_BYTES;
        let text = |offset: usize, length: usize| {
            blob.get(offset..offset + length)
                .and_then(|bytes| std::str::from_utf8(bytes).ok())
                .unwrap_or("")
        };
        let detail_len = u32_at(bytes, at + 12) as usize;
        let function = u32_at(bytes, at + 28);
        let slot = (detail_len != 0).then(|| text(u32_at(bytes, at + 8) as usize, detail_len));
        let inferred = bytes[at + 25] & 1 != 0;
        Name {
            ordinal,
            name: text(u32_at(bytes, at) as usize, u32_at(bytes, at + 4) as usize),
            detail: slot.filter(|_| !inferred),
            inferred_from: slot.filter(|_| inferred),
            address: u64_at(bytes, at + 16),
            kind: NameKind::from_byte(bytes[at + 24]),
            function: (function != NONE).then_some(function as usize),
        }
    }

    /// The primary name of this function, if any.
    pub fn function_name(&self, function: &Function) -> Option<Name<'_>> {
        if let Ok(index) = self
            .aarch64_elf_names
            .binary_search_by_key(&function.ordinal, |&(ordinal, _)| ordinal)
        {
            return self.aarch64_elf_names[index].1.map(|name| self.name(name));
        }
        (function.name != NONE).then(|| self.name(function.name as usize))
    }

    fn resolve_aarch64_elf_names(
        &mut self,
        read_symbols: impl FnOnce() -> Option<FunctionSymbols>,
    ) {
        if self.header.profile != FUNCTION_INDEX_PROFILE
            || self.header.format != "elf"
            || self.header.architecture != "aarch64"
        {
            return;
        }

        let affected: Vec<Function> = (0..self.len())
            .map(|ordinal| self.function(ordinal))
            .filter(|function| {
                function.name != NONE
                    && aarch64_elf_mapping_name(self.name(function.name as usize).name)
            })
            .collect();
        if affected.is_empty() {
            return;
        }

        // A mapping symbol marks the interpretation of bytes at this address.
        // Require a declared function name at the exact entry, since other
        // aliases in this index may only label the same address.
        let symbols = read_symbols();
        self.aarch64_elf_names = affected
            .iter()
            .map(|function| {
                let name = symbols
                    .as_ref()
                    .and_then(|symbols| declared_elf_name(symbols, function.address))
                    .and_then(|name| {
                        self.names_exact(name)
                            .find(|&ordinal| self.name(ordinal).function == Some(function.ordinal))
                    });
                (function.ordinal, name)
            })
            .collect();
        self.header.named_function_count = self.header.named_function_count.saturating_sub(
            self.aarch64_elf_names
                .iter()
                .filter(|(_, name)| name.is_none())
                .count(),
        );
    }

    /// The function that starts exactly at `address`.
    pub fn at_entry(&self, address: u64) -> Option<Function> {
        let ordinal = self.partition(|start| start < address);
        (ordinal < self.function_count)
            .then(|| self.function(ordinal))
            .filter(|function| function.address == address)
    }

    fn partition(&self, below: impl Fn(u64) -> bool) -> usize {
        let (mut low, mut high) = (0, self.function_count);
        while low < high {
            let middle = low + (high - low) / 2;
            if below(self.function(middle).address) {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        low
    }

    /// The function whose extent holds `address`, in O(log n).
    ///
    /// The nearest preceding start wins when its extent holds the address.
    /// Otherwise that start may be a label or a split-out block inside a
    /// function whose declared size reaches past it, so a bounded number of
    /// earlier functions are checked for a declared extent that holds the
    /// address before the address is called a gap.
    pub fn containing(&self, address: u64) -> Containing {
        let after = self.partition(|start| start <= address);
        if after == 0 {
            return Containing::None;
        }
        let function = self.function(after - 1);
        if function.contains(address) || function.address == address {
            return Containing::Inside(function);
        }
        let first = (after - 1).saturating_sub(MAX_ENCLOSING_LOOKBACK);
        let enclosing = (first..after - 1)
            .rev()
            .map(|ordinal| self.function(ordinal))
            .find(|earlier| {
                earlier.extent_kind() == ExtentKind::Declared && earlier.contains(address)
            });
        match enclosing {
            Some(enclosing) => Containing::Inside(enclosing),
            None => Containing::Gap {
                preceding: function,
            },
        }
    }

    /// Ordinals of the names equal to `text`, by binary search.
    pub fn names_exact(&self, text: &str) -> std::ops::Range<usize> {
        let lower = self.name_partition(|name| name < text);
        let upper = self.name_partition(|name| name <= text);
        lower..upper
    }

    fn name_partition(&self, below: impl Fn(&str) -> bool) -> usize {
        let (mut low, mut high) = (0, self.name_count);
        while low < high {
            let middle = low + (high - low) / 2;
            if below(self.name(middle).name) {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        low
    }

    /// Name ordinals matching a query, in name order. An exact, case
    /// sensitive query is a binary search over raw names and, when that
    /// finds nothing, one pass comparing demangled text. Other queries are
    /// one pass over the name table.
    pub fn search(&self, query: &NameQuery) -> Vec<usize> {
        if !query.contains && !query.ignore_case {
            let exact = self.names_exact(&query.text);
            if !exact.is_empty() {
                return exact.collect();
            }
            if self.header.format == "macho" {
                // Mach-O spells the C name `main` as `_main`.
                let prefixed = self.names_exact(&format!("_{}", query.text));
                if !prefixed.is_empty() {
                    return prefixed.collect();
                }
            }
            return (0..self.name_count)
                .filter(|&ordinal| {
                    let name = self.name(ordinal);
                    name.kind != NameKind::Import && name.detail == Some(query.text.as_str())
                })
                .collect();
        }
        let needle = if query.ignore_case {
            query.text.to_lowercase()
        } else {
            query.text.clone()
        };
        let hit = |text: &str| match (query.contains, query.ignore_case) {
            (true, true) => text.to_lowercase().contains(&needle),
            (true, false) => text.contains(&needle),
            (false, true) => text.to_lowercase() == needle,
            (false, false) => text == needle,
        };
        (0..self.name_count)
            .filter(|&ordinal| {
                let name = self.name(ordinal);
                hit(name.name) || (name.kind != NameKind::Import && name.detail.is_some_and(&hit))
            })
            .collect()
    }

    /// Every name attached to one function. One pass over the name table.
    pub fn aliases(&self, function: usize, limit: usize) -> Vec<Name<'_>> {
        (0..self.name_count)
            .map(|ordinal| self.name(ordinal))
            .filter(|name| name.function == Some(function))
            .take(limit)
            .collect()
    }

    /// The import slot name at exactly `address`. One pass over the names.
    pub fn import_at(&self, address: u64) -> Option<Name<'_>> {
        (0..self.name_count)
            .map(|ordinal| self.name(ordinal))
            .find(|name| name.kind == NameKind::Import && name.address == address)
    }

    /// Import slot addresses and their name ordinals, for bulk annotation.
    pub fn import_slots(&self) -> HashMap<u64, usize> {
        (0..self.name_count)
            .map(|ordinal| self.name(ordinal))
            .filter(|name| name.kind == NameKind::Import)
            .map(|name| (name.address, name.ordinal))
            .collect()
    }
}

fn index_path(root: &Path, binary_id: &str, create: bool) -> Result<PathBuf> {
    Ok(object_directory(root, binary_id, create)?.join(FILE_NAME))
}

fn profile_for_format(format: &str) -> &'static str {
    if format == crate::xbe::FORMAT {
        XBE_FUNCTION_INDEX_PROFILE
    } else {
        FUNCTION_INDEX_PROFILE
    }
}

fn is_pe_i386(format: &str, architecture: &str) -> bool {
    format == "pe" && architecture == "i386"
}

fn is_arm64_macho(format: &str, architecture: &str) -> bool {
    format == "macho" && architecture == "aarch64"
}

/// The bare symbol of an ELF PLT stub's `<symbol>@plt` name: a function
/// name on a start with import thunk evidence, which on ELF is a stub that
/// discovery named from the relocation of the slot it jumps through. Index
/// profile v15 also names the stub by this symbol, as an import thunk.
/// `build_index` and `FunctionIndex::lacks_plt_stub_aliases` share this
/// test, so an index built again for lacking the names has them.
/// The index profile of an ELF image whose PLT stubs answer to their bare
/// symbol: v19 for a linked ARM32 ELF, which also keeps v18's rules (its
/// declared Thumb-only core is mode evidence, and a branch that leaves its
/// function starts one), and v16 for every other architecture.
fn plt_alias_profile(architecture: &str) -> &'static str {
    if architecture == "arm" {
        ARM32_ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE
    } else {
        ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE
    }
}

/// Whether an index of this profile was built with the bare-symbol names of
/// its PLT stubs: v16 and v19. ARM32's v18 was not, so an ARM32 index under
/// v18 whose stubs are named `<symbol>@plt` is built again, under v19. (A
/// v17 index is built again whatever its stubs: `superseded_arm32_profile`.)
fn is_plt_alias_profile(profile: &str) -> bool {
    profile == ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE
        || profile == ARM32_ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE
}

/// The ARM32 ELF profiles an index is built again from: v15 and v17, which
/// predate the branch starts of v18 and v19.
fn superseded_arm32_profile(profile: &str) -> bool {
    profile == ARM32_ELF_CORE_FUNCTION_INDEX_PROFILE
        || profile == ARM32_ELF_CORE_PLT_ALIAS_FUNCTION_INDEX_PROFILE
}

fn plt_stub_symbol(name: &str, kind: NameKind, thunk: bool) -> Option<&str> {
    if kind != NameKind::Function || !thunk {
        return None;
    }
    name.strip_suffix("@plt")
        .filter(|symbol| !symbol.is_empty())
}

fn aarch64_elf_mapping_name(name: &str) -> bool {
    matches!(
        name.split_once('.').map_or(name, |(base, _)| base),
        "$x" | "$d"
    )
}

fn declared_elf_name(symbols: &FunctionSymbols, address: u64) -> Option<&str> {
    symbols.entries.get(&address)?.name.as_deref()
}

fn open(
    loaded: Loaded,
    binary_id: &str,
    read_symbols: impl FnOnce() -> Option<FunctionSymbols>,
) -> Result<FunctionIndex> {
    let header: FunctionIndexHeader =
        serde_json::from_slice(loaded.section(0)).context("function index header")?;
    ensure!(
        header.schema_version == FUNCTION_INDEX_SCHEMA_VERSION
            && ((header.profile == profile_for_format(&header.format)
                && !is_pe_i386(&header.format, &header.architecture))
                || (is_pe_i386(&header.format, &header.architecture)
                    && header.profile == PE_I386_FUNCTION_INDEX_PROFILE)
                || (header.format == "elf"
                    && header.architecture == "x86_64"
                    && header.profile == ORBIS_FUNCTION_INDEX_PROFILE)
                || (header.format == "elf"
                    && crate::cell_decode::CellIsa::for_architecture(&header.architecture)
                        .is_some()
                    && header.profile == CELL_FUNCTION_INDEX_PROFILE)
                || (header.format == "elf"
                    && header.architecture == crate::mips::R5900_ARCHITECTURE
                    && header.profile == R5900_ABI2_FUNCTION_INDEX_PROFILE)
                || (is_arm64_macho(&header.format, &header.architecture)
                    && header.profile == MACHO_SELECTOR_TAIL_FUNCTION_INDEX_PROFILE)
                || (header.format == "elf"
                    && header.architecture == "aarch64"
                    && header.profile == AARCH64_ELF_FUNCTION_INDEX_PROFILE)
                || (header.format == "pe"
                    && header.architecture == "x86_64"
                    && header.profile == LARGE_PE_X64_FUNCTION_INDEX_PROFILE)
                || (header.format == "elf"
                    && header.architecture == "arm"
                    && header.profile == ARM32_ELF_FUNCTION_INDEX_PROFILE)
                || (header.format == "elf"
                    && header.architecture != "arm"
                    && header.profile == ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE)
                || (header.format == "elf"
                    && header.architecture == "arm"
                    && header.profile == ARM32_ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE)
                || (header.format == "elf"
                    && header.architecture == "arm"
                    && superseded_arm32_profile(&header.profile))
                || (header.format == "elf"
                    && header.profile == UNMERGED_ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE)),
        "function index has another schema or profile"
    );
    ensure!(
        header.binary_id == binary_id,
        "function index belongs to another binary"
    );
    if let Some(coverage) = header.extent_coverage {
        ensure!(
            coverage.declared_extent_bytes <= coverage.attributed_bytes
                && coverage.attributed_bytes <= coverage.file_backed_executable_bytes
                && header.extent_coverage_unsupported.is_none(),
            "function index contains inconsistent extent coverage"
        );
    }
    let functions = loaded.section(1);
    let names = loaded.section(2);
    let blob = loaded.section(3).len();
    // Checked: a count near 2^61 would wrap to the table's real size in a
    // release build and send every accessor past the end of the table.
    ensure!(
        header.function_count.checked_mul(FUNCTION_BYTES) == Some(functions.len())
            && header.name_count.checked_mul(NAME_BYTES) == Some(names.len()),
        "function index tables do not match their header"
    );
    // Reject out-of-range references once, so accessors never read past a table.
    for at in (0..names.len()).step_by(NAME_BYTES) {
        let end = |offset: usize| {
            u32_at(names, at + offset) as u64 + u32_at(names, at + offset + 4) as u64
        };
        let function = u32_at(names, at + 28);
        ensure!(
            end(0) <= blob as u64
                && end(8) <= blob as u64
                && (function == NONE || (function as usize) < header.function_count),
            "function index name record is out of range"
        );
    }
    for at in (0..functions.len()).step_by(FUNCTION_BYTES) {
        let name = u32_at(functions, at + 16);
        ensure!(
            name == NONE || (name as usize) < header.name_count,
            "function index record is out of range"
        );
    }
    let mut index = FunctionIndex {
        function_count: header.function_count,
        name_count: header.name_count,
        header,
        loaded,
        aarch64_elf_names: Vec::new(),
        legacy_extent_coverage: OnceLock::new(),
    };
    index.resolve_aarch64_elf_names(read_symbols);
    Ok(index)
}

/// Outcome of looking for a published index.
#[allow(clippy::large_enum_variant)]
pub enum Stored {
    Ready(FunctionIndex),
    Absent,
    /// A file exists but failed verification. It is rebuilt on the next build.
    Damaged(String),
}

/// Load the published index for a binary, if one exists and verifies.
pub fn load(root: &Path, binary_id: &str) -> Result<Stored> {
    let idx_root = crate::overlay::effective_index_root(root, binary_id)?;
    let path = match index_path(&idx_root, binary_id, false) {
        Ok(path) => path,
        // The object directory does not exist yet: nothing was imported.
        Err(_) => return Ok(Stored::Absent),
    };
    // Under the recompute policy the index of a store this installation
    // did not produce is treated as absent unless this process built it:
    // the caller discovers the functions from the input bytes again.
    if !crate::store::trust::admits_named(&idx_root, TRUST_KIND, &path) {
        return Ok(Stored::Absent);
    }
    let read = nav_file::read_with_admission(&path, MAGIC, MAX_INDEX_BYTES, |opened| {
        crate::store::trust::admit_local_cached_file(&idx_root, &path, opened)
    });
    let read = match read {
        Err(error) if error.is::<crate::store::trust::UnsafeLocalCache>() => {
            return Ok(Stored::Absent);
        }
        other => other?,
    };
    Ok(match read {
        ReadOutcome::Absent => Stored::Absent,
        ReadOutcome::Damaged(reason) => Stored::Damaged(reason),
        ReadOutcome::Loaded(loaded) => match open(loaded, binary_id, || {
            let snapshot = open_snapshot(root, binary_id).ok()?;
            let image = Image::open(&snapshot).ok()?;
            image.function_symbols(MAX_SYMBOL_ROWS).ok()
        }) {
            Ok(index) if obsolete_native_index(root, binary_id, &index.header) => Stored::Absent,
            // Built by a build of PR #35 that named the alias profile v15.
            Ok(index) if index.header.profile == UNMERGED_ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE => {
                Stored::Absent
            }
            // An ARM32 index built before direct branches that leave their
            // function started one (v15, v17).
            Ok(index) if superseded_arm32_profile(&index.header.profile) => Stored::Absent,
            // Built before ELF PLT stubs answered to their bare symbol (v15).
            Ok(index) if index.lacks_plt_stub_aliases() => Stored::Absent,
            // Built before the user's function definitions last changed.
            Ok(index) if !definitions_current(root, binary_id, &index.header)? => Stored::Absent,
            Ok(index) => Stored::Ready(index),
            Err(error) => Stored::Damaged(format!("{error:#}")),
        },
    })
}

fn obsolete_native_index(root: &Path, binary_id: &str, header: &FunctionIndexHeader) -> bool {
    if header.profile != FUNCTION_INDEX_PROFILE {
        return false;
    }
    let Ok(directory) = object_directory(root, binary_id, false) else {
        return false;
    };
    let input = directory.join("input.bin");
    if is_arm64_macho(&header.format, &header.architecture) {
        let mut header = [0; 8];
        return File::open(input)
            .and_then(|mut file| file.read_exact(&mut header))
            .is_ok()
            && (crate::image::is_thin_arm64_macho(&header)
                || crate::macho_slice_view::has_magic(&header));
    }
    if header.format == "pe" && header.architecture == "x86_64" {
        // Built before discovery read every row of a large directory.
        return File::open(&input).is_ok_and(|mut file| {
            crate::image::pe_x64_exception_directory_rows(&mut file)
                .is_some_and(|rows| rows > crate::image::PE_X64_LEGACY_EXCEPTION_ROWS)
        });
    }
    if header.format != "elf" {
        return false;
    }
    match header.architecture.as_str() {
        // An index built before an ARM32 ELF's declared Thumb-only core
        // was read as mode evidence.
        "arm" => true,
        // An index built before MIPS32/MIPS64 images were decoded.
        "mips" => {
            crate::mips::is_r5900_file(&input)
                || crate::mips64::Variant::for_elf_file(&input).is_some()
        }
        crate::mips::R5900_ARCHITECTURE => {
            // v6 predates ABI2 frame starts. A detached snapshot has no
            // original flags to distinguish ABI2 from a valid EABI64 index.
            let mut prefix = [0; 40];
            File::open(input)
                .and_then(|mut file| file.read_exact(&mut prefix))
                .is_ok()
                && crate::mips::is_r5900_elf_header(&prefix)
                && prefix[36] & (crate::mips::R5900_ABI2 as u8) != 0
        }
        "x86_64" => crate::discovery::is_orbis_elf_file(&directory.join("input.bin")),
        "machine_21" | "machine_23" | "cell_ppu" => {
            crate::cell_decode::CellIsa::for_elf_file(&directory.join("input.bin")).is_some()
                || (header.architecture == "machine_21" && is_power_elf_file(&input))
        }
        // An index built before PowerPC images were decoded.
        "machine_20" => is_power_elf_file(&input),
        // An index built before SPARC images were decoded.
        "machine_2" | "machine_18" | "machine_43" => is_sparc_elf_file(&input),
        // An index built before Xtensa images were decoded.
        "machine_94" => {
            let mut header = [0; 20];
            File::open(&input)
                .and_then(|mut file| file.read_exact(&mut header))
                .is_ok()
                && crate::xtensa::is_xtensa_elf_header(&header)
        }
        // An index built before AVR images were decoded.
        "machine_83" => {
            let mut header = [0; 20];
            File::open(&input)
                .and_then(|mut file| file.read_exact(&mut header))
                .is_ok()
                && crate::avr::is_avr_elf_header(&header)
        }
        _ => false,
    }
}

fn is_sparc_elf_file(path: &Path) -> bool {
    let mut header = [0; 20];
    File::open(path)
        .and_then(|mut file| file.read_exact(&mut header))
        .is_ok()
        && crate::sparc::Variant::for_elf_header(&header).is_some()
}

fn is_power_elf_file(path: &Path) -> bool {
    let mut header = [0; 20];
    File::open(path)
        .and_then(|mut file| file.read_exact(&mut header))
        .is_ok()
        && crate::power::Variant::for_elf_header(&header).is_some()
}

struct PendingFunction {
    declared_size: Option<u64>,
    confidence: CandidateConfidence,
    arm_mode: Option<ArmMode>,
    evidence: u32,
}

struct PendingName {
    name: String,
    detail: Option<String>,
    /// How an inferred name was found (kernelcache names: confidence and
    /// source). Stored in the detail slot of a name that has no detail.
    inferred_from: Option<String>,
    address: u64,
    kind: NameKind,
}

fn bounded_name(name: &str) -> Option<String> {
    if name.is_empty() {
        return None;
    }
    if name.len() <= MAX_NAME_BYTES {
        return Some(name.to_owned());
    }
    let mut end = MAX_NAME_BYTES;
    while !name.is_char_boundary(end) {
        end -= 1;
    }
    Some(name[..end].to_owned())
}

fn evidence_bits(evidence: &[CandidateEvidence]) -> (u32, Option<u64>) {
    let mut bits = 0;
    let mut declared = None;
    for item in evidence {
        match *item {
            CandidateEvidence::ImageEntry => bits |= evidence::IMAGE_ENTRY,
            CandidateEvidence::UnwindTable => bits |= evidence::UNWIND_TABLE,
            CandidateEvidence::R5900Frame { declared_size, .. } => {
                bits |= evidence::UNWIND_TABLE;
                declared = declared.or(Some(declared_size).filter(|&size| size != 0));
            }
            CandidateEvidence::ElfSymbol { declared_size, .. } => {
                bits |= evidence::SYMBOL;
                declared = declared.or(declared_size.filter(|&size| size != 0));
            }
            CandidateEvidence::ElfLifecycle { .. }
            | CandidateEvidence::ElfLifecycleTailJump { .. } => bits |= evidence::LIFECYCLE,
            CandidateEvidence::MachoFunctionStarts => bits |= evidence::FUNCTION_STARTS,
            CandidateEvidence::MachoSymbol { .. } => bits |= evidence::SYMBOL,
            CandidateEvidence::MachoObjcMetadata => bits |= evidence::OBJC_METADATA,
            CandidateEvidence::MachoSwiftMetadata => bits |= evidence::SWIFT_METADATA,
            CandidateEvidence::GoRuntimeFunction { declared_size, .. } => {
                bits |= evidence::GO_RUNTIME;
                declared = declared.or(Some(declared_size).filter(|&size| size != 0));
            }
            CandidateEvidence::PeExceptionDirectory {
                declared_size,
                fragment,
            } => {
                bits |= evidence::UNWIND_TABLE;
                if fragment {
                    bits |= evidence::FRAGMENT;
                }
                declared = declared.or(declared_size.filter(|&size| size != 0));
            }
            CandidateEvidence::PeExport { .. } | CandidateEvidence::XbeExport { .. } => {
                bits |= evidence::EXPORT;
            }
            CandidateEvidence::DirectCall { .. } => bits |= evidence::DIRECT_CALL,
            CandidateEvidence::ExecutableRangeStart => bits |= evidence::RANGE_START,
            CandidateEvidence::ProloguePattern => bits |= evidence::PROLOGUE_PATTERN,
            CandidateEvidence::PltResolverPattern { .. }
            | CandidateEvidence::ElfPltResolver { .. } => {
                bits |= evidence::PLT_PATTERN;
            }
            CandidateEvidence::DataPointer { .. } | CandidateEvidence::PpuDescriptor { .. } => {
                bits |= evidence::DATA_POINTER;
            }
            CandidateEvidence::PeControlFlowGuard { .. } => bits |= evidence::GUARD_TABLE,
            CandidateEvidence::PaddingAlignedStart => bits |= evidence::PADDING_START,
            CandidateEvidence::CodeReference { .. } => bits |= evidence::CODE_REFERENCE,
            CandidateEvidence::TailJump { .. } => bits |= evidence::TAIL_JUMP,
            CandidateEvidence::LiteralBranch { .. } => bits |= evidence::LITERAL_BRANCH,
            CandidateEvidence::MachoObjcTailStub { .. } => {
                bits |= evidence::TAIL_JUMP | evidence::IMPORT_THUNK;
            }
            CandidateEvidence::PeImportThunk { .. }
            | CandidateEvidence::MachoSymbolStub { .. }
            | CandidateEvidence::ElfPltStub { .. } => bits |= evidence::IMPORT_THUNK,
            CandidateEvidence::UserDefinition => bits |= evidence::USER_DEFINITION,
        }
    }
    (bits, declared)
}

/// Demangle a symbol name. Mach-O prefixes every C and C++ symbol with one
/// underscore, so `__ZN..` there is the Itanium name `_ZN..`.
fn demangled(name: &str, macho: bool) -> Option<String> {
    symbols::demangle(name)
        .or_else(|| {
            macho
                .then(|| name.strip_prefix('_'))
                .flatten()
                .and_then(symbols::demangle)
        })
        .map(|(text, _)| text)
}

/// File-backed executable ranges of an image, sorted and merged.
pub(crate) fn executable_ranges(image: &Image) -> Vec<(u64, u64)> {
    let mut ranges: Vec<(u64, u64)> = image
        .info
        .segments
        .iter()
        .filter(|segment| segment.executable)
        .map(|segment| {
            (
                segment.address,
                segment
                    .address
                    .saturating_add(segment.file_size.min(segment.memory_size)),
            )
        })
        .filter(|(start, end)| start < end)
        .collect();
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for range in ranges {
        match merged.last_mut() {
            Some(last) if last.1 >= range.0 => last.1 = last.1.max(range.1),
            _ => merged.push(range),
        }
    }
    merged
}

/// Address ranges of the sections marked as code, sorted. Empty when the
/// image has no section headers or is a view this parser does not open.
fn executable_sections(root: &Path, snapshot: &Path) -> Vec<(u64, u64)> {
    let Ok(Opened::Image(mut source, _)) = nav_format::open_analysis(root, snapshot) else {
        return Vec::new();
    };
    let Ok(Some(layout)) = nav_format::parse(&mut source) else {
        return Vec::new();
    };
    let mut ranges: Vec<(u64, u64)> = layout
        .sections
        .iter()
        .filter(|section| section.executable && section.file_size != 0)
        .filter_map(|section| {
            let start = section.address?;
            Some((start, start.checked_add(section.file_size)?))
        })
        .collect();
    ranges.sort_unstable();
    ranges
}

/// Address ranges of loaded data that can hold code pointers, sorted.
///
/// Loader metadata is left out, because it holds function addresses that
/// are not references from the program: ELF symbol, relocation, hash, and
/// dynamic sections, and the Mach-O `__LINKEDIT` segment. With section
/// headers the ranges are data sections. Without them they are the readable
/// non-executable segments.
pub(crate) fn pointer_data_ranges(root: &Path, snapshot: &Path, image: &Image) -> Vec<(u64, u64)> {
    const SHF_ALLOC: u64 = 2;
    const SHF_EXECINSTR: u64 = 4;
    // SHT_PROGBITS, SHT_INIT_ARRAY, SHT_FINI_ARRAY, SHT_PREINIT_ARRAY.
    const POINTER_SECTION_TYPES: [u32; 4] = [1, 14, 15, 16];
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    if let Ok(Opened::Image(mut source, _)) = nav_format::open_analysis(root, snapshot)
        && let Ok(Some(layout)) = nav_format::parse(&mut source)
    {
        match &layout.details {
            nav_format::Details::Elf(elf) if !elf.relocatable => {
                ranges.extend(elf.sections.iter().filter_map(|section| {
                    (section.flags & SHF_ALLOC != 0
                        && section.flags & SHF_EXECINSTR == 0
                        && POINTER_SECTION_TYPES.contains(&section.kind)
                        && section.size != 0)
                        .then(|| section.address.checked_add(section.size))
                        .flatten()
                        .map(|end| (section.address, end))
                }));
            }
            nav_format::Details::Elf(_) => {}
            nav_format::Details::Pe | nav_format::Details::Mach(_) => {
                ranges.extend(layout.sections.iter().filter_map(|section| {
                    let start = section.address?;
                    (section.loaded && !section.executable && section.file_size != 0)
                        .then(|| start.checked_add(section.file_size))
                        .flatten()
                        .map(|end| (start, end))
                }));
            }
        }
    }
    if ranges.is_empty() {
        ranges.extend(image.info.segments.iter().filter_map(|segment| {
            let size = segment.file_size.min(segment.memory_size);
            (!segment.executable
                && segment.readable
                && size != 0
                && segment.name.as_deref() != Some("__LINKEDIT"))
            .then(|| segment.address.checked_add(size))
            .flatten()
            .map(|end| (segment.address, end))
        }));
    }
    ranges.sort_unstable();
    ranges
}

/// A cached window of executable bytes for many nearby short reads.
pub(crate) struct CodeWindow<'a> {
    image: &'a Image,
    start: u64,
    bytes: Vec<u8>,
}

impl<'a> CodeWindow<'a> {
    pub const BYTES: usize = 64 * 1024;

    pub fn new(image: &'a Image) -> Self {
        Self {
            image,
            start: 0,
            bytes: Vec::new(),
        }
    }

    /// Up to `want` bytes at `address`. Shorter at the end of a mapping.
    /// Empty when the address is not file-backed executable memory.
    pub fn get(&mut self, address: u64, want: usize) -> &[u8] {
        let want = want.min(Self::BYTES);
        let inside = address >= self.start
            && address - self.start < self.bytes.len() as u64
            && (address - self.start) as usize + want <= self.bytes.len();
        if !inside {
            match self.image.read_code(address, Self::BYTES) {
                Ok(bytes) => {
                    self.start = address;
                    self.bytes = bytes;
                }
                Err(_) => {
                    self.bytes.clear();
                    return &[];
                }
            }
        }
        let at = (address - self.start) as usize;
        &self.bytes[at..(at + want).min(self.bytes.len())]
    }
}

const MAX_HELPER_SIGNATURE_BYTES: usize = 40;

/// The stack probe of the Microsoft x64 C runtime (`chkstk.asm`), which the
/// compiler calls in any function with a frame larger than one page. It is
/// linked statically, so a stripped PE holds it without a name. These are
/// the encodings of its first ten instructions:
///
/// | bytes                      | instruction              |
/// |----------------------------|--------------------------|
/// | 48 83 ec 10                | sub rsp, 0x10            |
/// | 4c 89 14 24                | mov [rsp], r10           |
/// | 4c 89 5c 24 08             | mov [rsp+8], r11         |
/// | 4d 33 db                   | xor r11, r11             |
/// | 4c 8d 54 24 18             | lea r10, [rsp+0x18]      |
/// | 4c 2b d0                   | sub r10, rax             |
/// | 4d 0f 42 d3                | cmovb r10, r11           |
/// | 65 4c 8b 1c 25 10 00 00 00 | mov r11, gs:[0x10]       |
/// | 4d 3b d3                   | cmp r10, r11             |
const MSVC_X64_CHKSTK: [u8; 40] = [
    0x48, 0x83, 0xec, 0x10, 0x4c, 0x89, 0x14, 0x24, 0x4c, 0x89, 0x5c, 0x24, 0x08, 0x4d, 0x33, 0xdb,
    0x4c, 0x8d, 0x54, 0x24, 0x18, 0x4c, 0x2b, 0xd0, 0x4d, 0x0f, 0x42, 0xd3, 0x65, 0x4c, 0x8b, 0x1c,
    0x25, 0x10, 0x00, 0x00, 0x00, 0x4d, 0x3b, 0xd3,
];

/// Leading byte sequences that name a compiler runtime helper, for the
/// image formats and instruction sets where the helper is linked
/// statically. A match is the whole sequence, so the name is inferred from
/// forty exact bytes, never from a shorter prefix.
fn helper_signatures(
    isa: Option<InstructionSet>,
    format: &str,
) -> &'static [(&'static [u8], &'static str)] {
    match (isa, format) {
        (Some(InstructionSet::X86), "pe") => &[(&MSVC_X64_CHKSTK, "__chkstk")],
        _ => &[],
    }
}

/// The import slot an x86 or AArch64 thunk at `bytes` jumps through.
fn thunk_slot(isa: InstructionSet, address: u64, bytes: &[u8]) -> Option<u64> {
    match isa {
        InstructionSet::X86 | InstructionSet::X86_32 => {
            let bits = if isa == InstructionSet::X86 { 64 } else { 32 };
            let mut decoder =
                iced_x86::Decoder::with_ip(bits, bytes, address, iced_x86::DecoderOptions::NONE);
            let mut instruction = decoder.decode();
            if matches!(
                instruction.mnemonic(),
                iced_x86::Mnemonic::Endbr64 | iced_x86::Mnemonic::Endbr32
            ) {
                instruction = decoder.decode();
            }
            if instruction.is_invalid()
                || instruction.flow_control() != iced_x86::FlowControl::IndirectBranch
                || instruction.op0_kind() != iced_x86::OpKind::Memory
            {
                return None;
            }
            if instruction.is_ip_rel_memory_operand() {
                Some(instruction.ip_rel_memory_address())
            } else if bits == 32
                && instruction.memory_base() == iced_x86::Register::None
                && instruction.memory_index() == iced_x86::Register::None
            {
                Some(instruction.memory_displacement64())
            } else {
                None
            }
        }
        InstructionSet::Aarch64 => {
            let word = |index: usize| {
                bytes
                    .get(index * 4..index * 4 + 4)
                    .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
            };
            // An optional `bti c`, then `adrp x16, page`, then
            // `ldr x17, [x16, #offset]`. `br x17` follows within two words.
            let mut at = 0;
            if word(0)? == 0xd503_245f {
                at = 1;
            }
            let adrp = word(at)?;
            let load = word(at + 1)?;
            let page = |adrp: u32| {
                let immediate = (((adrp >> 5) & 0x7ffff) << 2) | ((adrp >> 29) & 3);
                let base = (address + 4 * at as u64) & !0xfff;
                base.wrapping_add_signed(((i64::from(immediate) << 43) >> 43) << 12)
            };
            // Mach-O stubs. `__stubs`: `adrp x16, page`, `ldr x16, [x16,
            // #offset]`, `br x16`. arm64e `__auth_stubs`: `adrp x17, page`,
            // `add x17, x17, #offset`, `ldr x16, [x17]`, `braa x16, x17`
            // (BRAA is 0xd71f0800 | Rn << 5 | Rm).
            if adrp & 0x9f00_001f == 0x9000_0010
                && load & 0xffc0_03ff == 0xf940_0210
                && word(at + 2) == Some(0xd61f_0200)
            {
                return Some(page(adrp).wrapping_add(u64::from((load >> 10) & 0xfff) * 8));
            }
            if adrp & 0x9f00_001f == 0x9000_0011
                && load & 0xffc0_03ff == 0x9100_0231
                && word(at + 2) == Some(0xf940_0230)
                && word(at + 3) == Some(0xd71f_0a11)
            {
                return Some(page(adrp).wrapping_add(u64::from((load >> 10) & 0xfff)));
            }
            if adrp & 0x9f00_001f != 0x9000_0010 || load & 0xffc0_03ff != 0xf940_0211 {
                return None;
            }
            let branches = (at + 2..at + 4).any(|index| word(index) == Some(0xd61f_0220));
            if !branches {
                return None;
            }
            let immediate = (((adrp >> 5) & 0x7ffff) << 2) | ((adrp >> 29) & 3);
            let page = ((i64::from(immediate) << 43) >> 43) << 12;
            let base = (address + 4 * at as u64) & !0xfff;
            let offset = u64::from((load >> 10) & 0xfff) * 8;
            Some(base.wrapping_add_signed(page).wrapping_add(offset))
        }
        // A RISC-V PLT entry: `auipc t3, hi`, `ld t3, lo(t3)`,
        // `jalr t1, t3` (any link and base register accepted as long as the
        // three agree).
        InstructionSet::Riscv(crate::riscv::Xlen::Rv64) => {
            crate::riscv::plt_entry_slot(address, bytes)
        }
        InstructionSet::Arm32(_)
        | InstructionSet::MipsI
        | InstructionSet::R5900
        | InstructionSet::Cell(_)
        | InstructionSet::Riscv(_)
        | InstructionSet::Power(_)
        | InstructionSet::Sparc(_)
        | InstructionSet::Avr
        | InstructionSet::Xtensa => None,
        InstructionSet::Mips(_) => None,
    }
}

/// glibc's start routine; `_start` passes it `main` in the first argument
/// register (`csu/libc-start.c`, `sysdeps/x86_64/start.S`,
/// `sysdeps/aarch64/start.S`).
pub(crate) const LIBC_START_MAIN: &str = "__libc_start_main";
/// Entry-point bytes decoded when looking for the call to it.
pub(crate) const MAX_START_BYTES: usize = 128;

/// The first argument the entry code at `entry` hands to the call that
/// `is_start(target, slot)` accepts: x86-64 `mov edi, imm32`, `mov rdi,
/// imm` or `lea rdi, [rip + disp]` before `call [rip + slot]` or `call
/// rel32`; AArch64 `adrp x0, page` and `add x0, x0, #offset` before `bl`.
/// Any other write of the register, or a branch or return first, gives
/// nothing.
pub(crate) fn libc_start_main_argument(
    isa: InstructionSet,
    entry: u64,
    bytes: &[u8],
    is_start: impl Fn(Option<u64>, Option<u64>) -> bool,
) -> Option<u64> {
    match isa {
        InstructionSet::X86 => {
            use iced_x86::{Code, FlowControl, OpKind, Register};
            let mut decoder =
                iced_x86::Decoder::with_ip(64, bytes, entry, iced_x86::DecoderOptions::NONE);
            let mut rdi = None;
            while decoder.can_decode() {
                let instruction = decoder.decode();
                if instruction.is_invalid() {
                    return None;
                }
                match instruction.flow_control() {
                    FlowControl::Call | FlowControl::IndirectCall => {
                        let (target, slot) = if instruction.op0_kind() == OpKind::Memory {
                            (
                                None,
                                instruction
                                    .is_ip_rel_memory_operand()
                                    .then(|| instruction.ip_rel_memory_address()),
                            )
                        } else if instruction.flow_control() == FlowControl::Call {
                            (Some(instruction.near_branch_target()), None)
                        } else {
                            (None, None)
                        };
                        return is_start(target, slot).then_some(rdi).flatten();
                    }
                    FlowControl::Next => {}
                    _ => return None,
                }
                let writes_rdi = instruction.op_count() > 0
                    && instruction.op0_kind() == OpKind::Register
                    && matches!(instruction.op0_register().full_register(), Register::RDI);
                if !writes_rdi {
                    continue;
                }
                rdi = match instruction.code() {
                    Code::Mov_r32_imm32 => Some(u64::from(instruction.immediate32())),
                    Code::Mov_rm64_imm32 => Some(instruction.immediate32to64() as u64),
                    Code::Mov_r64_imm64 => Some(instruction.immediate64()),
                    Code::Lea_r64_m if instruction.is_ip_rel_memory_operand() => {
                        Some(instruction.ip_rel_memory_address())
                    }
                    _ => None,
                };
            }
            None
        }
        InstructionSet::Aarch64 => {
            let mut x0 = None;
            for (index, chunk) in bytes.chunks_exact(4).enumerate() {
                let word = u32::from_le_bytes(chunk.try_into().ok()?);
                let here = entry + 4 * index as u64;
                if word & 0xfc00_0000 == 0x9400_0000 {
                    // BL imm26.
                    let offset = ((i64::from(word & 0x03ff_ffff) << 38) >> 38) << 2;
                    return is_start(Some(here.wrapping_add_signed(offset)), None)
                        .then_some(x0)
                        .flatten();
                }
                // B, BR, BLR, RET and the conditional branches end the search.
                if word & 0xfc00_0000 == 0x1400_0000
                    || word & 0xff00_0010 == 0x5400_0000
                    || word & 0xfe1f_fc1f == 0xd61f_0000
                {
                    return None;
                }
                if word & 0x1f != 0 {
                    continue; // another destination register than x0
                }
                x0 = if word & 0x9f00_0000 == 0x9000_0000 {
                    // ADRP x0, page.
                    let immediate = (((word >> 5) & 0x7ffff) << 2) | ((word >> 29) & 3);
                    let page = ((i64::from(immediate) << 43) >> 43) << 12;
                    Some((here & !0xfff).wrapping_add_signed(page))
                } else if word & 0xffc0_03ff == 0x9100_0000 {
                    // ADD x0, x0, #imm12 (no shift).
                    x0.map(|base: u64| base.wrapping_add(u64::from((word >> 10) & 0xfff)))
                } else {
                    // Any other instruction whose Rd field is x0 (a GOT load
                    // of `main` among them) is taken to write it: nothing is
                    // inferred, which is the conservative reading.
                    None
                };
            }
            None
        }
        _ => None,
    }
}

/// Build the index for a verified image and publish it. Building again
/// overwrites the file with identical bytes.
pub fn build(
    root: &Path,
    binary_id: &str,
    snapshot: &Path,
    image: &Image,
) -> Result<FunctionIndex> {
    let (discovery, user_definitions) = discover_with_definitions(root, binary_id, image)?;
    let index = build_index(
        root,
        binary_id,
        snapshot,
        image,
        discovery,
        user_definitions,
    )?;
    publish(root, binary_id, index)
}

/// Discovery with the binary's current function definitions as seeds, and
/// their digest.
fn discover_with_definitions(
    root: &Path,
    binary_id: &str,
    image: &Image,
) -> Result<(Discovery, Option<String>)> {
    let definitions = crate::function_definitions::load(root, binary_id)?;
    if definitions.starts.is_empty() {
        return Ok((discover(image, discovery_limits(image)), None));
    }
    Ok((
        crate::discovery::discover_with_user_starts(
            image,
            discovery_limits(image),
            definitions.starts.clone(),
        ),
        definitions.digest.clone(),
    ))
}

/// Whether an index was built with the binary's current function
/// definitions.
pub fn definitions_current(
    root: &Path,
    binary_id: &str,
    header: &FunctionIndexHeader,
) -> Result<bool> {
    Ok(crate::function_definitions::load(root, binary_id)?.digest == header.user_definitions)
}

fn publish(root: &Path, binary_id: &str, index: FunctionIndex) -> Result<FunctionIndex> {
    let idx_root = crate::overlay::effective_index_root(root, binary_id)?;
    if idx_root != root {
        crate::store::trust::prepare_scratch_root(&idx_root)?;
    }
    let path = index_path(&idx_root, binary_id, true)?;
    nav_file::publish_loaded(&path, &index.loaded)?;
    crate::store::trust::attest_named(TRUST_KIND, &path);
    Ok(index)
}

#[cfg(test)]
pub(crate) fn build_from_discovery(
    root: &Path,
    binary_id: &str,
    snapshot: &Path,
    image: &Image,
    discovery: Discovery,
) -> Result<FunctionIndex> {
    let index = build_index(root, binary_id, snapshot, image, discovery, None)?;
    publish(root, binary_id, index)
}

pub(crate) fn build_transient(
    root: &Path,
    binary_id: &str,
    snapshot: &Path,
    image: &Image,
) -> Result<FunctionIndex> {
    let (discovery, user_definitions) = discover_with_definitions(root, binary_id, image)?;
    build_index(
        root,
        binary_id,
        snapshot,
        image,
        discovery,
        user_definitions,
    )
}

fn build_index(
    root: &Path,
    binary_id: &str,
    snapshot: &Path,
    image: &Image,
    discovery: Discovery,
    user_definitions: Option<String>,
) -> Result<FunctionIndex> {
    let isa = InstructionSet::for_image(image);
    let arm = matches!(isa, Some(InstructionSet::Arm32(_)));
    let macho = image.info.format == "macho";
    let mut warnings: Vec<String> = Vec::new();
    let mut functions: BTreeMap<u64, PendingFunction> = BTreeMap::new();
    let mut names: Vec<PendingName> = Vec::new();
    let candidates_truncated = discovery.candidates.len() >= discovery.limits.max_candidates;
    let unexplored_bytes = discovery
        .unexplored_ranges
        .iter()
        .map(|range| range.end.saturating_sub(range.start))
        .sum();

    for candidate in &discovery.candidates {
        let (bits, declared) = evidence_bits(&candidate.evidence);
        functions.insert(
            candidate.address,
            PendingFunction {
                declared_size: declared,
                confidence: candidate.confidence,
                arm_mode: candidate.arm_mode,
                evidence: bits,
            },
        );
        if let Some(name) = candidate.name.as_deref().and_then(bounded_name) {
            names.push(PendingName {
                detail: demangled(&name, macho),
                inferred_from: None,
                name,
                address: candidate.address,
                kind: NameKind::Function,
            });
        }
    }

    // Aliases, data names, and import slots from ELF and Mach-O symbol tables.
    let mut symbol_tables = "not_applicable";
    let mut not_read: Vec<String> = Vec::new();
    let mut import_slots: BTreeMap<u64, usize> = BTreeMap::new();
    if image.info.format == crate::xbe::FORMAT
        && let Ok(Some(exports)) = image.xbe_exports()
    {
        symbol_tables = match exports.status {
            crate::xbe::XbeExportStatus::Complete => "read",
            crate::xbe::XbeExportStatus::Absent => "not_applicable",
            _ => "partial",
        };
        for row in exports.entries {
            if !functions.contains_key(&row.address) {
                continue;
            }
            for name in row.names {
                let detail = demangled(&name.name, false);
                names.push(PendingName {
                    name: name.name,
                    detail,
                    inferred_from: None,
                    address: row.address,
                    kind: NameKind::Function,
                });
            }
        }
    }
    match symbols::collect(root, snapshot, MAX_SYMBOL_ROWS, MAX_NAME_TEXT_BYTES) {
        Ok(Some(collected)) => {
            symbol_tables = if collected.total > collected.rows.len() {
                warnings.push(format!(
                    "{} of {} symbol rows were kept: the index bounds its rows and name text",
                    collected.rows.len(),
                    collected.total
                ));
                "truncated"
            } else if collected.partial {
                "partial"
            } else {
                "read"
            };
            warnings.extend(collected.warnings.iter().take(4).cloned());
            let linked = collected.address_kind == "virtual_address";
            let elf = image.info.format == "elf";
            // A cache-aware dyld view names its stub slots as import rows.
            let slots_named = collected
                .rows
                .iter()
                .any(|row| row.role == SymbolRole::Import && !row.slots.is_empty());
            for row in collected.rows {
                if matches!(row.kind, "section" | "file") || row.role == SymbolRole::Debug {
                    continue;
                }
                let Some(name) = bounded_name(&row.name) else {
                    continue;
                };
                if row.role == SymbolRole::Import {
                    for slot in &row.slots {
                        import_slots.entry(slot.address).or_insert(names.len());
                        names.push(PendingName {
                            name: name.clone(),
                            detail: row.library.clone(),
                            inferred_from: None,
                            address: slot.address,
                            kind: NameKind::Import,
                        });
                    }
                    continue;
                }
                let (Some(mut address), true) = (row.address, linked) else {
                    continue;
                };
                let function_symbol = elf && matches!(row.kind, "function" | "gnu_ifunc");
                // ELFv1: a function symbol names its descriptor; the name
                // belongs to the code the descriptor's first doubleword
                // gives.
                if function_symbol && let Some(code) = image.power_descriptor_code(address) {
                    address = code;
                }
                let mut mode = None;
                if arm && function_symbol {
                    // Bit 0 of an ARM function symbol selects Thumb.
                    mode = Some(if address & 1 == 1 {
                        ArmMode::Thumb
                    } else {
                        ArmMode::Arm
                    });
                    address &= !1;
                }
                if function_symbol
                    && address != 0
                    && !functions.contains_key(&address)
                    && image.is_executable_address(address)
                {
                    functions.insert(
                        address,
                        PendingFunction {
                            declared_size: row.size.filter(|&size| size != 0),
                            confidence: CandidateConfidence::SymbolTable,
                            arm_mode: mode,
                            evidence: evidence::SYMBOL,
                        },
                    );
                }
                let kind = if functions.contains_key(&address) {
                    NameKind::Function
                } else {
                    NameKind::Data
                };
                names.push(PendingName {
                    detail: row.demangled.or_else(|| demangled(&name, macho)),
                    inferred_from: None,
                    name,
                    address,
                    kind,
                });
            }
            // Bind opcodes and chained fixups are read below when they decode;
            // a cache-aware dyld view names its stub slots as import rows.
            if image.info.format == "macho"
                && !slots_named
                && !image
                    .macho_fixups()
                    .is_some_and(|fixups| fixups.source.is_some() && fixups.is_exhaustive())
            {
                not_read.push(
                    "Mach-O import slots (bind opcodes, chained fixups, indirect symbols): \
                     calls to imported functions are not named"
                        .to_owned(),
                );
            }
        }
        Ok(None) => {}
        Err(error) => {
            symbol_tables = "partial";
            warnings.push(format!("symbol tables were not read: {error:#}"));
        }
    }

    if image.info.format == "pe" {
        match image.pe_discovery_exports(MAX_EXPORTS) {
            Ok((base, page)) => {
                if page.next_offset.is_some() {
                    warnings.push(format!("only the first {MAX_EXPORTS} PE exports were read"));
                }
                for export in page.records {
                    let Some(address) = base.checked_add(u64::from(export.target_rva)) else {
                        continue;
                    };
                    let name = match export
                        .name
                        .as_ref()
                        .and_then(|name| bounded_name(&name.text))
                    {
                        Some(name) => name,
                        None => continue,
                    };
                    functions.entry(address).or_insert(PendingFunction {
                        declared_size: None,
                        confidence: CandidateConfidence::SymbolTable,
                        arm_mode: None,
                        evidence: evidence::EXPORT,
                    });
                    names.push(PendingName {
                        detail: symbols::demangle(&name).map(|(text, _)| text),
                        inferred_from: None,
                        name,
                        address,
                        kind: NameKind::Function,
                    });
                }
            }
            Err(error) => warnings.push(format!("PE exports were not read: {error:#}")),
        }
        // `pe_import_index` reads PE32+ images only; the 4-byte import
        // address table of a PE32 i386 image is read here (profile v13), so
        // its imports are named as an x64 image's are.
        let pe32_imports = (image.info.architecture == "i386").then(|| {
            image
                .read_pe32_import_index()
                .map_err(|error| format!("{error:#}"))
        });
        let imports = match &pe32_imports {
            Some(read) => read.as_ref().map(Option::as_ref).map_err(String::as_str),
            None => image.pe_import_index(),
        };
        match imports {
            Ok(Some(imports)) => {
                for (slot, target) in imports {
                    let name = match (&target.name, target.ordinal) {
                        (Some(name), _) => bounded_name(&name.text),
                        (None, Some(ordinal)) => Some(format!("ordinal#{ordinal}")),
                        (None, None) => None,
                    };
                    let Some(name) = name else { continue };
                    import_slots.entry(*slot).or_insert(names.len());
                    names.push(PendingName {
                        name,
                        detail: bounded_name(&target.library.text),
                        inferred_from: None,
                        address: *slot,
                        kind: NameKind::Import,
                    });
                }
            }
            Ok(None) => {}
            Err(error) => warnings.push(format!("PE imports were not read: {error}")),
        }
        not_read.push("PE delay-load import slots, COFF symbol table, PDB".to_owned());
    }

    // Mach-O loader fixups (`macho_fixups`, decoded from the image's bytes):
    // a slot a bind writes is an import slot the import table names, and a
    // rebase whose target lies in an instruction section is an observed
    // code pointer, whose target is taken for a function start (inferred).
    if macho && let Some(fixups) = image.macho_fixups() {
        if !fixups.is_exhaustive() {
            warnings.push(format!(
                "Mach-O loader fixups are {:?}: {}",
                fixups.status,
                fixups.warnings.first().map_or("", String::as_str)
            ));
        }
        for (slot, name, library) in crate::macho_fixups::bound_slots(&fixups, MAX_SYMBOL_ROWS) {
            if import_slots.contains_key(&slot) {
                continue;
            }
            let Some(name) = bounded_name(name) else {
                continue;
            };
            import_slots.insert(slot, names.len());
            names.push(PendingName {
                name,
                detail: library.map(str::to_owned),
                inferred_from: None,
                address: slot,
                kind: NameKind::Import,
            });
        }
        // LC_FUNCTION_STARTS lists every function the linker emitted, so
        // with it a code pointer to another address is not a function
        // start: arm64e signs computed-goto labels too (BootabilityBrain's
        // _lzvnDecode dispatches through such a table with `braa`). Without
        // it the pointer's target is taken for a function start.
        let linker_starts = functions
            .values()
            .any(|function| function.evidence & evidence::FUNCTION_STARTS != 0);
        let (pointers, _) =
            crate::macho_fixups::code_pointers(image, DISCOVERY_LIMITS.max_candidates);
        for pointer in pointers {
            if let Some(function) = functions.get_mut(&pointer.target) {
                function.evidence |= evidence::FIXUP_POINTER;
            } else if !linker_starts {
                functions.insert(
                    pointer.target,
                    PendingFunction {
                        declared_size: None,
                        confidence: CandidateConfidence::Inferred,
                        arm_mode: None,
                        evidence: evidence::FIXUP_POINTER,
                    },
                );
            }
        }
    }

    // Objective-C metadata names method IMPs (`-[Class sel]`) and
    // `objc_msgSend$sel` stubs, Swift metadata type metadata accessors and
    // the entry point, where no symbol names them (objc-swift track). The
    // name is observed; the start is the runtime's contract.
    if macho && let Ok(Some(md)) = crate::macho_meta_query::read_image(image) {
        let named: std::collections::HashSet<u64> = names
            .iter()
            .filter(|name| name.kind == NameKind::Function)
            .map(|name| name.address)
            .collect();
        for (address, name, by) in md.named_functions() {
            if named.contains(&address) || !image.is_executable_address(address) {
                continue;
            }
            let function = functions.entry(address).or_insert(PendingFunction {
                declared_size: None,
                confidence: CandidateConfidence::RuntimeTable,
                arm_mode: None,
                evidence: 0,
            });
            function.evidence |= match by {
                crate::macho_meta_query::NamedBy::Objc => evidence::OBJC_METADATA,
                crate::macho_meta_query::NamedBy::Swift => evidence::SWIFT_METADATA,
            };
            names.push(PendingName {
                name,
                detail: None,
                inferred_from: None,
                address,
                kind: NameKind::Function,
            });
        }
    }

    // Names inferred from the code of functions no table names: a function
    // whose body is one jump through a named import slot, and a compiler
    // runtime helper recognized by its exact leading bytes.
    let helpers = helper_signatures(isa, &image.info.format);
    if let Some(isa) = isa
        && (!import_slots.is_empty() || !helpers.is_empty())
    {
        let named: std::collections::HashSet<u64> = names
            .iter()
            .filter(|name| name.kind == NameKind::Function)
            .map(|name| name.address)
            .collect();
        let mut window = CodeWindow::new(image);
        let mut thunks = Vec::new();
        let mut recognized = Vec::new();
        for (&address, function) in functions.iter_mut() {
            if named.contains(&address) {
                continue;
            }
            let bytes = window.get(address, MAX_HELPER_SIGNATURE_BYTES);
            if let Some(slot) = thunk_slot(isa, address, bytes)
                && let Some(&import) = import_slots.get(&slot)
            {
                function.evidence |= evidence::IMPORT_THUNK;
                thunks.push((address, import));
            } else if let Some((_, name)) = helpers
                .iter()
                .find(|(signature, _)| bytes.starts_with(signature))
            {
                function.evidence |= evidence::HELPER_SIGNATURE;
                recognized.push((address, *name));
            }
        }
        for (address, import) in thunks {
            names.push(PendingName {
                name: names[import].name.clone(),
                detail: names[import].detail.clone(),
                inferred_from: None,
                address,
                kind: NameKind::ImportThunk,
            });
        }
        for (address, name) in recognized {
            names.push(PendingName {
                name: name.to_owned(),
                detail: None,
                inferred_from: None,
                address,
                kind: NameKind::Function,
            });
        }
    }

    // `main` of a dynamically linked ELF executable without a symbol for it:
    // the entry point hands it to `__libc_start_main` as the first argument.
    if image.info.format == "elf"
        && let (Some(isa), Some(entry)) = (isa, image.info.entry)
        && !names
            .iter()
            .any(|name| name.kind == NameKind::Function && name.name == "main")
    {
        let starts_libc = |target: Option<u64>, slot: Option<u64>| {
            let is_libc = |index: usize| names[index].name == LIBC_START_MAIN;
            slot.and_then(|slot| import_slots.get(&slot).copied())
                .is_some_and(is_libc)
                || target.is_some_and(|target| {
                    names.iter().any(|name| {
                        name.address == target
                            && name.name == LIBC_START_MAIN
                            && matches!(name.kind, NameKind::ImportThunk | NameKind::Function)
                    })
                })
        };
        let mut window = CodeWindow::new(image);
        let bytes = window.get(entry, MAX_START_BYTES).to_vec();
        if let Some(main) = libc_start_main_argument(isa, entry, &bytes, starts_libc)
            && image.is_executable_address(main)
        {
            functions.entry(main).or_insert(PendingFunction {
                declared_size: None,
                confidence: CandidateConfidence::Inferred,
                arm_mode: None,
                evidence: 0,
            });
            names.push(PendingName {
                name: "main".to_owned(),
                detail: None,
                inferred_from: Some(
                    "inferred; first argument of the entry point's call to __libc_start_main"
                        .to_owned(),
                ),
                address: main,
                kind: NameKind::Function,
            });
        }
    }

    // Kernelcache names (kernel_symbols): sysent, Mach traps, MIG, IOKit
    // classes and vtables, kmod_info. Each name records its confidence and
    // source apart from the detail, which name queries match as demangled
    // text; inferred names never replace a symbol.
    if let Some(backing) = image.kernelcache_backing()
        && crate::kernelcache::is_kernel_image(backing)
    {
        let ranges: Vec<(u64, u64)> = image
            .info
            .segments
            .iter()
            .filter(|s| s.memory_size != 0)
            .map(|s| (s.address, s.address.saturating_add(s.memory_size)))
            .collect();
        if !ranges.is_empty() {
            match crate::kernel_symbols::index_names(root, backing, &ranges) {
                Ok(kernel_names) => {
                    let named: std::collections::HashSet<u64> =
                        names.iter().map(|name| name.address).collect();
                    for (address, name, detail, function) in kernel_names {
                        if named.contains(&address) {
                            continue;
                        }
                        let Some(name) = bounded_name(&name) else {
                            continue;
                        };
                        if function && image.is_executable_address(address) {
                            functions.entry(address).or_insert(PendingFunction {
                                declared_size: None,
                                confidence: CandidateConfidence::Inferred,
                                arm_mode: None,
                                evidence: evidence::DATA_POINTER,
                            });
                        }
                        names.push(PendingName {
                            name,
                            detail: None,
                            inferred_from: Some(detail),
                            address,
                            kind: if function {
                                NameKind::Function
                            } else {
                                NameKind::Data
                            },
                        });
                    }
                }
                Err(error) => warnings.push(format!("kernelcache names were not read: {error:#}")),
            }
        }
    }

    // Extents: a declared size, else the next start within the same
    // executable section, else within the same executable mapping. An
    // executable segment often also maps strings and constants, so the
    // section, when the image has section headers, is the tighter bound.
    let ranges = executable_ranges(image);
    let extent_coverage_unsupported = image.extent_coverage_backing_issue().map(str::to_owned);
    let sections = executable_sections(root, snapshot);
    let range_end = |address: u64| {
        sections
            .iter()
            .chain(ranges.iter())
            .find(|(start, end)| address >= *start && address < *end)
            .map(|(_, end)| *end)
    };
    let starts: Vec<u64> = functions.keys().copied().collect();
    let ordinals: HashMap<u64, u32> = starts
        .iter()
        .enumerate()
        .map(|(ordinal, address)| (*address, ordinal as u32))
        .collect();

    // An ELF PLT stub is named `<symbol>@plt` while the import slot it jumps
    // through carries the bare `<symbol>` (PR #35). The stub is that slot's
    // import thunk, as a PE thunk that jumps through an import address table
    // entry is, and as the thunk names above make an unnamed AArch64 or
    // RISC-V stub, so the bare name is registered at the stub too. Name
    // queries (`find_function`, `callers`, `xrefs`) and the `->name`
    // constraint of `search_instructions` then resolve `memcpy` to the slot
    // and the stub instead of the slot alone. The suffixed name stays, and
    // stays the stub's primary name (a function name ranks before a thunk
    // name). The thunk name has no detail: the detail of a thunk name is the
    // import's library, which an ELF import does not name. An image with
    // such names is indexed under profile v15.
    let plt_aliases: Vec<PendingName> = if image.info.format == "elf" {
        names
            .iter()
            .filter_map(|name| {
                let thunk = functions
                    .get(&name.address)
                    .is_some_and(|function| function.evidence & evidence::IMPORT_THUNK != 0);
                Some(PendingName {
                    name: plt_stub_symbol(&name.name, name.kind, thunk)?.to_owned(),
                    detail: None,
                    inferred_from: None,
                    address: name.address,
                    kind: NameKind::ImportThunk,
                })
            })
            .collect()
    } else {
        Vec::new()
    };
    let plt_aliased = !plt_aliases.is_empty();
    names.extend(plt_aliases);

    names.sort_by(|a, b| {
        (a.name.as_str(), a.address, a.kind as u8).cmp(&(b.name.as_str(), b.address, b.kind as u8))
    });
    names.dedup_by(|a, b| a.name == b.name && a.address == b.address && a.kind == b.kind);
    ensure!(
        names.len() < NONE as usize && starts.len() < NONE as usize,
        "function index exceeds its record bound"
    );

    // The primary name of a function: prefer an exact function name over a
    // thunk name, then the shortest, then name order.
    let mut primary: HashMap<u64, usize> = HashMap::new();
    for (ordinal, name) in names.iter().enumerate() {
        if !matches!(name.kind, NameKind::Function | NameKind::ImportThunk) {
            continue;
        }
        let rank = |index: usize| (names[index].kind as u8, names[index].name.len(), index);
        primary
            .entry(name.address)
            .and_modify(|best| {
                if rank(ordinal) < rank(*best) {
                    *best = ordinal;
                }
            })
            .or_insert(ordinal);
    }
    if image.info.format == "elf" && image.info.architecture == "aarch64" {
        let symbols = OnceCell::new();
        primary.retain(|&address, ordinal| {
            if !aarch64_elf_mapping_name(&names[*ordinal].name) {
                return true;
            }
            let name = symbols
                .get_or_init(|| image.function_symbols(MAX_SYMBOL_ROWS).ok())
                .as_ref()
                .and_then(|symbols| declared_elf_name(symbols, address));
            let Some(name) = name else {
                return false;
            };
            let first = names.partition_point(|alias| alias.name.as_str() < name);
            let replacement = names[first..]
                .iter()
                .take_while(|alias| alias.name == name)
                .position(|alias| alias.address == address && alias.kind == NameKind::Function);
            if let Some(replacement) = replacement {
                *ordinal = first + replacement;
            }
            replacement.is_some()
        });
    }

    let mut function_bytes = Vec::with_capacity(starts.len() * FUNCTION_BYTES);
    let mut named_functions = 0;
    let mut coverage = ExtentCoverageBuilder::default();
    for (ordinal, (&address, function)) in functions.iter().enumerate() {
        let next = starts.get(ordinal + 1).copied();
        let mapping_end = range_end(address);
        let (end, extent) = match function.declared_size {
            Some(size) => (address.saturating_add(size), 1_u32),
            None => match (next, mapping_end) {
                (Some(next), Some(limit)) => (next.min(limit), 2),
                (Some(next), None) => (next, 2),
                (None, Some(limit)) => (limit, 2),
                (None, None) => (address, 0),
            },
        };
        let mode = match function.arm_mode {
            None => 0_u32,
            Some(ArmMode::Arm) => 1,
            Some(ArmMode::Thumb) => 2,
        };
        let confidence = function.confidence as u32;
        let flags = (confidence & 7) | (extent << 3) | (mode << 5) | (function.evidence << 8);
        let name = primary.get(&address).map_or(NONE, |&index| index as u32);
        named_functions += usize::from(name != NONE);
        coverage.add(&ranges, address, end, extent == 1);
        function_bytes.extend_from_slice(&address.to_le_bytes());
        function_bytes.extend_from_slice(&end.to_le_bytes());
        function_bytes.extend_from_slice(&name.to_le_bytes());
        function_bytes.extend_from_slice(&flags.to_le_bytes());
    }

    let mut blob: Vec<u8> = Vec::new();
    let mut name_bytes = Vec::with_capacity(names.len() * NAME_BYTES);
    let mut import_count = 0;
    for name in &names {
        let mut put = |text: Option<&str>| -> Result<(u32, u32)> {
            let Some(text) = text.filter(|text| !text.is_empty()) else {
                return Ok((0, 0));
            };
            let offset = u32::try_from(blob.len()).context("name blob exceeds 4 GiB")?;
            blob.extend_from_slice(text.as_bytes());
            Ok((offset, text.len() as u32))
        };
        let (name_offset, name_length) = put(Some(&name.name))?;
        // The detail slot holds either demangled text or library, or, for a
        // name with neither, how the name was inferred (flagged).
        let (slot, inferred) = match (&name.detail, &name.inferred_from) {
            (None, Some(source)) => (Some(source.as_str()), true),
            (detail, _) => (detail.as_deref(), false),
        };
        let slot = slot.filter(|text| text.len() <= MAX_NAME_BYTES && *text != name.name);
        let inferred = inferred && slot.is_some();
        let (detail_offset, detail_length) = put(slot)?;
        let function = match name.kind {
            NameKind::Function | NameKind::ImportThunk => {
                ordinals.get(&name.address).copied().unwrap_or(NONE)
            }
            NameKind::Import | NameKind::Data => NONE,
        };
        import_count += usize::from(name.kind == NameKind::Import);
        name_bytes.extend_from_slice(&name_offset.to_le_bytes());
        name_bytes.extend_from_slice(&name_length.to_le_bytes());
        name_bytes.extend_from_slice(&detail_offset.to_le_bytes());
        name_bytes.extend_from_slice(&detail_length.to_le_bytes());
        name_bytes.extend_from_slice(&name.address.to_le_bytes());
        name_bytes.extend_from_slice(&[name.kind as u8, u8::from(inferred), 0, 0]);
        name_bytes.extend_from_slice(&function.to_le_bytes());
    }

    warnings.extend(discovery.warnings.iter().take(8).cloned());
    warnings.truncate(MAX_WARNINGS);
    let status = if discovery.status == DiscoveryStatus::Unsupported {
        IndexStatus::Unsupported
    } else if discovery.status == DiscoveryStatus::Complete
        && !candidates_truncated
        && matches!(symbol_tables, "read" | "not_applicable")
    {
        IndexStatus::Complete
    } else {
        IndexStatus::Partial
    };
    let header = FunctionIndexHeader {
        schema_version: FUNCTION_INDEX_SCHEMA_VERSION,
        profile: if plt_aliased {
            plt_alias_profile(&image.info.architecture)
        } else if image.info.format == "elf" && image.info.architecture == "aarch64" {
            AARCH64_ELF_FUNCTION_INDEX_PROFILE
        } else if image.info.format == "elf" && image.info.architecture == "arm" {
            ARM32_ELF_FUNCTION_INDEX_PROFILE
        } else if is_pe_i386(&image.info.format, &image.info.architecture) {
            PE_I386_FUNCTION_INDEX_PROFILE
        } else if image.pe_x64_large_exception_directory() {
            LARGE_PE_X64_FUNCTION_INDEX_PROFILE
        } else if image.info.format == "elf"
            && crate::cell_decode::CellIsa::for_architecture(&image.info.architecture).is_some()
        {
            CELL_FUNCTION_INDEX_PROFILE
        } else if image
            .r5900_elf_flags()
            .is_some_and(|flags| flags & crate::mips::R5900_ABI2 != 0)
        {
            R5900_ABI2_FUNCTION_INDEX_PROFILE
        } else if image.info.format == "elf"
            && image.info.architecture == "x86_64"
            && crate::discovery::is_orbis_elf_file(snapshot)
        {
            ORBIS_FUNCTION_INDEX_PROFILE
        } else if is_arm64_macho(&image.info.format, &image.info.architecture)
            && image.fileset_header_range().is_none()
        {
            MACHO_SELECTOR_TAIL_FUNCTION_INDEX_PROFILE
        } else {
            profile_for_format(&image.info.format)
        }
        .to_owned(),
        binary_id: binary_id.to_owned(),
        format: image.info.format.clone(),
        architecture: image.info.architecture.clone(),
        status,
        function_count: starts.len(),
        named_function_count: named_functions,
        name_count: names.len(),
        import_count,
        discovery_status: discovery.status,
        discovery_limits: discovery.limits,
        candidates_truncated,
        decoded_instructions: discovery.decoded_instructions,
        unexplored_bytes,
        user_definitions,
        discovery_scope: discovery.scope,
        extent_coverage: extent_coverage_unsupported
            .is_none()
            .then(|| coverage.finish(&ranges)),
        extent_coverage_unsupported,
        symbol_tables: symbol_tables.to_owned(),
        warnings,
        not_read,
    };
    let header_bytes = serde_json::to_vec(&header)?;
    let loaded = nav_file::pack(
        MAGIC,
        &[&header_bytes, &function_bytes, &name_bytes, &blob],
        MAX_INDEX_BYTES,
    )?;
    open(loaded, binary_id, || {
        image.function_symbols(MAX_SYMBOL_ROWS).ok()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        native_view::ImageSource,
        store::open_snapshot,
        strings::{fixtures, import_fixture},
    };

    fn built(name: &str, bytes: &[u8]) -> (fixtures::Scratch, String, FunctionIndex) {
        let scratch = fixtures::Scratch::new(name);
        let root = scratch.0.clone();
        let binary_id = import_fixture(&root, bytes);
        let snapshot = open_snapshot(&root, &binary_id).unwrap();
        let image = ImageSource::resolve_in_store(&root, &snapshot)
            .unwrap()
            .open()
            .unwrap();
        let index = build(&root, &binary_id, &snapshot, &image).unwrap();
        (scratch, binary_id, index)
    }

    #[cfg(windows)]
    #[test]
    fn public_local_index_is_a_cache_miss() {
        let root = crate::store::trust::tests::scratch("public-function-index");
        std::fs::create_dir(&root).unwrap();
        crate::store::trust::prepare_store_root(&root).unwrap();
        let binary_id = import_fixture(&root, &fixtures::elf64());
        let snapshot = open_snapshot(&root, &binary_id).unwrap();
        let image = ImageSource::resolve_in_store(&root, &snapshot)
            .unwrap()
            .open()
            .unwrap();
        build(&root, &binary_id, &snapshot, &image).unwrap();
        let path = index_path(&root, &binary_id, false).unwrap();
        let grant = std::process::Command::new("icacls")
            .arg(&path)
            .arg("/grant")
            .arg("*S-1-1-0:(M)")
            .output()
            .unwrap();
        assert!(
            grant.status.success(),
            "{}",
            String::from_utf8_lossy(&grant.stderr)
        );
        assert!(matches!(load(&root, &binary_id).unwrap(), Stored::Absent));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn extent_coverage_counts_overlaps_once_and_clips_to_backed_mappings() {
        let ranges = [(10, 20), (30, 50)];
        let mut coverage = ExtentCoverageBuilder::default();
        for (start, end, declared) in [
            (0, 12, true),
            (11, 18, false),
            (13, 37, false),
            (15, 34, true),
            (37, 37, true),
            (38, 47, true),
            (41, 58, false),
            (60, 70, false),
        ] {
            coverage.add(&ranges, start, end, declared);
        }
        assert_eq!(
            coverage.finish(&ranges),
            FunctionExtentCoverage {
                file_backed_executable_bytes: 30,
                attributed_bytes: 29,
                declared_extent_bytes: 20,
            }
        );
    }

    /// Security review M4: `count * record size` was unchecked, so a count
    /// of the real one plus 2^61 (functions) or 2^59 (names) wrapped to the
    /// table's size, passed, and left accessors indexing past the tables.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn a_table_count_that_wraps_to_the_table_size_is_refused() {
        let (_scratch, binary_id, index) = built("fnidx-wrapping-count", &fixtures::elf64());
        let crafted = |change: &dyn Fn(&mut FunctionIndexHeader)| {
            let mut header = index.header.clone();
            change(&mut header);
            let header = serde_json::to_vec(&header).unwrap();
            let loaded = nav_file::pack(
                MAGIC,
                &[
                    &header,
                    index.loaded.section(1),
                    index.loaded.section(2),
                    index.loaded.section(3),
                ],
                MAX_INDEX_BYTES,
            )
            .unwrap();
            open(loaded, &binary_id, || None)
        };
        assert!(crafted(&|_| {}).is_ok(), "the unchanged index opens");
        // 24 * 2^61 and 32 * 2^59 are multiples of 2^64.
        for refused in [
            crafted(&|header| header.function_count += 1 << 61),
            crafted(&|header| header.name_count += 1 << 59),
        ] {
            let refusal = refused.err().expect("a wrapping count must be refused");
            assert!(
                refusal.to_string().contains("do not match their header"),
                "{refusal:#}"
            );
        }
    }

    #[test]
    fn an_older_index_can_measure_coverage_without_changing_its_id() {
        let (scratch, binary_id, index) = built("fnidx-legacy-coverage", &fixtures::elf64());
        let mut header = index.header.clone();
        let expected = header.extent_coverage.take();
        let header = serde_json::to_vec(&header).unwrap();
        let loaded = nav_file::pack(
            MAGIC,
            &[
                &header,
                index.loaded.section(1),
                index.loaded.section(2),
                index.loaded.section(3),
            ],
            MAX_INDEX_BYTES,
        )
        .unwrap();
        let old = open(loaded, &binary_id, || None).unwrap();
        let id = old.index_id().to_owned();
        assert_eq!(old.extent_coverage(), None);
        let snapshot = open_snapshot(&scratch.0, &binary_id).unwrap();
        let image = Image::open(&snapshot).unwrap();
        assert_eq!(Some(old.measure_legacy_extent_coverage(&image)), expected);
        assert_eq!(old.extent_coverage(), expected);
        assert_eq!(old.header.extent_coverage, None);
        assert_eq!(old.index_id(), id);
    }

    #[test]
    fn elf_symbols_give_names_aliases_sizes_and_import_slots() {
        // Addresses, sizes, and names are the literals of `fixtures::elf64`:
        // main at 0x400100 (8 bytes), helper at 0x400110 (3 bytes) with the
        // aliases `exported_fn` and a legacy Rust name, and the JUMP_SLOT
        // of `puts` at 0x700290.
        let (scratch, binary_id, index) = built("fnidx-elf", &fixtures::elf64());
        assert_eq!(index.header.binary_id, binary_id);
        assert_eq!(index.header.format, "elf");
        let main = index.at_entry(0x400100).expect("main is a function");
        assert_eq!(main.end, 0x400108);
        assert_eq!(main.extent_kind(), ExtentKind::Declared);
        assert_eq!(index.function_name(&main).unwrap().name, "main");
        assert!(main.has_evidence(evidence::SYMBOL));
        assert!(main.has_evidence(evidence::IMAGE_ENTRY));

        let helper = index.at_entry(0x400110).expect("helper is a function");
        assert_eq!(helper.end, 0x400113);
        let aliases: Vec<&str> = index
            .aliases(helper.ordinal, 8)
            .iter()
            .map(|name| name.name)
            .collect();
        assert!(aliases.contains(&"helper"), "{aliases:?}");
        assert!(aliases.contains(&"exported_fn"), "{aliases:?}");
        assert!(
            aliases.contains(&fixtures::RUST_LEGACY_SYMBOL),
            "{aliases:?}"
        );

        // Exact lookup, then lookup by the demangled Rust path.
        let exact = index.search(&NameQuery {
            text: "main".to_owned(),
            ..NameQuery::default()
        });
        assert_eq!(exact.len(), 1);
        assert_eq!(index.name(exact[0]).address, 0x400100);
        let demangled = index.search(&NameQuery {
            text: "core::fmt::write".to_owned(),
            ..NameQuery::default()
        });
        assert_eq!(demangled.len(), 1);
        assert_eq!(index.name(demangled[0]).address, 0x400110);
        assert_eq!(index.name(demangled[0]).name, fixtures::RUST_LEGACY_SYMBOL);
        let folded = index.search(&NameQuery {
            text: "MAIN".to_owned(),
            ignore_case: true,
            ..NameQuery::default()
        });
        assert_eq!(folded.len(), 1);
        assert!(
            index
                .search(&NameQuery {
                    text: "MAIN".to_owned(),
                    ..NameQuery::default()
                })
                .is_empty()
        );
        let part = index.search(&NameQuery {
            text: "xported".to_owned(),
            contains: true,
            ..NameQuery::default()
        });
        assert_eq!(part.len(), 1);
        assert_eq!(index.name(part[0]).name, "exported_fn");

        let puts = index.import_at(0x700290).expect("puts has a slot");
        assert_eq!(puts.name, "puts");
        assert_eq!(puts.kind, NameKind::Import);
        assert_eq!(puts.function, None);
        assert_eq!(index.header.import_count, 1);

        // Interior, entry, declared gap, and below-everything addresses.
        let Containing::Inside(inside) = index.containing(0x400107) else {
            panic!("0x400107 is the last byte of main");
        };
        assert_eq!(inside.address, 0x400100);
        let Containing::Gap { preceding } = index.containing(0x400108) else {
            panic!("0x400108 follows main's declared 8 bytes");
        };
        assert_eq!(preceding.address, 0x400100);
        let Containing::Inside(entry) = index.containing(0x400110) else {
            panic!("an entry is inside its function");
        };
        assert_eq!(entry.address, 0x400110);
        assert!(matches!(index.containing(0x1000), Containing::None));

        // A second load returns the same content ID without the image.
        let Stored::Ready(again) = load(&scratch.0, &binary_id).unwrap() else {
            panic!("the index was published");
        };
        assert_eq!(again.index_id(), index.index_id());
        assert_eq!(again.len(), index.len());
    }

    #[test]
    fn an_address_past_a_nested_start_belongs_to_the_function_that_declares_it() {
        use crate::discovery::{Discovery, FunctionCandidate};
        // 0x80 bytes of `nop` at 0x1000. A symbol declares 0x40 bytes at
        // 0x1000, and a second declares 4 bytes at 0x1010, inside the first.
        // A third, at 0x1060, has no declared size.
        let scratch = fixtures::Scratch::new("fnidx-nested");
        let root = scratch.0.clone();
        let binary_id = import_fixture(&root, &fixtures::elf64_code(&[0x90; 0x80]));
        let snapshot = open_snapshot(&root, &binary_id).unwrap();
        let image = ImageSource::resolve_in_store(&root, &snapshot)
            .unwrap()
            .open()
            .unwrap();
        let symbol = |address: u64, declared_size: Option<u64>| FunctionCandidate {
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
            status: DiscoveryStatus::Complete,
            scope: None,
            limits: DISCOVERY_LIMITS,
            candidates: vec![
                symbol(0x1000, Some(0x40)),
                symbol(0x1010, Some(4)),
                symbol(0x1060, None),
            ],
            unexplored_ranges: Vec::new(),
            inferred_macho_data: Vec::new(),
            limits_reached: Vec::new(),
            decoded_instructions: 0,
            decoded_bytes: 0,
            scanned_bytes: 0,
            warnings: Vec::new(),
        };
        let index = build_from_discovery(&root, &binary_id, &snapshot, &image, discovery).unwrap();
        let inside = |address: u64| match index.containing(address) {
            Containing::Inside(function) => Some(function.address),
            _ => None,
        };
        // Inside the nested extent: the nearest start.
        assert_eq!(inside(0x1010), Some(0x1010));
        assert_eq!(inside(0x1013), Some(0x1010));
        // Past the nested extent and still inside the outer declared size.
        assert_eq!(inside(0x1014), Some(0x1000));
        assert_eq!(inside(0x103f), Some(0x1000));
        // Past both declared sizes: a gap after the nearest start.
        let Containing::Gap { preceding } = index.containing(0x1040) else {
            panic!("0x1040 is past both declared extents");
        };
        assert_eq!(preceding.address, 0x1010);
        // An extent that is only inferred never reaches past a later start.
        assert_eq!(index.at_entry(0x1060).unwrap().end, 0x1080);
        assert_eq!(inside(0x107f), Some(0x1060));
        assert!(matches!(index.containing(0x1080), Containing::Gap { .. }));
    }

    #[test]
    fn a_damaged_index_is_reported_and_rebuilt_identically() {
        let (scratch, binary_id, index) = built("fnidx-damage", &fixtures::elf64());
        let path = index_path(&scratch.0, &binary_id, false).unwrap();
        let original = std::fs::read(&path).unwrap();
        let mut damaged = original.clone();
        let middle = damaged.len() / 2;
        damaged[middle] ^= 1;
        std::fs::write(&path, &damaged).unwrap();
        assert!(matches!(
            load(&scratch.0, &binary_id).unwrap(),
            Stored::Damaged(_)
        ));
        // An index of another binary under this name is also refused.
        let other = "0".repeat(64);
        assert!(matches!(load(&scratch.0, &other).unwrap(), Stored::Absent));

        let snapshot = open_snapshot(&scratch.0, &binary_id).unwrap();
        let image = ImageSource::resolve_in_store(&scratch.0, &snapshot)
            .unwrap()
            .open()
            .unwrap();
        let rebuilt = build(&scratch.0, &binary_id, &snapshot, &image).unwrap();
        assert_eq!(rebuilt.index_id(), index.index_id());
        assert_eq!(std::fs::read(&path).unwrap(), original);
    }

    #[test]
    fn macho_symbols_name_functions_and_report_unread_import_tables() {
        // `_main` at 0x100000300 and `_local_helper` at 0x100000308.
        let (_scratch, _, index) = built("fnidx-macho", &fixtures::macho64());
        let main = index.search(&NameQuery {
            text: "_main".to_owned(),
            ..NameQuery::default()
        });
        assert_eq!(main.len(), 1);
        assert_eq!(index.name(main[0]).address, 0x1_0000_0300);
        assert_eq!(index.name(main[0]).kind, NameKind::Function);
        assert!(
            index
                .header
                .not_read
                .iter()
                .any(|note| note.contains("Mach-O import slots"))
        );
        // The C spelling without the Mach-O underscore finds the same symbol.
        let plain = index.search(&NameQuery {
            text: "local_helper".to_owned(),
            ..NameQuery::default()
        });
        assert_eq!(plain.len(), 1);
        assert_eq!(index.name(plain[0]).name, "_local_helper");
        assert_eq!(index.name(plain[0]).address, 0x1_0000_0308);
        // `__ZN3foo3barE` is the Mach-O spelling of `_ZN3foo3barE`, the
        // Itanium encoding of the nested name foo::bar.
        assert_eq!(
            demangled("__ZN3foo3barE", true).as_deref(),
            Some("foo::bar")
        );
        assert_eq!(demangled("__ZN3foo3barE", false), None);
        assert_eq!(
            demangled("_ZN3foo3barE", false).as_deref(),
            Some("foo::bar")
        );
        assert_eq!(demangled("_main", true), None);
    }

    #[test]
    fn name_text_and_rows_are_bounded_and_the_truncation_is_visible() {
        let scratch = fixtures::Scratch::new("fnidx-bounds");
        let root = scratch.0.clone();
        let binary_id = import_fixture(&root, &fixtures::elf64());
        let snapshot = open_snapshot(&root, &binary_id).unwrap();
        let names = |rows: usize, text: usize| {
            let collected = symbols::collect(&root, &snapshot, rows, text)
                .unwrap()
                .unwrap();
            let kept: Vec<String> = collected.rows.iter().map(|row| row.name.clone()).collect();
            (kept, collected.total)
        };
        // `.symtab` holds helper, main, and the Rust name. `.dynsym` holds
        // puts, exported_fn, and _ZN3foo3barE: six entries in table order.
        let (all, total) = names(MAX_SYMBOL_ROWS, MAX_NAME_TEXT_BYTES);
        assert_eq!(total, 6);
        assert_eq!(
            all,
            [
                "helper",
                "main",
                fixtures::RUST_LEGACY_SYMBOL,
                "puts",
                "exported_fn",
                "_ZN3foo3barE"
            ]
        );
        // Ten bytes of name text hold "helper" (6) and "main" (4). Nothing
        // after the bound is kept, and the total still counts every entry.
        let (bounded, total) = names(MAX_SYMBOL_ROWS, 10);
        assert_eq!(bounded, ["helper", "main"]);
        assert_eq!(total, 6);
        let (two, total) = names(2, MAX_NAME_TEXT_BYTES);
        assert_eq!(two, ["helper", "main"]);
        assert_eq!(total, 6);
        assert_eq!(names(MAX_SYMBOL_ROWS, 0), (Vec::new(), 6));
    }

    #[test]
    fn the_msvc_stack_probe_is_named_only_by_its_whole_signature() {
        // The same ten instructions, assembled here one at a time from the
        // Intel SDM: REX.W 83 /5 ib; REX.WR 89 /r with a SIB for rsp; REX.WRB
        // 33 /r; REX.WR 8D /r; REX.WR 2B /r; REX.WRB 0F 42 /r; a GS prefix
        // on REX.WR 8B /r with an absolute disp32; REX.WRB 3B /r.
        let instructions: [&[u8]; 9] = [
            &[0x48, 0x83, 0xec, 0x10],
            &[0x4c, 0x89, 0x14, 0x24],
            &[0x4c, 0x89, 0x5c, 0x24, 0x08],
            &[0x4d, 0x33, 0xdb],
            &[0x4c, 0x8d, 0x54, 0x24, 0x18],
            &[0x4c, 0x2b, 0xd0],
            &[0x4d, 0x0f, 0x42, 0xd3],
            &[0x65, 0x4c, 0x8b, 0x1c, 0x25, 0x10, 0x00, 0x00, 0x00],
            &[0x4d, 0x3b, 0xd3],
        ];
        let probe: Vec<u8> = instructions.concat();
        assert_eq!(probe.len(), MAX_HELPER_SIGNATURE_BYTES);
        // iced decodes the sequence to the listed mnemonics.
        let mut decoder = iced_x86::Decoder::with_ip(64, &probe, 0x1000, 0);
        let mnemonics: Vec<iced_x86::Mnemonic> =
            std::iter::from_fn(|| decoder.can_decode().then(|| decoder.decode().mnemonic()))
                .collect();
        use iced_x86::Mnemonic::*;
        assert_eq!(mnemonics, [Sub, Mov, Mov, Xor, Lea, Sub, Cmovb, Mov, Cmp]);

        let pe = helper_signatures(Some(InstructionSet::X86), "pe");
        let name = |bytes: &[u8]| {
            pe.iter()
                .find(|(signature, _)| bytes.starts_with(signature))
                .map(|(_, name)| *name)
        };
        let mut followed = probe.clone();
        followed.extend_from_slice(&[0x73, 0x16]);
        assert_eq!(name(&followed), Some("__chkstk"));
        // One byte short, or any one byte changed, is not the helper.
        assert_eq!(name(&probe[..39]), None);
        for index in 0..probe.len() {
            let mut changed = probe.clone();
            changed[index] ^= 1;
            assert_eq!(name(&changed), None, "byte {index}");
        }
        // Other formats and instruction sets link no such helper.
        assert!(helper_signatures(Some(InstructionSet::X86), "elf").is_empty());
        assert!(helper_signatures(Some(InstructionSet::X86_32), "pe").is_empty());
        assert!(helper_signatures(None, "pe").is_empty());
    }

    #[test]
    fn riscv_plt_entries_name_their_slot() {
        // auipc t3, 0x2 ; ld t3, 0x178(t3) ; jalr t1, t3 ; nop (lld PLT entry).
        let entry = [
            0x17, 0x2e, 0x00, 0x00, 0x03, 0x3e, 0x8e, 0x17, 0x67, 0x03, 0x0e, 0x00, 0x13, 0x00,
            0x00, 0x00,
        ];
        let rv64 = InstructionSet::Riscv(crate::riscv::Xlen::Rv64);
        assert_eq!(
            thunk_slot(rv64, 0x1990, &entry),
            Some(0x1990 + 0x2000 + 0x178)
        );
        assert_eq!(thunk_slot(rv64, 0x1990, &entry[..8]), None);
        // A different base register in the load is not a PLT entry.
        let mut other = entry;
        other[5] = 0x3f;
        assert_eq!(thunk_slot(rv64, 0x1990, &other), None);
    }

    #[test]
    fn thunk_slots_follow_the_instruction_encodings() {
        // `jmp qword ptr [rip+0x2fe2]` at 0x1020 ends at 0x1026.
        let jump = [0xff, 0x25, 0xe2, 0x2f, 0x00, 0x00];
        assert_eq!(
            thunk_slot(InstructionSet::X86, 0x1020, &jump),
            Some(0x1026 + 0x2fe2)
        );
        // `endbr64` first, as in an IBT PLT entry.
        let mut ibt = vec![0xf3, 0x0f, 0x1e, 0xfa];
        ibt.extend_from_slice(&jump);
        assert_eq!(
            thunk_slot(InstructionSet::X86, 0x1020, &ibt),
            Some(0x102a + 0x2fe2)
        );
        // i386 `jmp dword ptr [0x0804a00c]`.
        let absolute = [0xff, 0x25, 0x0c, 0xa0, 0x04, 0x08];
        assert_eq!(
            thunk_slot(InstructionSet::X86_32, 0x8048300, &absolute),
            Some(0x0804_a00c)
        );
        // A direct jump or a register jump is not a thunk.
        assert_eq!(
            thunk_slot(InstructionSet::X86, 0x1000, &[0xe9, 0, 0, 0, 0]),
            None
        );
        assert_eq!(thunk_slot(InstructionSet::X86, 0x1000, &[0xff, 0xe0]), None);
        // AArch64 PLT entry at 0x1010: adrp x16, +0x10000 (immlo 0,
        // immhi 0x10); ldr x17, [x16, #0x18]; add x16, x16, #0x18; br x17.
        let words: [u32; 4] = [0x9000_0090, 0xf940_0e11, 0x9100_6210, 0xd61f_0220];
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        assert_eq!(
            thunk_slot(InstructionSet::Aarch64, 0x1010, &bytes),
            Some(0x1000 + 0x10000 + 0x18)
        );
        assert_eq!(
            thunk_slot(InstructionSet::Aarch64, 0x1010, &bytes[..8]),
            None
        );
    }

    #[test]
    fn main_is_the_first_argument_the_entry_hands_to_libc_start_main() {
        // glibc's x86-64 `_start` (sysdeps/x86_64/start.S), assembled at
        // 0x1000: endbr64; xor ebp, ebp; mov r9, rdx; pop rsi; mov rdx,
        // rsp; and rsp, -16; push rax; push rsp; xor r8d, r8d; xor ecx,
        // ecx; lea rdi, [rip + 0xfe1] (0x101f + 0xfe1 = 0x2000); call
        // [rip + 0x3fdb] (0x1025 + 0x3fdb = the GOT slot 0x5000); hlt.
        let start: Vec<u8> = [
            &[0xf3, 0x0f, 0x1e, 0xfa][..],
            &[0x31, 0xed],
            &[0x49, 0x89, 0xd1],
            &[0x5e],
            &[0x48, 0x89, 0xe2],
            &[0x48, 0x83, 0xe4, 0xf0],
            &[0x50, 0x54],
            &[0x45, 0x31, 0xc0],
            &[0x31, 0xc9],
            &[0x48, 0x8d, 0x3d, 0xe1, 0x0f, 0x00, 0x00],
            &[0xff, 0x15, 0xdb, 0x3f, 0x00, 0x00],
            &[0xf4],
        ]
        .concat();
        let libc_slot = |_: Option<u64>, slot: Option<u64>| slot == Some(0x5000);
        assert_eq!(
            libc_start_main_argument(InstructionSet::X86, 0x1000, &start, libc_slot),
            Some(0x2000)
        );
        // The call goes through a slot bound to something else: nothing.
        let other = |_: Option<u64>, slot: Option<u64>| slot == Some(0x6000);
        assert_eq!(
            libc_start_main_argument(InstructionSet::X86, 0x1000, &start, other),
            None
        );
        // rdi rewritten (xor edi, edi) after the lea: nothing is inferred.
        let mut clobbered = start.clone();
        clobbered.splice(31..31, [0x31, 0xff]);
        // The call moved by two bytes, so its slot is 0x5002.
        let moved = |_: Option<u64>, slot: Option<u64>| slot == Some(0x5002);
        assert_eq!(
            libc_start_main_argument(InstructionSet::X86, 0x1000, &clobbered, moved),
            None
        );

        // AArch64 at 0x400000: adrp x0, +1 page (immlo 1: 0xb0000000);
        // add x0, x0, #0x234 (0x9108d000); bl +0xf8 (0x9400003e) to
        // 0x400100, the `__libc_start_main` PLT stub.
        let words: [u32; 3] = [0xb000_0000, 0x9108_d000, 0x9400_003e];
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let stub = |target: Option<u64>, _: Option<u64>| target == Some(0x400100);
        assert_eq!(
            libc_start_main_argument(InstructionSet::Aarch64, 0x400000, &bytes, stub),
            Some(0x401234)
        );
        // A GOT load (ldr x0, [x0, #8]: 0xf9400400) instead of the add.
        let words: [u32; 3] = [0xb000_0000, 0xf940_0400, 0x9400_003e];
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        assert_eq!(
            libc_start_main_argument(InstructionSet::Aarch64, 0x400000, &bytes, stub),
            None
        );
    }

    /// An ARM32 ELF index lists the starts that only a branch from another
    /// function reaches, with the branch's mode (the branches fixture's
    /// listing: `arm_tail` A32, `thumb_tail` T32), under profile v18. One
    /// saved under v15 or v17, which predate those starts, is built again,
    /// to the same index.
    #[test]
    fn arm32_branch_starts_are_indexed_and_older_arm32_indexes_are_rebuilt() {
        let bytes = include_bytes!("../tests/fixtures/arm32_modes/cortex-a-branches.elf");
        let (scratch, binary_id, index) = built("fnidx-arm32-branches", bytes);
        assert_eq!(index.header.profile, ARM32_ELF_FUNCTION_INDEX_PROFILE);
        for (address, mode) in [(0x10074, ArmMode::Arm), (0x10094, ArmMode::Thumb)] {
            let function = index.at_entry(address).expect("an indexed start");
            assert_eq!(function.arm_mode(), Some(mode), "{address:#x}");
            assert!(function.has_evidence(evidence::TAIL_JUMP), "{address:#x}");
        }
        assert!(index.at_entry(0x1008c).is_none());
        let snapshot = open_snapshot(&scratch.0, &binary_id).unwrap();
        let image = Image::open(&snapshot).unwrap();
        for profile in [
            ARM32_ELF_CORE_FUNCTION_INDEX_PROFILE,
            ARM32_ELF_CORE_PLT_ALIAS_FUNCTION_INDEX_PROFILE,
        ] {
            let mut header = index.header.clone();
            header.profile = profile.to_owned();
            let header = serde_json::to_vec(&header).unwrap();
            let loaded = nav_file::pack(
                MAGIC,
                &[
                    &header,
                    index.loaded.section(1),
                    index.loaded.section(2),
                    index.loaded.section(3),
                ],
                MAX_INDEX_BYTES,
            )
            .unwrap();
            publish(
                &scratch.0,
                &binary_id,
                open(loaded, &binary_id, || None).unwrap(),
            )
            .unwrap();
            assert!(
                matches!(load(&scratch.0, &binary_id).unwrap(), Stored::Absent),
                "{profile}"
            );
            let again = build(&scratch.0, &binary_id, &snapshot, &image).unwrap();
            assert_eq!(again.index_id(), index.index_id(), "{profile}");
            let Stored::Ready(stored) = load(&scratch.0, &binary_id).unwrap() else {
                panic!("{profile}: the rebuilt index is reused");
            };
            assert_eq!(stored.index_id(), index.index_id(), "{profile}");
        }
    }

    /// PR #35: a PLT stub that discovery named `<symbol>@plt` also answers
    /// to `<symbol>`, as an import thunk, under profile v15. An index of such
    /// an image written under an earlier profile (0.2.0 wrote v6) is built
    /// again; the index of an image without such stubs keeps its profile
    /// and is reused.
    #[test]
    fn plt_stubs_answer_to_their_bare_symbol_and_older_indexes_are_rebuilt() {
        // The issue #25 library: `malloc` is an import, `obj_release` an
        // export the library calls through its own PLT stub.
        let bytes = include_bytes!("../tests/fixtures/elf_plt/libplt-gcc-O2.x64.so");
        let (scratch, binary_id, index) = built("fnidx-plt-alias", bytes);
        assert_eq!(index.header.profile, ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE);
        assert!(!index.lacks_plt_stub_aliases());
        let named = |text: &str| -> Vec<Name<'_>> {
            index
                .names_exact(text)
                .map(|ordinal| index.name(ordinal))
                .collect()
        };
        for symbol in ["malloc", "obj_release"] {
            let suffixed = named(&format!("{symbol}@plt"));
            let [stub] = suffixed.as_slice() else {
                panic!("{symbol}: one stub name: {suffixed:?}");
            };
            assert_eq!(stub.kind, NameKind::Function, "{symbol}");
            let bare = named(symbol);
            let thunk = bare
                .iter()
                .find(|name| name.kind == NameKind::ImportThunk)
                .unwrap_or_else(|| panic!("{symbol}: no thunk name: {bare:?}"));
            assert_eq!(
                (thunk.address, thunk.function),
                (stub.address, stub.function),
                "{symbol}"
            );
            // A thunk name's detail is the import's library; an ELF import
            // names none.
            assert_eq!(thunk.detail, None, "{symbol}");
            // The suffixed name stays the stub's primary name.
            let function = index
                .at_entry(stub.address)
                .expect("the stub is a function");
            assert_eq!(
                index.function_name(&function).map(|name| name.name),
                Some(stub.name),
                "{symbol}"
            );
        }
        // The slot of the import keeps its name; the export keeps its body.
        assert!(
            named("malloc")
                .iter()
                .any(|name| name.kind == NameKind::Import)
        );
        assert!(named("obj_release").iter().any(|name| {
            name.kind == NameKind::Function && name.function != named("obj_release@plt")[0].function
        }));

        // The same tables under the profile 0.2.0 wrote: built again, to the
        // same index.
        let mut header = index.header.clone();
        header.profile = FUNCTION_INDEX_PROFILE.to_owned();
        let header = serde_json::to_vec(&header).unwrap();
        let loaded = nav_file::pack(
            MAGIC,
            &[
                &header,
                index.loaded.section(1),
                index.loaded.section(2),
                index.loaded.section(3),
            ],
            MAX_INDEX_BYTES,
        )
        .unwrap();
        let older = open(loaded, &binary_id, || None).unwrap();
        assert!(older.lacks_plt_stub_aliases());
        publish(&scratch.0, &binary_id, older).unwrap();
        assert!(matches!(
            load(&scratch.0, &binary_id).unwrap(),
            Stored::Absent
        ));
        let snapshot = open_snapshot(&scratch.0, &binary_id).unwrap();
        let image = Image::open(&snapshot).unwrap();
        let again = build(&scratch.0, &binary_id, &snapshot, &image).unwrap();
        assert_eq!(again.index_id(), index.index_id());
        let Stored::Ready(stored) = load(&scratch.0, &binary_id).unwrap() else {
            panic!("the rebuilt index is reused");
        };
        assert_eq!(stored.index_id(), index.index_id());

        // The same tables under the name the alias profile had before it
        // was merged with ARM32's v15: built again, to the same index.
        let mut header = index.header.clone();
        header.profile = UNMERGED_ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE.to_owned();
        let header = serde_json::to_vec(&header).unwrap();
        let loaded = nav_file::pack(
            MAGIC,
            &[
                &header,
                index.loaded.section(1),
                index.loaded.section(2),
                index.loaded.section(3),
            ],
            MAX_INDEX_BYTES,
        )
        .unwrap();
        publish(
            &scratch.0,
            &binary_id,
            open(loaded, &binary_id, || None).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            load(&scratch.0, &binary_id).unwrap(),
            Stored::Absent
        ));
        let again = build(&scratch.0, &binary_id, &snapshot, &image).unwrap();
        assert_eq!(again.index_id(), index.index_id());
        assert_eq!(again.header.profile, ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE);

        // An ARM32 ELF with such stubs needs both rules: v19. ARM32's v18
        // has the core and branch-start rules only, so a v18 index with
        // such stubs is built again; v16 and v19 have the names. v15 and
        // v17 predate the branch starts and are built again.
        assert_eq!(
            plt_alias_profile("arm"),
            ARM32_ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE
        );
        assert_eq!(
            plt_alias_profile("x86_64"),
            ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE
        );
        assert!(is_plt_alias_profile(ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE));
        assert!(is_plt_alias_profile(
            ARM32_ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE
        ));
        assert!(!is_plt_alias_profile(ARM32_ELF_FUNCTION_INDEX_PROFILE));
        assert!(!is_plt_alias_profile(
            UNMERGED_ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE
        ));
        assert!(!is_plt_alias_profile(FUNCTION_INDEX_PROFILE));
        for profile in [
            ARM32_ELF_CORE_FUNCTION_INDEX_PROFILE,
            ARM32_ELF_CORE_PLT_ALIAS_FUNCTION_INDEX_PROFILE,
        ] {
            assert!(superseded_arm32_profile(profile), "{profile}");
        }
        for profile in [
            ARM32_ELF_FUNCTION_INDEX_PROFILE,
            ARM32_ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE,
        ] {
            assert!(!superseded_arm32_profile(profile), "{profile}");
        }
        let profiles = [
            ARM32_ELF_FUNCTION_INDEX_PROFILE,
            ARM32_ELF_CORE_FUNCTION_INDEX_PROFILE,
            ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE,
            ARM32_ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE,
            ARM32_ELF_CORE_PLT_ALIAS_FUNCTION_INDEX_PROFILE,
            UNMERGED_ELF_PLT_ALIAS_FUNCTION_INDEX_PROFILE,
            LARGE_PE_X64_FUNCTION_INDEX_PROFILE,
        ];
        for (i, a) in profiles.iter().enumerate() {
            assert!(profiles[i + 1..].iter().all(|b| a != b), "{a}");
        }

        // An ELF image whose stubs carry no such name keeps profile v6.
        let (scratch, binary_id, plain) = built("fnidx-plt-none", &fixtures::elf64());
        assert_eq!(plain.header.profile, FUNCTION_INDEX_PROFILE);
        assert!(!plain.lacks_plt_stub_aliases());
        let Stored::Ready(stored) = load(&scratch.0, &binary_id).unwrap() else {
            panic!("an index without PLT stub names is reused");
        };
        assert_eq!(stored.index_id(), plain.index_id());
    }
}
