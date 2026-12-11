//! A decode-only reference index: who calls, jumps to, or addresses what.
//!
//! This is the fast path behind the one-call `xrefs`, `callers`, `callees`,
//! and `find-string` tools. It does not need a semantic sweep. Each indexed
//! function is decoded linearly from its start to its end and every
//! statically encoded target is recorded:
//!
//! - direct calls, and direct jumps and branches that leave the function;
//! - calls and jumps through a statically addressed pointer slot (an import
//!   slot, a GOT entry, a function pointer variable);
//! - x86 RIP-relative and absolute memory operands and `lea`;
//! - x86 immediates that equal a mapped address, in images that are not
//!   position independent;
//! - AArch64 `adr`, literal loads, and `adrp` paired with `add` or a load;
//! - pointer-sized values in data that equal a function start.
//!
//! Everything here is inferred from bytes. A linear decode can misread data
//! embedded in code, and a function without a declared size is decoded up to
//! the next function start. Computed targets (register calls, jump tables,
//! pointer arithmetic) are not covered. The sweep-based reference index in
//! [`crate::references`] is the precise, graph-backed alternative.
//!
//! [`ReferenceSource`] is the seam for that alternative: anything that can
//! list references to an address range and from a function can stand in for
//! [`QuickRefs`] in the one-call tools.

use std::{
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use iced_x86::{
    Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess,
    OpKind, Register,
};
use serde::{Deserialize, Serialize};

use crate::{
    analysis::{InstructionDecoder, InstructionSet},
    arm32::ArmMode,
    function_index::{CodeWindow, Function, FunctionIndex, pointer_data_ranges},
    image::{Image, MAX_MAPPED_BYTE_READ},
    nav_file::{self, Loaded, ReadOutcome, u32_at, u64_at},
    store::object_directory,
};

pub const QUICK_REFS_SCHEMA_VERSION: u32 = 1;
/// Names the decode rules. A change to what is recorded is a new profile.
///
/// v2 records a jump or branch back to the entry of the function it is in
/// as [`RefKind::SelfJump`] (v1 dropped it), and adds the
/// reference-anchored strings of [`QuickRefs::anchored_strings`].
///
/// v3 adds the table of [`QuickRefs::chained_parent`]: for each x86-64 PE
/// unwind fragment, the function its chained unwind record names.
pub const QUICK_REFS_PROFILE: &str = "quick-references-v4";
const MAGIC: &[u8; 8] = b"ZWQREF01";
const PARTIAL_MAGIC: &[u8; 8] = b"ZWQRPT01";
pub(crate) const FILE_NAME: &str = "quick-references-v4.zwi";
const PARTIAL_NAME: &str = "quick-references-v4.partial";
/// Chained unwind records followed from one fragment to its function.
const MAX_UNWIND_CHAIN: usize = 32;
/// Exception directory rows read for the chained-parent table.
const MAX_EXCEPTION_ROWS: usize = 4 * 1024 * 1024;
/// Bytes of text kept for one reference-anchored string.
pub const MAX_ANCHORED_TEXT_BYTES: usize = 256;
/// Characters an unterminated or embedded reference-anchored string needs.
const MIN_ANCHORED_CHARS: usize = 4;
/// Reference-anchored strings kept in all, and their encoded bytes.
const MAX_ANCHORED_STRINGS: usize = 1 << 20;
const MAX_ANCHORED_SECTION_BYTES: usize = 64 * 1024 * 1024;
/// Address, text length, and flags in front of each anchored text.
const ANCHORED_HEADER_BYTES: usize = 11;
const MAX_INDEX_BYTES: u64 = 1024 * 1024 * 1024;
const ROW_BYTES: usize = 24;
/// Rows kept in all. Later functions are not indexed once this is reached.
const MAX_ROWS: usize = 4 * 1024 * 1024;
/// Bytes decoded for one function. A longer extent is decoded up to here.
const MAX_FUNCTION_BYTES: u64 = 4 * 1024 * 1024;
const MAX_DATA_SCAN_BYTES: u64 = 256 * 1024 * 1024;
/// Bytes decoded in all, as a multiple of the image's file-backed executable
/// bytes. Extents that do not overlap decode each byte once. Declared sizes
/// from a symbol table can overlap without limit, so the total is bounded.
const MAX_DECODE_PASSES: u64 = 8;
/// The total decode bound is never below this, so small images with a few
/// overlapping extents are still decoded in full.
const MIN_TOTAL_DECODE_BYTES: u64 = 1024 * 1024;
/// Functions decoded between deadline checks and progress reports.
const BATCH_FUNCTIONS: usize = 256;
/// Instructions an `adrp` result stays paired for.
const ADRP_WINDOW: u32 = 16;
/// Forward branch targets whose incoming page registers are remembered.
const MAX_PENDING_JOINS: usize = 32;
const X86_MAX_INSTRUCTION: usize = 15;
const NO_FUNCTION: u32 = u32::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum RefKind {
    Call = 0,
    /// A direct jump that leaves the function it is in.
    Jump = 1,
    /// A conditional branch that leaves the function it is in.
    ConditionalBranch = 2,
    /// A call through the pointer stored at the target address.
    IndirectCallSlot = 3,
    /// A jump through the pointer stored at the target address.
    IndirectJumpSlot = 4,
    /// The address is computed (`lea`, `adr`, `adrp` with `add`).
    DataAddress = 5,
    DataRead = 6,
    DataWrite = 7,
    DataReadWrite = 8,
    /// An immediate operand equal to a mapped address.
    ImmediateAddress = 9,
    /// A pointer-sized value in data equal to a function start.
    DataPointer = 10,
    /// A jump or branch inside a function back to that function's own
    /// entry, such as the stack-growth check of a Go function (call
    /// `runtime.morestack`, then branch to the start). It is control flow of
    /// the function itself, not a caller.
    SelfJump = 11,
}

impl RefKind {
    fn from_byte(byte: u8) -> Self {
        match byte {
            0 => Self::Call,
            1 => Self::Jump,
            2 => Self::ConditionalBranch,
            3 => Self::IndirectCallSlot,
            4 => Self::IndirectJumpSlot,
            5 => Self::DataAddress,
            6 => Self::DataRead,
            7 => Self::DataWrite,
            8 => Self::DataReadWrite,
            9 => Self::ImmediateAddress,
            11 => Self::SelfJump,
            _ => Self::DataPointer,
        }
    }

    /// True for a transfer of control to the target itself.
    pub fn is_transfer(self) -> bool {
        matches!(self, Self::Call | Self::Jump | Self::ConditionalBranch)
    }

    /// True for a call or jump through the slot at the target.
    pub fn is_slot_transfer(self) -> bool {
        matches!(self, Self::IndirectCallSlot | Self::IndirectJumpSlot)
    }
}

/// One reference. `source` is the instruction or data slot address.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Row {
    pub target: u64,
    pub source: u64,
    /// Ordinal in the function index of the function holding `source`.
    pub function: Option<u32>,
    pub kind: RefKind,
    /// Encoded length of the source instruction, or the pointer width.
    pub size: u8,
}

impl Row {
    fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.target.to_le_bytes());
        out.extend_from_slice(&self.source.to_le_bytes());
        out.extend_from_slice(&self.function.unwrap_or(NO_FUNCTION).to_le_bytes());
        out.extend_from_slice(&[self.kind as u8, self.size, 0, 0]);
    }

    fn decode(bytes: &[u8], at: usize) -> Self {
        let function = u32_at(bytes, at + 16);
        Self {
            target: u64_at(bytes, at),
            source: u64_at(bytes, at + 8),
            function: (function != NO_FUNCTION).then_some(function),
            kind: RefKind::from_byte(bytes[at + 20]),
            size: bytes[at + 21],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefStatus {
    /// Every indexed function was decoded to its end.
    Complete,
    /// A bound was reached, a function was unreadable, or the function
    /// index itself is partial.
    Partial,
    /// The instruction set has no decoder. Only data pointers are indexed.
    Unsupported,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Coverage {
    pub function_count: usize,
    pub functions_scanned: usize,
    pub unreadable_functions: usize,
    /// Functions longer than the per-function decode bound.
    pub truncated_functions: usize,
    pub bytes_decoded: u64,
    pub instructions_decoded: u64,
    pub invalid_instructions: u64,
    pub references: usize,
    pub calls: usize,
    pub slot_transfers: usize,
    pub data_references: usize,
    pub data_pointers: usize,
    pub data_bytes_scanned: u64,
    /// Direct transfers whose target is outside every mapped segment.
    pub unmapped_targets: u64,
    pub row_limit_reached: bool,
    pub data_scan_limit_reached: bool,
    /// The scan stopped at its total decode bound: function extents overlap
    /// so much that decoding every one would not finish in bounded time.
    #[serde(default)]
    pub decode_limit_reached: bool,
    /// Reference-anchored strings recorded (see
    /// [`QuickRefs::anchored_strings`]).
    #[serde(default)]
    pub anchored_strings: usize,
    /// The anchored string bound stopped the recording early.
    #[serde(default)]
    pub anchored_string_limit_reached: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuickRefsHeader {
    pub schema_version: u32,
    pub profile: String,
    pub binary_id: String,
    /// The function index these rows were attributed with.
    pub function_index_id: String,
    pub status: RefStatus,
    pub coverage: Coverage,
    /// What data references the decode models for this instruction set.
    pub data_reference_model: String,
}

/// Anything that can answer reference queries for the one-call tools. The
/// persisted sweep reference index can implement this to replace the quick
/// scan where a sweep already ran.
pub trait ReferenceSource {
    /// References whose target is in `start..end`, in target then source order.
    fn references_to(&self, start: u64, end: u64, offset: usize, limit: usize)
    -> (usize, Vec<Row>);
    /// References whose source is inside the function with this ordinal.
    fn references_from(&self, function: u32) -> Vec<Row>;
    /// The function a fragment belongs to when the image's own metadata
    /// names it (an x86-64 PE chained unwind record). Observed, not inferred.
    fn chained_parent(&self, _function: u32) -> Option<u32> {
        None
    }
}

/// A loaded, verified quick reference index.
pub struct QuickRefs {
    loaded: Loaded,
    pub header: QuickRefsHeader,
    rows: usize,
}

impl std::fmt::Debug for QuickRefs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QuickRefs")
            .field("index_id", &self.loaded.id)
            .field("rows", &self.rows)
            .finish()
    }
}

impl QuickRefs {
    pub fn index_id(&self) -> &str {
        &self.loaded.id
    }

    pub fn len(&self) -> usize {
        self.rows
    }

    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    pub fn byte_len(&self) -> usize {
        self.loaded.byte_len()
    }

    pub fn row(&self, ordinal: usize) -> Row {
        Row::decode(self.loaded.section(1), ordinal * ROW_BYTES)
    }

    fn lower_bound(&self, target: u64) -> usize {
        let (mut low, mut high) = (0, self.rows);
        let rows = self.loaded.section(1);
        while low < high {
            let middle = low + (high - low) / 2;
            if u64_at(rows, middle * ROW_BYTES) < target {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        low
    }

    /// Row ordinals whose target is in `start..end`, in O(log n).
    pub fn range(&self, start: u64, end: u64) -> std::ops::Range<usize> {
        if start >= end {
            return 0..0;
        }
        self.lower_bound(start)..self.lower_bound(end)
    }

    fn by_function(&self, position: usize) -> usize {
        u32_at(self.loaded.section(2), position * 4) as usize
    }

    /// Text read at the targets of address-computing references (`lea`,
    /// `adr`, `adrp` with `add`, an immediate address) where no terminator
    /// bounds it as an ordinary string: inside a longer run, or running on
    /// into the next referenced address. Go, Rust, and Swift keep their
    /// string constants this way, as one blob of unterminated texts each
    /// addressed with a separate length.
    ///
    /// The bytes are observed. That they are one string, and where it ends
    /// (at the next referenced address, a terminator, or the byte bound),
    /// is inferred. Entries come in address order.
    pub fn anchored_strings(&self) -> AnchoredStrings<'_> {
        AnchoredStrings {
            bytes: self.loaded.section(3),
            at: 0,
        }
    }
}

/// Where a reference-anchored string was taken to end.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AnchoredEnd {
    /// A NUL or another byte that is not text.
    Terminator,
    /// The address the next reference targets: another string begins there.
    NextReference,
    /// [`MAX_ANCHORED_TEXT_BYTES`] were read and the text continues.
    ByteBound,
    /// The end of the mapped bytes.
    MappingEnd,
    /// The length an instruction beside the address loads into the next
    /// argument register (a Go string's length operand).
    LengthOperand,
}

/// One reference-anchored string.
#[derive(Debug, Clone, Copy)]
pub struct AnchoredString<'a> {
    pub address: u64,
    pub text: &'a str,
    pub end: AnchoredEnd,
    /// The byte before the address is also text: the string is the tail of
    /// a longer run, which the string index lists from its first byte.
    pub inside_run: bool,
}

/// Flag values of the ends, in their low three bits. Bit 3 is `inside_run`.
const ANCHORED_ENDS: [AnchoredEnd; 5] = [
    AnchoredEnd::Terminator,
    AnchoredEnd::NextReference,
    AnchoredEnd::ByteBound,
    AnchoredEnd::MappingEnd,
    AnchoredEnd::LengthOperand,
];
const INSIDE_RUN_FLAG: u8 = 8;

/// Iterator over the anchored string section. A malformed entry ends it;
/// the section is digest-verified, so that only follows a defect.
pub struct AnchoredStrings<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Iterator for AnchoredStrings<'a> {
    type Item = AnchoredString<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let header = self.bytes.get(self.at..self.at + ANCHORED_HEADER_BYTES)?;
        let address = u64_at(header, 0);
        let length = usize::from(u16::from_le_bytes([header[8], header[9]]));
        let flags = header[10];
        let start = self.at + ANCHORED_HEADER_BYTES;
        let (Some(text), Some(&end)) = (
            self.bytes
                .get(start..start + length)
                .and_then(|text| std::str::from_utf8(text).ok()),
            ANCHORED_ENDS.get(usize::from(flags & 7)),
        ) else {
            self.at = self.bytes.len();
            return None;
        };
        self.at = start + length;
        Some(AnchoredString {
            address,
            text,
            end,
            inside_run: flags & INSIDE_RUN_FLAG != 0,
        })
    }
}

/// A byte that may be part of a text: printable ASCII, tab, line feed,
/// carriage return, or a byte of a multi-byte UTF-8 scalar.
fn is_text_byte(byte: u8) -> bool {
    matches!(byte, b'\t' | b'\n' | b'\r' | 0x20..=0x7e | 0x80..)
}

/// Record the reference-anchored strings of [`QuickRefs::anchored_strings`].
/// `rows` are sorted by target. `lengths` holds the length operands seen
/// beside computed addresses, [`LENGTH_BYTES`] each.
fn anchored_strings(
    image: &Image,
    index: &FunctionIndex,
    rows: &[Row],
    lengths: &[u8],
    coverage: &mut Coverage,
) -> Vec<u8> {
    let mut targets: Vec<u64> = rows
        .iter()
        .filter(|row| matches!(row.kind, RefKind::DataAddress | RefKind::ImmediateAddress))
        .map(|row| row.target)
        .collect();
    targets.dedup();
    // The longest length operand seen for each address. Uses of a prefix
    // of a string load a shorter length for the same address.
    let mut operands: Vec<(u64, u32)> = lengths
        .chunks_exact(LENGTH_BYTES)
        .map(|entry| (u64_at(entry, 0), u32_at(entry, 8)))
        .collect();
    operands.sort_unstable_by(|left, right| left.0.cmp(&right.0).then(right.1.cmp(&left.1)));
    operands.dedup_by_key(|entry| entry.0);
    let operand = |target: u64| {
        operands
            .binary_search_by_key(&target, |entry| entry.0)
            .ok()
            .map(|position| operands[position].1 as usize)
    };
    let mut out = Vec::new();
    let mut count = 0;
    for (position, &target) in targets.iter().enumerate() {
        if count >= MAX_ANCHORED_STRINGS
            || out.len() + ANCHORED_HEADER_BYTES + MAX_ANCHORED_TEXT_BYTES
                > MAX_ANCHORED_SECTION_BYTES
        {
            coverage.anchored_string_limit_reached = true;
            break;
        }
        // Code is not text, even where its bytes are printable.
        if matches!(
            index.containing(target),
            crate::function_index::Containing::Inside(_)
        ) {
            continue;
        }
        let next = targets.get(position + 1).copied();
        let operand = operand(target);
        // A length operand bounds the text; otherwise the next referenced
        // address does, as another string starts there.
        let span = match (operand, next) {
            (Some(length), _) => length as u64,
            (None, Some(next)) => next - target,
            (None, None) => MAX_ANCHORED_TEXT_BYTES as u64,
        };
        let want = span.min(MAX_ANCHORED_TEXT_BYTES as u64) as usize;
        // One byte more shows whether a terminator follows.
        let Ok(read) = image.read_mapped_prefix(target, want + 1) else {
            continue;
        };
        let after = read.bytes.get(want).copied();
        let bytes = &read.bytes[..read.bytes.len().min(want)];
        let run = bytes
            .iter()
            .position(|&byte| !is_text_byte(byte))
            .unwrap_or(bytes.len());
        let valid = match std::str::from_utf8(&bytes[..run]) {
            Ok(text) => text.len(),
            Err(error) => error.valid_up_to(),
        };
        let text = std::str::from_utf8(&bytes[..valid]).unwrap_or_default();
        let end = if valid < bytes.len() {
            AnchoredEnd::Terminator
        } else if bytes.len() < want {
            AnchoredEnd::MappingEnd
        } else if operand.is_some() && span as usize == want {
            AnchoredEnd::LengthOperand
        } else if span as usize == want && next.is_some() {
            AnchoredEnd::NextReference
        } else {
            AnchoredEnd::ByteBound
        };
        let inside_run = target
            .checked_sub(1)
            .and_then(|before| image.read_mapped_bytes(before, 1).ok())
            .is_some_and(|before| before.bytes.first().copied().is_some_and(is_text_byte));
        // The ordinary string index deliberately excludes runs shorter than
        // four characters. A directly referenced, NUL-terminated short run
        // is useful even though scanning every such run would be noisy.
        let chars = text.chars().count();
        let short_terminated = (1..MIN_ANCHORED_CHARS).contains(&chars)
            && !inside_run
            && read.bytes.get(valid) == Some(&0);
        if chars < MIN_ANCHORED_CHARS && !short_terminated {
            continue;
        }
        // A terminated text that starts a run is an ordinary string, which
        // the string index already lists at this address.
        let terminated = end == AnchoredEnd::Terminator
            || (end == AnchoredEnd::LengthOperand && after.is_none_or(|byte| !is_text_byte(byte)));
        if terminated && !inside_run && !short_terminated {
            continue;
        }
        let flags = ANCHORED_ENDS
            .iter()
            .position(|known| *known == end)
            .unwrap_or(0) as u8
            | if inside_run { INSIDE_RUN_FLAG } else { 0 };
        out.extend_from_slice(&target.to_le_bytes());
        out.extend_from_slice(&(text.len() as u16).to_le_bytes());
        out.push(flags);
        out.extend_from_slice(text.as_bytes());
        count += 1;
    }
    coverage.anchored_strings = count;
    out
}

impl ReferenceSource for QuickRefs {
    fn references_to(
        &self,
        start: u64,
        end: u64,
        offset: usize,
        limit: usize,
    ) -> (usize, Vec<Row>) {
        let range = self.range(start, end);
        let total = range.len();
        (
            total,
            range
                .skip(offset)
                .take(limit)
                .map(|ordinal| self.row(ordinal))
                .collect(),
        )
    }

    fn references_from(&self, function: u32) -> Vec<Row> {
        // Section 2 lists row ordinals ordered by (function, source).
        let key = |position: usize| {
            self.row(self.by_function(position))
                .function
                .unwrap_or(NO_FUNCTION)
        };
        let (mut low, mut high) = (0, self.rows);
        while low < high {
            let middle = low + (high - low) / 2;
            if key(middle) < function {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        (low..self.rows)
            .map(|position| self.row(self.by_function(position)))
            .take_while(|row| row.function == Some(function))
            .collect()
    }

    fn chained_parent(&self, function: u32) -> Option<u32> {
        // Section 4: (fragment ordinal, parent ordinal) pairs sorted by fragment.
        let pairs = self.loaded.section(4);
        let count = pairs.len() / 8;
        let (mut low, mut high) = (0, count);
        while low < high {
            let middle = low + (high - low) / 2;
            match u32_at(pairs, middle * 8).cmp(&function) {
                std::cmp::Ordering::Less => low = middle + 1,
                std::cmp::Ordering::Greater => high = middle,
                std::cmp::Ordering::Equal => return Some(u32_at(pairs, middle * 8 + 4)),
            }
        }
        None
    }
}

/// Read `length` bytes at `offset` of a file, or `None` past its end.
fn read_file_at(file: &mut std::fs::File, offset: u64, length: usize) -> Option<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    // A header may claim more bytes than the file holds: check before the
    // buffer is allocated, so a hostile size costs nothing.
    let size = file.metadata().ok()?.len();
    if offset.checked_add(length as u64)? > size {
        return None;
    }
    file.seek(SeekFrom::Start(offset)).ok()?;
    let mut bytes = vec![0; length];
    file.read_exact(&mut bytes).ok()?;
    Some(bytes)
}

/// For each x86-64 PE unwind fragment in the index, the function its chained
/// unwind record names: the `RUNTIME_FUNCTION` stored after the unwind codes
/// of an `UNWIND_INFO` with `UNW_FLAG_CHAININFO`, followed to the first
/// record that is not chained. Read from the snapshot file, so the table is
/// observed metadata. Returns sorted (fragment ordinal, parent ordinal)
/// pairs; malformed or unmapped records are skipped. Every read is bounded.
fn pe_chained_parents(snapshot: &Path, image: &Image, index: &FunctionIndex) -> Vec<(u32, u32)> {
    use crate::function_index::evidence::FRAGMENT;
    if image.info.format != "pe" {
        return Vec::new();
    }
    let fragments: Vec<Function> = (0..index.len())
        .map(|ordinal| index.function(ordinal))
        .filter(|function| function.has_evidence(FRAGMENT))
        .collect();
    chained_parents_of(snapshot, index, fragments)
}

/// The primary function of one x86-64 PE unwind fragment: the function the
/// fragment's chained unwind records name, read as [`pe_chained_parents`]
/// reads them (at most `MAX_UNWIND_CHAIN` records), when that function is
/// not itself a fragment. `None` for a function that is not a fragment, an
/// image that is not PE, and a chain that is malformed, cyclic, or ends at
/// another fragment.
pub(crate) fn pe_chained_primary(
    snapshot: &Path,
    image: &Image,
    index: &FunctionIndex,
    fragment: &Function,
) -> Option<Function> {
    use crate::function_index::evidence::FRAGMENT;
    if image.info.format != "pe" || !fragment.has_evidence(FRAGMENT) {
        return None;
    }
    let (_, parent) = *chained_parents_of(snapshot, index, vec![*fragment]).first()?;
    let parent = index.function(parent as usize);
    (!parent.has_evidence(FRAGMENT)).then_some(parent)
}

/// [`pe_chained_parents`] for the given fragments of a PE image.
fn chained_parents_of(
    snapshot: &Path,
    index: &FunctionIndex,
    fragments: Vec<Function>,
) -> Vec<(u32, u32)> {
    if fragments.is_empty() {
        return Vec::new();
    }
    let Ok(mut file) = std::fs::File::open(snapshot) else {
        return Vec::new();
    };
    let le32 = |bytes: &[u8], at: usize| {
        bytes
            .get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
    };
    let Some(dos) = read_file_at(&mut file, 0, 64) else {
        return Vec::new();
    };
    if &dos[..2] != b"MZ" {
        return Vec::new();
    }
    let Some(pe) = le32(&dos, 0x3c).map(u64::from) else {
        return Vec::new();
    };
    // COFF header (24 bytes with the signature) and a PE32+ optional header.
    let Some(head) = read_file_at(&mut file, pe, 24 + 240) else {
        return Vec::new();
    };
    let machine = u16::from_le_bytes([head[4], head[5]]);
    let sections = u16::from_le_bytes([head[6], head[7]]) as usize;
    let optional_size = u16::from_le_bytes([head[20], head[21]]) as u64;
    let magic = u16::from_le_bytes([head[24], head[25]]);
    if &head[..4] != b"PE\0\0" || machine != 0x8664 || magic != 0x20b || optional_size < 112 + 32 {
        return Vec::new();
    }
    let base = u64::from_le_bytes(head[24 + 24..24 + 32].try_into().unwrap());
    let directories = le32(&head, 24 + 108).unwrap_or(0);
    if directories < 4 {
        return Vec::new();
    }
    let (Some(exception_rva), Some(exception_size)) =
        (le32(&head, 24 + 112 + 24), le32(&head, 24 + 112 + 28))
    else {
        return Vec::new();
    };
    let Some(table) = read_file_at(&mut file, pe + 24 + optional_size, sections.min(96) * 40)
    else {
        return Vec::new();
    };
    let section_rows: Vec<(u64, u64, u64)> = table
        .chunks_exact(40)
        .filter_map(|row| {
            let virtual_size = u64::from(le32(row, 8)?);
            let rva = u64::from(le32(row, 12)?);
            let raw_size = u64::from(le32(row, 16)?);
            let raw = u64::from(le32(row, 20)?);
            let size = if virtual_size == 0 {
                raw_size
            } else {
                virtual_size.min(raw_size)
            };
            Some((rva, size, raw))
        })
        .collect();
    let file_offset = |rva: u64, length: u64| {
        section_rows.iter().find_map(|&(start, size, raw)| {
            (rva >= start && rva.checked_add(length)? <= start + size).then(|| raw + rva - start)
        })
    };
    let rows = (exception_size as usize / 12).min(MAX_EXCEPTION_ROWS);
    let Some(offset) = file_offset(u64::from(exception_rva), rows as u64 * 12) else {
        return Vec::new();
    };
    let Some(directory) = read_file_at(&mut file, offset, rows * 12) else {
        return Vec::new();
    };
    let row_at = |begin: u32| {
        let (mut low, mut high) = (0, rows);
        while low < high {
            let middle = low + (high - low) / 2;
            let start = le32(&directory, middle * 12)?;
            match start.cmp(&begin) {
                std::cmp::Ordering::Less => low = middle + 1,
                std::cmp::Ordering::Greater => high = middle,
                std::cmp::Ordering::Equal => return le32(&directory, middle * 12 + 8),
            }
        }
        None
    };
    let mut pairs = Vec::new();
    for fragment in fragments {
        let Some(begin) = fragment
            .address
            .checked_sub(base)
            .and_then(|rva| u32::try_from(rva).ok())
        else {
            continue;
        };
        let Some(mut unwind) = row_at(begin) else {
            continue;
        };
        let mut root = None;
        for _ in 0..MAX_UNWIND_CHAIN {
            // An odd unwind RVA links to another row instead of a record.
            if unwind & 1 != 0 {
                break;
            }
            let Some(at) = file_offset(u64::from(unwind), 4) else {
                break;
            };
            let Some(header) = read_file_at(&mut file, at, 4) else {
                break;
            };
            if header[0] >> 3 & 4 == 0 {
                break;
            }
            // The chained entry follows the codes, padded to an even count.
            let codes = (u64::from(header[2]) + 1) & !1;
            let Some(entry) = file_offset(u64::from(unwind) + 4 + 2 * codes, 12)
                .and_then(|at| read_file_at(&mut file, at, 12))
            else {
                break;
            };
            let (Some(parent), Some(next)) = (le32(&entry, 0), le32(&entry, 8)) else {
                break;
            };
            root = Some(parent);
            if next == unwind {
                break;
            }
            unwind = next;
        }
        if let Some(parent) = root
            .and_then(|rva| base.checked_add(u64::from(rva)))
            .and_then(|address| index.at_entry(address))
            .filter(|parent| parent.ordinal != fragment.ordinal)
        {
            pairs.push((fragment.ordinal as u32, parent.ordinal as u32));
        }
    }
    pairs.sort_unstable();
    pairs
}

fn directory(root: &Path, binary_id: &str, create: bool) -> Result<PathBuf> {
    object_directory(root, binary_id, create)
}

fn open(loaded: Loaded, binary_id: &str, function_index_id: &str) -> Result<QuickRefs> {
    let header: QuickRefsHeader =
        serde_json::from_slice(loaded.section(0)).context("quick reference header")?;
    ensure!(
        header.schema_version == QUICK_REFS_SCHEMA_VERSION && header.profile == QUICK_REFS_PROFILE,
        "quick reference index has another schema or profile"
    );
    ensure!(
        header.binary_id == binary_id && header.function_index_id == function_index_id,
        "quick reference index belongs to another binary or function index"
    );
    let rows = loaded.section(1).len() / ROW_BYTES;
    ensure!(
        loaded.section(1).len() == rows * ROW_BYTES
            && loaded.section(2).len() == rows * 4
            && rows == header.coverage.references,
        "quick reference tables do not match their header"
    );
    let order = loaded.section(2);
    ensure!(
        (0..rows).all(|position| (u32_at(order, position * 4) as usize) < rows),
        "quick reference order table is out of range"
    );
    let chained = loaded.section(4);
    let functions = header.coverage.function_count as u64;
    ensure!(
        chained.len() % 8 == 0
            && (0..chained.len() / 8).all(|pair| {
                u64::from(u32_at(chained, pair * 8)) < functions
                    && u64::from(u32_at(chained, pair * 8 + 4)) < functions
                    && (pair == 0 || u32_at(chained, pair * 8 - 8) < u32_at(chained, pair * 8))
            }),
        "quick reference chained-parent table is malformed"
    );
    Ok(QuickRefs {
        loaded,
        header,
        rows,
    })
}

#[allow(clippy::large_enum_variant)]
pub enum Stored {
    Ready(QuickRefs),
    Absent,
    Damaged(String),
}

#[cfg(all(test, windows))]
thread_local! {
    static BEFORE_ADMISSION: std::cell::RefCell<Option<Box<dyn FnOnce(&Path, &std::fs::File)>>> =
        std::cell::RefCell::new(None);
}

/// Load the published index if it exists, verifies, and was built for this
/// function index.
pub fn load(root: &Path, binary_id: &str, function_index_id: &str) -> Result<Stored> {
    let idx_root = crate::overlay::effective_index_root(root, binary_id)?;
    let Ok(directory) = directory(&idx_root, binary_id, false) else {
        return Ok(Stored::Absent);
    };
    let path = directory.join(FILE_NAME);
    let read = nav_file::read_with_admission(&path, MAGIC, MAX_INDEX_BYTES, |opened| {
        #[cfg(all(test, windows))]
        BEFORE_ADMISSION.with(|hook| {
            if let Some(hook) = hook.borrow_mut().take() {
                hook(&path, opened);
            }
        });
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
        ReadOutcome::Loaded(loaded) => match open(loaded, binary_id, function_index_id) {
            Ok(index) => Stored::Ready(index),
            Err(error) => Stored::Damaged(format!("{error:#}")),
        },
    })
}

fn load_after_publish(mut read: impl FnMut() -> Result<Stored>) -> Result<QuickRefs> {
    let mut retries = 0;
    let mut first_absent = None;
    loop {
        match read()? {
            Stored::Ready(index) => return Ok(index),
            Stored::Damaged(reason) => {
                anyhow::bail!("published quick reference index is unreadable: {reason}")
            }
            Stored::Absent => {
                let since = first_absent.get_or_insert_with(Instant::now);
                if retries >= 32 || since.elapsed() >= std::time::Duration::from_millis(250) {
                    anyhow::bail!("quick reference index disappeared after it was published");
                }
                retries += 1;
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }
}

/// Rows found so far by an unfinished scan.
pub struct PartialRows {
    rows: Vec<u8>,
    pub coverage: Coverage,
}

impl PartialRows {
    /// Rows whose target is in `start..end`. One pass over the rows.
    pub fn references_to(&self, start: u64, end: u64, limit: usize) -> Vec<Row> {
        (0..self.rows.len() / ROW_BYTES)
            .map(|ordinal| Row::decode(&self.rows, ordinal * ROW_BYTES))
            .filter(|row| row.target >= start && row.target < end)
            .take(limit)
            .collect()
    }
}

pub enum BuildOutcome {
    Ready(QuickRefs),
    /// The deadline passed. The scan state is saved and the next build
    /// continues from it.
    Preparing {
        fraction: f64,
        partial: PartialRows,
    },
}

#[derive(Serialize, Deserialize)]
struct PartialHeader {
    binary_id: String,
    function_index_id: String,
    profile: String,
    next_function: usize,
    coverage: Coverage,
}

/// Mapped, file-backed address ranges of an image.
struct Layout {
    /// `(start, end, executable)`, sorted by start.
    mapped: Vec<(u64, u64, bool)>,
    /// Immediates are tested only when no mapping starts below 64 KiB:
    /// with a low base every small constant would look like an address.
    immediates: bool,
}

impl Layout {
    fn new(image: &Image) -> Self {
        let mut mapped: Vec<(u64, u64, bool)> = image
            .info
            .segments
            .iter()
            .filter_map(|segment| {
                let size = segment.file_size.min(segment.memory_size);
                let end = segment.address.checked_add(size)?;
                (size != 0).then_some((segment.address, end, segment.executable))
            })
            .collect();
        mapped.sort_unstable();
        let immediates = mapped.first().is_some_and(|first| first.0 >= 0x1_0000);
        Self { mapped, immediates }
    }

    fn is_mapped(&self, address: u64) -> bool {
        self.mapped
            .iter()
            .any(|(start, end, _)| address >= *start && address < *end)
    }
}

struct Scan<'a> {
    layout: &'a Layout,
    rows: &'a mut Vec<u8>,
    /// Length operands seen beside a computed address, [`LENGTH_BYTES`]
    /// each: the address, then the length.
    lengths: &'a mut Vec<u8>,
    coverage: &'a mut Coverage,
    function: u32,
    start: u64,
    end: u64,
}

/// An address and a `u32` length.
const LENGTH_BYTES: usize = 12;
/// Length operands kept in all.
const MAX_LENGTHS: usize = 4 * 1024 * 1024;
/// Instructions after a computed address within which the next argument
/// register may receive its length.
const LENGTH_WINDOW: u32 = 4;

/// Go passes a string as a pointer and a length in consecutive integer
/// argument registers (the Go internal ABI, `ABIInternal`). On AMD64 they
/// are RAX, RBX, RCX, RDI, RSI, R8, R9, R10, R11.
fn go_amd64_next_argument(register: Register) -> Option<Register> {
    const ORDER: [Register; 9] = [
        Register::RAX,
        Register::RBX,
        Register::RCX,
        Register::RDI,
        Register::RSI,
        Register::R8,
        Register::R9,
        Register::R10,
        Register::R11,
    ];
    let position = ORDER.iter().position(|known| *known == register)?;
    ORDER.get(position + 1).copied()
}

impl Scan<'_> {
    /// Note that `length` was loaded beside the address `target`.
    fn length(&mut self, target: u64, length: u64) {
        if length == 0 || length > MAX_ANCHORED_TEXT_BYTES as u64 || !self.layout.is_mapped(target)
        {
            return;
        }
        if self.lengths.len() / LENGTH_BYTES >= MAX_LENGTHS {
            return;
        }
        self.lengths.extend_from_slice(&target.to_le_bytes());
        self.lengths
            .extend_from_slice(&(length as u32).to_le_bytes());
    }

    fn push(&mut self, kind: RefKind, source: u64, target: u64, size: usize) {
        if self.rows.len() / ROW_BYTES >= MAX_ROWS {
            self.coverage.row_limit_reached = true;
            return;
        }
        match kind {
            RefKind::Call => self.coverage.calls += 1,
            RefKind::IndirectCallSlot | RefKind::IndirectJumpSlot => {
                self.coverage.slot_transfers += 1
            }
            RefKind::Jump | RefKind::ConditionalBranch | RefKind::SelfJump => {}
            RefKind::DataPointer => self.coverage.data_pointers += 1,
            _ => self.coverage.data_references += 1,
        }
        Row {
            target,
            source,
            function: (self.function != NO_FUNCTION).then_some(self.function),
            kind,
            size: size.min(255) as u8,
        }
        .encode(self.rows);
    }

    /// Record a direct transfer. Jumps and branches inside the function are
    /// control flow of the function itself, not references to another place.
    /// One back to the function's own entry is kept as a self jump: the
    /// entry is an address callers name, so its references include it.
    fn transfer(&mut self, kind: RefKind, source: u64, target: u64, size: usize) {
        if kind != RefKind::Call && target >= self.start && target < self.end {
            if target == self.start && self.function != NO_FUNCTION {
                self.push(RefKind::SelfJump, source, target, size);
            }
            return;
        }
        if !self.layout.is_mapped(target) {
            self.coverage.unmapped_targets += 1;
            return;
        }
        self.push(kind, source, target, size);
    }

    fn data(&mut self, kind: RefKind, source: u64, target: u64, size: usize) {
        if self.layout.is_mapped(target) {
            self.push(kind, source, target, size);
        }
    }
}

/// The statically known address of an x86 memory operand: RIP-relative, or
/// a bare displacement with no base, index, or thread segment.
fn x86_static_memory(instruction: &Instruction) -> Option<u64> {
    let has_memory =
        (0..instruction.op_count()).any(|op| instruction.op_kind(op) == OpKind::Memory);
    if !has_memory {
        return None;
    }
    if instruction.is_ip_rel_memory_operand() {
        return Some(instruction.ip_rel_memory_address());
    }
    (instruction.memory_base() == Register::None
        && instruction.memory_index() == Register::None
        && !matches!(instruction.memory_segment(), Register::FS | Register::GS))
    .then(|| instruction.memory_displacement64())
}

fn scan_x86(
    scan: &mut Scan<'_>,
    window: &mut CodeWindow<'_>,
    bits: u32,
    info: &mut InstructionInfoFactory,
) -> bool {
    let mut cursor = scan.start;
    let mut instruction = Instruction::default();
    // The register a `lea` last loaded an address into, the address, and
    // the instruction count then.
    let mut address_register: Option<(Register, u64, u32)> = None;
    let mut count = 0_u32;
    while cursor < scan.end {
        let want = (scan.end - cursor).min(CodeWindow::BYTES as u64) as usize;
        let chunk = window.get(cursor, want);
        if chunk.is_empty() {
            return cursor != scan.start;
        }
        // A chunk shorter than asked for ends at the end of its mapping.
        let last = chunk.len() < want || chunk.len() as u64 >= scan.end - cursor;
        let mut decoder = Decoder::with_ip(bits, chunk, cursor, DecoderOptions::NONE);
        let before = cursor;
        while decoder.can_decode() {
            if !last && chunk.len() - decoder.position() < X86_MAX_INSTRUCTION {
                break;
            }
            decoder.decode_out(&mut instruction);
            scan.coverage.instructions_decoded += 1;
            cursor = decoder.ip();
            if instruction.is_invalid() {
                scan.coverage.invalid_instructions += 1;
                continue;
            }
            let source = instruction.ip();
            let size = instruction.len();
            count = count.wrapping_add(1);
            if bits == 64 {
                if let Some((register, address, at)) = address_register
                    && count.wrapping_sub(at) <= LENGTH_WINDOW
                    && instruction.mnemonic() == Mnemonic::Mov
                    && instruction.op_count() == 2
                    && instruction.op0_kind() == OpKind::Register
                    && go_amd64_next_argument(register)
                        == Some(instruction.op0_register().full_register())
                {
                    let length = match instruction.op1_kind() {
                        OpKind::Immediate32 => Some(u64::from(instruction.immediate32())),
                        OpKind::Immediate32to64 => {
                            u64::try_from(instruction.immediate32to64()).ok()
                        }
                        OpKind::Immediate64 => Some(instruction.immediate64()),
                        _ => None,
                    };
                    if let Some(length) = length {
                        scan.length(address, length);
                    }
                    address_register = None;
                }
                if instruction.mnemonic() == Mnemonic::Lea
                    && instruction.op0_kind() == OpKind::Register
                    && let Some(address) = x86_static_memory(&instruction)
                {
                    address_register =
                        Some((instruction.op0_register().full_register(), address, count));
                }
            }
            let near = matches!(
                instruction.op0_kind(),
                OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
            );
            match instruction.flow_control() {
                FlowControl::Call if near => scan.transfer(
                    RefKind::Call,
                    source,
                    instruction.near_branch_target(),
                    size,
                ),
                FlowControl::UnconditionalBranch if near => scan.transfer(
                    RefKind::Jump,
                    source,
                    instruction.near_branch_target(),
                    size,
                ),
                FlowControl::ConditionalBranch if near => scan.transfer(
                    RefKind::ConditionalBranch,
                    source,
                    instruction.near_branch_target(),
                    size,
                ),
                FlowControl::IndirectCall => {
                    if let Some(slot) = x86_static_memory(&instruction) {
                        scan.data(RefKind::IndirectCallSlot, source, slot, size);
                    }
                }
                FlowControl::IndirectBranch => {
                    if let Some(slot) = x86_static_memory(&instruction) {
                        scan.data(RefKind::IndirectJumpSlot, source, slot, size);
                    }
                }
                _ => {
                    if let Some(address) = x86_static_memory(&instruction) {
                        let kind = if instruction.mnemonic() == Mnemonic::Lea {
                            RefKind::DataAddress
                        } else {
                            match info
                                .info(&instruction)
                                .used_memory()
                                .first()
                                .map(|memory| memory.access())
                            {
                                Some(OpAccess::Write | OpAccess::CondWrite) => RefKind::DataWrite,
                                Some(OpAccess::ReadWrite | OpAccess::ReadCondWrite) => {
                                    RefKind::DataReadWrite
                                }
                                Some(OpAccess::Read | OpAccess::CondRead) => RefKind::DataRead,
                                _ => RefKind::DataAddress,
                            }
                        };
                        scan.data(kind, source, address, size);
                    }
                    if scan.layout.immediates {
                        for op in 0..instruction.op_count() {
                            let value = match instruction.op_kind(op) {
                                OpKind::Immediate32 => u64::from(instruction.immediate32()),
                                OpKind::Immediate64 => instruction.immediate64(),
                                OpKind::Immediate32to64 => {
                                    let value = instruction.immediate32to64();
                                    if value < 0 {
                                        continue;
                                    }
                                    value as u64
                                }
                                _ => continue,
                            };
                            scan.data(RefKind::ImmediateAddress, source, value, size);
                        }
                    }
                }
            }
        }
        scan.coverage.bytes_decoded += cursor - before;
        if cursor == before {
            // The tail is shorter than one instruction.
            break;
        }
    }
    true
}

fn sign_extend(value: u32, bits: u32) -> i64 {
    (i64::from(value) << (64 - bits)) >> (64 - bits)
}

/// Forget the registers a call does not preserve: x0 to x18 and the link
/// register (Procedure Call Standard for the Arm 64-bit Architecture, 6.1.1).
fn clear_caller_saved(pages: &mut Pages) {
    for page in &mut pages[..=18] {
        *page = None;
    }
    pages[30] = None;
}

/// Page address held by each register after an `adrp`, with its age.
type Pages = [Option<(u64, u32)>; 32];

/// Remember the page registers a forward branch inside the function carries
/// to its target. The decode is linear, so without this a block that is
/// reached only by a branch would see the registers as the instructions
/// before it left them: after a return, as unknown.
fn carry_to(pending: &mut Vec<(u64, Pages)>, scan: &Scan<'_>, pc: u64, target: u64, pages: &Pages) {
    if target > pc
        && target < scan.end
        && pending.len() < MAX_PENDING_JOINS
        && pages.iter().any(Option::is_some)
    {
        pending.push((target, *pages));
    }
}

/// Merge the registers carried to `pc` by earlier branches into the current
/// ones. A register is known when any way of reaching `pc` sets it, and
/// unknown when two ways disagree.
fn join_at(pending: &mut Vec<(u64, Pages)>, pc: u64, pages: &mut Pages) {
    let mut index = 0;
    while index < pending.len() {
        if pending[index].0 > pc {
            index += 1;
            continue;
        }
        let (target, carried) = pending.swap_remove(index);
        if target != pc {
            // Not an instruction boundary of this decode.
            continue;
        }
        for (current, carried) in pages.iter_mut().zip(carried) {
            match (*current, carried) {
                (None, Some(_)) => *current = carried,
                (Some((here, _)), Some((there, _))) if here != there => *current = None,
                _ => {}
            }
        }
    }
}

/// The constant an A64 instruction moves into its destination register:
/// `movz` with no shift (`sf 10 100101 00 imm16 Rd`), or `orr` (immediate)
/// with the zero register as its source (`sf 01 100100 N immr imms 11111
/// Rd`), whose immediate is the `DecodeBitMasks` value of N:immr:imms.
fn moved_constant(word: u32) -> Option<u64> {
    if word & 0x7fe0_0000 == 0x5280_0000 {
        return Some(u64::from((word >> 5) & 0xffff));
    }
    if word & 0x7f80_0000 != 0x3200_0000 || (word >> 5) & 31 != 31 {
        return None;
    }
    let wide = word >> 31 == 1;
    let n = (word >> 22) & 1;
    if !wide && n == 1 {
        // Reserved: a 32-bit operation with a 64-bit element.
        return None;
    }
    let immr = (word >> 16) & 63;
    let imms = (word >> 10) & 63;
    // The element size is 2^len, len the highest set bit of N:NOT(imms).
    let len = ((n << 6) | (!imms & 63)).checked_ilog2()?;
    if len == 0 {
        return None;
    }
    let size = 1_u32 << len;
    let levels = size - 1;
    let (ones, rotate) = (imms & levels, immr & levels);
    if ones == levels {
        // Reserved: an element of all ones.
        return None;
    }
    let element_mask = if size == 64 {
        u64::MAX
    } else {
        (1_u64 << size) - 1
    };
    let run = (1_u64 << (ones + 1)) - 1;
    let element = if rotate == 0 {
        run
    } else {
        ((run >> rotate) | (run << (size - rotate))) & element_mask
    };
    let width = if wide { 64 } else { 32 };
    Some(
        (0..width)
            .step_by(size as usize)
            .fold(0, |value, shift| value | (element << shift)),
    )
}

fn scan_aarch64(scan: &mut Scan<'_>, window: &mut CodeWindow<'_>) -> bool {
    let mut pages: Pages = [None; 32];
    let mut pending: Vec<(u64, Pages)> = Vec::new();
    let mut cursor = scan.start & !3;
    let mut count = 0_u32;
    // The register an `adrp` and `add` pair last put an address in, the
    // address, and the instruction count then.
    let mut address_register: Option<(usize, u64, u32)> = None;
    while cursor < scan.end {
        let want = (scan.end - cursor).min(CodeWindow::BYTES as u64) as usize;
        let chunk = window.get(cursor, want);
        if chunk.len() < 4 {
            return cursor != scan.start;
        }
        let words = chunk.len() / 4;
        for index in 0..words {
            let pc = cursor + 4 * index as u64;
            let word = u32::from_le_bytes(chunk[index * 4..index * 4 + 4].try_into().unwrap());
            count += 1;
            scan.coverage.instructions_decoded += 1;
            if !pending.is_empty() {
                join_at(&mut pending, pc, &mut pages);
            }
            let rd = (word & 31) as usize;
            let rn = ((word >> 5) & 31) as usize;
            // A constant moved into the register after the one that got an
            // address: the Go internal ABI's string length (pointer in Rn,
            // length in Rn+1). Go's assembler moves a constant with `movz`
            // unless its bits form a logical immediate, as 1, 2, 3, 4, 8,
            // 16, 24, 28, 30, 32 and 64 do: then with `orr rd, zr, #imm`.
            if let Some(constant) = moved_constant(word)
                && let Some((register, address, at)) = address_register
            {
                if rd == register + 1 && count - at <= LENGTH_WINDOW {
                    scan.length(address, constant);
                }
                address_register = None;
            }
            // Register 31 is the stack pointer or the zero register, never
            // a register that holds a page address.
            let live = |pages: &Pages, register: usize| {
                pages[register]
                    .filter(|(_, at)| register != 31 && count - at <= ADRP_WINDOW)
                    .map(|(page, _)| page)
            };
            if word & 0x7c00_0000 == 0x1400_0000 {
                // b and bl: imm26 words from this instruction.
                let target = pc.wrapping_add_signed(sign_extend(word & 0x03ff_ffff, 26) << 2);
                if word >> 31 == 1 {
                    scan.transfer(RefKind::Call, pc, target, 4);
                    clear_caller_saved(&mut pages);
                } else {
                    scan.transfer(RefKind::Jump, pc, target, 4);
                    carry_to(&mut pending, scan, pc, target, &pages);
                    pages = [None; 32];
                }
            } else if word & 0x9f00_0000 == 0x9000_0000 {
                let immediate = (((word >> 5) & 0x7ffff) << 2) | ((word >> 29) & 3);
                let page = (pc & !0xfff).wrapping_add_signed(sign_extend(immediate, 21) << 12);
                pages[rd] = (rd != 31).then_some((page, count));
            } else if word & 0x9f00_0000 == 0x1000_0000 {
                let immediate = (((word >> 5) & 0x7ffff) << 2) | ((word >> 29) & 3);
                scan.data(
                    RefKind::DataAddress,
                    pc,
                    pc.wrapping_add_signed(sign_extend(immediate, 21)),
                    4,
                );
                pages[rd] = None;
            } else if word & 0xffc0_0000 == 0x9100_0000 {
                // add xd, xn, #imm12 without shift.
                if let Some(page) = live(&pages, rn) {
                    let target = page.wrapping_add(u64::from((word >> 10) & 0xfff));
                    scan.data(RefKind::DataAddress, pc, target, 4);
                    if rd < 30 {
                        address_register = Some((rd, target, count));
                    }
                }
                pages[rd] = None;
            } else if word & 0x3b00_0000 == 0x3900_0000 {
                // Load or store with an unsigned scaled offset.
                let vector = word & 0x0400_0000 != 0;
                let opc = (word >> 22) & 3;
                let scale = if vector && opc >= 2 { 4 } else { word >> 30 };
                if let Some(page) = live(&pages, rn) {
                    let target = page.wrapping_add(u64::from((word >> 10) & 0xfff) << scale);
                    // opc 0 stores. A 128-bit vector store is opc 2.
                    let kind = if opc == 0 || (vector && opc == 2) {
                        RefKind::DataWrite
                    } else {
                        RefKind::DataRead
                    };
                    scan.data(kind, pc, target, 4);
                }
                if !vector && opc != 0 {
                    pages[rd] = None;
                }
            } else if word & 0x3b00_0000 == 0x1800_0000 {
                // Literal load: imm19 words from this instruction.
                let target = pc.wrapping_add_signed(sign_extend((word >> 5) & 0x7ffff, 19) << 2);
                scan.data(RefKind::DataRead, pc, target, 4);
                if word & 0x0400_0000 == 0 {
                    pages[rd] = None;
                }
            } else if word & 0xff00_0010 == 0x5400_0000 || word & 0x7e00_0000 == 0x3400_0000 {
                // b.cond, cbz, cbnz.
                let target = pc.wrapping_add_signed(sign_extend((word >> 5) & 0x7ffff, 19) << 2);
                scan.transfer(RefKind::ConditionalBranch, pc, target, 4);
                carry_to(&mut pending, scan, pc, target, &pages);
            } else if word & 0x7e00_0000 == 0x3600_0000 {
                // tbz, tbnz.
                let target = pc.wrapping_add_signed(sign_extend((word >> 5) & 0x3fff, 14) << 2);
                scan.transfer(RefKind::ConditionalBranch, pc, target, 4);
                carry_to(&mut pending, scan, pc, target, &pages);
            } else if word & 0xfe00_0000 == 0xd600_0000 {
                // Branches through a register, with and without pointer
                // authentication: br, blr, ret, braa, blraa, retab. A call
                // (opc 1) preserves the callee-saved registers. After a
                // return or a computed jump no register is known.
                if (word >> 21) & 3 == 1 {
                    clear_caller_saved(&mut pages);
                } else {
                    pages = [None; 32];
                }
            } else if word & 0x3a00_0000 == 0x2800_0000 {
                // Load or store pair. A load writes Rt and Rt2, and the
                // pre- and post-indexed forms (bit 23) write the base.
                let second = ((word >> 10) & 31) as usize;
                let vector = word & 0x0400_0000 != 0;
                if word & 0x0040_0000 != 0 && !vector {
                    pages[rd] = None;
                    pages[second] = None;
                }
                if word & 0x0080_0000 != 0 {
                    pages[rn] = None;
                }
            } else if word & 0x3b00_0000 == 0x3800_0000 {
                // Load or store with an unscaled, indexed, or register
                // offset, and atomic memory operations. The pre- and
                // post-indexed forms write the base: bit 10 set with bit 21
                // clear, or with bit 11 set in the authenticated loads.
                if word & 0x0000_0400 != 0 && (word & 0x0020_0000 == 0 || word & 0x0000_0800 != 0) {
                    pages[rn] = None;
                }
                if word & 0x0400_0000 == 0 {
                    pages[rd] = None;
                }
            } else if word & 0x3f00_0000 == 0x0800_0000 {
                // Exclusive and compare-and-swap forms also write the status
                // or compare register (Rs, and Rs+1 for a pair) and Rt2.
                let status = ((word >> 16) & 31) as usize;
                pages[status] = None;
                pages[(status + 1) & 31] = None;
                pages[((word >> 10) & 31) as usize] = None;
                pages[rd] = None;
            } else {
                pages[rd] = None;
            }
        }
        scan.coverage.bytes_decoded += 4 * words as u64;
        cursor += 4 * words as u64;
    }
    true
}

/// A linear decode of one RISC-V function: direct transfers (`jal`, branches,
/// and `jalr` paired with the `auipc` right before it) and data addresses
/// formed by `auipc` or `lui` and a later `addi`, load or store of the same
/// register within [`RISCV_PAIR_WINDOW`] instructions, with no write of that
/// register between. Every transfer ends the pairs.
fn scan_riscv(scan: &mut Scan<'_>, window: &mut CodeWindow<'_>, xlen: crate::riscv::Xlen) -> bool {
    const RISCV_PAIR_WINDOW: u32 = 8;
    let mut upper: [Option<(u64, u32)>; 32] = [None; 32];
    let mut pairing = crate::riscv::Pairing::default();
    let mut count = 0_u32;
    let mut cursor = scan.start & !1;
    while cursor < scan.end {
        let want = (scan.end - cursor).min(CodeWindow::BYTES as u64) as usize;
        let chunk = window.get(cursor, want);
        if chunk.len() < 2 {
            return cursor != scan.start;
        }
        let last = chunk.len() < want || chunk.len() as u64 >= scan.end - cursor;
        let mut at = 0_usize;
        let before = cursor;
        while at + 2 <= chunk.len() {
            let rest = &chunk[at..];
            if !last && rest.len() < 4 {
                break;
            }
            let pc = cursor;
            let (decoded, size) = crate::riscv::decode(xlen, pc, rest);
            let size = size.clamp(2, rest.len().max(2)).min(4);
            at += size;
            cursor += size as u64;
            count += 1;
            scan.coverage.instructions_decoded += 1;
            let Some(mut instruction) = decoded else {
                scan.coverage.invalid_instructions += 1;
                pairing = crate::riscv::Pairing::default();
                upper = [None; 32];
                continue;
            };
            pairing.observe(xlen, pc, &mut instruction);
            let mask = |value: u64| match xlen {
                crate::riscv::Xlen::Rv32 => value & 0xffff_ffff,
                crate::riscv::Xlen::Rv64 => value,
            };
            let live = upper[usize::from(instruction.rs1 & 31)]
                .filter(|&(_, at)| instruction.rs1 != 0 && count - at <= RISCV_PAIR_WINDOW)
                .map(|(value, _)| value);
            let data = match instruction.mnemonic {
                "addi" if instruction.rd != 0 => Some(RefKind::DataAddress),
                "lb" | "lh" | "lw" | "ld" | "lbu" | "lhu" | "lwu" | "flw" | "fld" => {
                    Some(RefKind::DataRead)
                }
                "sb" | "sh" | "sw" | "sd" | "fsw" | "fsd" => Some(RefKind::DataWrite),
                _ => None,
            };
            if let (Some(kind), Some(value), 4) = (data, live, size) {
                scan.data(
                    kind,
                    pc,
                    mask(value.wrapping_add_signed(instruction.imm)),
                    size,
                );
            }
            if let Some(target) = instruction.target {
                match instruction.flow {
                    FlowControl::Call => scan.transfer(RefKind::Call, pc, target, size),
                    FlowControl::UnconditionalBranch => {
                        scan.transfer(RefKind::Jump, pc, target, size)
                    }
                    FlowControl::ConditionalBranch => {
                        scan.transfer(RefKind::ConditionalBranch, pc, target, size)
                    }
                    _ => {}
                }
            }
            if instruction.flow != FlowControl::Next {
                upper = [None; 32];
                continue;
            }
            let rd = usize::from(instruction.rd);
            if rd != 0 && rd < 32 {
                upper[rd] = match instruction.mnemonic {
                    "auipc" => Some((mask(pc.wrapping_add_signed(instruction.imm)), count)),
                    "lui" => Some((mask(instruction.imm as u64), count)),
                    _ => None,
                };
            }
        }
        scan.coverage.bytes_decoded += cursor - before;
        if cursor == before {
            break;
        }
    }
    true
}

/// A linear decode of one PowerPC function: direct transfers (`b`, `bl`,
/// `bc`), and data addresses formed by `lis` (or `addis` from the TOC
/// pointer r2) with a later `addi`, load or store of the same register
/// within [`POWER_PAIR_WINDOW`] instructions, by r2-relative `addi`, loads
/// and stores when the image's TOC is known, and by PC-relative prefixed
/// instructions. Every transfer ends the pairs.
fn scan_power(
    scan: &mut Scan<'_>,
    window: &mut CodeWindow<'_>,
    variant: crate::power::Variant,
    toc: Option<u64>,
    call_target: &dyn Fn(u64) -> u64,
) -> bool {
    use crate::power::Op;
    const POWER_PAIR_WINDOW: u32 = 8;
    let mut upper: [Option<(u64, u32)>; 32] = [None; 32];
    let mut count = 0_u32;
    let mut cursor = scan.start & !3;
    while cursor < scan.end {
        let want = (scan.end - cursor).min(CodeWindow::BYTES as u64) as usize;
        let chunk = window.get(cursor, want);
        if chunk.len() < 4 {
            return cursor != scan.start;
        }
        let last = chunk.len() as u64 >= scan.end - cursor;
        let before = cursor;
        let mut at = 0_usize;
        while at + 4 <= chunk.len() {
            let rest = &chunk[at..];
            if !last && rest.len() < 8 {
                break;
            }
            let pc = cursor;
            let (decoded, size) = crate::power::decode(variant, pc, rest);
            let size = size.clamp(4, 8).min(rest.len());
            at += size;
            cursor += size as u64;
            count += 1;
            scan.coverage.instructions_decoded += 1;
            let Some(instruction) = decoded else {
                scan.coverage.invalid_instructions += 1;
                upper = [None; 32];
                continue;
            };
            if let Some(target) = instruction.target {
                match crate::power::flow_control(instruction.flow) {
                    FlowControl::Call => {
                        scan.transfer(RefKind::Call, pc, call_target(target), size)
                    }
                    FlowControl::UnconditionalBranch => {
                        scan.transfer(RefKind::Jump, pc, target, size)
                    }
                    FlowControl::ConditionalBranch => {
                        scan.transfer(RefKind::ConditionalBranch, pc, target, size)
                    }
                    _ => {}
                }
            }
            if instruction.flow != crate::power::Flow::Next {
                upper = [None; 32];
                continue;
            }
            let ops = instruction.operands();
            let live = |register: u8| {
                if register == 2 && toc.is_some() {
                    return toc;
                }
                upper[usize::from(register & 31)]
                    .filter(|&(_, at)| register != 0 && count - at <= POWER_PAIR_WINDOW)
                    .map(|(value, _)| value)
            };
            let m = instruction.mnemonic;
            let store = m.starts_with("st") || m.starts_with("pst");
            let load = m.starts_with('l') || m.starts_with("pl");
            match (m, ops) {
                ("lis", [Op::R(rt), Op::Imm(hi)]) => {
                    upper[usize::from(*rt)] = Some((variant.wrap((*hi << 16) as u64), count));
                    continue;
                }
                ("addis", [Op::R(rt), Op::R(ra), Op::Imm(hi)]) => {
                    let base = live(*ra);
                    upper[usize::from(*rt)] =
                        base.map(|base| (variant.wrap(base.wrapping_add_signed(*hi << 16)), count));
                    continue;
                }
                ("addi", [Op::R(_), Op::R(ra), Op::Imm(lo)]) => {
                    if let Some(base) = live(*ra) {
                        scan.data(
                            RefKind::DataAddress,
                            pc,
                            variant.wrap(base.wrapping_add_signed(*lo)),
                            size,
                        );
                    }
                }
                ("paddi", [Op::R(_), _, Op::Imm(d), Op::Imm(1)]) => {
                    scan.data(RefKind::DataAddress, pc, pc.wrapping_add_signed(*d), size);
                }
                (_, [_, Op::Mem(d, base), Op::Imm(1)]) if size == 8 && (load || store) => {
                    let _ = base;
                    let kind = if store {
                        RefKind::DataWrite
                    } else {
                        RefKind::DataRead
                    };
                    scan.data(kind, pc, pc.wrapping_add_signed(*d), size);
                }
                (_, [_, Op::Mem(d, base)]) if (load || store) && *base != 0 => {
                    if let Some(value) = live(*base) {
                        let kind = if store {
                            RefKind::DataWrite
                        } else {
                            RefKind::DataRead
                        };
                        scan.data(kind, pc, variant.wrap(value.wrapping_add_signed(*d)), size);
                    }
                }
                _ => {}
            }
            // The first register operand of other forms is (or may be) a
            // destination: forget the address it held.
            if !store && let Some(Op::R(rt)) = ops.first() {
                upper[usize::from(*rt & 31)] = None;
            }
        }
        scan.coverage.bytes_decoded += cursor - before;
        if cursor == before {
            break;
        }
    }
    true
}

/// A linear decode of one SPARC function: direct transfers (`call`,
/// branches) and data addresses formed by `sethi` with a later `or`/`add`,
/// load or store of the same register within [`SPARC_PAIR_WINDOW`]
/// instructions (`%hi`/`%lo` pairs). A transfer ends the pairs after its
/// delay slot.
fn scan_sparc(
    scan: &mut Scan<'_>,
    window: &mut CodeWindow<'_>,
    variant: crate::sparc::Variant,
) -> bool {
    const SPARC_PAIR_WINDOW: u32 = 8;
    let mut upper: [Option<(u64, u32)>; 32] = [None; 32];
    let mut count = 0_u32;
    let mut clear_after = None;
    let mut cursor = scan.start & !3;
    while cursor < scan.end {
        let want = (scan.end - cursor).min(CodeWindow::BYTES as u64) as usize;
        let chunk = window.get(cursor, want);
        if chunk.len() < 4 {
            return cursor != scan.start;
        }
        let before = cursor;
        for raw in chunk.chunks_exact(4) {
            let pc = cursor;
            cursor += 4;
            count += 1;
            scan.coverage.instructions_decoded += 1;
            if clear_after == Some(pc) {
                upper = [None; 32];
                clear_after = None;
            }
            let word = u32::from_be_bytes(raw.try_into().expect("four bytes"));
            let Some(instruction) = crate::sparc::decode_word(variant, pc, word) else {
                scan.coverage.invalid_instructions += 1;
                upper = [None; 32];
                continue;
            };
            if let Some(target) = instruction.target {
                match instruction.flow {
                    crate::sparc::Flow::Call => scan.transfer(RefKind::Call, pc, target, 4),
                    crate::sparc::Flow::Branch => scan.transfer(RefKind::Jump, pc, target, 4),
                    crate::sparc::Flow::Conditional => {
                        scan.transfer(RefKind::ConditionalBranch, pc, target, 4)
                    }
                    _ => {}
                }
            }
            if instruction.flow != crate::sparc::Flow::Next {
                // The delay slot still runs with the registers as they are.
                clear_after = Some(variant.wrap(pc.wrapping_add(8)));
            }
            let rd = ((word >> 25) & 31) as usize;
            let rs1 = ((word >> 14) & 31) as usize;
            let immediate = word & (1 << 13) != 0;
            let simm13 = i64::from(((word & 0x1fff) << 19) as i32 >> 19);
            let live = |register: usize| {
                upper[register]
                    .filter(|&(_, at)| register != 0 && count - at <= SPARC_PAIR_WINDOW)
                    .map(|(value, _)| value)
            };
            match word >> 30 {
                // sethi %hi(x), rd
                0 if (word >> 22) & 7 == 4 => {
                    if rd != 0 {
                        upper[rd] = Some((u64::from(word & 0x3f_ffff) << 10, count));
                    }
                    continue;
                }
                2 => {
                    let op3 = (word >> 19) & 63;
                    if immediate
                        && matches!(op3, 0x00 | 0x02)
                        && let Some(base) = live(rs1)
                    {
                        scan.data(
                            RefKind::DataAddress,
                            pc,
                            variant.wrap(base.wrapping_add_signed(simm13)),
                            4,
                        );
                    }
                    if !matches!(op3, 0x38..=0x3a) {
                        upper[rd] = None;
                    }
                }
                3 => {
                    let op3 = (word >> 19) & 63;
                    let store = matches!(op3, 0x04..=0x07 | 0x0e | 0x24..=0x27);
                    if immediate && let Some(base) = live(rs1) {
                        let kind = if store {
                            RefKind::DataWrite
                        } else {
                            RefKind::DataRead
                        };
                        scan.data(kind, pc, variant.wrap(base.wrapping_add_signed(simm13)), 4);
                    }
                    if !store && op3 < 0x20 {
                        upper[rd] = None;
                    }
                }
                _ => {}
            }
        }
        scan.coverage.bytes_decoded += cursor - before;
        if cursor == before {
            break;
        }
    }
    true
}

/// A linear decode of one AVR function: direct transfers (`rjmp`, `rcall`,
/// `jmp`, `call`, branches, skips), `lds`/`sts` data addresses and `ldi`
/// pairs that load a pointer register (X, Y or Z) within
/// [`AVR_PAIR_WINDOW`] instructions. Data addresses are reported at the
/// ELF's data VMA (`crate::avr::DATA_VMA` + the data-space address).
fn scan_avr(scan: &mut Scan<'_>, window: &mut CodeWindow<'_>) -> bool {
    const AVR_PAIR_WINDOW: u32 = 4;
    // Low byte of a pointer pair loaded by `ldi`: (value, instruction count).
    let mut low: [Option<(u8, u32)>; 3] = [None; 3];
    let mut count = 0_u32;
    let mut cursor = scan.start & !1;
    while cursor < scan.end {
        let want = (scan.end - cursor).min(CodeWindow::BYTES as u64) as usize;
        let chunk = window.get(cursor, want);
        if chunk.len() < 2 {
            return cursor != scan.start;
        }
        let last = chunk.len() as u64 >= scan.end - cursor;
        let before = cursor;
        let mut at = 0_usize;
        while at + 2 <= chunk.len() {
            let rest = &chunk[at..];
            if !last && rest.len() < 6 {
                break;
            }
            let pc = cursor;
            count += 1;
            scan.coverage.instructions_decoded += 1;
            let Some(instruction) = crate::avr::decode(pc, rest) else {
                scan.coverage.invalid_instructions += 1;
                low = [None; 3];
                at += 2;
                cursor += 2;
                continue;
            };
            let size = usize::from(instruction.len);
            at += size;
            cursor += size as u64;
            if let Some(target) = instruction.target {
                match instruction.flow {
                    crate::avr::Flow::Call => scan.transfer(RefKind::Call, pc, target, size),
                    crate::avr::Flow::Branch => scan.transfer(RefKind::Jump, pc, target, size),
                    crate::avr::Flow::Conditional | crate::avr::Flow::Skip => {
                        scan.transfer(RefKind::ConditionalBranch, pc, target, size)
                    }
                    _ => {}
                }
            }
            let ops = instruction.operands();
            match (instruction.mnemonic, ops) {
                ("lds", [_, crate::avr::Op::Data(address)]) => scan.data(
                    RefKind::DataRead,
                    pc,
                    crate::avr::DATA_VMA + u64::from(*address),
                    size,
                ),
                ("sts", [crate::avr::Op::Data(address), _]) => scan.data(
                    RefKind::DataWrite,
                    pc,
                    crate::avr::DATA_VMA + u64::from(*address),
                    size,
                ),
                ("ldi", [crate::avr::Op::R(register), crate::avr::Op::Imm(value)])
                    if *register >= 26 =>
                {
                    let pair = usize::from((register - 26) / 2);
                    if register & 1 == 0 {
                        low[pair] = Some((*value, count));
                    } else if let Some((low_value, at)) = low[pair]
                        && count - at <= AVR_PAIR_WINDOW
                    {
                        let address = u64::from(*value) << 8 | u64::from(low_value);
                        scan.data(
                            RefKind::DataAddress,
                            pc,
                            crate::avr::DATA_VMA + address,
                            size,
                        );
                        low[pair] = None;
                    }
                }
                _ => {}
            }
            if instruction.flow != crate::avr::Flow::Next {
                low = [None; 3];
            }
        }
        scan.coverage.bytes_decoded += cursor - before;
        if cursor == before {
            break;
        }
    }
    true
}

/// A linear decode of one Xtensa function: direct transfers (calls, `j`,
/// branches) and `l32r` literal reads (the literal word itself is reported
/// as a data address too, when it lies in the image: Xtensa code loads its
/// addresses from literal pools).
fn scan_xtensa(scan: &mut Scan<'_>, window: &mut CodeWindow<'_>) -> bool {
    let mut cursor = scan.start;
    while cursor < scan.end {
        let want = (scan.end - cursor).min(CodeWindow::BYTES as u64) as usize;
        let chunk = window.get(cursor, want).to_vec();
        if chunk.len() < 2 {
            return cursor != scan.start;
        }
        let last = chunk.len() as u64 >= scan.end - cursor;
        let before = cursor;
        let mut at = 0_usize;
        while at + 2 <= chunk.len() {
            let rest = &chunk[at..];
            if !last && rest.len() < 3 {
                break;
            }
            let pc = cursor;
            scan.coverage.instructions_decoded += 1;
            let Some(instruction) = crate::xtensa::decode::decode(rest, pc) else {
                scan.coverage.invalid_instructions += 1;
                at += 1;
                cursor += 1;
                continue;
            };
            let size = usize::from(instruction.len);
            at += size;
            cursor += size as u64;
            if let Some(target) = instruction.target {
                match instruction.flow {
                    crate::xtensa::Flow::Call => scan.transfer(RefKind::Call, pc, target, size),
                    crate::xtensa::Flow::Branch => scan.transfer(RefKind::Jump, pc, target, size),
                    crate::xtensa::Flow::Conditional => {
                        scan.transfer(RefKind::ConditionalBranch, pc, target, size)
                    }
                    _ => {}
                }
            }
            if let Some(literal) = instruction.literal {
                scan.data(RefKind::DataRead, pc, literal, size);
                if let Ok(word) = <[u8; 4]>::try_from(window.get(literal, 4)) {
                    let value = u64::from(u32::from_le_bytes(word));
                    if value != 0 {
                        scan.data(RefKind::DataAddress, pc, value, size);
                    }
                }
            }
        }
        scan.coverage.bytes_decoded += cursor - before;
        if cursor == before {
            break;
        }
    }
    true
}

/// The pointer a MIPS GOT slot at `address` initially holds in the image (a
/// local page entry of a low image may be zero).
fn mips_pointer(image: &Image, variant: crate::mips64::Variant, address: u64) -> Option<u64> {
    let width = if variant.wide() { 8 } else { 4 };
    let bytes = image.read_mapped_bytes(address, width).ok()?.bytes;
    let value = match (width, variant.big_endian) {
        (8, true) => u64::from_be_bytes(bytes.as_slice().try_into().ok()?),
        (8, false) => u64::from_le_bytes(bytes.as_slice().try_into().ok()?),
        (_, true) => u64::from(u32::from_be_bytes(bytes.as_slice().try_into().ok()?)),
        (_, false) => u64::from(u32::from_le_bytes(bytes.as_slice().try_into().ok()?)),
    };
    Some(value)
}

/// A linear decode of one MIPS32/MIPS64 function: direct transfers (`jal`,
/// `bal`, `j`, `b`, conditional branches), and addresses formed in registers:
/// `lui` constants, `addiu`/`daddiu`/`ori` and `addu`/`daddu` of known
/// values, with `$t9` holding the function's own address at entry (the PIC
/// convention, so `$gp` setups resolve) and `$gp` the image's `_gp` (non-PIC
/// code). An `addiu` of a known value is a data address; a load or store
/// through one is a data read or write. A pointer-sized load from the
/// `.got` section (a GOT slot) gives the slot's initial content in the image; a later
/// `jalr`/`jr` through a known code address is a call or jump to it (all
/// inferred). A call or `syscall` keeps only what a callee preserves; an
/// unconditional transfer, a trap or an unknown word ends what every register
/// is known to hold. Values of other registers than `$gp`, `$s0-$s7` and
/// `$fp` set more than
/// [`MIPS_KNOWN_WINDOW`] instructions ago are forgotten.
fn scan_mips(
    scan: &mut Scan<'_>,
    window: &mut CodeWindow<'_>,
    variant: crate::mips64::Variant,
    gp: Option<u64>,
    got: Option<(u64, u64)>,
    read_pointer: &dyn Fn(u64) -> Option<u64>,
    is_code: &dyn Fn(u64) -> bool,
) -> bool {
    use crate::mips64::{Flow, Op};
    const MIPS_KNOWN_WINDOW: u32 = 24;
    // (value, instruction count when set, a code pointer loaded from data)
    let mut known: [Option<(u64, u32, bool)>; 32] = [None; 32];
    let mut count = 0_u32;
    let mut pending: Option<Flow> = None;
    let entry = scan.start;
    known[25] = Some((entry, 0, false));
    if let Some(gp) = gp {
        known[28] = Some((gp, 0, false));
    }
    let mut cursor = scan.start & !3;
    let wrap = |value: u64| {
        if variant.wide() {
            value
        } else {
            // 32-bit registers hold sign-extended values; addresses wrap.
            value & 0xffff_ffff
        }
    };
    while cursor < scan.end {
        let want = (scan.end - cursor).min(CodeWindow::BYTES as u64) as usize;
        let chunk = window.get(cursor, want);
        if chunk.len() < 4 {
            return cursor != scan.start;
        }
        let before = cursor;
        let mut at = 0_usize;
        while at + 4 <= chunk.len() {
            let pc = cursor;
            let decoded = crate::mips64::decode(variant, pc, &chunk[at..]);
            at += 4;
            cursor += 4;
            count += 1;
            scan.coverage.instructions_decoded += 1;
            let Some(insn) = decoded else {
                scan.coverage.invalid_instructions += 1;
                known = [None; 32];
                continue;
            };
            let live = |register: u8, known: &[Option<(u64, u32, bool)>; 32]| {
                if register == 0 {
                    return Some((0, false));
                }
                known[usize::from(register & 31)]
                    // `$gp` and the saved registers hold long-lived values
                    // (a copy of `$gp`, a base pointer): they do not age.
                    .filter(|&(_, set, _)| {
                        count - set <= MIPS_KNOWN_WINDOW
                            || set == 0
                            || matches!(register, 16..=23 | 28 | 30)
                    })
                    .map(|(value, _, code)| (value, code))
            };
            match insn.flow {
                Flow::Call | Flow::CallBranch => {
                    if let Some(target) = insn.target {
                        scan.transfer(RefKind::Call, pc, target, 4);
                    }
                }
                Flow::Jump => {
                    if let Some(target) = insn.target {
                        scan.transfer(RefKind::Jump, pc, target, 4);
                    }
                }
                Flow::Branch => {
                    if let Some(target) = insn.target {
                        scan.transfer(RefKind::ConditionalBranch, pc, target, 4);
                    }
                }
                Flow::CallRegister | Flow::JumpRegister => {
                    let register = insn
                        .ops
                        .iter()
                        .rev()
                        .find_map(|op| match op {
                            Op::Gpr(register) => Some(*register),
                            _ => None,
                        })
                        .unwrap_or(0);
                    if let Some((target, _)) = live(register, &known)
                        && is_code(target)
                    {
                        let kind = if insn.flow == Flow::CallRegister {
                            RefKind::Call
                        } else {
                            RefKind::Jump
                        };
                        scan.transfer(kind, pc, target, 4);
                    }
                }
                _ => {}
            }
            // What the previous transfer leaves known once its delay slot
            // (this instruction) has run: after a call only what the callee
            // preserves ($s0-$s7, $gp, $sp, $fp), after an unconditional
            // transfer nothing (the next word starts another path).
            let after = pending.take();
            if insn.delay || !matches!(insn.flow, Flow::Next) {
                // The delay slot still runs before control moves.
                if insn.delay {
                    pending = Some(insn.flow);
                } else if insn.flow == Flow::Syscall {
                    // The kernel returns with the registers a call
                    // preserves ($s0-$s7, $gp, $sp, $fp) unchanged.
                    for (register, slot) in known.iter_mut().enumerate() {
                        if !matches!(register, 16..=23 | 28..=30) {
                            *slot = None;
                        }
                    }
                } else {
                    known = [None; 32];
                }
                for register in 1..32 {
                    if insn.writes & (1 << register) != 0 {
                        known[register] = None;
                    }
                }
                continue;
            }
            let ops = insn.ops;
            let mut result: Option<(u64, bool)> = None;
            match (insn.name, ops[0], ops[1], ops[2]) {
                ("lui", Op::Gpr(_), Op::Imm(hi), _) => {
                    result = Some((wrap(((hi as u32) << 16) as i32 as i64 as u64), false));
                }
                ("addiu" | "daddiu", Op::Gpr(_), Op::Gpr(rs), Op::Imm(lo)) => {
                    if let Some((base, _)) = live(rs, &known).filter(|_| rs != 0) {
                        let value = wrap(base.wrapping_add_signed(lo));
                        scan.data(RefKind::DataAddress, pc, value, 4);
                        result = Some((value, false));
                    }
                }
                ("ori", Op::Gpr(_), Op::Gpr(rs), Op::Imm(lo)) => {
                    if let Some((base, _)) = live(rs, &known) {
                        result = Some((wrap(base | lo as u64), false));
                    }
                }
                ("addu" | "daddu" | "or", Op::Gpr(_), Op::Gpr(rs), Op::Gpr(rt)) => {
                    if let (Some((a, code_a)), Some((b, code_b))) =
                        (live(rs, &known), live(rt, &known))
                    {
                        let value = if insn.name == "or" {
                            a | b
                        } else {
                            wrap(a.wrapping_add(b))
                        };
                        // `move rd, rs` (or/addu with $zero) keeps a code pointer.
                        result = Some((value, (code_a && b == 0) || (code_b && a == 0)));
                    }
                }
                (_, _, Op::Mem { base, offset }, _) if base != 0 => {
                    let store = insn.name.starts_with('s');
                    if let Some((address, _)) = live(base, &known) {
                        let address = wrap(address.wrapping_add_signed(i64::from(offset)));
                        let kind = if store {
                            RefKind::DataWrite
                        } else {
                            RefKind::DataRead
                        };
                        scan.data(kind, pc, address, 4);
                        // A pointer-sized load from the GOT reads a slot: its
                        // initial content is what the code finds.
                        let pointer_load = got
                            .is_some_and(|(start, end)| (start..end).contains(&address))
                            && match insn.name {
                                "lw" => !variant.wide(),
                                "ld" => variant.wide(),
                                _ => false,
                            };
                        if pointer_load && let Some(value) = read_pointer(address) {
                            result = Some((value, true));
                        }
                    }
                }
                _ => {}
            }
            for register in 1..32 {
                if insn.writes & (1 << register) != 0 {
                    known[register] = result.map(|(value, code)| (value, count, code));
                }
            }
            match after {
                Some(Flow::Call | Flow::CallRegister | Flow::CallBranch) => {
                    for (register, slot) in known.iter_mut().enumerate() {
                        if !matches!(register, 16..=23 | 28..=30) {
                            *slot = None;
                        }
                    }
                }
                Some(Flow::Jump | Flow::JumpRegister | Flow::Return | Flow::Trap) => {
                    known = [None; 32];
                }
                _ => {}
            }
        }
        scan.coverage.bytes_decoded += cursor - before;
        if cursor == before {
            break;
        }
    }
    true
}

fn scan_arm32(scan: &mut Scan<'_>, window: &mut CodeWindow<'_>, mode: ArmMode) -> bool {
    let mut cursor = scan.start;
    while cursor < scan.end {
        let want = (scan.end - cursor).min(CodeWindow::BYTES as u64) as usize;
        let chunk = window.get(cursor, want);
        if chunk.is_empty() {
            return cursor != scan.start;
        }
        // A chunk shorter than asked for ends at the end of its mapping.
        let last = chunk.len() < want || chunk.len() as u64 >= scan.end - cursor;
        let mut decoder = InstructionDecoder::new(InstructionSet::Arm32(mode), chunk, cursor);
        let mut at = 0_usize;
        let before = cursor;
        while at < chunk.len() {
            if !last && chunk.len() - at < 4 {
                break;
            }
            let pc = cursor;
            let decoded = decoder.decode();
            let size = decoded.len();
            if size == 0 {
                scan.coverage.invalid_instructions += 1;
                scan.coverage.bytes_decoded += cursor - before;
                return true;
            }
            scan.coverage.instructions_decoded += 1;
            at += size;
            cursor += size as u64;
            let Some(target) = decoded.direct_target(pc) else {
                if decoded.flow().is_none() {
                    scan.coverage.invalid_instructions += 1;
                }
                continue;
            };
            match decoded.flow() {
                Some(FlowControl::Call) => scan.transfer(RefKind::Call, pc, target, size),
                Some(FlowControl::UnconditionalBranch) => {
                    scan.transfer(RefKind::Jump, pc, target, size)
                }
                Some(FlowControl::ConditionalBranch) => {
                    scan.transfer(RefKind::ConditionalBranch, pc, target, size)
                }
                _ => {}
            }
        }
        scan.coverage.bytes_decoded += cursor - before;
        if cursor == before {
            break;
        }
    }
    true
}

/// How pointers are stored in this image's data: width in bytes, whether
/// the low bit of a code pointer is the Thumb flag, and byte order.
pub(crate) fn pointer_format(image: &Image) -> (usize, bool, bool) {
    let isa = InstructionSet::for_image(image);
    let (width, thumb) = match isa {
        Some(
            InstructionSet::X86
            | InstructionSet::Aarch64
            | InstructionSet::Riscv(crate::riscv::Xlen::Rv64)
            | InstructionSet::Power(crate::power::Variant::Ppc64 | crate::power::Variant::Ppc64Le)
            | InstructionSet::Sparc(crate::sparc::Variant::Sparc64),
        ) => (8, false),
        Some(
            InstructionSet::X86_32
            | InstructionSet::MipsI
            | InstructionSet::R5900
            | InstructionSet::Cell(_)
            | InstructionSet::Riscv(crate::riscv::Xlen::Rv32)
            | InstructionSet::Power(crate::power::Variant::Ppc32)
            | InstructionSet::Sparc(crate::sparc::Variant::Sparc32),
        ) => (4, false),
        // AVR data holds 16-bit pointers (to data, or to code words).
        Some(InstructionSet::Avr) => (2, false),
        Some(InstructionSet::Xtensa) => (4, false),
        Some(InstructionSet::Mips(variant)) => (if variant.wide() { 8 } else { 4 }, false),
        Some(InstructionSet::Arm32(_)) => (4, true),
        None => (
            if image.info.architecture.contains("64") {
                8
            } else {
                4
            },
            false,
        ),
    };
    // PowerPC's big-endian variants store big-endian pointers.
    let big_endian = matches!(
        isa,
        Some(
            InstructionSet::Power(crate::power::Variant::Ppc32 | crate::power::Variant::Ppc64)
                | InstructionSet::Sparc(_)
        )
    ) || matches!(isa, Some(InstructionSet::Mips(variant)) if variant.big_endian);
    (width, thumb, big_endian)
}

/// Record pointer-sized values in non-executable data that equal a function
/// start. The value is observed. That it is a code pointer is inferred.
#[allow(clippy::too_many_arguments)]
fn scan_data_pointers(
    image: &Image,
    ranges: &[(u64, u64)],
    index: &FunctionIndex,
    width: usize,
    thumb: bool,
    big_endian: bool,
    rows: &mut Vec<u8>,
    coverage: &mut Coverage,
) {
    let layout = Layout::new(image);
    let mut scanned = coverage.data_bytes_scanned;
    let mut scan = Scan {
        layout: &layout,
        rows,
        lengths: &mut Vec::new(),
        coverage,
        function: NO_FUNCTION,
        start: 0,
        end: 0,
    };
    let complete = scan_data_words(
        image,
        ranges,
        width,
        big_endian,
        MAX_DATA_SCAN_BYTES,
        &mut scanned,
        |slot, mut value| {
            if thumb {
                value &= !1;
            }
            if index.at_entry(value).is_some() {
                scan.push(RefKind::DataPointer, slot, value, width);
            }
        },
    );
    scan.coverage.data_bytes_scanned = scanned;
    if !complete {
        scan.coverage.data_scan_limit_reached = true;
    }
}

/// Visit every non-zero, naturally aligned pointer-sized word of the file-
/// backed bytes in `ranges` as `(slot address, value)`. `scanned` counts the
/// bytes read and stops the scan at `max_bytes`. Returns false when the byte
/// bound (or the bound on failed reads) stopped the scan early.
pub(crate) fn scan_data_words(
    image: &Image,
    ranges: &[(u64, u64)],
    width: usize,
    big_endian: bool,
    max_bytes: u64,
    scanned: &mut u64,
    mut visit: impl FnMut(u64, u64),
) -> bool {
    let layout = Layout::new(image);
    let mut failed_reads: u64 = 0;
    for &(start, end) in ranges {
        // Pointers are stored at their natural alignment.
        let mut cursor = start.next_multiple_of(width as u64);
        while cursor < end {
            if *scanned >= max_bytes {
                return false;
            }
            let want = (end - cursor).min(MAX_MAPPED_BYTE_READ as u64) as usize;
            let want = want - want % width;
            if want == 0 {
                break;
            }
            let Ok(bytes) = image.read_mapped_bytes(cursor, want) else {
                // Skip a page that has no single file backing. A section
                // header can declare any size, so the skips are bounded: a
                // read can only succeed from inside a mapping, so an
                // failed read moves straight to the first step of the same
                // stride inside a mapping, and the scan gives up after as
                // many failed reads inside mappings as the byte limit
                // allows reads.
                if layout.is_mapped(cursor) {
                    failed_reads += 1;
                }
                if failed_reads > max_bytes / MAX_MAPPED_BYTE_READ as u64 {
                    return false;
                }
                match next_data_read(&layout, cursor, end) {
                    Some(next) => cursor = next,
                    None => break,
                }
                continue;
            };
            *scanned += bytes.bytes.len() as u64;
            for (slot, raw) in bytes.bytes.chunks_exact(width).enumerate() {
                // `raw` is exactly `width` bytes (chunks_exact); AVR data
                // holds 2-byte pointers, so every width is read by length.
                let value = raw.iter().enumerate().fold(0u64, |value, (i, &byte)| {
                    let shift = if big_endian { width - 1 - i } else { i };
                    value | (u64::from(byte) << (8 * shift))
                });
                if value != 0 {
                    visit(cursor + (slot * width) as u64, value);
                }
            }
            cursor += want as u64;
        }
    }
    true
}

/// The next cursor of the data pointer scan after a failed read at `cursor`:
/// the first later point of the same [`MAX_MAPPED_BYTE_READ`] stride that
/// lies inside a file-backed mapping and below `end`, or `None`. A read can
/// only succeed from inside a mapping, so the points skipped here are the
/// ones whose reads would fail; a corrupt section size of up to 2^64 bytes
/// costs a step per mapping, not a step per stride.
fn next_data_read(layout: &Layout, cursor: u64, end: u64) -> Option<u64> {
    let stride = MAX_MAPPED_BYTE_READ as u64;
    let step = cursor.checked_add(stride)?;
    layout
        .mapped
        .iter()
        .filter(|(_, mapped_end, _)| *mapped_end > step)
        .find_map(|&(start, mapped_end, _)| {
            let from = start.max(step);
            let point = step.checked_add((from - step).div_ceil(stride).checked_mul(stride)?)?;
            (point < mapped_end).then_some(point)
        })
        .filter(|point| *point < end)
}

fn load_partial(
    root: &Path,
    directory: &Path,
    binary_id: &str,
    function_index_id: &str,
) -> Option<(PartialHeader, Vec<u8>, Vec<u8>)> {
    let path = directory.join(PARTIAL_NAME);
    let ReadOutcome::Loaded(loaded) =
        nav_file::read_with_admission(&path, PARTIAL_MAGIC, MAX_INDEX_BYTES, |opened| {
            crate::store::trust::admit_local_cached_file(root, &path, opened)
        })
        .ok()?
    else {
        return None;
    };
    let header: PartialHeader = serde_json::from_slice(loaded.section(0)).ok()?;
    (header.binary_id == binary_id
        && header.function_index_id == function_index_id
        && header.profile == QUICK_REFS_PROFILE
        && loaded.section(1).len() % ROW_BYTES == 0
        && loaded.section(2).len() % LENGTH_BYTES == 0
        && header.next_function <= header.coverage.function_count)
        .then(|| {
            (
                header,
                loaded.section(1).to_vec(),
                loaded.section(2).to_vec(),
            )
        })
}

/// Build or continue the index for a verified image. With a `deadline`, the
/// scan stops at the first batch boundary after it, saves its state, and
/// returns [`BuildOutcome::Preparing`]. Every call decodes at least one
/// batch, so repeated calls always finish. `progress` receives the fraction
/// of functions decoded.
pub fn build(
    root: &Path,
    binary_id: &str,
    snapshot: &Path,
    image: &Image,
    index: &FunctionIndex,
    deadline: Option<Instant>,
    progress: &dyn Fn(f64),
) -> Result<BuildOutcome> {
    let idx_root = crate::overlay::effective_index_root(root, binary_id)?;
    if idx_root != root {
        crate::store::trust::prepare_scratch_root(&idx_root)?;
    }
    let directory = directory(&idx_root, binary_id, true)?;
    let function_count = index.len();
    let isa = InstructionSet::for_image(image);
    let (mut next, mut rows, mut lengths, mut coverage) =
        match load_partial(&idx_root, &directory, binary_id, index.index_id()) {
            Some((header, rows, lengths)) if header.coverage.function_count == function_count => {
                (header.next_function, rows, lengths, header.coverage)
            }
            _ => (
                0,
                Vec::new(),
                Vec::new(),
                Coverage {
                    function_count,
                    ..Coverage::default()
                },
            ),
        };
    let layout = Layout::new(image);
    let mut window = CodeWindow::new(image);
    let mut info = InstructionInfoFactory::new();
    let fraction = |next: usize| {
        if function_count == 0 {
            1.0
        } else {
            next as f64 / function_count as f64
        }
    };
    let executable_bytes: u64 = layout
        .mapped
        .iter()
        .filter(|(_, _, executable)| *executable)
        .map(|(start, end, _)| end - start)
        .sum();
    let decode_bound = executable_bytes
        .saturating_mul(MAX_DECODE_PASSES)
        .max(MIN_TOTAL_DECODE_BYTES);
    let mut first_batch = true;
    while next < function_count
        && isa.is_some()
        && !coverage.row_limit_reached
        && !coverage.decode_limit_reached
    {
        // A bounded call that was cancelled stops like one whose deadline
        // passed: the scan state is saved and the next call continues it.
        if !first_batch
            && deadline.is_some_and(|deadline| {
                Instant::now() >= deadline || crate::decompile::cancel::ambient_cancelled()
            })
        {
            let header = PartialHeader {
                binary_id: binary_id.to_owned(),
                function_index_id: index.index_id().to_owned(),
                profile: QUICK_REFS_PROFILE.to_owned(),
                next_function: next,
                coverage: coverage.clone(),
            };
            nav_file::write(
                &directory.join(PARTIAL_NAME),
                PARTIAL_MAGIC,
                &[&serde_json::to_vec(&header)?, &rows, &lengths],
            )?;
            return Ok(BuildOutcome::Preparing {
                fraction: fraction(next),
                partial: PartialRows { rows, coverage },
            });
        }
        first_batch = false;
        let batch_end = (next + BATCH_FUNCTIONS).min(function_count);
        for ordinal in next..batch_end {
            if coverage.bytes_decoded >= decode_bound {
                coverage.decode_limit_reached = true;
                break;
            }
            let function = index.function(ordinal);
            let mut end = function.end.max(function.address);
            if end - function.address > MAX_FUNCTION_BYTES {
                end = function.address + MAX_FUNCTION_BYTES;
                coverage.truncated_functions += 1;
            }
            let mut scan = Scan {
                layout: &layout,
                rows: &mut rows,
                lengths: &mut lengths,
                coverage: &mut coverage,
                function: ordinal as u32,
                start: function.address,
                end,
            };
            let readable = match isa {
                Some(InstructionSet::X86) => scan_x86(&mut scan, &mut window, 64, &mut info),
                Some(InstructionSet::X86_32) => scan_x86(&mut scan, &mut window, 32, &mut info),
                Some(InstructionSet::Aarch64) => scan_aarch64(&mut scan, &mut window),
                Some(InstructionSet::Arm32(default)) => scan_arm32(
                    &mut scan,
                    &mut window,
                    function.arm_mode().unwrap_or(default),
                ),
                Some(InstructionSet::Riscv(xlen)) => scan_riscv(&mut scan, &mut window, xlen),
                Some(InstructionSet::Power(variant)) => scan_power(
                    &mut scan,
                    &mut window,
                    variant,
                    image.power_toc(),
                    &|target| crate::power::call_target(image, variant, target),
                ),
                Some(InstructionSet::Sparc(variant)) => scan_sparc(&mut scan, &mut window, variant),
                Some(InstructionSet::Avr) => scan_avr(&mut scan, &mut window),
                Some(InstructionSet::Xtensa) => scan_xtensa(&mut scan, &mut window),
                Some(InstructionSet::Mips(variant)) => scan_mips(
                    &mut scan,
                    &mut window,
                    variant,
                    image.mips_gp(),
                    image.mips_got(),
                    &|address| mips_pointer(image, variant, address),
                    &|address| address.is_multiple_of(4) && image.is_executable_address(address),
                ),
                Some(InstructionSet::MipsI | InstructionSet::R5900 | InstructionSet::Cell(_))
                | None => false,
            };
            if !readable && end > function.address {
                coverage.unreadable_functions += 1;
            }
            coverage.functions_scanned += 1;
        }
        next = batch_end;
        progress(fraction(next) * 0.95);
    }

    let (width, thumb, big_endian) = pointer_format(image);
    let data = pointer_data_ranges(root, snapshot, image);
    scan_data_pointers(
        image,
        &data,
        index,
        width,
        thumb,
        big_endian,
        &mut rows,
        &mut coverage,
    );

    let mut decoded: Vec<Row> = (0..rows.len() / ROW_BYTES)
        .map(|ordinal| Row::decode(&rows, ordinal * ROW_BYTES))
        .collect();
    drop(rows);
    decoded.sort_unstable();
    decoded.dedup();
    let mut order: Vec<u32> = (0..decoded.len() as u32).collect();
    order.sort_unstable_by_key(|&ordinal| {
        let row = &decoded[ordinal as usize];
        (row.function.unwrap_or(NO_FUNCTION), row.source, ordinal)
    });
    let mut row_bytes = Vec::with_capacity(decoded.len() * ROW_BYTES);
    for row in &decoded {
        row.encode(&mut row_bytes);
    }
    let order_bytes: Vec<u8> = order
        .iter()
        .flat_map(|ordinal| ordinal.to_le_bytes())
        .collect();
    coverage.references = decoded.len();
    let anchored = anchored_strings(image, index, &decoded, &lengths, &mut coverage);
    drop(lengths);
    let chained: Vec<u8> = pe_chained_parents(snapshot, image, index)
        .into_iter()
        .flat_map(|(fragment, parent)| {
            let mut pair = [0; 8];
            pair[..4].copy_from_slice(&fragment.to_le_bytes());
            pair[4..].copy_from_slice(&parent.to_le_bytes());
            pair
        })
        .collect();
    let status = if isa.is_none() {
        RefStatus::Unsupported
    } else if coverage.row_limit_reached
        || coverage.decode_limit_reached
        || coverage.data_scan_limit_reached
        || coverage.unreadable_functions != 0
        || coverage.truncated_functions != 0
        || index.header.status != crate::function_index::IndexStatus::Complete
    {
        RefStatus::Partial
    } else {
        RefStatus::Complete
    };
    let header = QuickRefsHeader {
        schema_version: QUICK_REFS_SCHEMA_VERSION,
        profile: QUICK_REFS_PROFILE.to_owned(),
        binary_id: binary_id.to_owned(),
        function_index_id: index.index_id().to_owned(),
        status,
        coverage,
        data_reference_model: match isa {
            Some(InstructionSet::X86) => {
                "x86-64: RIP-relative and absolute memory operands, lea, and immediates equal \
                 to a mapped address when the image base is at or above 0x10000"
            }
            Some(InstructionSet::X86_32) => {
                "i386: absolute memory operands and immediates equal to a mapped address"
            }
            Some(InstructionSet::Aarch64) => {
                "AArch64: adr, literal loads, and adrp paired with add or a scaled load within \
                 16 instructions"
            }
            Some(InstructionSet::Arm32(_)) => {
                "ARM32: none. Only direct branches and data pointers are indexed"
            }
            Some(InstructionSet::MipsI) => "MIPS-I: no quick scan. Use saved graph references",
            Some(InstructionSet::Mips(_)) => {
                "MIPS32/MIPS64: lui constants with addiu, ori, addu and loads or stores within \
                 24 instructions, $t9 as the function's address and $gp as _gp at entry, and \
                 calls through GOT slots by their initial content"
            }
            Some(InstructionSet::R5900) => "R5900 references use the saved graph index",
            Some(InstructionSet::Cell(_)) => "Cell references use the saved graph index",
            Some(InstructionSet::Riscv(_)) => {
                "RISC-V: auipc or lui paired with addi, a load or a store within 8 \
                 instructions"
            }
            Some(InstructionSet::Power(_)) => {
                "PowerPC: lis or TOC-relative addis paired with addi, a load or a store within \
                 8 instructions, r2-relative accesses, and PC-relative prefixed instructions"
            }
            Some(InstructionSet::Sparc(_)) => {
                "SPARC: sethi paired with or, add, a load or a store within 8 instructions"
            }
            Some(InstructionSet::Xtensa) => {
                "Xtensa: l32r literal reads, and the literal word as an address when it is one"
            }
            Some(InstructionSet::Avr) => {
                "AVR: lds and sts data addresses (reported at the ELF data VMA 0x800000 + the \
                 address) and ldi pairs loading X, Y or Z within 4 instructions"
            }
            None => "none: the instruction set has no decoder",
        }
        .to_owned(),
    };
    nav_file::write(
        &directory.join(FILE_NAME),
        MAGIC,
        &[
            &serde_json::to_vec(&header)?,
            &row_bytes,
            &order_bytes,
            &anchored,
            &chained,
        ],
    )?;
    let _ = std::fs::remove_file(directory.join(PARTIAL_NAME));
    // Files of the earlier profile are never read again.
    for stale in ["quick-references-v2.zwi", "quick-references-v2.partial"] {
        let _ = std::fs::remove_file(directory.join(stale));
    }
    progress(1.0);
    load_after_publish(|| load(root, binary_id, index.index_id())).map(BuildOutcome::Ready)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{
        function_index,
        native_view::ImageSource,
        store::open_snapshot,
        strings::{fixtures, import_fixture},
    };

    struct Built {
        _scratch: fixtures::Scratch,
        root: PathBuf,
        binary_id: String,
        snapshot: PathBuf,
        index: FunctionIndex,
        image: Image,
    }

    fn prepare(name: &str, bytes: &[u8]) -> Built {
        let scratch = fixtures::Scratch::new(name);
        let root = scratch.0.clone();
        let binary_id = import_fixture(&root, bytes);
        let snapshot = open_snapshot(&root, &binary_id).unwrap();
        let image = ImageSource::resolve_in_store(&root, &snapshot)
            .unwrap()
            .open()
            .unwrap();
        let index = function_index::build(&root, &binary_id, &snapshot, &image).unwrap();
        Built {
            _scratch: scratch,
            root,
            binary_id,
            snapshot,
            index,
            image,
        }
    }

    fn ready(built: &Built) -> QuickRefs {
        match build(
            &built.root,
            &built.binary_id,
            &built.snapshot,
            &built.image,
            &built.index,
            None,
            &|_| {},
        )
        .unwrap()
        {
            BuildOutcome::Ready(refs) => refs,
            BuildOutcome::Preparing { .. } => panic!("no deadline was given"),
        }
    }

    #[cfg(windows)]
    #[test]
    fn public_local_quick_reference_index_is_a_cache_miss() {
        let root = crate::store::trust::tests::scratch("public-quick-refs");
        std::fs::create_dir(&root).unwrap();
        crate::store::trust::prepare_store_root(&root).unwrap();
        let binary_id = import_fixture(&root, &fixtures::elf64());
        let snapshot = open_snapshot(&root, &binary_id).unwrap();
        let image = ImageSource::resolve_in_store(&root, &snapshot)
            .unwrap()
            .open()
            .unwrap();
        let index = function_index::build(&root, &binary_id, &snapshot, &image).unwrap();
        build(&root, &binary_id, &snapshot, &image, &index, None, &|_| {}).unwrap();
        let path = directory(&root, &binary_id, false).unwrap().join(FILE_NAME);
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
        assert!(matches!(
            load(&root, &binary_id, index.index_id()).unwrap(),
            Stored::Absent
        ));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn private_replacement_during_post_publish_admission_is_retried() {
        let built = prepare("qrefs-replaced-during-admission", &elf_with_call());
        crate::store::trust::register_store(&built.root, crate::store::trust::Origin::Local)
            .unwrap();
        assert_eq!(
            crate::store::trust::origin(&built.root),
            crate::store::trust::Origin::Local
        );
        let root = built.root.clone();
        let fired = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let observed = fired.clone();
        BEFORE_ADMISSION.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move |path, opened| {
                let replacement = path.with_extension("replacement");
                std::fs::copy(path, &replacement).unwrap();
                std::fs::rename(&replacement, path).unwrap();
                let current = std::fs::File::open(path).unwrap();
                crate::store::trust::admit_local_cached_file(&root, path, &current).unwrap();
                let error = crate::store::trust::admit_local_cached_file(&root, path, opened)
                    .err()
                    .expect("replaced file must fail identity admission");
                assert!(error.is::<crate::store::trust::UnsafeLocalCache>());
                observed.store(true, std::sync::atomic::Ordering::Relaxed);
            }));
        });
        let refs = ready(&built);
        assert!(fired.load(std::sync::atomic::Ordering::Relaxed));
        let Stored::Ready(saved) =
            load(&built.root, &built.binary_id, built.index.index_id()).unwrap()
        else {
            panic!("private replacement must remain readable");
        };
        assert_eq!(saved.index_id(), refs.index_id());
    }

    /// `fixtures::elf64` with `main` rewritten to reference the string and
    /// call `helper`:
    ///
    /// | address  | bytes                  | instruction                  |
    /// |----------|------------------------|------------------------------|
    /// | 0x400100 | 48 8d 05 f9 00 20 00   | lea rax, [rip+0x2000f9]      |
    /// | 0x400107 | e8 04 00 00 00         | call 0x400110                |
    /// | 0x40010c | c3                     | ret                          |
    ///
    /// The lea ends at 0x400107, so it addresses 0x600200. The call ends at
    /// 0x40010c, so its target is 0x40010c + 4. `main`'s symbol size becomes
    /// 13 bytes.
    pub(crate) fn elf_with_call() -> Vec<u8> {
        let mut bytes = fixtures::elf64();
        bytes[0x100..0x10d].copy_from_slice(&[
            0x48, 0x8d, 0x05, 0xf9, 0x00, 0x20, 0x00, 0xe8, 0x04, 0x00, 0x00, 0x00, 0xc3,
        ]);
        // st_size of the `main` entry: .symtab at 0x300, third entry.
        bytes[0x300 + 48 + 16..0x300 + 48 + 24].copy_from_slice(&13_u64.to_le_bytes());
        bytes
    }

    #[test]
    fn x86_scan_records_the_call_and_the_string_address() {
        let built = prepare("qrefs-elf", &elf_with_call());
        let refs = ready(&built);
        assert_eq!(refs.header.function_index_id, built.index.index_id());
        let main = built.index.at_entry(0x400100).unwrap();
        let helper = built.index.at_entry(0x400110).unwrap();

        let (total, to_helper) = refs.references_to(0x400110, 0x400111, 0, 16);
        assert_eq!(total, 1, "{to_helper:?}");
        assert_eq!(
            to_helper[0],
            Row {
                target: 0x400110,
                source: 0x400107,
                function: Some(main.ordinal as u32),
                kind: RefKind::Call,
                size: 5,
            }
        );
        let (total, to_string) = refs.references_to(0x600200, 0x600201, 0, 16);
        assert_eq!(total, 1, "{to_string:?}");
        assert_eq!(to_string[0].source, 0x400100);
        assert_eq!(to_string[0].kind, RefKind::DataAddress);
        assert_eq!(to_string[0].size, 7);
        assert_eq!(to_string[0].function, Some(main.ordinal as u32));

        // Everything `main` references, in source order.
        let from_main = refs.references_from(main.ordinal as u32);
        let summary: Vec<(u64, u64, RefKind)> = from_main
            .iter()
            .map(|row| (row.source, row.target, row.kind))
            .collect();
        assert_eq!(
            summary,
            vec![
                (0x400100, 0x600200, RefKind::DataAddress),
                (0x400107, 0x400110, RefKind::Call),
            ]
        );
        assert!(refs.references_from(helper.ordinal as u32).is_empty());
        // Paging: offset past the single row.
        assert_eq!(refs.references_to(0x400110, 0x400111, 1, 16).1.len(), 0);
        assert_eq!(refs.references_to(0x400111, 0x400110, 0, 16).0, 0);
        assert_eq!(refs.header.coverage.calls, 1);
        assert!(refs.header.coverage.functions_scanned >= 2);

        // The published index loads without the image and is identical.
        let Stored::Ready(again) =
            load(&built.root, &built.binary_id, built.index.index_id()).unwrap()
        else {
            panic!("the index was published");
        };
        assert_eq!(again.index_id(), refs.index_id());
        // A different function index ID does not match this file.
        assert!(matches!(
            load(&built.root, &built.binary_id, &"0".repeat(64)).unwrap(),
            Stored::Damaged(_)
        ));
    }

    /// A tester reported that `callees` listed 8 of 10 direct calls to a
    /// callee, and that the two it did not list were the calls in the blocks
    /// the function's first two conditional branches jump to. The listing is
    /// bounded per row (`call_site_count` carries the total), but every
    /// direct call in the function's extent must be indexed, including the
    /// ones in blocks reached only through an early branch.
    ///
    /// The image is the fallback shape the report describes: a real entry at
    /// 0x1000 followed by the frame prologue at 0x100a, which discovery takes
    /// for another start, so the real entry keeps only its first ten bytes.
    /// Eight calls sit on the main path and two in the blocks the early
    /// conditional branches jump to, at the end of the function.
    #[test]
    fn calls_in_blocks_reached_by_an_early_branch_are_indexed() {
        use crate::discovery::{
            CandidateConfidence, CandidateEvidence, Discovery, DiscoveryStatus, FunctionCandidate,
        };

        const ENTRY: u64 = 0x1000;
        const PROLOGUE: u64 = 0x100a;
        const HELPER: u64 = 0x1080;
        const CALLS: [u64; 10] = [
            0x1018, 0x1025, 0x102a, 0x102f, 0x1034, 0x1039, 0x103e, 0x1043, 0x1060, 0x1070,
        ];

        let mut code = vec![0x90_u8; 0x100];
        let put = |code: &mut [u8], address: u64, bytes: &[u8]| {
            let at = (address - ENTRY) as usize;
            code[at..at + bytes.len()].copy_from_slice(bytes);
        };
        let displacement = |source: u64, target: u64, size: u64| {
            i32::try_from(target as i64 - (source as i64 + size as i64)).unwrap()
        };
        let call = |code: &mut [u8], address: u64| {
            put(code, address, &[0xe8]);
            put(
                code,
                address + 1,
                &displacement(address, HELPER, 5).to_le_bytes(),
            );
        };
        // `jne rel32`, the early conditional branch shape of the report.
        let branch = |code: &mut [u8], address: u64, target: u64| {
            put(code, address, &[0x0f, 0x85]);
            put(
                code,
                address + 2,
                &displacement(address, target, 6).to_le_bytes(),
            );
        };

        // cmp rsp, [r14+0x10]; jbe 0x104d (the stack-growth path).
        put(&mut code, ENTRY, &[0x49, 0x3b, 0x66, 0x10, 0x0f, 0x86]);
        put(
            &mut code,
            ENTRY + 6,
            &displacement(ENTRY + 4, 0x104d, 6).to_le_bytes(),
        );
        // push rbp; mov rbp, rsp at the prologue discovery starts a function at.
        put(&mut code, PROLOGUE, &[0x55, 0x48, 0x89, 0xe5]);
        put(&mut code, 0x100e, &[0x31, 0xc0]); // xor eax, eax
        put(&mut code, 0x1010, &[0x85, 0xc0]); // test eax, eax
        branch(&mut code, 0x1012, 0x1060);
        call(&mut code, 0x1018);
        put(&mut code, 0x101d, &[0x85, 0xdb]); // test ebx, ebx
        branch(&mut code, 0x101f, 0x1070);
        for address in [0x1025, 0x102a, 0x102f, 0x1034, 0x1039, 0x103e, 0x1043] {
            call(&mut code, address);
        }
        put(&mut code, 0x1048, &[0xc3]); // ret
        put(&mut code, 0x104d, &[0x31, 0xc0, 0xc3]); // the jbe target
        // The two blocks the early conditional branches jump to, at the end.
        call(&mut code, 0x1060);
        put(&mut code, 0x1065, &[0xc3]);
        call(&mut code, 0x1070);
        put(&mut code, 0x1075, &[0xc3]);
        put(&mut code, HELPER, &[0x31, 0xc0, 0xc3]); // xor eax, eax; ret

        let scratch = fixtures::Scratch::new("qrefs-early-branch");
        let root = scratch.0.clone();
        let binary_id = import_fixture(&root, &fixtures::elf64_code(&code));
        let snapshot = open_snapshot(&root, &binary_id).unwrap();
        let image = ImageSource::resolve_in_store(&root, &snapshot)
            .unwrap()
            .open()
            .unwrap();
        let candidate = |address, evidence| FunctionCandidate {
            address,
            arm_mode: None,
            code_architecture: None,
            name: None,
            confidence: CandidateConfidence::Inferred,
            evidence: vec![evidence],
            extent: None,
        };
        let discovery = Discovery {
            status: DiscoveryStatus::Partial,
            scope: None,
            limits: function_index::DISCOVERY_LIMITS,
            candidates: vec![
                candidate(ENTRY, CandidateEvidence::DirectCall { source: 0x2000 }),
                candidate(PROLOGUE, CandidateEvidence::ProloguePattern),
            ],
            unexplored_ranges: Vec::new(),
            inferred_macho_data: Vec::new(),
            limits_reached: Vec::new(),
            decoded_instructions: 0,
            decoded_bytes: 0,
            scanned_bytes: 0,
            warnings: Vec::new(),
        };
        let index =
            function_index::build_from_discovery(&root, &binary_id, &snapshot, &image, discovery)
                .unwrap();
        let entry = index.at_entry(ENTRY).unwrap();
        assert_eq!(entry.end, PROLOGUE);
        assert_eq!(entry.extent_kind(), function_index::ExtentKind::NextStart);
        let body = index.at_entry(PROLOGUE).unwrap();
        assert_eq!(body.end, ENTRY + 0x100);

        let refs = match build(&root, &binary_id, &snapshot, &image, &index, None, &|_| {}).unwrap()
        {
            BuildOutcome::Ready(refs) => refs,
            BuildOutcome::Preparing { .. } => panic!("no deadline was given"),
        };
        let from_body = refs.references_from(body.ordinal as u32);
        let called: Vec<u64> = from_body
            .iter()
            .filter(|row| row.kind == RefKind::Call && row.target == HELPER)
            .map(|row| row.source)
            .collect();
        assert_eq!(called, CALLS);
        // The branches into the late blocks are control flow of the function,
        // not call edges of it.
        assert!(
            !from_body.iter().any(|row| {
                row.kind == RefKind::ConditionalBranch && matches!(row.target, 0x1060 | 0x1070)
            }),
            "{from_body:?}"
        );
        // The other end of the edge: a query for the callee lists every site.
        let (total, rows) = refs.references_to(HELPER, HELPER + 1, 0, 32);
        assert_eq!(total, CALLS.len());
        assert_eq!(rows.len(), CALLS.len());
        assert_eq!(refs.header.coverage.calls, CALLS.len());
    }

    #[test]
    fn a_passed_deadline_saves_state_and_later_calls_finish_with_the_same_index() {
        // 600 `call` instructions to 600 one-byte functions: three batches.
        let targets = 600_usize;
        let mut code = Vec::new();
        let calls_end = 5 * targets + 1;
        for index in 0..targets {
            let next = 5 * (index + 1);
            let target = calls_end + index;
            code.push(0xe8);
            code.extend_from_slice(&((target - next) as u32).to_le_bytes());
        }
        code.push(0xc3);
        code.extend(std::iter::repeat_n(0xc3, targets));
        let built = prepare("qrefs-deadline", &fixtures::elf64_code(&code));
        assert!(
            built.index.len() > 2 * BATCH_FUNCTIONS,
            "{}",
            built.index.len()
        );

        let past = Instant::now();
        let mut fractions = Vec::new();
        let mut calls = 0;
        let refs = loop {
            calls += 1;
            assert!(calls < 16, "a budget-limited scan must finish");
            match build(
                &built.root,
                &built.binary_id,
                &built.snapshot,
                &built.image,
                &built.index,
                Some(past),
                &|_| {},
            )
            .unwrap()
            {
                BuildOutcome::Ready(refs) => break refs,
                BuildOutcome::Preparing { fraction, partial } => {
                    assert!(fraction > 0.0 && fraction < 1.0);
                    assert!(partial.coverage.functions_scanned > 0);
                    fractions.push(fraction);
                }
            }
        };
        assert!(calls >= 3, "600 functions need at least three batches");
        assert!(
            fractions.windows(2).all(|pair| pair[0] < pair[1]),
            "{fractions:?}"
        );

        // Each of the 600 targets has exactly one call, from the entry.
        let entry = built.index.at_entry(0x1000).unwrap();
        for index in [0, 1, 299, 599] {
            let target = 0x1000 + (calls_end + index) as u64;
            let (total, rows) = refs.references_to(target, target + 1, 0, 4);
            assert_eq!(total, 1, "target {index}");
            assert_eq!(rows[0].source, 0x1000 + 5 * index as u64);
            assert_eq!(rows[0].kind, RefKind::Call);
            assert_eq!(rows[0].function, Some(entry.ordinal as u32));
        }
        assert_eq!(refs.header.coverage.calls, targets);

        // An uninterrupted build produces byte-identical content.
        let resumed_id = refs.index_id().to_owned();
        let direct = ready(&built);
        assert_eq!(direct.index_id(), resumed_id);
    }

    /// A bounded scan whose call was cancelled stops after its first batch
    /// and saves its state, as at a passed deadline; an unbounded scan
    /// ignores the cancellation.
    #[test]
    fn a_cancelled_bounded_scan_stops_after_one_batch_and_resumes() {
        let targets = 600_usize;
        let mut code = Vec::new();
        let calls_end = 5 * targets + 1;
        for index in 0..targets {
            let next = 5 * (index + 1);
            code.push(0xe8);
            code.extend_from_slice(&((calls_end + index - next) as u32).to_le_bytes());
        }
        code.push(0xc3);
        code.extend(std::iter::repeat_n(0xc3, targets));
        let built = prepare("qrefs-cancel", &fixtures::elf64_code(&code));
        let token = crate::decompile::cancel::CancelToken::new();
        token.cancel();
        let far = Some(Instant::now() + std::time::Duration::from_secs(3600));
        let scan = |deadline| {
            crate::decompile::cancel::with_ambient(Some(token.id()), || {
                build(
                    &built.root,
                    &built.binary_id,
                    &built.snapshot,
                    &built.image,
                    &built.index,
                    deadline,
                    &|_| {},
                )
                .unwrap()
            })
        };
        let BuildOutcome::Preparing { fraction, partial } = scan(far) else {
            panic!("a cancelled bounded scan must stop");
        };
        assert!(fraction > 0.0 && fraction < 1.0, "{fraction}");
        assert!(
            (1..=BATCH_FUNCTIONS).contains(&partial.coverage.functions_scanned),
            "{:?}",
            partial.coverage
        );
        let BuildOutcome::Ready(refs) = scan(None) else {
            panic!("an unbounded scan runs to the end");
        };
        assert_eq!(refs.index_id(), ready(&built).index_id());
    }

    #[test]
    fn aarch64_patterns_follow_the_a64_encodings() {
        let layout = Layout {
            mapped: vec![(0x1_0000, 0x3_0000, true)],
            immediates: true,
        };
        fn words(words: &[u32]) -> Vec<u8> {
            words.iter().flat_map(|word| word.to_le_bytes()).collect()
        }
        // Five words at 0x10000, encoded by hand from the A64 tables:
        //   adrp: 1 immlo(2) 10000 immhi(19) rd, with immlo 1 for one page.
        //   add:  0x91000000 | imm12 << 10 | rn << 5 | rd.
        //   bl:   0x94000000 | imm26, in words.
        //   ldr literal: 0x58000000 | imm19 << 5 | rt, in words.
        //   b.eq: 0x54000000 | imm19 << 5, here -4 words.
        let code = words(&[
            0xb000_0000, // adrp x0, 0x11000
            0x9108_d000, // add x0, x0, #0x234
            0x9400_0002, // bl 0x10010
            0x5800_0081, // ldr x1, 0x1001c
            0x54ff_ff80, // b.eq 0x10000
        ]);
        let mut rows = Vec::new();
        let mut coverage = Coverage::default();
        // The function is 0x10000..0x10014. The b.eq targets its own start:
        // control flow inside the function, kept as a self jump because the
        // start is an address other code names (profile v2).
        let mut scan = Scan {
            layout: &layout,
            rows: &mut rows,
            lengths: &mut Vec::new(),
            coverage: &mut coverage,
            function: 7,
            start: 0x1_0000,
            end: 0x1_0014,
        };
        decode_words_for_test(&mut scan, &code, 0x1_0000);
        let found: Vec<Row> = (0..rows.len() / ROW_BYTES)
            .map(|ordinal| Row::decode(&rows, ordinal * ROW_BYTES))
            .collect();
        let summary: Vec<(u64, u64, RefKind)> = found
            .iter()
            .map(|row| (row.source, row.target, row.kind))
            .collect();
        assert_eq!(
            summary,
            vec![
                (0x1_0004, 0x1_1234, RefKind::DataAddress),
                (0x1_0008, 0x1_0010, RefKind::Call),
                (0x1_000c, 0x1_001c, RefKind::DataRead),
                (0x1_0010, 0x1_0000, RefKind::SelfJump),
            ]
        );
        assert!(found.iter().all(|row| row.function == Some(7)));
    }

    /// Branches inside a function are not references, except one back to
    /// the function's own entry. Encodings from the A64 tables:
    /// `b imm26` is 0x14000000 | imm26 and `cbz xt, imm19` is
    /// 0xb4000000 | imm19 << 5 | rt, both counted in words from the branch.
    #[test]
    fn only_a_branch_to_the_own_entry_is_a_self_jump() {
        let layout = Layout {
            mapped: vec![(0x1_0000, 0x3_0000, true)],
            immediates: true,
        };
        let code: Vec<u8> = [
            0xd503_201f_u32,               // 0x10000 nop
            0xb400_0000 | (0x7_ffff << 5), // 0x10004 cbz x0, 0x10000 (-1 word)
            0x17ff_ffff,                   // 0x10008 b 0x10004 (-1 word): inside, not the entry
            0x17ff_fffd,                   // 0x1000c b 0x10000 (-3 words)
            0x1400_0002,                   // 0x10010 b 0x10018: past the end, another place
        ]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
        let mut rows = Vec::new();
        let mut coverage = Coverage::default();
        let mut scan = Scan {
            layout: &layout,
            rows: &mut rows,
            lengths: &mut Vec::new(),
            coverage: &mut coverage,
            function: 3,
            start: 0x1_0000,
            end: 0x1_0014,
        };
        decode_words_for_test(&mut scan, &code, 0x1_0000);
        let found: Vec<(u64, u64, RefKind)> = (0..rows.len() / ROW_BYTES)
            .map(|ordinal| Row::decode(&rows, ordinal * ROW_BYTES))
            .map(|row| (row.source, row.target, row.kind))
            .collect();
        assert_eq!(
            found,
            vec![
                (0x1_0004, 0x1_0000, RefKind::SelfJump),
                (0x1_000c, 0x1_0000, RefKind::SelfJump),
                (0x1_0010, 0x1_0018, RefKind::Jump),
            ]
        );
        // A data pointer scan has no function, so nothing is a self jump.
        assert_eq!(
            RefKind::from_byte(RefKind::SelfJump as u8),
            RefKind::SelfJump
        );
        assert!(!RefKind::SelfJump.is_transfer());
    }

    /// The Go internal ABI passes a string as a pointer register and a
    /// length in the next one. `adrp x0, +1 page` (0xb0000000), `add x0, x0,
    /// #0x234` (0x9108d000), `movz x1, #33` (0xd2800000 | 33 << 5 | 1).
    #[test]
    fn aarch64_records_the_length_beside_a_computed_address() {
        let layout = Layout {
            mapped: vec![(0x1_0000, 0x3_0000, true)],
            immediates: true,
        };
        let run = |words: &[u32]| {
            let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            let mut rows = Vec::new();
            let mut lengths = Vec::new();
            let mut coverage = Coverage::default();
            let mut scan = Scan {
                layout: &layout,
                rows: &mut rows,
                lengths: &mut lengths,
                coverage: &mut coverage,
                function: 0,
                start: 0x1_0000,
                end: 0x1_0000 + code.len() as u64,
            };
            decode_words_for_test(&mut scan, &code, 0x1_0000);
            lengths
                .chunks_exact(LENGTH_BYTES)
                .map(|entry| (u64_at(entry, 0), u32_at(entry, 8)))
                .collect::<Vec<_>>()
        };
        const NOP: u32 = 0xd503_201f;
        assert_eq!(
            run(&[0xb000_0000, 0x9108_d000, 0xd280_0000 | 33 << 5 | 1]),
            [(0x1_1234, 33)]
        );
        // Go moves a length whose bits form a logical immediate with orr:
        // `ORR $16, ZR, R1` is 0xb27c03e1 (as `go tool objdump` prints it
        // for gofmt, darwin/arm64).
        assert_eq!(
            run(&[0xb000_0000, 0x9108_d000, 0xb27c_03e1]),
            [(0x1_1234, 16)]
        );
        // A length into another register than the next one is not taken.
        assert_eq!(
            run(&[0xb000_0000, 0x9108_d000, 0xd280_0000 | 33 << 5 | 2]),
            []
        );
        // Nor one more than four instructions later.
        assert_eq!(
            run(&[
                0xb000_0000,
                0x9108_d000,
                NOP,
                NOP,
                NOP,
                NOP,
                0xd280_0000 | 33 << 5 | 1
            ]),
            []
        );
    }

    /// Constants moved by `movz` and by `orr` from the zero register. The
    /// words and their values are those `go tool objdump` prints for the
    /// darwin/arm64 gofmt build (an independent decoder); the 32-bit form
    /// is `orr w1, wzr, #3` as `llvm-mc -triple=aarch64 -show-encoding`
    /// encodes it.
    #[test]
    fn a64_moved_constants_decode_movz_and_logical_immediates() {
        for (word, value) in [
            (0xd282_0043_u32, 4098_u64),          // MOVD $4098, R3 (movz)
            (0xb240_07e2, 3),                     // ORR $3, ZR, R2
            (0xb240_03e1, 1),                     // ORR $1, ZR, R1
            (0xb27f_03e1, 2),                     // ORR $2, ZR, R1
            (0xb27e_03e5, 4),                     // ORR $4, ZR, R5
            (0xb27c_03e1, 16),                    // ORR $16, ZR, R1
            (0xb27d_07e1, 24),                    // ORR $24, ZR, R1
            (0xb27e_0be2, 28),                    // ORR $28, ZR, R2
            (0xb27f_0fe1, 30),                    // ORR $30, ZR, R1
            (0xb27b_03e1, 32),                    // ORR $32, ZR, R1
            (0xb27a_03e5, 64),                    // ORR $64, ZR, R5
            (0xb202_e7e4, 0xcccc_cccc_cccc_cccc), // MOVD $-3689348814741910324, R4
            (0x3200_07e1, 3),                     // orr w1, wzr, #3
        ] {
            assert_eq!(moved_constant(word), Some(value), "{word:#010x}");
        }
        // Not moves of a constant: orr from another register than zr,
        // movz with a shift, movk, and add.
        for word in [0xb240_0002_u32, 0xd2a0_0021, 0xf280_0021, 0x9108_d000] {
            assert_eq!(moved_constant(word), None, "{word:#010x}");
        }
    }

    /// `elf_with_call` with `main` rewritten (Intel SDM encodings):
    ///
    /// | address  | bytes                | instruction                 |
    /// |----------|----------------------|-----------------------------|
    /// | 0x400100 | 48 8d 05 xx xx xx xx | lea rax, [rip+disp]         |
    /// | 0x400107 | bb nn 00 00 00       | mov ebx, nn                 |
    /// | 0x40010c | c3                   | ret                         |
    ///
    /// `.rodata` holds "Hello, zword!\0" at 0x600200. The lea ends at
    /// 0x400107, so disp = target - 0x400107.
    pub(crate) fn elf_with_go_string(target: u64, length: u32) -> Vec<u8> {
        let mut bytes = elf_with_call();
        let disp = (target - 0x400107) as u32;
        let mut code = vec![0x48, 0x8d, 0x05];
        code.extend_from_slice(&disp.to_le_bytes());
        code.push(0xbb);
        code.extend_from_slice(&length.to_le_bytes());
        code.push(0xc3);
        bytes[0x100..0x10d].copy_from_slice(&code);
        bytes
    }

    fn anchored(bytes: &[u8], name: &str) -> Vec<(u64, String, AnchoredEnd, bool)> {
        let built = prepare(name, bytes);
        let refs = ready(&built);
        refs.anchored_strings()
            .map(|found| {
                (
                    found.address,
                    found.text.to_owned(),
                    found.end,
                    found.inside_run,
                )
            })
            .collect()
    }

    #[test]
    fn reference_anchored_strings_take_the_length_operand_and_skip_plain_strings() {
        // Five of the thirteen characters: an unterminated Go-style string.
        assert_eq!(
            anchored(&elf_with_go_string(0x600200, 5), "qrefs-go-5"),
            vec![(
                0x600200,
                "Hello".to_owned(),
                AnchoredEnd::LengthOperand,
                false
            )]
        );
        // All thirteen, followed by the NUL: the string index lists it.
        assert_eq!(
            anchored(&elf_with_go_string(0x600200, 13), "qrefs-go-13"),
            vec![]
        );
        // The tail "zword!" of the run, up to its NUL: the run's own row
        // starts at 0x600200, so the tail is listed here.
        assert_eq!(
            anchored(&elf_with_go_string(0x600207, 0), "qrefs-go-tail"),
            vec![(0x600207, "zword!".to_owned(), AnchoredEnd::Terminator, true)]
        );
    }

    #[test]
    fn referenced_short_terminated_string_is_kept_without_indexing_all_short_runs() {
        let mut bytes = elf_with_go_string(0x600200, 0);
        bytes[0x200] = b'/';
        bytes[0x201] = 0;
        assert_eq!(
            anchored(&bytes, "qrefs-short-terminated"),
            vec![(0x600200, "/".to_owned(), AnchoredEnd::Terminator, false)]
        );
        // A lone printable byte followed by a non-NUL control byte is not
        // enough evidence to add a one-character row.
        bytes[0x201] = 0xff;
        assert_eq!(anchored(&bytes, "qrefs-short-no-nul"), vec![]);
    }

    /// `fixtures::pe64()` with four `.pdata` rows (x64 exception data:
    /// `RUNTIME_FUNCTION` is begin, end, unwind RVA; an `UNWIND_INFO` whose
    /// first byte has flag 4 in bits 3..8 is followed by the chained
    /// `RUNTIME_FUNCTION`, after its codes padded to an even count):
    ///
    /// | begin  | unwind | chained entry                     |
    /// |--------|--------|-----------------------------------|
    /// | 0x1000 | 0x2100 | none                              |
    /// | 0x1020 | 0x2110 | 0x1000, two codes before it       |
    /// | 0x1030 | 0x2130 | itself (a cycle)                  |
    /// | 0x1040 | 0x2150 | 0x1000 with an unwind RVA past the file |
    ///
    /// Each row's code is a lone `ret` (c3).
    fn pe_with_unwind_chains() -> Vec<u8> {
        let mut b = fixtures::pe64();
        let put32 = |b: &mut Vec<u8>, at: usize, value: u32| {
            b[at..at + 4].copy_from_slice(&value.to_le_bytes())
        };
        put32(&mut b, 0x188 + 8, 0x50);
        put32(&mut b, 0x188 + 40 + 8, 0x200);
        for at in [0x200, 0x220, 0x230, 0x240] {
            b[at] = 0xc3;
        }
        b[0x500..0x504].copy_from_slice(&[0x01, 0, 0, 0]);
        // Two codes (four bytes) precede the chained entry at 0x2110 + 8.
        b[0x510..0x514].copy_from_slice(&[0x01 | (4 << 3), 0, 2, 0]);
        for (at, value) in [(0x518, 0x1000), (0x51c, 0x1001), (0x520, 0x2100)] {
            put32(&mut b, at, value);
        }
        b[0x530..0x534].copy_from_slice(&[0x01 | (4 << 3), 0, 0, 0]);
        for (at, value) in [(0x534, 0x1030), (0x538, 0x1031), (0x53c, 0x2130)] {
            put32(&mut b, at, value);
        }
        b[0x550..0x554].copy_from_slice(&[0x01 | (4 << 3), 0, 0, 0]);
        for (at, value) in [(0x554, 0x1000), (0x558, 0x1001), (0x55c, 0x9000)] {
            put32(&mut b, at, value);
        }
        for (row, (begin, end, unwind)) in [
            (0x1000, 0x1001, 0x2100),
            (0x1020, 0x1021, 0x2110),
            (0x1030, 0x1031, 0x2130),
            (0x1040, 0x1041, 0x2150),
        ]
        .into_iter()
        .enumerate()
        {
            put32(&mut b, 0x580 + row * 12, begin);
            put32(&mut b, 0x584 + row * 12, end);
            put32(&mut b, 0x588 + row * 12, unwind);
        }
        put32(&mut b, 0x98 + 112 + 24, 0x2180);
        put32(&mut b, 0x98 + 112 + 28, 48);
        b
    }

    #[test]
    fn file_reads_past_the_end_are_refused_before_allocating() {
        let path = std::env::temp_dir().join(format!(
            "zword-quick-refs-read-at-{}.bin",
            std::process::id()
        ));
        std::fs::write(&path, (0u8..16).collect::<Vec<_>>()).unwrap();
        let mut file = std::fs::File::open(&path).unwrap();
        assert_eq!(read_file_at(&mut file, 12, 4), Some(vec![12, 13, 14, 15]));
        assert_eq!(read_file_at(&mut file, 0, 16).map(|b| b.len()), Some(16));
        // One byte past the end, a claimed size far past it, and an offset
        // whose end overflows all read nothing.
        assert_eq!(read_file_at(&mut file, 12, 5), None);
        assert_eq!(read_file_at(&mut file, 0, 48 << 20), None);
        assert_eq!(read_file_at(&mut file, u64::MAX, 1), None);
        drop(file);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn chained_unwind_records_name_the_parent_and_malformed_chains_end() {
        let built = prepare("quick-refs-unwind-chains", &pe_with_unwind_chains());
        let address = |ordinal: u32| built.index.function(ordinal as usize).address;
        let pairs: Vec<(u64, u64)> =
            pe_chained_parents(&built.snapshot, &built.image, &built.index)
                .into_iter()
                .map(|(fragment, parent)| (address(fragment), address(parent)))
                .collect();
        // The cycle names only itself and is dropped; the record past the end
        // of the file still names its parent before the chain stops.
        assert_eq!(
            pairs,
            vec![
                (0x1_4000_1020, 0x1_4000_1000),
                (0x1_4000_1040, 0x1_4000_1000)
            ]
        );
        // One fragment's primary function, as decompile resolves an address
        // inside it: the cycle and a function that is no fragment have none.
        let primary = |address: u64| {
            let function = built.index.at_entry(address).unwrap();
            pe_chained_primary(&built.snapshot, &built.image, &built.index, &function)
                .map(|parent| parent.address)
        };
        assert_eq!(primary(0x1_4000_1020), Some(0x1_4000_1000));
        assert_eq!(primary(0x1_4000_1040), Some(0x1_4000_1000));
        assert_eq!(primary(0x1_4000_1030), None);
        assert_eq!(primary(0x1_4000_1000), None);
        // The table is persisted and read back through the reference source.
        let refs = ready(&built);
        let fragment = built.index.at_entry(0x1_4000_1020).unwrap().ordinal as u32;
        let parent = built.index.at_entry(0x1_4000_1000).unwrap().ordinal as u32;
        assert_eq!(refs.chained_parent(fragment), Some(parent));
        assert_eq!(refs.chained_parent(parent), None);
        // A directory that claims more rows than the file holds yields nothing.
        let mut truncated = pe_with_unwind_chains();
        truncated[0x98 + 112 + 28..0x98 + 112 + 32].copy_from_slice(&0x10_0000_u32.to_le_bytes());
        let built = prepare("quick-refs-unwind-truncated", &truncated);
        assert!(pe_chained_parents(&built.snapshot, &built.image, &built.index).is_empty());
    }

    #[test]
    fn x86_jumps_to_the_own_entry_are_self_jumps() {
        // 0x1000: nop (90); 0x1001: jne 0x1000 (75 fd); 0x1003: jmp 0x1001
        // (eb fc); 0x1005: ret (c3).
        let built = prepare(
            "qrefs-self",
            &fixtures::elf64_code(&[0x90, 0x75, 0xfd, 0xeb, 0xfc, 0xc3]),
        );
        let refs = ready(&built);
        let (total, rows) = refs.references_to(0x1000, 0x1006, 0, 16);
        assert_eq!(total, 1, "{rows:?}");
        assert_eq!((rows[0].source, rows[0].kind), (0x1001, RefKind::SelfJump));
    }

    /// The data references the AArch64 matcher records for `words` placed
    /// at 0x10000, as `(source, target, kind)`. Pages 0x10000..0x30000 are
    /// mapped. The function covers every word, so branches inside it are
    /// not recorded.
    fn a64_data_rows(code: &[u32]) -> Vec<(u64, u64, RefKind)> {
        let layout = Layout {
            mapped: vec![(0x1_0000, 0x3_0000, true)],
            immediates: true,
        };
        let bytes: Vec<u8> = code.iter().flat_map(|word| word.to_le_bytes()).collect();
        let mut rows = Vec::new();
        let mut coverage = Coverage::default();
        let mut scan = Scan {
            layout: &layout,
            rows: &mut rows,
            lengths: &mut Vec::new(),
            coverage: &mut coverage,
            function: 0,
            start: 0x1_0000,
            end: 0x1_0000 + bytes.len() as u64,
        };
        decode_words_for_test(&mut scan, &bytes, 0x1_0000);
        (0..rows.len() / ROW_BYTES)
            .map(|ordinal| Row::decode(&rows, ordinal * ROW_BYTES))
            .filter(|row| !row.kind.is_transfer())
            .map(|row| (row.source, row.target, row.kind))
            .collect()
    }

    #[test]
    fn aarch64_page_registers_are_forgotten_when_another_instruction_writes_them() {
        // Encodings, from the A64 instruction tables:
        //   adrp xd, +1 page:        0xb0000000 | rd           (immlo 1)
        //   ldr xt, [xn, #8]:        0xf9400400 | rn << 5 | rt (imm12 1, scale 8)
        //   add xd, xn, #4:          0x91001000 | rn << 5 | rd
        //   ldp xt, xt2, [sp]:       0xa94003e0 | rt2 << 10 | rt
        //   ldr xt, [xn], #8:        0xf8408400 | rn << 5 | rt (post-index)
        //   ldr xt, [xn, #8]!:       0xf8408c00 | rn << 5 | rt (pre-index)
        //   stxr ws, xt, [xn]:       0xc8007c00 | rs << 16 | rn << 5 | rt
        //   bl +0 words:             0x94000000
        //   blraaz x8:               0xd63f081f | 8 << 5
        //   retab:                   0xd65f0fff
        //   nop:                     0xd503201f
        let adrp = |rd: u32| 0xb000_0000 | rd;
        let load = |rt: u32, rn: u32| 0xf940_0400 | rn << 5 | rt;
        let add = |rd: u32, rn: u32| 0x9100_1000 | rn << 5 | rd;
        const NOP: u32 = 0xd503_201f;

        // The page stays known across an unrelated instruction.
        assert_eq!(
            a64_data_rows(&[adrp(9), NOP, load(0, 9)]),
            [(0x1_0008, 0x1_1008, RefKind::DataRead)]
        );
        // `ldp x8, x9, [sp]` loads x9 as its second register.
        assert_eq!(
            a64_data_rows(&[adrp(9), 0xa940_03e0 | 9 << 10 | 8, load(0, 9)]),
            []
        );
        // ...and x8 as its first.
        assert_eq!(
            a64_data_rows(&[adrp(8), 0xa940_03e0 | 9 << 10 | 8, load(0, 8)]),
            []
        );
        // A post-indexed and a pre-indexed load write their base register.
        assert_eq!(
            a64_data_rows(&[adrp(9), 0xf840_8400 | 9 << 5, load(1, 9)]),
            []
        );
        assert_eq!(
            a64_data_rows(&[adrp(9), 0xf840_8c00 | 9 << 5, load(1, 9)]),
            []
        );
        // `stxr w9, x0, [x1]` writes its status into w9.
        assert_eq!(
            a64_data_rows(&[adrp(9), 0xc800_7c00 | 9 << 16 | 1 << 5, load(2, 9)]),
            []
        );
        // A call does not preserve x1, and does preserve x19. The call
        // targets its own address, inside the function.
        assert_eq!(a64_data_rows(&[adrp(1), 0x9400_0000, add(0, 1)]), []);
        assert_eq!(
            a64_data_rows(&[adrp(19), 0x9400_0000, add(0, 19)]),
            [(0x1_0008, 0x1_1004, RefKind::DataAddress)]
        );
        // The same for an authenticated call through a register.
        assert_eq!(
            a64_data_rows(&[adrp(1), 0xd63f_081f | 8 << 5, add(0, 1)]),
            []
        );
        assert_eq!(
            a64_data_rows(&[adrp(19), 0xd63f_081f | 8 << 5, add(0, 19)]),
            [(0x1_0008, 0x1_1004, RefKind::DataAddress)]
        );
        // After an authenticated return nothing is known.
        assert_eq!(a64_data_rows(&[adrp(19), 0xd65f_0fff, add(0, 19)]), []);
        // `adrp xzr` writes nothing, and `add x0, sp, #4` reads the stack
        // pointer, which is register number 31 too.
        assert_eq!(a64_data_rows(&[adrp(31), add(0, 31)]), []);
    }

    #[test]
    fn aarch64_page_registers_follow_forward_branches_past_a_return() {
        // The shape of a function with an early return, as compilers emit
        // it on arm64e. Encodings as in the test above, and:
        //   cbz x8, +3 words:            0xb4000068
        //   ldp x20, x19, [sp], #0x20:   0xa8c24ff4 (post-index, writes sp)
        //   retab:                       0xd65f0fff
        //
        // | pc      | instruction              |
        // |---------|--------------------------|
        // | 0x10000 | adrp x19, 0x11000        |
        // | 0x10004 | ldr x8, [x19, #8]        |
        // | 0x10008 | cbz x8, 0x10014          |
        // | 0x1000c | ldp x20, x19, [sp], #32  |
        // | 0x10010 | retab                    |
        // | 0x10014 | ldr x8, [x19, #8]        |
        //
        // 0x10014 is reached only by the cbz, where x19 still holds the
        // page. The ldp and the return before it are another path.
        let adrp = |rd: u32| 0xb000_0000 | rd;
        let load = |rt: u32, rn: u32| 0xf940_0400 | rn << 5 | rt;
        const NOP: u32 = 0xd503_201f;
        let read = |pc: u64| (pc, 0x1_1008, RefKind::DataRead);
        assert_eq!(
            a64_data_rows(&[
                adrp(19),
                load(8, 19),
                0xb400_0068,
                0xa8c2_4ff4,
                0xd65f_0fff,
                load(8, 19)
            ]),
            [read(0x1_0004), read(0x1_0014)]
        );
        // Without the branch nothing carries x19 past the ldp.
        assert_eq!(
            a64_data_rows(&[
                adrp(19),
                load(8, 19),
                NOP,
                0xa8c2_4ff4,
                0xd65f_0fff,
                load(8, 19)
            ]),
            [read(0x1_0004)]
        );
        // The falling-through path sets x19 to another page (immlo 2, so
        // two pages up): the two ways of reaching 0x10010 disagree, so the
        // register is unknown there.
        assert_eq!(
            a64_data_rows(&[
                adrp(19),
                0xb400_0068, // cbz x8, 0x10010
                0xd000_0013, // adrp x19, 0x12000
                NOP,
                load(8, 19)
            ]),
            []
        );
        // Both ways agree: known.
        assert_eq!(
            a64_data_rows(&[adrp(19), 0xb400_0068, NOP, NOP, load(8, 19)]),
            [read(0x1_0010)]
        );
        // An unconditional forward jump carries its registers too, and the
        // skipped instruction after it starts from nothing.
        //   b +2 words: 0x14000002
        assert_eq!(
            a64_data_rows(&[adrp(19), 0x1400_0002, load(8, 19), load(8, 19)]),
            [read(0x1_000c)]
        );
    }

    #[test]
    fn aarch64_vector_stores_are_writes() {
        // adrp x8, +1 page; then, with imm12 1 and a 16 byte scale:
        //   str q0, [x8, #16]: 0x3d800000 | 1 << 10 | 8 << 5
        //   ldr q0, [x8, #16]: 0x3dc00000 | 1 << 10 | 8 << 5
        // and with an 8 byte scale:
        //   str d0, [x8, #8]:  0xfd000000 | 1 << 10 | 8 << 5
        //   str x0, [x8, #8]:  0xf9000000 | 1 << 10 | 8 << 5
        assert_eq!(
            a64_data_rows(&[
                0xb000_0008,
                0x3d80_0500,
                0x3dc0_0500,
                0xfd00_0500,
                0xf900_0500
            ]),
            [
                (0x1_0004, 0x1_1010, RefKind::DataWrite),
                (0x1_0008, 0x1_1010, RefKind::DataRead),
                (0x1_000c, 0x1_1008, RefKind::DataWrite),
                (0x1_0010, 0x1_1008, RefKind::DataWrite),
            ]
        );
    }

    #[test]
    fn overlapping_declared_extents_stop_at_the_total_decode_bound() {
        use crate::discovery::{
            CandidateConfidence, CandidateEvidence, Discovery, DiscoveryStatus, FunctionCandidate,
        };
        // 64 KiB of `nop`, and 64 function symbols one byte apart that each
        // declare the whole mapping as their size. Decoding every extent
        // would read 64 * 64 KiB = 4 MiB. The bound for this image is the
        // 1 MiB floor, which 16 extents of about 64 KiB reach.
        let code = vec![0x90_u8; 64 * 1024];
        let scratch = fixtures::Scratch::new("qrefs-overlap");
        let root = scratch.0.clone();
        let binary_id = import_fixture(&root, &fixtures::elf64_code(&code));
        let snapshot = open_snapshot(&root, &binary_id).unwrap();
        let image = ImageSource::resolve_in_store(&root, &snapshot)
            .unwrap()
            .open()
            .unwrap();
        let candidates: Vec<FunctionCandidate> = (0..64_u64)
            .map(|index| FunctionCandidate {
                address: 0x1000 + index,
                arm_mode: None,
                code_architecture: None,
                name: None,
                confidence: CandidateConfidence::SymbolTable,
                evidence: vec![CandidateEvidence::ElfSymbol {
                    declared_size: Some(64 * 1024),
                    dynamic: false,
                }],
                extent: None,
            })
            .collect();
        let discovery = Discovery {
            status: DiscoveryStatus::Complete,
            scope: None,
            limits: function_index::DISCOVERY_LIMITS,
            candidates,
            inferred_macho_data: Vec::new(),
            unexplored_ranges: Vec::new(),
            limits_reached: Vec::new(),
            decoded_instructions: 0,
            decoded_bytes: 0,
            scanned_bytes: 0,
            warnings: Vec::new(),
        };
        let index =
            function_index::build_from_discovery(&root, &binary_id, &snapshot, &image, discovery)
                .unwrap();
        assert_eq!(index.len(), 64);
        assert_eq!(index.function(63).end, 0x1000 + 63 + 64 * 1024);
        let BuildOutcome::Ready(refs) =
            build(&root, &binary_id, &snapshot, &image, &index, None, &|_| {}).unwrap()
        else {
            panic!("no deadline was given");
        };
        let coverage = &refs.header.coverage;
        assert!(coverage.decode_limit_reached, "{coverage:?}");
        assert_eq!(refs.header.status, RefStatus::Partial);
        // Each extent is cut at the end of the mapping, so the first is
        // 65536 bytes and each later one a byte shorter. The scan stops
        // before the first extent that starts at or past 1 MiB decoded:
        // 17 extents decode 17 * 65536 - 136 bytes.
        assert_eq!(coverage.functions_scanned, 17);
        assert_eq!(coverage.bytes_decoded, 17 * 65536 - (0..17).sum::<u64>());
        assert_eq!(coverage.function_count, 64);
    }

    /// Run the AArch64 matcher over a buffer through a temporary image-less
    /// window substitute: the buffer is written to a file-backed ELF.
    fn decode_words_for_test(scan: &mut Scan<'_>, code: &[u8], base: u64) {
        let scratch = fixtures::Scratch::new("qrefs-a64");
        let mut elf = fixtures::elf64_code(code);
        // e_machine = EM_AARCH64 (183), entry and segment address = base.
        elf[18..20].copy_from_slice(&183_u16.to_le_bytes());
        elf[24..32].copy_from_slice(&base.to_le_bytes());
        elf[0x40 + 16..0x40 + 24].copy_from_slice(&base.to_le_bytes());
        elf[0x40 + 24..0x40 + 32].copy_from_slice(&base.to_le_bytes());
        let path = fixtures::write(&scratch.0, &elf);
        let image = Image::open(&path).unwrap();
        assert_eq!(image.info.architecture, "aarch64");
        let mut window = CodeWindow::new(&image);
        assert!(scan_aarch64(scan, &mut window));
    }

    /// The C++ class fixture with the `.init_array` section header's
    /// `sh_size` set to 0xe974d780502f5108, the one field of the corrupted
    /// copy found by the class track that makes the scan spin. The data
    /// pointer scan used to step through that range one failed 1 MiB read
    /// at a time: about 2^44 steps.
    pub(crate) fn huge_init_array_elf() -> Vec<u8> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/classes/hier-gcc-O2");
        let mut bytes = std::fs::read(path).unwrap();
        let shoff = u64::from_le_bytes(bytes[40..48].try_into().unwrap()) as usize;
        let header = shoff + 21 * 64;
        // SHT_INIT_ARRAY, 8 bytes long, in the unmodified fixture.
        assert_eq!(u32_at(&bytes, header + 4), 14);
        assert_eq!(u64_at(&bytes, header + 32), 8);
        bytes[header + 32..header + 40].copy_from_slice(&0xe974_d780_502f_5108_u64.to_le_bytes());
        bytes
    }

    #[test]
    fn a_data_section_with_a_corrupt_huge_size_is_scanned_in_bounded_time() {
        let built = prepare("qrefs-huge-init-array", &huge_init_array_elf());
        let started = Instant::now();
        let refs = ready(&built);
        assert!(
            started.elapsed() < std::time::Duration::from_secs(20),
            "{:?}",
            started.elapsed()
        );
        assert!(refs.header.coverage.functions_scanned > 0);
        assert!(!refs.header.coverage.data_scan_limit_reached);
    }

    /// The Mach-O build of the class fixture with the size of its
    /// `__DATA_CONST,__const` section set to 0xe007403ed193265e: the same
    /// fault through the Mach-O section table (found by fuzzing mutated
    /// copies of the gate corpus Mach-O binaries).
    #[test]
    fn a_macho_data_section_with_a_corrupt_huge_size_is_scanned_in_bounded_time() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/classes/hier-macho-O2.dylib");
        let mut bytes = std::fs::read(path).unwrap();
        // The third section header of the __DATA_CONST segment command.
        let header = 496;
        assert_eq!(&bytes[header..header + 7], b"__const");
        assert_eq!(&bytes[header + 16..header + 28], b"__DATA_CONST");
        assert_eq!(u64_at(&bytes, header + 40), 0x3f0);
        bytes[header + 40..header + 48].copy_from_slice(&0xe007_403e_d193_265e_u64.to_le_bytes());
        let built = prepare("qrefs-huge-macho-const", &bytes);
        let started = Instant::now();
        let refs = ready(&built);
        assert!(
            started.elapsed() < std::time::Duration::from_secs(20),
            "{:?}",
            started.elapsed()
        );
        assert!(refs.header.coverage.functions_scanned > 0);
    }

    #[test]
    fn a_failed_data_read_moves_to_the_next_stride_point_inside_a_mapping() {
        let stride = MAX_MAPPED_BYTE_READ as u64;
        let layout = Layout {
            mapped: vec![
                (0x1000, 0x2000, false),
                (0x1000 + 5 * stride + 7, 0x1000 + 5 * stride + 9, false),
                (0x1000 + 9 * stride - 4, 0x1000 + 9 * stride + 4, false),
            ],
            immediates: false,
        };
        // Inside a mapping: the next stride point, as before.
        assert_eq!(
            next_data_read(&layout, 0x1000 - stride, u64::MAX),
            Some(0x1000)
        );
        // The second mapping holds no stride point; the third does.
        assert_eq!(
            next_data_read(&layout, 0x1000, u64::MAX),
            Some(0x1000 + 9 * stride)
        );
        // Past every mapping, or past the end of the range: done.
        assert_eq!(next_data_read(&layout, 0x1000 + 9 * stride, u64::MAX), None);
        assert_eq!(next_data_read(&layout, 0x1000, 0x1000 + 9 * stride), None);
        assert_eq!(next_data_read(&layout, u64::MAX - 3, u64::MAX), None);
    }

    /// The smallest AVR executable with initialised data, laid out as
    /// avr-gcc lays out a real one (robustness-6, batch 12: a 704-byte AVR
    /// `hello-world` made `callers`, `xrefs` and `callees` panic, because
    /// the data-pointer scan read AVR's 2-byte pointers as 4-byte ones).
    ///
    /// | address  | bytes | instruction / value          |
    /// |----------|-------|------------------------------|
    /// | 0x0      | 01 d0 | rcall 0x4                    |
    /// | 0x2      | 08 95 | ret                          |
    /// | 0x4      | 08 95 | ret                          |
    /// | 0x800060 | 04 00 | .data: 16-bit pointer to 0x4 |
    /// | 0x800062 | 00 00 |                              |
    fn avr_with_data_pointer() -> Vec<u8> {
        let text: &[u8] = &[0x01, 0xd0, 0x08, 0x95, 0x08, 0x95];
        let data: &[u8] = &[0x04, 0x00, 0x00, 0x00];
        let names: &[u8] = b"\0.text\0.data\0.shstrtab\0";
        let (text_at, data_at, names_at, sections_at) = (116_u32, 122_u32, 126_u32, 152_u32);
        let mut elf = vec![0x7f, b'E', b'L', b'F', 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        for (value, width) in [
            (2, 2),           // e_type ET_EXEC
            (83, 2),          // e_machine EM_AVR
            (1, 4),           // e_version
            (0, 4),           // e_entry
            (52, 4),          // e_phoff
            (sections_at, 4), // e_shoff
            (0x82, 4),        // e_flags: avr:2, link-relax
            (52, 2),          // e_ehsize
            (32, 2),          // e_phentsize
            (2, 2),           // e_phnum
            (40, 2),          // e_shentsize
            (4, 2),           // e_shnum
            (3, 2),           // e_shstrndx
        ] {
            elf.extend_from_slice(&u32::to_le_bytes(value)[..width]);
        }
        let words = |elf: &mut Vec<u8>, values: &[u32]| {
            for value in values {
                elf.extend_from_slice(&value.to_le_bytes());
            }
        };
        // PT_LOAD text (R E) and PT_LOAD data (RW, loaded after the text).
        words(&mut elf, &[1, text_at, 0, 0, 6, 6, 5, 2]);
        words(&mut elf, &[1, data_at, 0x0080_0060, 6, 4, 4, 6, 1]);
        assert_eq!(elf.len(), text_at as usize);
        elf.extend_from_slice(text);
        elf.extend_from_slice(data);
        elf.extend_from_slice(names);
        elf.resize(sections_at as usize, 0);
        words(&mut elf, &[0; 10]);
        words(&mut elf, &[1, 1, 6, 0, text_at, 6, 0, 0, 2, 0]);
        words(&mut elf, &[7, 1, 3, 0x0080_0060, data_at, 4, 0, 0, 1, 0]);
        words(
            &mut elf,
            &[13, 3, 0, 0, names_at, names.len() as u32, 0, 0, 1, 0],
        );
        elf
    }

    #[test]
    fn avr_data_holds_two_byte_pointers() {
        let built = prepare("qrefs-avr", &avr_with_data_pointer());
        let refs = ready(&built);
        assert!(built.index.at_entry(0x4).is_some());
        let (total, rows) = refs.references_to(0x4, 0x5, 0, 16);
        assert!(
            rows.iter()
                .any(|row| row.kind == RefKind::DataPointer && row.source == 0x0080_0060),
            "{total} {rows:?}"
        );
        assert!(refs.header.coverage.data_bytes_scanned >= 4);
    }
}
