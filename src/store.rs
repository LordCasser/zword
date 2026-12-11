use std::{
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, ErrorKind, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sha2_fast::{Digest as FastDigest, Sha256 as FastSha256};

use crate::analysis::{
    AnalysisProfile, AnalysisStatus, Block, BoundaryConfidence, FunctionGraph, Limits,
};
use crate::android_jni::{self, BindingEvidence, BindingInput, BindingStatus};
use crate::batch_pack::{self, PackSource};
use crate::io_stats::{self, Op};
use crate::semantic_pack;

#[path = "store/import_paths.rs"]
mod import_paths;

pub(crate) use import_paths::NonRegularImportFile;
#[cfg(windows)]
pub(crate) use import_paths::open_windows_import_child;

#[path = "store/indexed_graph.rs"]
mod indexed_graph;

#[path = "store/trust.rs"]
pub mod trust;

const STORE_VERSION: u32 = 3;
const MAX_PAGE_BLOCKS: usize = 256;
const MAX_PAGE_BYTES: usize = 2 * 1024 * 1024;
// Current macOS restore IPSWs exceed 16 GiB. Snapshotting streams the input;
// retain a finite default while allowing these archives without reconfiguration.
const DEFAULT_MAX_INPUT_BYTES: u64 = 32 * 1024 * 1024 * 1024;
const MAX_MANIFEST_BYTES: u64 = 4 * 1024 * 1024;
const MAX_GRAPH_LOAD_BYTES: u64 = 64 * 1024 * 1024;
const MAX_CHILD_ORIGIN_BYTES: u64 = 64 * 1024;
const MAX_WARNINGS: usize = 256;
const MAX_WARNING_BYTES: usize = 512;
pub(crate) const MAX_CALL_TARGETS: usize = 1024;
const LOOKUP_SLOTS: u8 = 128;
const MAX_LOOKUP_BYTES: u64 = 4096;
const LOADER_PROFILE: &str = "default-loader-v1";

fn executable_loader_profile(format: &str) -> &'static str {
    // The new Mach-O loader uses initial segment permissions and a VM entry.
    if format == "macho" {
        "macho-loader-v2"
    } else {
        LOADER_PROFILE
    }
}

const DIRECT_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v2");
const X86_TABLE_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v3");
const AARCH64_TABLE_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v4");
const MACHO_TABLE_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v5");
const PE_TABLE_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v6");
const GO_CALL_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v7");
const PE_GO_CALL_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v8");
const PE_IMPORT_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v9");
const I386_GO_CALL_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v10");
const THUMB_IT_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v11");
const ARM32_TRANSFERS_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v12");
const ARM32_PARALLEL_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v13");
/// Sweep profile v46: evidence-based noreturn calls, table guards outside
/// the entry block, several tables per function, classified boundaries.
const FUNCTION_BOUNDS_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v14");
const BOUNDED_DISPATCH_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v15");
const EXTENDED_DISPATCH_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v16");
const MACHO_CLEANUP_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v17");

const MIPS_DELAY_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v18");

const MIPS_O32_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v19");
const PE_EXCEPTION_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v20");
const VERIFIED_PE_HANDLER_ANALYZER: &str =
    concat!(identity_version!(), "+reachable-disassembly-v21");
const PE_DISPATCH_REENTRY_ANALYZER: &str =
    concat!(identity_version!(), "+reachable-disassembly-v22");
const PE_REMAPPED_SWITCH_ANALYZER: &str =
    concat!(identity_version!(), "+reachable-disassembly-v23");
const PE_SWITCH_BOUNDS_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v24");
const PE_FH4_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v25");
const GO_PANIC_RECOVERY_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v26");
const MACHO_TYPED_LSDA_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v27");
/// Mach-O arm64 with the detached traversal also seeded by landing pads that
/// have catch or filter actions (sweep profiles v93 and v94).
const MACHO_ACTION_PAD_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v32");
/// Mach-O arm64 graphs include observed writes to preserved registers.
const MACHO_CALLEE_WRITES_ANALYZER: &str =
    concat!(identity_version!(), "+reachable-disassembly-v43");
const XBE_KERNEL_IMPORT_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v28");
const R5900_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v29");
/// Little-endian RISC-V ELF graphs (sweep profile v95).
const RISCV_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v33");
/// PowerPC ELF graphs (sweep profile v104).
const POWER_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v38");
/// MIPS32/MIPS64 ELF graphs (sweep profile v105).
const MIPS_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v39");
/// SPARC ELF graphs (sweep profile v107).
const SPARC_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v40");
/// AVR ELF graphs (sweep profile v108).
const AVR_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v41");
/// Xtensa ELF graphs (sweep profile v109).
const XTENSA_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v42");
const MACHO_EARLY_STACK_FAILURE_ANALYZER: &str =
    concat!(identity_version!(), "+reachable-disassembly-v30");
/// PE x64 with language handlers identified by kind (sweep profile v92).
const PE_HANDLER_KIND_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v31");
/// PE x64 with witnessed nonreturning FH4 rethrows (sweep profile v112).
const PE_FH4_RETHROW_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v44");
/// PE ARM64 graphs with A64 literal loads and, in an ARM64X image, the
/// code map's instruction set per range (sweep profile v121). The x64
/// functions of an ARM64X image are saved as PE x86-64 graphs.
const PE_AARCH64_ANALYZER: &str = concat!(identity_version!(), "+reachable-disassembly-v49");
/// PE i386 with 32-bit import slots and callee stack evidence (sweep
/// profile v120, `AnalysisProfile::I386Abi`, and one-function commands
/// under `AnalysisProfile::Current`).
const PE_I386_ABI_ANALYZER: &str =
    concat!(identity_version!(), "+reachable-disassembly-i386-abi-v1");
/// PE x64 under `AnalysisProfile::Current` (sweep profile v124 and
/// one-function commands): v112's rules, with unwind records also read from
/// read-only code where no loader write reaches them. Sweeps v112 to v123
/// arrive as `AnalysisProfile::PrePeUnwindInCode` and keep
/// `PE_FH4_RETHROW_ANALYZER`.
const PE_UNWIND_IN_CODE_ANALYZER: &str = concat!(
    identity_version!(),
    "+reachable-disassembly-pe-unwind-in-code-v1"
);
/// Linked ARM32 ELF under `AnalysisProfile::Current` (sweep profile v134
/// and one-function commands): the function-bounds rules, with the
/// Thumb-only core an ELF declares in its own metadata as observed mode
/// evidence (`Image::arm32_elf_core_mode`). Sweeps v70 and earlier arrive
/// under older profiles and keep `FUNCTION_BOUNDS_ANALYZER`.
const ARM32_ELF_CORE_ANALYZER: &str = concat!(
    identity_version!(),
    "+reachable-disassembly-arm32-elf-core-v1"
);

// ---- Issue #24: the analyzer id of the no-return closure. Keep this id,
// the sweep profiles v130 and v131 (`sweep.rs`) and the rule's switch
// (`analysis::noreturn_closure_applies`) together when renumbering. ----
/// ELF x86-64 and AArch64 under `AnalysisProfile::Current` (sweep profiles
/// v130 and v131, and one-function commands): calls that do not return are
/// settled over the image's direct-call graph, and a path ends, with the
/// graph partial, at a call whose fallthrough is another function's
/// (`analysis::noreturn_closure`, `analysis::FUNCTION_END_WARNING_PREFIX`).
/// Sweeps v126, v127 and earlier arrive as
/// `AnalysisProfile::PreXbeKernelImports` and keep the analyzer ids they
/// were saved under.
pub(crate) const ELF_NORETURN_CLOSURE_ANALYZER: &str = concat!(
    identity_version!(),
    "+reachable-disassembly-elf-noreturn-closure-v1"
);
// ---- Issue #25: the analyzer id of the PLT export evidence. Keep this id
// and the sweep profiles v132 and v133 (`sweep.rs`) together when
// renumbering. ----
/// ELF x86-64 and AArch64 under `AnalysisProfile::Current` (sweep profiles
/// v132 and v133, and one-function commands): the closure analyzer's
/// graphs, with the evidence that names a PLT stub of one of the image's
/// own exports (`analysis::PLT_EXPORT_WARNING_PREFIX`). Sweeps v130 and
/// v131 arrive as `AnalysisProfile::PreElfPltExports` and keep
/// `ELF_NORETURN_CLOSURE_ANALYZER`.
pub(crate) const ELF_PLT_EXPORTS_ANALYZER: &str = concat!(
    identity_version!(),
    "+reachable-disassembly-elf-plt-exports-v1"
);

/// PE x64 under `AnalysisProfile::PeAnySizeDirectory` (sweep profile v129,
/// and one-function commands on an image whose exception directory is
/// larger than the readers of sweep v124 read in full): the directory is
/// read whatever its row count. Every other PE x64 image keeps
/// `PE_UNWIND_IN_CODE_ANALYZER`, under which those readers and this one
/// build the same graph.
const PE_ANY_SIZE_DIRECTORY_ANALYZER: &str = concat!(
    identity_version!(),
    "+reachable-disassembly-pe-any-size-directory-v1"
);

/// `Current` is two analyzers for PE x64: an image whose exception
/// directory is larger than the readers of sweep v124 read in full is
/// analyzed, and its graphs are named, as `PeAnySizeDirectory`. A graph the
/// earlier readers saved for such an image (each function partial, the
/// directory "not indexed") is therefore never served for `Current`.
///
/// The row count comes from the headers of the binary's snapshot in this
/// store, which is what the analyzer reads it from. A binary this store
/// holds no snapshot of keeps `Current`.
fn resolved_profile(root: &Path, binary_id: &str, profile: AnalysisProfile) -> AnalysisProfile {
    if matches!(profile, AnalysisProfile::Current)
        && large_pe_x64_exception_directory(root, binary_id)
    {
        AnalysisProfile::PeAnySizeDirectory
    } else {
        profile
    }
}

/// Whether the snapshot of `binary_id` is a PE32+ x64 file whose headers
/// declare more exception rows than `image::PE_X64_LEGACY_EXCEPTION_ROWS`.
///
/// The snapshot is not hashed here. Its ID is the digest of its bytes, so
/// the answer is a property of the ID and is remembered per process; and
/// either answer names a graph that an analysis of the verified input made,
/// so a damaged snapshot can cost a cached graph but cannot change one.
fn large_pe_x64_exception_directory(root: &Path, binary_id: &str) -> bool {
    type Known = std::collections::HashMap<String, bool>;
    static KNOWN: std::sync::Mutex<Option<Known>> = std::sync::Mutex::new(None);
    const MAX_KNOWN: usize = 4096;
    if let Ok(known) = KNOWN.lock()
        && let Some(large) = known.as_ref().and_then(|known| known.get(binary_id))
    {
        return *large;
    }
    let Some(rows) = snapshot_exception_rows(root, binary_id) else {
        return false;
    };
    let large = rows.is_some_and(|rows| rows > crate::image::PE_X64_LEGACY_EXCEPTION_ROWS);
    if let Ok(mut known) = KNOWN.lock() {
        let known = known.get_or_insert_with(Known::new);
        if known.len() >= MAX_KNOWN {
            known.clear();
        }
        known.insert(binary_id.to_owned(), large);
    }
    large
}

/// The exception row count in the headers of the stored input of
/// `binary_id`: `None` when the store holds no readable input file for it,
/// `Some(None)` when the input is not a PE32+ x64 file.
fn snapshot_exception_rows(root: &Path, binary_id: &str) -> Option<Option<u64>> {
    validate_binary_id(binary_id).ok()?;
    let dir = object_directory(root, binary_id, false).ok()?;
    let mut candidates = Vec::from([dir.join("input.bin")]);
    if let Ok(entries) = fs::read_dir(&dir) {
        for entry in entries.flatten().take(128) {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with("input-") && name.ends_with(".bin") {
                candidates.push(entry.path());
            }
        }
    }
    candidates.into_iter().find_map(|path| {
        let metadata = fs::symlink_metadata(&path).ok()?;
        if is_redirect(&metadata) || !metadata.is_file() {
            return None;
        }
        let mut file = File::open(&path).ok()?;
        Some(crate::image::pe_x64_exception_directory_rows(&mut file))
    })
}
/// ELF x86-64 under `AnalysisProfile::Current` (one-function commands and
/// sweep v137):
/// the PLT export analyzer's rules, with the jump tables of unoptimized
/// code recovered too (`jump_table::infer_all`). Sweep v132 arrives as
/// `PreUnoptimizedDispatch` and keeps `ELF_PLT_EXPORTS_ANALYZER`; earlier
/// ELF x86-64 sweeps and callee reads keep the names they had.
const ELF_X64_UNOPTIMIZED_DISPATCH_ANALYZER: &str = concat!(
    identity_version!(),
    "+reachable-disassembly-unoptimized-dispatch-v1"
);

fn analyzer_version(
    profile: AnalysisProfile,
    format: &str,
    architecture: &str,
    arm_mode: Option<crate::arm32::ArmMode>,
) -> &'static str {
    // Only `Current` itself (one-function commands and sweep v137) recovers
    // the jump tables of unoptimized ELF x86-64 code; sweep v132 arrives as
    // `PreUnoptimizedDispatch`, which is `Current` without them, and keeps
    // the PLT export analyzer's name.
    if matches!(profile, AnalysisProfile::Current) && format == "elf" && architecture == "x86_64" {
        return ELF_X64_UNOPTIMIZED_DISPATCH_ANALYZER;
    }
    let profile = match profile {
        AnalysisProfile::PreUnoptimizedDispatch => AnalysisProfile::Current,
        profile => profile,
    };
    // Only `Current` itself reads an ARM32 ELF's declared Thumb-only core
    // (sweep v134, one-function commands); every other profile keeps the
    // name its ARM32 ELF graphs were saved under, those that are `Current`
    // only outside their own images (`PrePeUnwindInCode`,
    // `PrePeAnySizeDirectory`, `PeAnySizeDirectory`, `PreElfPltExports`)
    // included, so this reads the profile as it is asked.
    if matches!(profile, AnalysisProfile::Current) && format == "elf" && architecture == "arm" {
        return ARM32_ELF_CORE_ANALYZER;
    }
    let profile = match (
        profile,
        crate::analysis::noreturn_closure_applies(format, architecture),
    ) {
        (AnalysisProfile::Current, true) => return ELF_PLT_EXPORTS_ANALYZER,
        (AnalysisProfile::PreElfPltExports, true) => return ELF_NORETURN_CLOSURE_ANALYZER,
        // `Current` for every other format and architecture.
        (AnalysisProfile::PreElfPltExports, false) => AnalysisProfile::Current,
        (profile, _) => profile,
    };
    // Sweep v129 names its PE x64 graphs with an analyzer of their own.
    // Sweep v124 (`PrePeAnySizeDirectory`) keeps the one `Current` has, and
    // outside PE x64 both profiles are `Current`, except on ELF x86-64 and
    // AArch64 (above), where like `PrePeUnwindInCode` they keep the name of
    // the sweeps before v130.
    let pe_x64 = format == "pe" && architecture == "x86_64";
    let profile = match profile {
        AnalysisProfile::PeAnySizeDirectory if pe_x64 => return PE_ANY_SIZE_DIRECTORY_ANALYZER,
        AnalysisProfile::PrePeAnySizeDirectory | AnalysisProfile::PeAnySizeDirectory => {
            AnalysisProfile::Current
        }
        profile => profile,
    };
    // `Current` analyzes a PE i386 function as `I386Abi` does (one-function
    // commands; `PrePeUnwindInCode` is `Current` outside PE x64);
    // `PreXbeKernelImports` keeps the v70 graphs and their name.
    if matches!(profile, AnalysisProfile::I386Abi)
        || (matches!(
            profile,
            AnalysisProfile::Current | AnalysisProfile::PrePeUnwindInCode
        ) && format == "pe"
            && architecture == "i386")
    {
        return PE_I386_ABI_ANALYZER;
    }
    let profile = match profile {
        AnalysisProfile::PrePeUnwindInCode if pe_x64 => return PE_FH4_RETHROW_ANALYZER,
        AnalysisProfile::PrePeUnwindInCode => AnalysisProfile::Current,
        profile => profile,
    };
    if matches!(profile, AnalysisProfile::MachoEarlyStackFailure)
        && format == "macho"
        && architecture == "x86_64"
    {
        return MACHO_EARLY_STACK_FAILURE_ANALYZER;
    }
    if format == "macho" && architecture == "aarch64" {
        match profile {
            AnalysisProfile::Current => return MACHO_CALLEE_WRITES_ANALYZER,
            AnalysisProfile::PreAarch64CalleeWrites => return MACHO_ACTION_PAD_ANALYZER,
            _ => {}
        }
    }
    if matches!(profile, AnalysisProfile::Current)
        && format == "elf"
        && architecture == crate::mips::R5900_ARCHITECTURE
    {
        return R5900_ANALYZER;
    }
    if matches!(profile, AnalysisProfile::Current)
        && format == "elf"
        && crate::riscv::Xlen::for_architecture(architecture).is_some()
    {
        return RISCV_ANALYZER;
    }
    if matches!(profile, AnalysisProfile::Current)
        && format == "elf"
        && crate::power::Variant::for_architecture(architecture).is_some()
    {
        return POWER_ANALYZER;
    }
    if matches!(profile, AnalysisProfile::Current)
        && format == "elf"
        && crate::mips64::Variant::for_architecture(architecture).is_some()
    {
        return MIPS_ANALYZER;
    }
    if matches!(profile, AnalysisProfile::Current)
        && format == "elf"
        && crate::sparc::Variant::for_architecture(architecture).is_some()
    {
        return SPARC_ANALYZER;
    }
    if matches!(profile, AnalysisProfile::Current)
        && format == "elf"
        && architecture == crate::avr::ARCHITECTURE
    {
        return AVR_ANALYZER;
    }
    if matches!(profile, AnalysisProfile::Current)
        && format == "elf"
        && crate::xtensa::is_xtensa(architecture)
    {
        return XTENSA_ANALYZER;
    }
    if matches!(profile, AnalysisProfile::Current) && format == "xbe" && architecture == "i386" {
        return XBE_KERNEL_IMPORT_ANALYZER;
    }
    // Earlier PE x64 sweeps (v91, v98) arrive as `PreXbeKernelImports` and
    // keep the analyzer they were stored with.
    if pe_x64 {
        match profile {
            AnalysisProfile::Current => return PE_UNWIND_IN_CODE_ANALYZER,
            AnalysisProfile::PrePeFh4Rethrows => return PE_HANDLER_KIND_ANALYZER,
            _ => {}
        }
    }
    // v70 PE ARM64 graphs arrive as `PreXbeKernelImports` and keep the
    // function-bounds analyzer name below.
    if matches!(profile, AnalysisProfile::Current) && format == "pe" && architecture == "aarch64" {
        return PE_AARCH64_ANALYZER;
    }
    let profile = match profile {
        AnalysisProfile::PreAarch64CalleeWrites
        | AnalysisProfile::PrePeFh4Rethrows
        | AnalysisProfile::PreXbeKernelImports
        | AnalysisProfile::MachoEarlyStackFailure => AnalysisProfile::Current,
        other => other,
    };
    if matches!(profile, AnalysisProfile::Current) && architecture == "aarch64" && format == "macho"
    {
        return MACHO_TYPED_LSDA_ANALYZER;
    }
    if matches!(
        profile,
        AnalysisProfile::Current | AnalysisProfile::PreMachoTypedLsda
    ) && architecture == "aarch64"
        && matches!(format, "elf" | "macho")
    {
        return GO_PANIC_RECOVERY_ANALYZER;
    }
    let profile = if matches!(
        profile,
        AnalysisProfile::PreGoPanicRecovery | AnalysisProfile::PreMachoTypedLsda
    ) {
        AnalysisProfile::Current
    } else {
        profile
    };
    if architecture == "mipsel" && matches!(format, "elf" | "ps-x-exe") {
        return if matches!(
            profile,
            AnalysisProfile::Current
                | AnalysisProfile::PrePeExceptionScopes
                | AnalysisProfile::PreVerifiedPeHandlers
                | AnalysisProfile::PrePeFh4
                | AnalysisProfile::PrePeSwitchBounds
                | AnalysisProfile::PrePeRemappedSwitches
                | AnalysisProfile::PrePeDispatchReentry
        ) {
            MIPS_O32_ANALYZER
        } else {
            MIPS_DELAY_ANALYZER
        };
    }
    if format == "pe" && architecture == "x86_64" {
        match profile {
            AnalysisProfile::Current => return PE_FH4_ANALYZER,
            AnalysisProfile::PrePeFh4 => return PE_SWITCH_BOUNDS_ANALYZER,
            AnalysisProfile::PrePeSwitchBounds => return PE_REMAPPED_SWITCH_ANALYZER,
            AnalysisProfile::PrePeRemappedSwitches => return PE_DISPATCH_REENTRY_ANALYZER,
            AnalysisProfile::PrePeDispatchReentry => return VERIFIED_PE_HANDLER_ANALYZER,
            AnalysisProfile::PreVerifiedPeHandlers => return PE_EXCEPTION_ANALYZER,
            _ => {}
        }
    }
    let profile = if matches!(
        profile,
        AnalysisProfile::PreMipsO32
            | AnalysisProfile::PrePeExceptionScopes
            | AnalysisProfile::PreVerifiedPeHandlers
            | AnalysisProfile::PrePeFh4
            | AnalysisProfile::PrePeSwitchBounds
            | AnalysisProfile::PrePeRemappedSwitches
            | AnalysisProfile::PrePeDispatchReentry
    ) {
        AnalysisProfile::Current
    } else {
        profile
    };
    let profile = match profile {
        AnalysisProfile::Current if format == "macho" && architecture == "aarch64" => {
            return MACHO_CLEANUP_ANALYZER;
        }
        AnalysisProfile::Current | AnalysisProfile::PreMachoCleanup
            if matches!(
                (format, architecture),
                ("elf" | "macho", "aarch64") | ("elf", "x86_64")
            ) =>
        {
            return EXTENDED_DISPATCH_ANALYZER;
        }
        AnalysisProfile::PreExtendedDispatch
            if matches!(format, "elf" | "macho") && architecture == "aarch64" =>
        {
            return BOUNDED_DISPATCH_ANALYZER;
        }
        AnalysisProfile::Current
        | AnalysisProfile::PreBoundedDispatch
        | AnalysisProfile::PreExtendedDispatch
        | AnalysisProfile::PreMachoCleanup => {
            return FUNCTION_BOUNDS_ANALYZER;
        }
        // Graphs of this profile keep the analyzer names they were saved under.
        AnalysisProfile::PreFunctionBounds => AnalysisProfile::Current,
        other => other,
    };
    if format == "elf" && architecture == "arm" {
        if matches!(profile, AnalysisProfile::Current) {
            return ARM32_PARALLEL_ANALYZER;
        }
        if matches!(profile, AnalysisProfile::PreArm32Parallel) {
            return ARM32_TRANSFERS_ANALYZER;
        }
        if matches!(profile, AnalysisProfile::PreArm32Transfers)
            && arm_mode == Some(crate::arm32::ArmMode::Thumb)
        {
            return THUMB_IT_ANALYZER;
        }
    }
    let profile = if matches!(
        profile,
        AnalysisProfile::PreThumbIt
            | AnalysisProfile::PreArm32Transfers
            | AnalysisProfile::PreArm32Parallel
    ) {
        AnalysisProfile::Current
    } else {
        profile
    };
    match (profile, format, architecture) {
        (AnalysisProfile::Current, "elf" | "pe", "i386") => I386_GO_CALL_ANALYZER,
        (
            AnalysisProfile::Current | AnalysisProfile::PreI386GoCalls,
            "pe",
            "x86_64" | "aarch64",
        ) => PE_IMPORT_ANALYZER,
        (AnalysisProfile::PrePeImports, "pe", "x86_64" | "aarch64") => PE_GO_CALL_ANALYZER,
        (
            AnalysisProfile::Current
            | AnalysisProfile::PreI386GoCalls
            | AnalysisProfile::PrePeImports
            | AnalysisProfile::PrePeGoCalls,
            "elf" | "macho",
            "x86_64" | "aarch64",
        ) => GO_CALL_ANALYZER,
        (
            AnalysisProfile::PreGoCalls
            | AnalysisProfile::MachoTables
            | AnalysisProfile::ElfTables
            | AnalysisProfile::X86Tables,
            "elf",
            "x86_64",
        ) => X86_TABLE_ANALYZER,
        (
            AnalysisProfile::PrePeGoCalls | AnalysisProfile::PreGoCalls,
            "pe",
            "x86_64" | "aarch64",
        ) => PE_TABLE_ANALYZER,
        (AnalysisProfile::PreGoCalls | AnalysisProfile::MachoTables, "macho", "aarch64") => {
            MACHO_TABLE_ANALYZER
        }
        (
            AnalysisProfile::Current
            | AnalysisProfile::PreI386GoCalls
            | AnalysisProfile::PrePeImports
            | AnalysisProfile::PrePeGoCalls
            | AnalysisProfile::PreGoCalls
            | AnalysisProfile::MachoTables
            | AnalysisProfile::ElfTables,
            _,
            "aarch64",
        ) => AARCH64_TABLE_ANALYZER,
        _ => DIRECT_ANALYZER,
    }
}

/// A byte-for-byte snapshot whose identifier is the SHA-256 of the stored bytes.
#[derive(Debug, Serialize)]
pub struct Snapshot {
    pub source: String,
    pub path: PathBuf,
    pub binary_id: String,
    pub size: u64,
}

fn open_bounded_input(source: &Path, max_bytes: u64) -> Result<File> {
    let input = File::open(source).with_context(|| format!("opening {}", source.display()))?;
    validate_bounded_input(&input, max_bytes)?;
    Ok(input)
}

fn validate_bounded_input(input: &File, max_bytes: u64) -> Result<()> {
    if max_bytes == 0 {
        bail!("max_bytes must be positive");
    }
    let input_metadata = input.metadata()?;
    if !input_metadata.is_file() {
        bail!("input must be a regular file");
    }
    let length = input_metadata.len();
    if length > max_bytes {
        bail!("input is {length} bytes, above configured limit {max_bytes}");
    }
    Ok(())
}

/// Where [`ImportRootAnchor::resolve_file_outside_store`] can see the
/// store appear while it resolves an import.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StoreExclusionStep {
    /// The store root could not be opened.
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    OpenFailed,
    /// The import was resolved while no store existed.
    ResolvedWithoutStore,
}

/// The configured MCP import directory kept open for the server lifetime.
pub struct ImportRootAnchor {
    file: File,
    path: PathBuf,
}

impl ImportRootAnchor {
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Keep the configured, canonical root directory open for the server lifetime.
    pub fn new(path: &Path) -> Result<Self> {
        let file = import_paths::open_root(path)?;
        Ok(Self {
            file,
            path: path.to_owned(),
        })
    }

    /// Reject a configured pathname that has been rebound since startup.
    pub fn check_current(&self) -> Result<()> {
        self.open_current().map(drop)
    }

    fn open_current(&self) -> Result<File> {
        let current = import_paths::open_root(&self.path)
            .context("configured import root changed since server startup")?;
        ensure!(
            self.matches_directory(&current)?,
            "configured import root changed since server startup"
        );
        Ok(current)
    }

    /// Resolve an MCP input without looking up names outside the held root.
    pub fn resolve_file(&self, requested: &Path) -> Result<(PathBuf, File)> {
        self.resolve(requested, false, true, None)
    }

    /// [`Self::resolve_file`] that also refuses any path passing through
    /// the store at `store_root`, compared by directory identity rather
    /// than by path text. The default store sits inside the default import
    /// root; without this, its packs, records and stored inputs could be
    /// imported and read back raw. A store that does not exist yet
    /// holds nothing to protect, so the plain policy applies.
    pub fn resolve_file_outside_store(
        &self,
        requested: &Path,
        store_root: &Path,
    ) -> Result<(PathBuf, File)> {
        self.resolve_file_outside_store_with(requested, store_root, |_| {})
    }

    /// `at_step` runs at each [`StoreExclusionStep`], so a test can change
    /// the store while a resolution is in flight.
    fn resolve_file_outside_store_with<F: FnMut(StoreExclusionStep)>(
        &self,
        requested: &Path,
        store_root: &Path,
        mut at_step: F,
    ) -> Result<(PathBuf, File)> {
        #[cfg(target_os = "macos")]
        {
            use crate::macos_path_trust::{self, ObjectKind};
            use std::os::fd::AsRawFd;

            for retry in 0..2 {
                match fs::symlink_metadata(store_root) {
                    Err(error) if error.kind() == ErrorKind::NotFound => {
                        ensure!(retry == 0, "snapshot store disappeared during import retry");
                        macos_path_trust::admit_original_path(
                            store_root,
                            ObjectKind::ContainerForConfidentialFile,
                            true,
                        )
                        .with_context(|| macos_path_trust::refusal("store root", store_root))?;
                        let resolved = self.resolve(requested, false, true, None)?;
                        at_step(StoreExclusionStep::ResolvedWithoutStore);
                        match fs::symlink_metadata(store_root) {
                            Err(error) if error.kind() == ErrorKind::NotFound => {
                                return Ok(resolved);
                            }
                            Ok(_) => {
                                drop(resolved);
                                continue;
                            }
                            Err(error) => {
                                return Err(error)
                                    .context("rechecking the store root after import resolution");
                            }
                        }
                    }
                    Err(error) => {
                        return Err(error).context("inspecting the store root to exclude it");
                    }
                    Ok(_) => {}
                }
                macos_path_trust::admit_original_path(
                    store_root,
                    ObjectKind::ConfidentialDirectory,
                    false,
                )
                .with_context(|| macos_path_trust::refusal("store root", store_root))?;
                let canonical = fs::canonicalize(store_root)
                    .context("resolving the store root to exclude it")?;
                macos_path_trust::admit_original_path(
                    &canonical,
                    ObjectKind::ConfidentialDirectory,
                    false,
                )
                .with_context(|| macos_path_trust::refusal("store root", &canonical))?;
                let store = import_paths::open_root(&canonical)
                    .context("opening the canonical store root to exclude it")?;
                macos_path_trust::admit_fd(store.as_raw_fd(), ObjectKind::ConfidentialDirectory)
                    .with_context(|| macos_path_trust::refusal("store root", &canonical))?;
                let live =
                    fs::canonicalize(store_root).context("rechecking the original store path")?;
                ensure!(
                    live == canonical,
                    "store path changed during exclusion admission"
                );
                let current = import_paths::open_root(&live)?;
                ensure!(
                    import_paths::same_directory(&store, &current)?,
                    "store directory changed during exclusion admission"
                );
                let resolved = self.resolve(requested, false, true, Some(&store))?;
                let live = fs::canonicalize(store_root)
                    .context("rechecking the store path after import resolution")?;
                ensure!(
                    live == canonical,
                    "store path changed during import resolution"
                );
                let current = import_paths::open_root(&live)?;
                ensure!(
                    import_paths::same_directory(&store, &current)?,
                    "store directory changed during import resolution"
                );
                return Ok(resolved);
            }
            bail!("snapshot store changed during import retry");
        }
        #[cfg(not(target_os = "macos"))]
        for retry in 0..2 {
            match import_paths::open_root(store_root) {
                Ok(store) => {
                    let resolved = self.resolve(requested, false, true, Some(&store))?;
                    let current = import_paths::open_root(store_root)
                        .context("rechecking the store root after import resolution")?;
                    ensure!(
                        import_paths::same_directory(&store, &current)?,
                        "snapshot store changed during import resolution"
                    );
                    return Ok(resolved);
                }
                Err(error) => {
                    at_step(StoreExclusionStep::OpenFailed);
                    match fs::symlink_metadata(store_root) {
                        Err(missing) if missing.kind() == ErrorKind::NotFound => {
                            ensure!(retry == 0, "snapshot store disappeared during import retry");
                            let resolved = self.resolve(requested, false, true, None)?;
                            at_step(StoreExclusionStep::ResolvedWithoutStore);
                            match fs::symlink_metadata(store_root) {
                                Err(error) if error.kind() == ErrorKind::NotFound => {
                                    return Ok(resolved);
                                }
                                Ok(_) => {
                                    drop(resolved);
                                    continue;
                                }
                                Err(error) => {
                                    return Err(error).context(
                                        "rechecking the store root after import resolution",
                                    );
                                }
                            }
                        }
                        // The store was created after the open failed: the
                        // first write of a concurrent request makes it. Open
                        // it again.
                        Ok(_) if retry == 0 => continue,
                        _ => return Err(error.context("opening the store root to exclude it")),
                    }
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        bail!("snapshot store changed during import retry")
    }

    /// Admit a directory through the same policy used for file imports.
    pub fn resolve_directory(&self, requested: &Path) -> Result<(PathBuf, File)> {
        self.resolve(requested, true, true, None)
    }

    pub(crate) fn resolve_source_directory(
        &self,
        requested: &Path,
        excluded_store: &File,
    ) -> Result<(PathBuf, File)> {
        ensure!(
            excluded_store.metadata()?.is_dir(),
            "snapshot store is not a directory"
        );
        self.resolve(requested, true, true, Some(excluded_store))
    }

    /// Reopen an admitted path without following a replacement link.
    pub fn open_file(&self, admitted: &Path) -> Result<File> {
        self.resolve(admitted, false, false, None)
            .map(|(_, file)| file)
    }

    fn resolve(
        &self,
        requested: &Path,
        directory: bool,
        allow_links: bool,
        excluded_store: Option<&File>,
    ) -> Result<(PathBuf, File)> {
        // This identity-checked handle is a new open file description.
        // Root source snapshots therefore have independent directory cursors.
        let current = self.open_current()?;
        let result = import_paths::resolve(
            &self.path,
            &current,
            requested,
            directory,
            allow_links,
            excluded_store,
        )?;
        self.check_current()?;
        Ok(result)
    }

    pub fn matches_directory(&self, directory: &File) -> Result<bool> {
        same_directory_object(&self.file, directory)
    }
}

pub(crate) fn same_directory_object(first: &File, second: &File) -> Result<bool> {
    import_paths::same_directory(first, second)
}

pub(crate) fn open_import_root_file(root: &Path, admitted: &Path) -> Result<File> {
    ImportRootAnchor::new(root)?.open_file(admitted)
}

fn copy_input(
    input: File,
    output: &mut File,
    max_bytes: u64,
    mut capture: Option<&mut Vec<u8>>,
) -> Result<(u64, String)> {
    let mut reader = BufReader::with_capacity(1024 * 1024, input);
    let mut hasher = FastSha256::new();
    let mut copied = 0_u64;
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let count = reader.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        copied = copied
            .checked_add(count as u64)
            .context("input size overflow")?;
        if copied > max_bytes {
            bail!("input expanded beyond configured limit {max_bytes}");
        }
        let chunk = &buffer[..count];
        output.write_all(chunk)?;
        if let Some(bytes) = capture.as_deref_mut() {
            bytes
                .try_reserve_exact(chunk.len())
                .map_err(|error| std::io::Error::new(ErrorKind::OutOfMemory, error))?;
            bytes.extend_from_slice(chunk);
        }
        hasher.update(chunk);
    }
    Ok((copied, fast_sha256_hex(hasher)))
}

fn fast_sha256_hex(hasher: FastSha256) -> String {
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// A temporary copy whose digest identifies the copied bytes.
/// Dropping it removes the private staging file.
pub struct TransientInput {
    pub(crate) path: PathBuf,
    pub(crate) binary_id: String,
    pub(crate) size: u64,
}

impl TransientInput {
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TransientInput {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

pub(crate) fn transient_input(
    source: &Path,
    root: &Path,
    max_bytes: u64,
) -> Result<TransientInput> {
    let input = open_bounded_input(source, max_bytes)?;
    transient_input_from_file(input, root, max_bytes)
}

/// Make a private, automatically removed copy of an MCP key file from an
/// import-root-anchored handle. Key bytes are never published as an object.
pub fn transient_input_under_root(
    source: &Path,
    import_root: &Path,
    root: &Path,
    max_bytes: u64,
) -> Result<TransientInput> {
    let input = open_import_root_file(import_root, source)?;
    transient_input_from_file(input, root, max_bytes)
}

/// A pathname for legacy path-based readers that resolves back to the already
/// admitted file descriptor. Keep this value alive through every reopen.
/// Linux and Android name the descriptor under /proc/self/fd, macOS under
/// /dev/fd. Elsewhere it owns a private bounded copy instead: on Windows
/// there is no descriptor pathname, FreeBSD's /dev/fd holds only 0 to 2
/// unless fdescfs is mounted, and NetBSD's and OpenBSD's /dev/fd nodes
/// stop at a fixed count and share the file offset of the descriptor.
pub struct PinnedInput {
    path: PathBuf,
    #[cfg(any(zword_linux, zword_android, target_os = "macos"))]
    _file: File,
    #[cfg(not(any(zword_linux, zword_android, target_os = "macos")))]
    _captured: TransientInput,
}

impl PinnedInput {
    pub fn path(&self) -> &Path {
        &self.path
    }
}

pub fn pin_input_under_root(
    source: &Path,
    import_root: &Path,
    store_root: &Path,
    max_bytes: u64,
) -> Result<PinnedInput> {
    let file = open_import_root_file(import_root, source)?;
    pin_input_from_file(file, store_root, max_bytes)
}

pub fn pin_input_from_file(file: File, store_root: &Path, max_bytes: u64) -> Result<PinnedInput> {
    validate_bounded_input(&file, max_bytes)?;
    #[cfg(any(zword_linux, zword_android, target_os = "macos"))]
    {
        use std::os::fd::AsRawFd;

        #[cfg(any(zword_linux, zword_android))]
        let path = PathBuf::from(format!("/proc/self/fd/{}", file.as_raw_fd()));
        #[cfg(target_os = "macos")]
        let path = PathBuf::from(format!("/dev/fd/{}", file.as_raw_fd()));
        let _ = store_root;
        Ok(PinnedInput { path, _file: file })
    }
    #[cfg(not(any(zword_linux, zword_android, target_os = "macos")))]
    {
        let captured = transient_input_from_file(file, store_root, max_bytes)?;
        Ok(PinnedInput {
            path: captured.path().to_owned(),
            _captured: captured,
        })
    }
}

/// Admit one import-root file and return the opened handle for readers that
/// can consume a `File` directly, including large companion-based formats.
pub fn admitted_file_under_root(source: &Path, import_root: &Path) -> Result<File> {
    open_import_root_file(import_root, source)
}

pub fn transient_input_from_file(
    input: File,
    root: &Path,
    max_bytes: u64,
) -> Result<TransientInput> {
    validate_bounded_input(&input, max_bytes)?;
    let staging = store_directory(root, &["staging"], true)?;
    #[cfg(target_os = "macos")]
    let _staging_guard = mac_private_container(&staging)?;
    let path = unique_temp_path(&staging, "preview")?;
    let mut output = create_private_store_file(&path)?;
    #[cfg(target_os = "macos")]
    if let Err(error) = mac_private_created_file(&output) {
        mac_remove_created_file(&output, &path);
        drop(output);
        return Err(error);
    }
    let result = copy_input(input, &mut output, max_bytes, None);
    drop(output);
    match result {
        Ok((size, binary_id)) => Ok(TransientInput {
            path,
            binary_id,
            size,
        }),
        Err(error) => {
            let _ = fs::remove_file(&path);
            Err(error)
        }
    }
}

/// Copy an input into the content-addressed store with bounded streaming memory.
/// Analysis should only open `Snapshot::path`, never reopen the original path.
pub fn snapshot_input(source: &Path, root: &Path, max_bytes: u64) -> Result<Snapshot> {
    snapshot_input_inner(source, root, max_bytes, None)
}

/// Reuse a verified stored input of the same bytes without staging another
/// full copy. Cold inputs still take one streaming copy/hash pass. This is
/// useful for explicit repeat imports of multi-gigabyte archives.
pub fn snapshot_input_reusing_verified(
    source: &Path,
    root: &Path,
    max_bytes: u64,
) -> Result<Snapshot> {
    let input = open_bounded_input(source, max_bytes)?;
    snapshot_input_from_file_reusing_verified(source, input, root, max_bytes)
}

/// The source handle supplies both the optional digest probe and any copy;
/// replacing its pathname cannot substitute another file after admission.
pub fn snapshot_input_from_file_reusing_verified(
    source: &Path,
    mut input: File,
    root: &Path,
    max_bytes: u64,
) -> Result<Snapshot> {
    validate_bounded_input(&input, max_bytes)?;
    let size = input.metadata()?.len();
    if has_snapshot_size_candidate(root, size)? {
        let binary_id = hash_open_file_bounded(&mut input, max_bytes)?;
        ensure!(
            input.metadata()?.len() == size,
            "input changed size during verified-reuse hash"
        );
        if let Ok(path) = open_snapshot_with_max_bytes(root, &binary_id, Some(max_bytes)) {
            return Ok(Snapshot {
                source: source.display().to_string(),
                path,
                binary_id,
                size,
            });
        }
    }
    input.seek(SeekFrom::Start(0))?;
    snapshot_input_from_file(source, input, root, max_bytes)
}

/// Snapshot an already opened input. Hashing and copying retain this handle,
/// so a pathname replacement cannot substitute another file after admission.
pub(crate) fn snapshot_input_from_file(
    source: &Path,
    input: File,
    root: &Path,
    max_bytes: u64,
) -> Result<Snapshot> {
    snapshot_input_inner_from_file(source, input, root, max_bytes, None, None)
}

/// Return whether this copy published a new stored file. A matching verified
/// object may be reused after the copy is hashed, without a second prehash.
pub fn snapshot_input_from_file_with_status(
    source: &Path,
    input: File,
    root: &Path,
    max_bytes: u64,
) -> Result<(Snapshot, bool)> {
    let mut published = false;
    let snapshot =
        snapshot_input_inner_from_file(source, input, root, max_bytes, None, Some(&mut published))?;
    Ok((snapshot, published))
}

/// MCP import from a canonical path inside `import_root`, pinned through a
/// no-follow directory walk before the bounded snapshot copy begins.
pub fn snapshot_input_under_root(
    source: &Path,
    import_root: &Path,
    root: &Path,
    max_bytes: u64,
) -> Result<Snapshot> {
    let input = open_import_root_file(import_root, source)?;
    snapshot_input_from_file_reusing_verified(source, input, root, max_bytes)
}

/// Bytes carried directly from the bounded writer that assigned the binary ID.
pub(crate) struct CapturedDraftSnapshot {
    snapshot: Snapshot,
    bytes: Arc<[u8]>,
}

impl CapturedDraftSnapshot {
    pub(crate) fn snapshot(&self) -> &Snapshot {
        &self.snapshot
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub(crate) fn open_image(&self) -> Result<crate::image::Image> {
        crate::image::Image::open_snapshot_bytes(&self.snapshot.path, Arc::clone(&self.bytes))
    }
}

pub(crate) fn snapshot_input_with_capture(
    source: &Path,
    root: &Path,
    max_bytes: u64,
) -> Result<CapturedDraftSnapshot> {
    anyhow::ensure!(
        max_bytes <= crate::capsule::MAX_SNAPSHOT_BYTES as u64
            && crate::capsule::owns_compact_memory_store(root),
        "retained snapshot capture requires a bounded private compact memory draft"
    );
    let mut bytes = Vec::new();
    let snapshot = snapshot_input_inner(source, root, max_bytes, Some(&mut bytes))?;
    Ok(CapturedDraftSnapshot {
        snapshot,
        bytes: bytes.into(),
    })
}

fn snapshot_input_inner(
    source: &Path,
    root: &Path,
    max_bytes: u64,
    capture: Option<&mut Vec<u8>>,
) -> Result<Snapshot> {
    let input = open_bounded_input(source, max_bytes)?;
    snapshot_input_inner_from_file(source, input, root, max_bytes, capture, None)
}

struct TemporaryInput(PathBuf);

impl Drop for TemporaryInput {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn snapshot_input_inner_from_file(
    source: &Path,
    mut input: File,
    root: &Path,
    max_bytes: u64,
    capture: Option<&mut Vec<u8>>,
    published_out: Option<&mut bool>,
) -> Result<Snapshot> {
    validate_bounded_input(&input, max_bytes)?;
    input.seek(SeekFrom::Start(0))?;
    let staging = store_directory(root, &["staging"], true)?;
    #[cfg(target_os = "macos")]
    let _staging_guard = mac_private_container(&staging)?;
    let temporary = unique_temp_path(&staging, "input")?;
    let _remove_temporary = TemporaryInput(temporary.clone());
    // A stored input may be a proprietary binary: private to the user.
    let mut output = create_private_store_file(&temporary)?;
    #[cfg(target_os = "macos")]
    if let Err(error) = mac_private_created_file(&output) {
        mac_remove_created_file(&output, &temporary);
        drop(output);
        return Err(error);
    }
    // The copy is hashed while it is written and is private until renamed:
    // seal it (backdate its last-write time) so its verification record is
    // not racy and any later write is visible (see snapshot_verify).
    let result = copy_input(input, &mut output, max_bytes, capture).and_then(|copied| {
        let sealed = crate::snapshot_verify::seal_private(&output).ok();
        if !crate::capsule::omit_draft_sync(&temporary) {
            output.sync_all()?;
        }
        Ok((copied, sealed))
    });
    drop(output);
    let ((size, binary_id), sealed) = match result {
        Ok(value) => value,
        Err(error) => {
            let _ = fs::remove_file(&temporary);
            return Err(error);
        }
    };
    #[cfg(target_os = "macos")]
    let temporary_guard = mac_private_existing_file(&temporary)?;
    let dir = object_directory(root, &binary_id, true)?;
    #[cfg(target_os = "macos")]
    let _object_guard = mac_private_container(&dir)?;
    let canonical = dir.join("input.bin");
    let canonical_is_regular = fs::symlink_metadata(&canonical)
        .is_ok_and(|metadata| !is_redirect(&metadata) && metadata.is_file());
    let mut proven = sealed;
    let (path, published) = if canonical.exists() {
        let hashed_from = SystemTime::now();
        if canonical_is_regular && reusable_snapshot_matches(&canonical, size, &binary_id)? {
            fs::remove_file(&temporary)?;
            proven = Some(hashed_from);
            (canonical, false)
        } else {
            // Preserve any concurrent readers of the damaged path and publish a
            // fresh verified snapshot under the same content-addressed directory.
            let repaired = dir.join(format!("input-{}.bin", unique_suffix()?));
            fs::rename(&temporary, &repaired)?;
            (repaired, true)
        }
    } else {
        match fs::rename(&temporary, &canonical) {
            Ok(()) => (canonical, true),
            Err(_error) if canonical.exists() => {
                let hashed_from = SystemTime::now();
                let concurrent_is_regular = fs::symlink_metadata(&canonical)
                    .is_ok_and(|metadata| !is_redirect(&metadata) && metadata.is_file());
                if concurrent_is_regular && reusable_snapshot_matches(&canonical, size, &binary_id)?
                {
                    fs::remove_file(&temporary)?;
                    proven = Some(hashed_from);
                    (canonical, false)
                } else {
                    let repaired = dir.join(format!("input-{}.bin", unique_suffix()?));
                    fs::rename(&temporary, &repaired)?;
                    (repaired, true)
                }
            }
            Err(error) => return Err(error.into()),
        }
    };
    #[cfg(target_os = "macos")]
    if published {
        mac_same_file(&temporary_guard, &path)?;
    }
    if published {
        let mut permissions = fs::metadata(&path)?.permissions();
        permissions.set_readonly(true);
        fs::set_permissions(&path, permissions)?;
    }
    // Record the proof (the hashed copy, or the full hash of the existing
    // snapshot) for later opens.
    if let Some(proven) = proven {
        crate::snapshot_verify::record_verified(&path, &binary_id, proven);
    }
    if !crate::capsule::omit_draft_sync(&dir)
        && let Ok(directory) = File::open(&dir)
    {
        let _ = directory.sync_all();
    }
    if let Some(value) = published_out {
        *value = published;
    }
    Ok(Snapshot {
        source: source.display().to_string(),
        path,
        binary_id,
        size,
    })
}

pub const fn default_max_input_bytes() -> u64 {
    DEFAULT_MAX_INPUT_BYTES
}

/// An exclusive, store-local directory for materializing one child.
pub struct Materialization {
    root: PathBuf,
    directory: PathBuf,
}

impl Materialization {
    pub fn new(root: &Path) -> Result<Self> {
        trust::prepare_store_root(root)?;
        let root = root.canonicalize()?;
        let staging = store_directory(&root, &["staging"], true)?.canonicalize()?;
        #[cfg(target_os = "macos")]
        let _staging_guard = mac_private_container(&staging)?;
        if staging.parent() != Some(root.as_path()) {
            bail!("staging directory is outside the snapshot store");
        }
        let directory = unique_temp_path(&staging, "child")?;
        private_directory_builder(false).create(&directory)?;
        #[cfg(windows)]
        if let Err(error) = checked_directory(&directory, true) {
            let _ = fs::remove_dir(&directory);
            return Err(error);
        }
        #[cfg(target_os = "macos")]
        if let Err(error) = mac_private_container(&directory) {
            let _ = fs::remove_dir(&directory);
            return Err(error);
        }
        Ok(Self { root, directory })
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }

    fn checked_directory(&self) -> Result<PathBuf> {
        let staging = store_directory(&self.root, &["staging"], false)?.canonicalize()?;
        let metadata = fs::symlink_metadata(&self.directory)?;
        let resolved = self.directory.canonicalize()?;
        if is_redirect(&metadata)
            || !metadata.is_dir()
            || staging.parent() != Some(self.root.as_path())
            || resolved.parent() != Some(staging.as_path())
            || resolved != self.directory
        {
            bail!("child staging path is redirected or outside the store staging directory");
        }
        #[cfg(target_os = "macos")]
        let _directory_guard = mac_private_container(&resolved)?;
        #[cfg(windows)]
        crate::windows_path_trust::windows_profile::verify_confidential_directory(&resolved)?;
        Ok(resolved)
    }
}

impl Drop for Materialization {
    fn drop(&mut self) {
        if let Ok(directory) = self.checked_directory() {
            let _ = fs::remove_dir_all(directory);
        }
    }
}

/// Verify and publish the completed child by digest without copying its bytes.
pub fn adopt_materialized(
    materialization: Materialization,
    binary_id: &str,
    size: u64,
) -> Result<Snapshot> {
    validate_binary_id(binary_id)?;
    let binary_id = binary_id.to_ascii_lowercase();
    let staged_directory = materialization.checked_directory()?;
    #[cfg(target_os = "macos")]
    let _staging_guard = mac_private_container(&staged_directory)?;
    let staged = staged_directory.join(&binary_id);
    #[cfg(target_os = "macos")]
    let staged_guard = mac_private_existing_file(&staged)?;
    if !snapshot_matches(&staged, &binary_id, Some(size))? {
        bail!("materialized child failed size or SHA-256 verification");
    }
    // The staged child is private to this materialization and was just
    // hashed in full: seal it so its published record is not racy.
    let sealed = crate::snapshot_verify::seal_private_path(&staged).ok();
    let dir = object_directory(&materialization.root, &binary_id, true)?;
    #[cfg(target_os = "macos")]
    let _object_guard = mac_private_container(&dir)?;
    for slot in 0..8 {
        let path = if slot == 0 {
            dir.join("input.bin")
        } else {
            dir.join(format!("input-child-{slot}.bin"))
        };
        let published = match fs::hard_link(&staged, &path) {
            Ok(()) => true,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                if !snapshot_matches(&path, &binary_id, Some(size))? {
                    continue;
                }
                false
            }
            Err(error) => return Err(error).context("publishing materialized child"),
        };
        #[cfg(target_os = "macos")]
        if published {
            mac_same_file(&staged_guard, &path)?;
        }
        // On Windows the readonly attribute applies to all links to a file.
        // Only the publisher sets it, after unlinking its staging name.
        fs::remove_file(&staged)?;
        if published {
            let mut permissions = path.metadata()?.permissions();
            permissions.set_readonly(true);
            fs::set_permissions(&path, permissions)?;
            if let Some(sealed) = sealed {
                crate::snapshot_verify::record_verified(&path, &binary_id, sealed);
            }
        }
        if let Ok(directory) = File::open(&dir) {
            let _ = directory.sync_all();
        }
        return Ok(Snapshot {
            source: format!("materialized:{binary_id}"),
            path,
            binary_id,
            size,
        });
    }
    bail!("all materialized snapshot repair slots are occupied by invalid inputs")
}

/// Persist the source record of a materialization after the child was adopted.
pub fn save_child_origin(root: &Path, origin: &serde_json::Value) -> Result<String> {
    let bytes = serde_json::to_vec(origin)?;
    if bytes.len() as u64 > MAX_CHILD_ORIGIN_BYTES {
        bail!("child origin exceeds the storage limit");
    }
    let id = format!("{:x}", Sha256::digest(&bytes));
    let directory = store_directory(root, &["origins", &id[..2]], true)?;
    replace_record_file(&directory, &format!("{id}.json"), &bytes)?;
    #[cfg(unix)]
    File::open(directory)?.sync_all()?;
    Ok(id)
}

/// Read one pinned origin independently of the child and parent snapshots.
pub fn read_child_origin(root: &Path, id: &str) -> Result<serde_json::Value> {
    validate_binary_id(id)?;
    let id = id.to_ascii_lowercase();
    let file = store_directory(root, &["origins", &id[..2]], false)?.join(format!("{id}.json"));
    let metadata = fs::symlink_metadata(&file)?;
    if !metadata.is_file() || is_redirect(&metadata) {
        bail!("child origin is not a regular file");
    }
    let mut bytes = Vec::new();
    let opened = File::open(&file)?;
    #[cfg(windows)]
    trust::admit_local_cached_file(root, &file, &opened)?;
    opened
        .take(MAX_CHILD_ORIGIN_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_CHILD_ORIGIN_BYTES || format!("{:x}", Sha256::digest(&bytes)) != id
    {
        bail!("child origin failed size or SHA-256 verification");
    }
    Ok(serde_json::from_slice(&bytes)?)
}

const ANDROID_JNI_BINDING_SCHEMA: u32 = 1;
const MAX_JNI_APK_BYTES: u64 = 1024 * 1024 * 1024;
const MAX_JNI_MEMBER_BYTES: u64 = 64 * 1024 * 1024;
const MAX_JNI_ARCHIVE_ENTRIES: usize = 16_384;
const MAX_JNI_MEMBER_NAME_BYTES: usize = 4_096;
const MAX_JNI_BINDING_BYTES: u64 = 64 * 1024;

/// A verified archive member's original coordinates and content identity.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AndroidJniBindingMember {
    pub index: usize,
    pub name: String,
    pub binary_id: String,
    pub size: u64,
    pub local_header_offset: u64,
    pub central_directory_offset: u64,
    pub stored_offset: u64,
    pub compressed_size: u64,
    pub declared_crc32: u32,
    pub flags: u16,
    pub compression_method: u16,
}

impl AndroidJniBindingMember {
    fn validate(&self, parent_size: u64) -> Result<()> {
        validate_binary_id(&self.binary_id)?;
        ensure!(
            self.index < MAX_JNI_ARCHIVE_ENTRIES
                && !self.name.is_empty()
                && self.name.len() <= MAX_JNI_MEMBER_NAME_BYTES
                && self.size <= MAX_JNI_MEMBER_BYTES
                && self.compressed_size <= MAX_JNI_MEMBER_BYTES
                && self.local_header_offset.saturating_add(30) <= self.stored_offset
                && self.stored_offset.saturating_add(self.compressed_size)
                    <= self.central_directory_offset
                && self.central_directory_offset.saturating_add(46) <= parent_size,
            "invalid APK JNI member coordinates"
        );
        Ok(())
    }
}

/// Observed ZIP member origins and a selected static JNI candidate.
/// Only complete static evidence receives an ID. Runtime resolution remains unknown.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AndroidJniBinding {
    pub schema_version: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub binding_id: Option<String>,
    pub parent_binary_id: String,
    pub parent_size: u64,
    pub dex_member: AndroidJniBindingMember,
    pub elf_member: AndroidJniBindingMember,
    pub class_index: usize,
    pub method_index: u32,
    pub evidence: BindingEvidence,
}

impl AndroidJniBinding {
    fn validate_complete(&self) -> Result<()> {
        ensure!(
            self.schema_version == ANDROID_JNI_BINDING_SCHEMA,
            "unsupported APK JNI binding schema"
        );
        validate_binary_id(&self.parent_binary_id)?;
        self.dex_member.validate(self.parent_size)?;
        self.elf_member.validate(self.parent_size)?;
        ensure!(
            self.parent_size <= MAX_JNI_APK_BYTES
                && self.binding_id.is_none()
                && self.dex_member.index != self.elf_member.index
                && self.dex_member.name != self.elf_member.name
                && self.dex_member.central_directory_offset
                    != self.elf_member.central_directory_offset
                && (self.dex_member.stored_offset + self.dex_member.compressed_size
                    <= self.elf_member.local_header_offset
                    || self.elf_member.stored_offset + self.elf_member.compressed_size
                        <= self.dex_member.local_header_offset),
            "conflicting APK JNI binding origins"
        );
        let (Some(declaration), Some(loader), Some(candidate)) = (
            &self.evidence.declaration,
            &self.evidence.loader,
            &self.evidence.candidate,
        ) else {
            bail!("APK JNI binding lacks static evidence");
        };
        ensure!(
            self.evidence.status == BindingStatus::Complete
                && self.evidence.diagnostic.is_none()
                && declaration.class_index == self.class_index
                && declaration.method.method.index == self.method_index
                && self.elf_member.name
                    == format!("lib/{}/lib{}.so", candidate.abi, loader.library)
                && (loader.code_file_offset as u64).saturating_add(loader.code_bytes.len() as u64)
                    <= self.dex_member.size
                && candidate
                    .code_file_offset
                    .saturating_add(candidate.entry_bytes.len() as u64)
                    <= self.elf_member.size,
            "APK JNI evidence conflicts with its selected origins"
        );
        Ok(())
    }
}

fn read_jni_member(
    parent: &mut File,
    parent_size: u64,
    index: usize,
    entry: zip::read::ZipFileEntry<'_>,
) -> Result<(AndroidJniBindingMember, Vec<u8>)> {
    ensure!(!entry.is_dir(), "APK JNI member is a directory");
    let size = entry.size();
    let mut member = AndroidJniBindingMember {
        index,
        name: entry.name()?.into_owned(),
        binary_id: String::new(),
        size,
        local_header_offset: entry.header_start(),
        central_directory_offset: entry.central_header_start(),
        stored_offset: 0,
        compressed_size: entry.compressed_size(),
        declared_crc32: entry.crc32(),
        flags: entry.flags().as_u16(),
        #[allow(deprecated)]
        compression_method: entry.compression().to_u16(),
    };
    ensure!(
        size <= MAX_JNI_MEMBER_BYTES && member.compressed_size <= MAX_JNI_MEMBER_BYTES,
        "APK JNI member exceeds the 64 MiB byte limit"
    );
    let reader = entry.with_reader(parent, zip::ZipReadOptions::default())?;
    member.stored_offset = reader
        .data_start()
        .context("APK JNI member has no data offset")?;
    let mut bytes = Vec::with_capacity(size as usize);
    reader.take(size + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 == size,
        "APK JNI member has a different decoded size"
    );
    member.binary_id = format!("{:x}", Sha256::digest(&bytes));
    member.validate(parent_size)?;
    Ok((member, bytes))
}

fn selected_jni_members(
    parent: &mut File,
    dex_index: usize,
    elf_index: usize,
) -> Result<[zip::read::ZipFileEntry<'static>; 2]> {
    // Use the same iterator and local-header consistency policy as materialization.
    let mut archive =
        zip::unstable::read::ZipIterable::try_new(parent, zip::read::Config::default())?
            .enforce_header_consistency(true);
    ensure!(
        archive.len() <= MAX_JNI_ARCHIVE_ENTRIES,
        "APK JNI archive exceeds the entry limit"
    );
    ensure!(
        dex_index != elf_index && dex_index < archive.len() && elf_index < archive.len(),
        "select distinct APK JNI member indexes within the ZIP directory"
    );
    let mut dex = None;
    let mut elf = None;
    let mut manifests = 0;
    for (index, entry) in archive.files()?.enumerate() {
        let entry = entry?;
        let name = entry.name()?;
        ensure!(
            name.len() <= MAX_JNI_MEMBER_NAME_BYTES,
            "APK member name exceeds the byte limit"
        );
        if name == "AndroidManifest.xml" {
            ensure!(
                !entry.is_dir() && entry.size() != 0,
                "invalid root AndroidManifest.xml archive entry"
            );
            manifests += 1;
        }
        if index == dex_index {
            dex = Some(entry);
        } else if index == elf_index {
            elf = Some(entry);
        }
    }
    ensure!(
        manifests == 1,
        "APK JNI binding requires one root AndroidManifest.xml"
    );
    let dex = dex.context("APK DEX member index not found")?;
    let elf = elf.context("APK ELF member index not found")?;
    let dex_name = dex.name()?;
    let elf_name = elf.name()?;
    let (mut dex_names, mut elf_names) = (0, 0);
    for entry in archive.files()? {
        let entry = entry?;
        let name = entry.name()?;
        dex_names += usize::from(name == dex_name);
        elf_names += usize::from(name == elf_name);
    }
    ensure!(
        dex_name != elf_name && dex_names == 1 && elf_names == 1,
        "APK JNI binding has duplicate selected member names"
    );
    Ok([dex, elf])
}

/// Resolve a static JNI binding from two exact indexes in one verified APK.
/// The call does not publish child snapshots or independent origins.
pub fn resolve_android_jni_binding_from_apk(
    root: &Path,
    parent_binary_id: &str,
    dex_member_index: usize,
    elf_member_index: usize,
    class_index: usize,
    method_index: u32,
) -> Result<AndroidJniBinding> {
    validate_binary_id(parent_binary_id)?;
    let parent_binary_id = parent_binary_id.to_ascii_lowercase();
    let snapshot = open_snapshot_with_max_bytes(root, &parent_binary_id, Some(MAX_JNI_APK_BYTES))
        .context("opening verified APK snapshot within the 1 GiB byte limit")?;
    let mut parent = File::open(snapshot)?;
    let starting = parent.metadata()?;
    let parent_size = starting.len();
    ensure!(
        parent_size <= MAX_JNI_APK_BYTES,
        "APK exceeds the 1 GiB byte limit"
    );
    // Authenticate the exact open descriptor that will supply the ZIP bytes.
    let mut digest = Sha256::new();
    let hashed = std::io::copy(&mut (&mut parent).take(parent_size + 1), &mut digest)?;
    ensure!(
        hashed == parent_size && format!("{:x}", digest.finalize()) == parent_binary_id,
        "APK JNI parent failed SHA-256 verification"
    );
    let [dex, elf] = selected_jni_members(&mut parent, dex_member_index, elf_member_index)?;
    let (dex_member, dex) = read_jni_member(&mut parent, parent_size, dex_member_index, dex)?;
    let (elf_member, elf) = read_jni_member(&mut parent, parent_size, elf_member_index, elf)?;
    let ending = parent.metadata()?;
    ensure!(
        ending.len() == parent_size && ending.modified()? == starting.modified()?,
        "APK JNI parent was changed during member inspection"
    );
    let evidence = android_jni::build(
        &dex,
        &elf,
        BindingInput {
            dex_member: &dex_member.name,
            elf_member: &elf_member.name,
            class_index,
            method_index,
        },
    );
    let mut binding = AndroidJniBinding {
        schema_version: ANDROID_JNI_BINDING_SCHEMA,
        binding_id: None,
        parent_binary_id,
        parent_size,
        dex_member,
        elf_member,
        class_index,
        method_index,
        evidence,
    };
    if binding.evidence.status == BindingStatus::Complete {
        binding.binding_id = Some(save_android_jni_binding(root, &binding)?);
    }
    Ok(binding)
}

fn save_android_jni_binding(root: &Path, binding: &AndroidJniBinding) -> Result<String> {
    binding.validate_complete()?;
    let bytes = serde_json::to_vec(binding)?;
    ensure!(
        bytes.len() as u64 <= MAX_JNI_BINDING_BYTES,
        "APK JNI binding exceeds the storage limit"
    );
    let id = format!("{:x}", Sha256::digest(&bytes));
    let directory = store_directory(root, &["android-jni-bindings", &id[..2]], true)?;
    let name = format!("{id}.json");
    let temporary = unique_temp_path(&directory, &name)?;
    let result = write_bytes_sync(&temporary, &bytes).and_then(|()| {
        #[cfg(target_os = "macos")]
        let _directory_guard = mac_private_container(&directory)?;
        #[cfg(target_os = "macos")]
        let temporary_guard = mac_private_existing_file(&temporary)?;
        let published = directory.join(&name);
        match fs::hard_link(&temporary, &published) {
            Ok(()) => {
                #[cfg(target_os = "macos")]
                mac_same_file(&temporary_guard, &published)?;
                Ok(())
            }
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                read_android_jni_binding(root, &id).map(|_| ())
            }
            Err(error) => Err(error).context("publishing APK JNI binding"),
        }
    });
    let _ = fs::remove_file(&temporary);
    result?;
    sync_store_path(root, &directory)?;
    Ok(id)
}

/// Verify a saved binding without opening the original APK or either member.
/// This does not modify the store.
pub fn read_android_jni_binding(root: &Path, binding_id: &str) -> Result<AndroidJniBinding> {
    validate_binary_id(binding_id)?;
    let id = binding_id.to_ascii_lowercase();
    let file = store_directory(root, &["android-jni-bindings", &id[..2]], false)?
        .join(format!("{id}.json"));
    let metadata = fs::symlink_metadata(&file)?;
    ensure!(
        metadata.is_file() && !is_redirect(&metadata) && metadata.len() <= MAX_JNI_BINDING_BYTES,
        "APK JNI binding is not a bounded regular file"
    );
    #[cfg(target_os = "macos")]
    let mut opened = mac_private_existing_file(&file)?;
    #[cfg(not(target_os = "macos"))]
    let mut opened = File::open(&file)?;
    #[cfg(windows)]
    trust::admit_local_cached_file(root, &file, &opened)?;
    let mut bytes = Vec::new();
    (&mut opened)
        .take(MAX_JNI_BINDING_BYTES + 1)
        .read_to_end(&mut bytes)?;
    #[cfg(target_os = "macos")]
    mac_same_file(&opened, &file)?;
    ensure!(
        bytes.len() as u64 <= MAX_JNI_BINDING_BYTES
            && format!("{:x}", Sha256::digest(&bytes)) == id,
        "APK JNI binding failed size or SHA-256 verification"
    );
    let mut binding: AndroidJniBinding =
        serde_json::from_slice(&bytes).context("decoding APK JNI binding record")?;
    binding.validate_complete()?;
    binding.binding_id = Some(id);
    Ok(binding)
}

pub(crate) fn snapshot_matches(
    path: &Path,
    digest: &str,
    expected_size: Option<u64>,
) -> Result<bool> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error.into()),
    };
    let size = metadata.len();
    if is_redirect(&metadata)
        || !metadata.is_file()
        || expected_size.is_some_and(|expected| expected != size)
    {
        return Ok(false);
    }
    #[cfg(target_os = "macos")]
    let opened = mac_private_existing_file(path)?;
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::fs::MetadataExt;
        let held = opened.metadata()?;
        ensure!(
            (metadata.dev(), metadata.ino()) == (held.dev(), held.ino()),
            "store file changed during verification"
        );
    }
    // A full SHA-256 once, then a cheap verification record (see snapshot_verify).
    let matches = crate::snapshot_verify::matches(path, &metadata, digest)?;
    #[cfg(target_os = "macos")]
    mac_same_file(&opened, path)?;
    Ok(matches)
}

pub(crate) fn is_redirect(metadata: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        // FILE_ATTRIBUTE_REPARSE_POINT includes junctions and symlinks.
        metadata.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    metadata.file_type().is_symlink()
}

#[cfg(test)]
thread_local! {
    /// The directories whose sync was requested on this thread while a test
    /// records them. Recorded on every platform, also where a directory
    /// cannot be synced and the request does nothing.
    pub(crate) static SYNCED_DIRECTORIES: std::cell::RefCell<Option<Vec<PathBuf>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn record_directory_sync(path: &Path) {
    SYNCED_DIRECTORIES.with(|recorded| {
        if let Some(recorded) = recorded.borrow_mut().as_mut() {
            recorded.push(path.to_owned());
        }
    });
}

pub(crate) fn sync_directory(path: &Path) -> Result<()> {
    if crate::capsule::omit_draft_sync(path) {
        return Ok(());
    }
    #[cfg(test)]
    record_directory_sync(path);
    if cfg!(unix) {
        let path = if path.as_os_str().is_empty() {
            Path::new(".")
        } else {
            path
        };
        io_stats::timed(Op::DirSync, || {
            File::open(path).and_then(|directory| directory.sync_all())
        })
        .with_context(|| format!("syncing directory {}", path.display()))?;
    }
    Ok(())
}

fn valid_macho_lsda_evidence(
    manifest: &Manifest,
    cleanup: &crate::analysis::ExceptionCleanupEvidence,
) -> bool {
    let Some(typed) = &cleanup.macho_lsda_type_table else {
        return cleanup.call_sites.iter().all(|row| row.action.is_none());
    };
    let personality = &typed.personality;
    // From the action-pad analyzer on, pads with catch or filter actions are
    // decoded too, so the evidence status is the traversal's own.
    let action_pads_decoded = matches!(
        manifest.analyzer_version.as_str(),
        MACHO_ACTION_PAD_ANALYZER | MACHO_CALLEE_WRITES_ANALYZER
    );
    manifest.format == "macho"
        && manifest.architecture == "aarch64"
        && (action_pads_decoded || manifest.analyzer_version == MACHO_TYPED_LSDA_ANALYZER)
        && cleanup.go_recovery.is_none()
        && cleanup.pe_scope_table.is_none()
        && (10..=46).contains(&typed.header_bytes.len())
        && typed.header_bytes.len().is_multiple_of(2)
        && typed.header_bytes.starts_with("ff9b")
        && typed
            .header_bytes
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
        && personality.slot_address.is_multiple_of(8)
        && personality.table_bytes.len() == 8
        && personality
            .table_bytes
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
        && crate::analysis::supported_macho_lsda_personality(
            &personality.name,
            &personality.library,
        )
        && cleanup.lsda_file_offset.is_some_and(|start| {
            let Some(header_end) = start.checked_add((typed.header_bytes.len() / 2) as u64) else {
                return false;
            };
            header_end <= typed.base_file_offset
                && cleanup.call_sites.iter().all(|row| {
                    row.file_offset >= header_end
                        && (8..=80).contains(&row.bytes.len())
                        && row.bytes.len().is_multiple_of(2)
                        && row.bytes.bytes().all(|byte| byte.is_ascii_hexdigit())
                        && row
                            .file_offset
                            .checked_add((row.bytes.len() / 2) as u64)
                            .is_some_and(|end| end <= typed.base_file_offset)
                        && (row.action.is_none()
                            || row.landing_pad.is_none()
                            || action_pads_decoded
                            || cleanup.status == AnalysisStatus::Partial)
                })
        })
}

/// Sync the directories through which the stored packs of one function are
/// reached: its function directory and the binary's batch containers, each
/// when present. A pack an earlier writer published may be visible although
/// that writer was killed before syncing the name, so a new result calls
/// this before it pins a pack it did not write.
pub(crate) fn sync_function_names(root: &Path, binary_id: &str, address: u64) -> Result<()> {
    let directory = function_dir(root, binary_id, address)?;
    match fs::symlink_metadata(&directory) {
        Ok(_) => sync_directory(&directory)?,
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    batch_pack::sync_published(root, binary_id)
}

/// Sync a directory and each directory entry that leads to it within the store.
pub(crate) fn sync_store_path(root: &Path, leaf: &Path) -> Result<()> {
    // On Unix each directory of the path is recorded as it is synced.
    #[cfg(all(test, not(unix)))]
    record_directory_sync(leaf);
    if cfg!(unix) {
        use std::path::Component;

        let outside_store = || {
            format!(
                "{} is outside store root {}",
                leaf.display(),
                root.display()
            )
        };
        let relative = leaf.strip_prefix(root).with_context(outside_store)?;
        let mut depth = 0;
        for component in relative.components() {
            match component {
                Component::Normal(_) => depth += 1,
                Component::CurDir => {}
                _ => bail!(outside_store()),
            }
        }
        for directory in leaf.ancestors().take(depth) {
            sync_directory(directory)?;
        }
        sync_directory(root)?;
    }
    Ok(())
}

/// Sync the resolved store root's entry in its immediate parent directory.
/// The caller supplies a durable hierarchy above that parent.
pub(crate) fn sync_store_root_parent(root: &Path) -> Result<()> {
    if cfg!(unix) {
        let path = if root.as_os_str().is_empty() {
            Path::new(".")
        } else {
            root
        };
        let resolved = path
            .canonicalize()
            .with_context(|| format!("resolving store root {}", path.display()))?;
        if let Some(parent) = resolved.parent() {
            sync_directory(parent)?;
        }
    }
    Ok(())
}

/// A builder for directories of a store. A store can hold proprietary
/// binaries and analysis of them, so on Unix every directory it creates is
/// for the user only (0700, before the umask).
///
/// Windows creation inherits the parent access list. Writable store
/// directories are separately admitted or protected before payload bytes.
pub fn private_directory_builder(recursive: bool) -> fs::DirBuilder {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(recursive);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder
}

/// Create one directory, private to the user from its first moment: 0700
/// on Unix; on Windows an access list of the user, SYSTEM and
/// Administrators that inherits nothing from the parent. Fails when the
/// name exists, like `create_dir`.
pub fn create_private_directory(path: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        crate::windows_path_trust::windows_profile::create_private_directory(path)
    }
    #[cfg(not(windows))]
    {
        private_directory_builder(false).create(path)
    }
}

/// [`create_private_directory`] for a directory that may exist, with its
/// missing parents. On Windows the parents inherit as usual: only the
/// directory named is Zword's own.
pub fn create_private_directory_all(path: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        if path.is_dir() {
            return Ok(());
        }
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            private_directory_builder(true).create(parent)?;
        }
        match create_private_directory(path) {
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
            other => other,
        }
    }
    #[cfg(not(windows))]
    {
        private_directory_builder(true).create(path)
    }
}

/// Options that create a new file of a store, never an existing name and
/// never through a link in the last component, readable and writable by the
/// user only on Unix (0600). See [`private_directory_builder`] for Windows.
pub fn private_file_options() -> OpenOptions {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options
}

fn create_private_store_file(path: &Path) -> Result<File> {
    #[cfg(windows)]
    {
        crate::windows_path_trust::windows_profile::create_private_generated_file(path)
    }
    #[cfg(not(windows))]
    {
        Ok(private_file_options().open(path)?)
    }
}

#[cfg(target_os = "macos")]
fn mac_private_container(path: &Path) -> Result<File> {
    use crate::macos_path_trust::{self, ObjectKind};

    let directory = macos_path_trust::admit_open_path(path, ObjectKind::ConfidentialDirectory)
        .with_context(|| macos_path_trust::refusal("store directory", path))?;
    ensure!(
        trust::owned_private(&directory.metadata()?, true),
        "store directory is not private to this user"
    );
    Ok(directory)
}

#[cfg(target_os = "macos")]
fn mac_private_created_file(file: &File) -> Result<()> {
    use crate::macos_path_trust::{self, ObjectKind};
    use std::os::fd::AsRawFd;

    macos_path_trust::admit_fd(file.as_raw_fd(), ObjectKind::ConfidentialFile)
        .context("new store file failed the macOS path trust check")?;
    ensure!(
        trust::owned_private(&file.metadata()?, true),
        "new store file is not private to this user"
    );
    Ok(())
}

#[cfg(target_os = "macos")]
fn mac_remove_created_file(opened: &File, path: &Path) {
    use std::os::unix::fs::MetadataExt;

    if let (Ok(held), Ok(current)) = (opened.metadata(), fs::symlink_metadata(path))
        && current.is_file()
        && !is_redirect(&current)
        && (held.dev(), held.ino()) == (current.dev(), current.ino())
    {
        let _ = fs::remove_file(path);
    }
}

#[cfg(target_os = "macos")]
fn mac_private_existing_file(path: &Path) -> Result<File> {
    use crate::macos_path_trust::{self, ObjectKind};

    let file = macos_path_trust::admit_open_path(path, ObjectKind::ConfidentialFile)
        .with_context(|| macos_path_trust::refusal("store file", path))?;
    ensure!(
        trust::owned_private(&file.metadata()?, true),
        "store file is not private to this user"
    );
    Ok(file)
}

#[cfg(target_os = "macos")]
fn mac_same_file(opened: &File, path: &Path) -> Result<()> {
    use std::os::unix::fs::MetadataExt;

    let current = mac_private_existing_file(path)?;
    let before = opened.metadata()?;
    let after = current.metadata()?;
    ensure!(
        (before.dev(), before.ino()) == (after.dev(), after.ino()),
        "store file changed during publication"
    );
    Ok(())
}

fn reusable_snapshot_matches(path: &Path, size: u64, digest: &str) -> Result<bool> {
    #[cfg(target_os = "macos")]
    {
        let mut opened = mac_private_existing_file(path)?;
        let matches = opened.metadata()?.len() == size && hash_open_file(&mut opened)? == digest;
        mac_same_file(&opened, path)?;
        Ok(matches)
    }
    #[cfg(not(target_os = "macos"))]
    {
        Ok(path.metadata()?.len() == size && hash_file(path)? == digest)
    }
}

/// Create one directory of a store unless it exists, and refuse a link, a
/// junction or anything else that is not a directory under that name.
fn checked_directory(path: &Path, create: bool) -> Result<()> {
    if create {
        match private_directory_builder(false).create(path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.into()),
        }
    }
    let metadata = fs::symlink_metadata(path).context("opening snapshot store directory")?;
    if is_redirect(&metadata) || !metadata.is_dir() {
        bail!("snapshot store path contains a redirected or non-directory component");
    }
    #[cfg(windows)]
    if create {
        crate::windows_path_trust::windows_profile::admit_or_protect_empty_confidential_directory(
            path,
        )?;
    }
    #[cfg(target_os = "macos")]
    if create {
        let _checked = mac_private_container(path)?;
    }
    Ok(())
}

pub(crate) fn store_directory(root: &Path, names: &[&str], create: bool) -> Result<PathBuf> {
    if create {
        trust::prepare_store_root(root)?;
        crate::capsule::ensure_native_write_root(root)?;
    }
    let mut path = root.to_owned();
    for name in names {
        path.push(name);
        checked_directory(&path, create)?;
    }
    Ok(path)
}

/// Directories below a store root that this process already walked from the
/// root and found to be real directories.
static CHECKED_DIRECTORIES: std::sync::Mutex<Option<std::collections::HashSet<PathBuf>>> =
    std::sync::Mutex::new(None);
const MAX_CHECKED_DIRECTORIES: usize = 4096;

pub(crate) fn forget_checked_directories_under(prefix: &Path) {
    let canon = prefix.canonicalize().ok();
    if let Ok(mut guard) = CHECKED_DIRECTORIES.lock()
        && let Some(ref mut set) = *guard
    {
        set.retain(|path| {
            !path.starts_with(prefix)
                && canon
                    .as_ref()
                    .is_none_or(|resolved| !path.starts_with(resolved))
        });
    }
}

/// Create the directory `leaf` below `root` for a writer, with every missing
/// directory on the way, and refuse to pass through a symbolic link, a
/// junction or any other reparse point, or a non-directory, at any level
/// below the root. A received store can hold such a link in place of
/// `functions`, `packs` or a function directory; a writer that followed it
/// would create its files wherever the link points.
///
/// The check is by name, one component at a time, and the parent of `leaf`
/// is remembered once checked. It therefore covers a store whose links were
/// there when the process first wrote below them, which is a received
/// store. It does not cover another process of the same user swapping a
/// directory for a link while this one runs. Files below `leaf` are created
/// with [`private_file_options`], which never follows a link in the last
/// component.
pub(crate) fn ensure_store_directory(root: &Path, leaf: &Path) -> Result<()> {
    use std::path::Component;

    let relative = leaf.strip_prefix(root).with_context(|| {
        format!(
            "{} is outside store root {}",
            leaf.display(),
            root.display()
        )
    })?;
    ensure!(
        relative
            .components()
            .all(|component| matches!(component, Component::Normal(_))),
        "{} is not a plain path below the store root",
        leaf.display()
    );
    let depth = relative.components().count();
    if depth == 0 {
        trust::prepare_store_root(root)?;
        return Ok(());
    }
    let parent = leaf.parent().context("store directory has no parent")?;
    let known = CHECKED_DIRECTORIES
        .lock()
        .is_ok_and(|checked| checked.as_ref().is_some_and(|set| set.contains(parent)));
    if !known {
        trust::prepare_store_root(root)?;
        crate::capsule::ensure_native_write_root(root)?;
        let mut path = root.to_owned();
        for component in relative.components().take(depth - 1) {
            path.push(component);
            checked_directory(&path, true)?;
        }
        if let Ok(mut checked) = CHECKED_DIRECTORIES.lock() {
            let set = checked.get_or_insert_with(Default::default);
            if set.len() >= MAX_CHECKED_DIRECTORIES {
                set.clear();
            }
            set.insert(parent.to_owned());
        }
    }
    checked_directory(leaf, true)
}

/// The store root above a function directory
/// (`<root>/objects/<aa>/<id>/functions/<address>`), when `dir` has that shape.
fn function_dir_root(dir: &Path) -> Option<&Path> {
    let mut ancestors = dir.ancestors();
    ancestors.next()?;
    let functions = ancestors.next()?;
    let object = ancestors.next()?;
    let shard = ancestors.next()?;
    let objects = ancestors.next()?;
    let root = ancestors.next()?;
    let id = object.file_name()?.to_str()?;
    (functions.file_name()? == "functions"
        && validate_binary_id(id).is_ok()
        && shard.file_name()?.to_str()? == &id[..2]
        && objects.file_name()? == "objects")
        .then_some(root)
}

#[cfg(windows)]
fn function_cache_root(path: &Path) -> Option<&Path> {
    let parent = path.parent()?;
    function_dir_root(parent).or_else(|| function_dir_root(parent.parent()?))
}

#[cfg(windows)]
fn admit_function_cached_file(path: &Path, opened: &File) -> Result<()> {
    if let Some(root) = function_cache_root(path) {
        trust::admit_local_cached_file(root, path, opened)?;
    }
    Ok(())
}

#[cfg(windows)]
fn batch_container_root(path: &Path) -> Option<&Path> {
    let batches = path.parent()?;
    let object = batches.parent()?;
    if batches != batch_pack::directory_in(object) {
        return None;
    }
    let id = object.file_name()?.to_str()?;
    validate_binary_id(id).ok()?;
    let shard = object.parent()?;
    if shard.file_name()?.to_str()? != &id[..2] {
        return None;
    }
    let objects = shard.parent()?;
    (objects.file_name()? == "objects")
        .then(|| objects.parent())
        .flatten()
}

/// [`ensure_store_directory`] for a function directory or a directory in it.
pub(crate) fn ensure_function_directory(dir: &Path, leaf: &Path) -> Result<()> {
    let relative = leaf
        .strip_prefix(dir)
        .context("leaf is outside its directory")?;
    match function_dir_root(dir) {
        // The walk above `dir` is remembered for the whole binary.
        Some(root) => ensure_store_directory(root, dir)?,
        None => {
            // Not laid out as a store: check the names this call can see.
            fs::create_dir_all(dir)?;
            checked_directory(dir, false)?;
        }
    }
    let mut path = dir.to_owned();
    for component in relative.components() {
        ensure!(
            matches!(component, std::path::Component::Normal(_)),
            "{} is not a plain path below its directory",
            leaf.display()
        );
        path.push(component);
        checked_directory(&path, true)?;
    }
    Ok(())
}

pub fn object_directory(root: &Path, binary_id: &str, create: bool) -> Result<PathBuf> {
    store_directory(root, &["objects", &binary_id[..2], binary_id], create)
}

/// Advisory size probe for an imported input. A matching length only decides
/// whether the caller should try verified reuse; it never establishes byte
/// identity. Existing store directories are checked for redirects before each
/// descent, and only canonical input or repair-file names are considered.
pub(crate) fn has_snapshot_size_candidate(root: &Path, size: u64) -> Result<bool> {
    let pool = root.join("objects");
    match fs::symlink_metadata(&pool) {
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error.into()),
        Ok(_) => {}
    }
    let pool = store_directory(root, &["objects"], false)?;
    for shard in fs::read_dir(&pool)? {
        let shard = shard?;
        let shard_name = shard.file_name();
        let Some(shard_name) = shard_name.to_str() else {
            continue;
        };
        if shard_name.len() != 2 || !shard_name.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            continue;
        }
        let shard_dir = store_directory(root, &["objects", shard_name], false)?;
        for object in fs::read_dir(shard_dir)? {
            let object = object?;
            let object_name = object.file_name();
            let Some(object_name) = object_name.to_str() else {
                continue;
            };
            if object_name.len() != 64
                || !object_name.starts_with(shard_name)
                || !object_name.bytes().all(|byte| byte.is_ascii_hexdigit())
            {
                continue;
            }
            let dir = store_directory(root, &["objects", shard_name, object_name], false)?;
            for candidate in fs::read_dir(dir)? {
                let candidate = candidate?;
                let name = candidate.file_name();
                let Some(name) = name.to_str() else { continue };
                if name != "input.bin" && !(name.starts_with("input-") && name.ends_with(".bin")) {
                    continue;
                }
                let metadata = fs::symlink_metadata(candidate.path())?;
                ensure!(
                    !is_redirect(&metadata),
                    "snapshot input candidate is a redirect"
                );
                if metadata.is_file() && metadata.len() == size {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// Resolve a previously imported input by digest. The file is verified before
/// being returned, so a stale or modified cache entry cannot silently change
/// the analyzed bytes.
pub fn open_snapshot(root: &Path, binary_id: &str) -> Result<PathBuf> {
    open_snapshot_with_max_bytes(root, binary_id, None)
}

pub(crate) fn open_snapshot_with_max_bytes(
    root: &Path,
    binary_id: &str,
    max_bytes: Option<u64>,
) -> Result<PathBuf> {
    validate_binary_id(binary_id)?;
    let dir = object_directory(root, binary_id, false)?;
    #[cfg(target_os = "macos")]
    let _object_guard = mac_private_container(&dir)?;
    let canonical = dir.join("input.bin");
    let mut candidates = Vec::from([canonical]);
    for entry in fs::read_dir(&dir).context("listing snapshot candidates")? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with("input-") && name.ends_with(".bin") {
            candidates.push(entry.path());
        }
        if candidates.len() > 128 {
            bail!("too many snapshot candidates for {binary_id}");
        }
    }
    // A candidate with a verification record this installation wrote is
    // accepted without hashing anything, so a directory padded with large
    // files that are not the input costs a store of this installation
    // nothing.
    let mut regular = Vec::with_capacity(candidates.len());
    let mut oversized = 0_usize;
    for path in candidates {
        let Ok(metadata) = fs::symlink_metadata(&path) else {
            continue;
        };
        if is_redirect(&metadata) || !metadata.is_file() {
            continue;
        }
        if max_bytes.is_some_and(|limit| metadata.len() > limit) {
            oversized += 1;
            continue;
        }
        #[cfg(target_os = "macos")]
        let opened = mac_private_existing_file(&path)?;
        #[cfg(target_os = "macos")]
        {
            use std::os::unix::fs::MetadataExt;
            let held = opened.metadata()?;
            ensure!(
                (metadata.dev(), metadata.ino()) == (held.dev(), held.ino()),
                "store input changed during reuse"
            );
        }
        if crate::snapshot_verify::vouched(&path, &metadata, binary_id) {
            #[cfg(target_os = "macos")]
            mac_same_file(&opened, &path)?;
            return Ok(path);
        }
        regular.push((path, metadata));
    }
    // What is left is hashed in full. A file that failed is not hashed
    // again by this process while its size and times stay as they were:
    // without that, every request for the ID would hash every such file.
    let mut refused = 0_usize;
    for (path, metadata) in regular {
        let stamp = MismatchStamp::of(&metadata);
        if known_mismatch(&path, binary_id, &stamp) {
            refused += 1;
            continue;
        }
        if snapshot_matches(&path, binary_id, None)? {
            return Ok(path);
        }
        remember_mismatch(path, binary_id, stamp);
        refused += 1;
    }
    if oversized > 0 {
        bail!(
            "no verified input snapshot for {binary_id}: {oversized} candidate(s) exceed the input size limit and were not read, {refused} did not match"
        );
    }
    bail!("no verified input snapshot for {binary_id}")
}

/// What identified a snapshot candidate when its full hash did not match.
#[derive(Clone, PartialEq, Eq)]
struct MismatchStamp {
    size: u64,
    modified: Option<SystemTime>,
    created: Option<SystemTime>,
}

impl MismatchStamp {
    fn of(metadata: &fs::Metadata) -> Self {
        Self {
            size: metadata.len(),
            modified: metadata.modified().ok(),
            created: metadata.created().ok(),
        }
    }
}

type Mismatches = std::collections::HashMap<(PathBuf, String), MismatchStamp>;
/// Candidates whose bytes this process hashed and found to be another
/// file. Remembering a mismatch can only keep a file from being served.
static SNAPSHOT_MISMATCHES: std::sync::Mutex<Option<Mismatches>> = std::sync::Mutex::new(None);
const MAX_SNAPSHOT_MISMATCHES: usize = 1024;

fn known_mismatch(path: &Path, binary_id: &str, stamp: &MismatchStamp) -> bool {
    SNAPSHOT_MISMATCHES.lock().is_ok_and(|known| {
        known
            .as_ref()
            .is_some_and(|known| known.get(&(path.to_owned(), binary_id.to_owned())) == Some(stamp))
    })
}

fn remember_mismatch(path: PathBuf, binary_id: &str, stamp: MismatchStamp) {
    if let Ok(mut known) = SNAPSHOT_MISMATCHES.lock() {
        let known = known.get_or_insert_with(Default::default);
        if known.len() >= MAX_SNAPSHOT_MISMATCHES {
            known.clear();
        }
        known.insert((path, binary_id.to_owned()), stamp);
    }
}

fn unique_suffix() -> Result<String> {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
    Ok(format!("{}-{now}-{sequence}", std::process::id()))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BlockLocation {
    start: u64,
    offset: u64,
    length: u64,
    sha256: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct Manifest {
    store_version: u32,
    binary_id: String,
    analyzer_version: String,
    loader_profile: String,
    limits: Limits,
    schema_version: u32,
    stage: String,
    format: String,
    architecture: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    arm_mode: Option<crate::arm32::ArmMode>,
    entry: u64,
    status: serde_json::Value,
    boundary_confidence: serde_json::Value,
    instruction_count: usize,
    block_count: usize,
    call_targets: Vec<u64>,
    call_targets_truncated: bool,
    warnings: Vec<String>,
    warnings_truncated: bool,
    block_file: String,
    block_index: Vec<BlockLocation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    exception_cleanup: Option<crate::analysis::ExceptionCleanupEvidence>,
}

pub(crate) struct StoredGraph {
    manifest: Arc<Manifest>,
    /// The graph's own manifest or pack file, or the batch container that
    /// holds it.
    path: PathBuf,
    artifact_id: String,
    packed: Option<(GraphPayload, u64)>,
}

enum GraphPayload {
    Bytes(PackSource),
    Indexed(Box<indexed_graph::BlockSource>),
}

// Retain indexes used for pinned pagination. Directory scans and full graph
// loads can touch many manifests once, so they leave the page cache alone.
static GRAPH_CACHE: semantic_pack::ManifestCache<Manifest> =
    semantic_pack::ManifestCache::new(2 * 1024 * 1024);

impl StoredGraph {
    pub(crate) fn arm_mode(&self) -> Option<crate::arm32::ArmMode> {
        self.manifest.arm_mode
    }

    pub(crate) fn artifact_id(&self) -> Result<String> {
        Ok(self.artifact_id.clone())
    }

    fn contains_blocks(&self, dir: &Path) -> bool {
        if self.packed.is_some() {
            return true;
        }
        let path = dir.join(&self.manifest.block_file);
        #[cfg(windows)]
        {
            File::open(&path).is_ok_and(|file| admit_function_cached_file(&path, &file).is_ok())
        }
        #[cfg(not(windows))]
        {
            path.is_file()
        }
    }

    fn open_payload(&mut self) -> Result<(GraphPayload, u64)> {
        if let Some(packed) = self.packed.take() {
            return Ok(packed);
        }
        let dir = self
            .path
            .parent()
            .context("graph manifest has no parent directory")?;
        let path = dir.join(&self.manifest.block_file);
        let file = File::open(&path)?;
        #[cfg(windows)]
        admit_function_cached_file(&path, &file)?;
        let length = file.metadata()?.len();
        Ok((GraphPayload::Bytes(PackSource::File(file)), length))
    }

    fn open_blocks(&mut self) -> Result<(PackSource, u64)> {
        let (payload, length) = self.open_payload()?;
        let source = match payload {
            GraphPayload::Bytes(source) => source,
            GraphPayload::Indexed(source) => PackSource::Virtual(source),
        };
        Ok((source, length))
    }

    fn open_block_reader(&mut self, multiple_blocks: bool) -> Result<(GraphBlockReader, u64)> {
        let packed = self.packed.is_some();
        let (payload, length) = self.open_payload()?;
        let reader = match payload {
            GraphPayload::Bytes(source) => {
                GraphBlockReader::Bytes(BlockReader::new(source, multiple_blocks, packed))
            }
            GraphPayload::Indexed(source) => GraphBlockReader::Indexed(source),
        };
        Ok((reader, length))
    }
}

#[derive(Serialize)]
pub struct SavedFunction {
    pub binary_id: String,
    pub address: u64,
    pub artifact_id: String,
    pub stage: String,
    pub analyzer_version: String,
    pub status: serde_json::Value,
    pub block_count: usize,
    pub instruction_count: usize,
    pub manifest_path: String,
}

#[derive(Serialize)]
pub struct FunctionPage {
    pub binary_id: String,
    pub address: u64,
    pub artifact_id: String,
    pub schema_version: u32,
    pub analyzer_version: String,
    pub loader_profile: String,
    pub limits: Limits,
    pub stage: String,
    pub status: serde_json::Value,
    pub boundary_confidence: serde_json::Value,
    pub format: String,
    pub architecture: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm_mode: Option<crate::arm32::ArmMode>,
    pub instruction_count: usize,
    pub block_count: usize,
    pub call_targets: Vec<u64>,
    pub call_targets_truncated: bool,
    pub warnings: Vec<String>,
    pub warnings_truncated: bool,
    pub offset: usize,
    pub blocks: Vec<Block>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exception_cleanup: Option<crate::analysis::ExceptionCleanupEvidence>,
    pub next_offset: Option<usize>,
}

pub fn hash_file(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    hash_open_file(&mut file)
}

pub(crate) fn hash_open_file(file: &mut File) -> Result<String> {
    file.seek(SeekFrom::Start(0))?;
    let mut reader = BufReader::with_capacity(1024 * 1024, file);
    let mut hasher = FastSha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let count = reader.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(fast_sha256_hex(hasher))
}

/// Hash an admitted input without allowing growth after its initial metadata
/// check to turn a bounded import into an unbounded read. Read at most one
/// byte beyond the cap so an oversized stream is rejected before reuse.
pub(crate) fn hash_open_file_bounded(file: &mut File, max_bytes: u64) -> Result<String> {
    file.seek(SeekFrom::Start(0))?;
    let mut hasher = FastSha256::new();
    let mut total = 0_u64;
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let next = max_bytes
            .saturating_sub(total)
            .saturating_add(1)
            .min(buffer.len() as u64) as usize;
        let count = file.read(&mut buffer[..next])?;
        if count == 0 {
            break;
        }
        total = total
            .checked_add(count as u64)
            .context("input size overflow")?;
        ensure!(
            total <= max_bytes,
            "input grew above configured limit {max_bytes}"
        );
        hasher.update(&buffer[..count]);
    }
    Ok(fast_sha256_hex(hasher))
}

/// A binary ID has one spelling: 64 lowercase hexadecimal digits, as every
/// writer produces it. Upper case would name the same directory on a
/// case-insensitive file system and then fail every identity check inside.
pub fn validate_binary_id(binary_id: &str) -> Result<()> {
    if binary_id.len() != 64
        || !binary_id
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        bail!("binary_id must be a 64-character lowercase hexadecimal SHA-256 digest");
    }
    Ok(())
}

pub(crate) fn function_dir(root: &Path, binary_id: &str, address: u64) -> Result<PathBuf> {
    validate_binary_id(binary_id)?;
    Ok(root
        .join("objects")
        .join(&binary_id[..2])
        .join(binary_id)
        .join("functions")
        .join(format!("{address:016x}")))
}

fn unique_temp_path(dir: &Path, stem: &str) -> Result<PathBuf> {
    Ok(dir.join(format!(".{stem}.{}.tmp", unique_suffix()?)))
}

fn write_bytes_sync(path: &Path, value: &[u8]) -> Result<()> {
    #[cfg(target_os = "macos")]
    let _directory_guard =
        mac_private_container(path.parent().context("store file has no parent")?)?;
    let file = io_stats::timed(Op::Create, || create_private_store_file(path))?;
    #[cfg(target_os = "macos")]
    if let Err(error) = mac_private_created_file(&file) {
        mac_remove_created_file(&file, path);
        return Err(error);
    }
    let mut writer = BufWriter::new(file);
    writer.write_all(value)?;
    writer.flush()?;
    io_stats::timed(Op::FileSync, || writer.get_ref().sync_all())?;
    Ok(())
}

fn open_graph(path: PathBuf, use_cache: bool) -> Result<StoredGraph> {
    let artifact_id = manifest_id(&path)?;
    let packed = is_graph_pack(&path);
    open_graph_as(path, artifact_id, packed, use_cache)
}

fn open_graph_as(
    path: PathBuf,
    artifact_id: String,
    packed: bool,
    use_cache: bool,
) -> Result<StoredGraph> {
    let mut file = File::open(&path)?;
    #[cfg(windows)]
    admit_function_cached_file(&path, &file)?;
    let (encoded, packed) = if packed {
        let (length, encoded) = semantic_pack::read_graph_manifest(&mut file, MAX_MANIFEST_BYTES)?;
        (encoded, Some((file, length)))
    } else {
        let length = file.metadata()?.len();
        if length > MAX_MANIFEST_BYTES {
            bail!("manifest exceeds {MAX_MANIFEST_BYTES} bytes");
        }
        let mut encoded = Vec::with_capacity(length as usize);
        file.take(MAX_MANIFEST_BYTES + 1)
            .read_to_end(&mut encoded)?;
        if encoded.len() as u64 > MAX_MANIFEST_BYTES {
            bail!("manifest grew beyond {MAX_MANIFEST_BYTES} bytes");
        }
        (encoded, None)
    };
    let payload_bytes = packed.as_ref().map(|(_, length)| *length);
    let decode = |encoded: &[u8]| decode_manifest(encoded, &artifact_id, payload_bytes);
    let manifest = match payload_bytes {
        Some(length) if use_cache => {
            GRAPH_CACHE.get_or_decode(&artifact_id, length, encoded, decode)?
        }
        _ => Arc::new(decode(&encoded)?),
    };
    Ok(StoredGraph {
        manifest,
        path,
        artifact_id,
        packed: packed.map(|(file, length)| (GraphPayload::Bytes(PackSource::File(file)), length)),
    })
}

/// The batch container directory of the binary that owns a function directory.
fn batch_directory(function_dir: &Path) -> Option<PathBuf> {
    Some(batch_pack::directory_in(function_dir.parent()?.parent()?))
}

fn open_batch_graph(located: batch_pack::Located, use_cache: bool) -> Result<StoredGraph> {
    #[cfg(windows)]
    if let Some(root) = batch_container_root(located.container()) {
        let opened = File::open(located.container())?;
        trust::admit_local_cached_file(root, located.container(), &opened)?;
    }
    let artifact_id = located.artifact_id()?;
    if located.is_derived() {
        return derived::open(&located, artifact_id, use_cache);
    }
    let length = located.payload_bytes();
    // Paged reads pass `use_cache`; a whole-graph load streams the payload.
    let (encoded, payload) = located.open(MAX_MANIFEST_BYTES, use_cache)?;
    let decode = |encoded: &[u8]| decode_manifest(encoded, &artifact_id, Some(length));
    let manifest = if use_cache {
        GRAPH_CACHE.get_or_decode(&artifact_id, length, encoded, decode)?
    } else {
        Arc::new(decode(&encoded)?)
    };
    Ok(StoredGraph {
        manifest,
        path: located.container().to_owned(),
        artifact_id,
        packed: Some((
            GraphPayload::Bytes(PackSource::Batch(Box::new(payload))),
            length,
        )),
    })
}

pub(crate) fn verify_capsule_graph(
    located: batch_pack::Located,
    binary_id: &str,
    address: u64,
    pin: &str,
) -> Result<()> {
    let graph = open_batch_graph(located, false)?;
    anyhow::ensure!(
        graph.artifact_id == pin
            && graph.manifest.binary_id == binary_id
            && graph.manifest.entry == address,
        "capsule graph does not match its pinned sweep row"
    );
    graph.load(8192, 2048)?;
    Ok(())
}

/// The best current graph for this request among the batch containers.
fn best_batch_manifest(
    dir: &Path,
    binary_id: &str,
    address: u64,
    requested: Option<Limits>,
    profile: Option<AnalysisProfile>,
    exact_limits: bool,
) -> Result<Option<StoredGraph>> {
    let Some(directory) = batch_directory(dir) else {
        return Ok(None);
    };
    let mut best: Option<StoredGraph> = None;
    for located in batch_pack::find(&directory, address, batch_pack::Kind::Graph, None)? {
        // An unreadable entry is skipped: the caller can analyze again.
        let Ok(saved) = open_batch_graph(located, false) else {
            continue;
        };
        if current_manifest(&saved.manifest, binary_id, address, profile)
            && satisfies_budget(&saved.manifest, requested, exact_limits)
            && best
                .as_ref()
                .is_none_or(|old| quality(&saved.manifest) > quality(&old.manifest))
        {
            best = Some(saved);
        }
    }
    Ok(best)
}

fn decode_manifest(
    encoded: &[u8],
    artifact_id: &str,
    payload_bytes: Option<u64>,
) -> Result<Manifest> {
    if format!("{:x}", Sha256::digest(encoded)) != artifact_id {
        bail!("manifest failed SHA-256 verification");
    }
    let manifest: Manifest = serde_json::from_slice(encoded)?;
    validate_manifest(&manifest, payload_bytes)?;
    Ok(manifest)
}

fn validate_manifest(manifest: &Manifest, payload_bytes: Option<u64>) -> Result<()> {
    if manifest.store_version != STORE_VERSION {
        bail!("unsupported store version {}", manifest.store_version);
    }
    if manifest.block_count != manifest.block_index.len() {
        bail!("stored block index is inconsistent");
    }
    if let Some(cleanup) = &manifest.exception_cleanup
        && (cleanup.ordinary_block_count > manifest.block_count
            || cleanup.call_sites.len()
                > if cleanup.macho_lsda_type_table.is_some() {
                    crate::macho_unwind::MAX_OWNER_ROWS
                } else {
                    crate::analysis::MAX_CLEANUP_ROWS
                }
            || !valid_macho_lsda_evidence(manifest, cleanup)
            || cleanup.call_targets.len() > MAX_CALL_TARGETS
            || cleanup.descriptor_bytes.len()
                != if cleanup.go_recovery.is_some() {
                    8
                } else if cleanup.pe_scope_table.is_some() {
                    24
                } else {
                    16
                }
            || if let Some(go) = &cleanup.go_recovery {
                !valid_go_panic_recovery(manifest, cleanup, go)
            } else if let Some(pe) = &cleanup.pe_scope_table {
                manifest.format != "pe"
                    || manifest.architecture != "x86_64"
                    || cleanup.lsda_address.is_some()
                    || cleanup.lsda_file_offset.is_some()
                    || !matches!(
                        pe.kind.as_str(),
                        "c_scope" | "fh3_catch" | "gs_cookie_check" | "fh4"
                    )
                    || (pe.kind == "fh4") != pe.fh4.is_some()
                    || pe.fh4.as_ref().is_some_and(|fh4| {
                        !valid_fh4_evidence(fh4, manifest.entry..cleanup.code_end)
                            || !cleanup.call_sites.is_empty()
                            || !pe.termination_callbacks.is_empty()
                            || cleanup.status != crate::analysis::AnalysisStatus::Partial
                    })
                    || (pe.kind == "gs_cookie_check"
                        && (!cleanup.call_sites.is_empty()
                            || cleanup.ordinary_block_count != manifest.block_count
                            || !cleanup.call_targets.is_empty()
                            || !pe.termination_callbacks.is_empty()
                            || pe.handler_slot_address.is_some()))
                    || cleanup.call_sites.len() + pe.termination_callbacks.len()
                        > crate::analysis::MAX_CLEANUP_ROWS
                    || pe.termination_callbacks.iter().any(|row| {
                        row.protected_start < manifest.entry
                            || row.protected_end > cleanup.code_end
                            || row.protected_start >= row.protected_end
                            || row.callback_address == 0
                            || row.bytes.len() != 32
                            || !row.bytes.bytes().all(|byte| byte.is_ascii_hexdigit())
                    })
                    || pe.witnesses.is_empty()
                    || pe.witnesses.len() > crate::analysis::MAX_CLEANUP_ROWS
                    || pe.witnesses.iter().any(|witness| {
                        witness.bytes.is_empty()
                            || witness.bytes.len() > 512
                            || !witness.bytes.len().is_multiple_of(2)
                            || !witness.bytes.bytes().all(|byte| byte.is_ascii_hexdigit())
                    })
            } else {
                cleanup.lsda_address.is_none() || cleanup.lsda_file_offset.is_none()
            }
            || cleanup.code_end <= manifest.entry
            || cleanup.call_sites.iter().any(|row| {
                row.protected_start < manifest.entry
                    || row.protected_end > cleanup.code_end
                    || row.protected_end < row.protected_start
                    || (row.protected_end == row.protected_start && row.landing_pad.is_some())
                    || row.bytes.len() > 80
                    || row
                        .landing_pad
                        .is_some_and(|pad| !(manifest.entry..cleanup.code_end).contains(&pad))
            }))
    {
        bail!("invalid exception cleanup metadata");
    }
    if manifest.warnings.len() > MAX_WARNINGS
        || manifest.call_targets.len() > MAX_CALL_TARGETS
        || manifest
            .warnings
            .iter()
            .any(|warning| warning.len() > MAX_WARNING_BYTES)
    {
        bail!("manifest metadata exceeds bounds");
    }
    for block in &manifest.block_index {
        validate_binary_id(&block.sha256)?;
    }
    let digest = manifest
        .block_file
        .strip_prefix("blocks-")
        .and_then(|s| s.strip_suffix(".jsonl"))
        .ok_or_else(|| anyhow!("invalid stored block filename"))?;
    validate_binary_id(digest)?;
    if let Some(length) = payload_bytes {
        let end = manifest
            .block_index
            .iter()
            .try_fold(0u64, |offset, block| {
                if block.offset != offset || block.length == 0 {
                    bail!("invalid packed graph block index");
                }
                offset
                    .checked_add(block.length)
                    .and_then(|end| end.checked_add(1))
                    .context("packed graph block range overflow")
            })?;
        if end != length {
            bail!("packed graph payload size does not match the manifest");
        }
    }
    Ok(())
}

fn valid_go_panic_recovery(
    manifest: &Manifest,
    cleanup: &crate::analysis::ExceptionCleanupEvidence,
    go: &crate::analysis::GoPanicRecoveryEvidence,
) -> bool {
    let distance = go.entry.checked_sub(manifest.entry);
    let recorded = u32::from_str_radix(&cleanup.descriptor_bytes, 16)
        .ok()
        .map(|value| u64::from(value.swap_bytes()));
    manifest.architecture == "aarch64"
        && matches!(manifest.format.as_str(), "elf" | "macho")
        && manifest.status == "partial"
        && cleanup.status == AnalysisStatus::Complete
        && cleanup.pe_scope_table.is_none()
        && cleanup.lsda_address.is_none()
        && cleanup.lsda_file_offset.is_none()
        && cleanup.call_sites.is_empty()
        && cleanup.ordinary_block_count.checked_add(1) == Some(manifest.block_count)
        && manifest
            .block_index
            .last()
            .is_some_and(|block| block.start == go.entry)
        && go.entry > manifest.entry
        && go.entry.is_multiple_of(4)
        && cleanup
            .descriptor_bytes
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
        && distance == recorded
        && go.end.is_multiple_of(4)
        && go.end <= cleanup.code_end
        && go.end.checked_sub(go.entry).is_some_and(|size| {
            (16..=4 * crate::analysis::MAX_GO_RECOVERY_INSTRUCTIONS as u64).contains(&size)
        })
        && go.runtime_deferreturn.address != 0
        && go.runtime_deferreturn.address.is_multiple_of(4)
        && go.runtime_deferreturn.name.as_deref() == Some("runtime.deferreturn")
        && cleanup.call_targets == [go.runtime_deferreturn.address]
}

fn valid_fh4_evidence(fh4: &crate::analysis::PeFh4Evidence, owner: std::ops::Range<u64>) -> bool {
    let valid_record = |record: &crate::analysis::PeExceptionScopeWitness| {
        record.address != 0
            && !record.bytes.is_empty()
            && record.bytes.len() <= 512
            && record.bytes.len().is_multiple_of(2)
            && record.bytes.bytes().all(|byte| byte.is_ascii_hexdigit())
    };
    fh4.function_info_address != 0
        && fh4.unwind_actions.len() + fh4.catch_continuations.len()
            <= crate::analysis::MAX_CLEANUP_ROWS
        && fh4.unsupported.len() <= crate::analysis::MAX_CLEANUP_ROWS
        && fh4
            .unsupported
            .iter()
            .all(|reason| reason.len() <= MAX_WARNING_BYTES)
        && fh4.unwind_actions.iter().all(|row| {
            row.callback_address != 0
                && valid_record(&row.record)
                && row.body_end.is_none_or(|end| {
                    end > row.callback_address
                        && end - row.callback_address <= 8 * 15
                        && (end <= owner.start || row.callback_address >= owner.end)
                })
        })
        && fh4.catch_continuations.iter().all(|row| {
            row.catch_function_address != 0
                && owner.contains(&row.continuation_address)
                && valid_record(&row.record)
                && row.protected_ranges.len() <= crate::analysis::MAX_CLEANUP_ROWS
                && row.protected_ranges.iter().all(|range| {
                    range.start >= owner.start && range.end <= owner.end && range.start < range.end
                })
        })
}

fn graph_pack_path(dir: &Path, artifact_id: &str) -> PathBuf {
    dir.join(format!("manifest-{artifact_id}.pack"))
}

fn is_graph_pack(path: &Path) -> bool {
    path.extension()
        .is_some_and(|extension| extension == "pack")
}

fn pinned_graph_path(dir: &Path, artifact_id: &str) -> Result<PathBuf> {
    validate_binary_id(artifact_id)?;
    let pack = graph_pack_path(dir, artifact_id);
    match fs::symlink_metadata(&pack) {
        Ok(metadata) if metadata.is_file() && !is_redirect(&metadata) => Ok(pack),
        Ok(_) => bail!("packed graph is not a regular file"),
        Err(error) if error.kind() == ErrorKind::NotFound => {
            Ok(dir.join(format!("manifest-{artifact_id}.json")))
        }
        Err(error) => Err(error.into()),
    }
}

fn manifest_id(path: &Path) -> Result<String> {
    let filename = path
        .file_name()
        .and_then(|name| name.to_str())
        .context("manifest has no valid UTF-8 filename")?;
    let digest = filename
        .strip_prefix("manifest-")
        .and_then(|name| {
            name.strip_suffix(".pack")
                .or_else(|| name.strip_suffix(".json"))
        })
        .context("invalid manifest filename")?;
    validate_binary_id(digest)?;
    Ok(digest.to_owned())
}

fn quality_values(
    stage: &str,
    status: &serde_json::Value,
    instruction_count: usize,
    block_count: usize,
) -> (u8, u8, usize, usize) {
    let stage = match stage {
        "decompiled" => 3,
        "lifted" => 2,
        "reachable_disassembly" | "disassembly" => 1,
        _ => 0,
    };
    let status = if status == "complete" { 2 } else { 1 };
    (stage, status, instruction_count, block_count)
}

fn quality(manifest: &Manifest) -> (u8, u8, usize, usize, u8) {
    let (stage, status, instructions, blocks) = quality_values(
        &manifest.stage,
        &manifest.status,
        manifest.instruction_count,
        manifest.block_count,
    );
    (
        stage,
        status,
        instructions,
        blocks,
        match manifest.analyzer_version.as_str() {
            XBE_KERNEL_IMPORT_ANALYZER => 7,
            ARM32_PARALLEL_ANALYZER => 6,
            ARM32_TRANSFERS_ANALYZER => 5,
            THUMB_IT_ANALYZER => 4,
            I386_GO_CALL_ANALYZER => 3,
            PE_IMPORT_ANALYZER => 2,
            GO_CALL_ANALYZER | PE_GO_CALL_ANALYZER => 1,
            _ => 0,
        },
    )
}

fn best_manifest(dir: &Path, binary_id: &str, address: u64) -> Result<Option<StoredGraph>> {
    best_manifest_with_limits(dir, binary_id, address, None, None, false)
}

#[derive(Serialize, Deserialize, PartialEq)]
struct LookupStamp {
    generation: Option<String>,
    modified: SystemTime,
}

#[derive(Serialize, Deserialize)]
struct LookupRecord {
    stamp: LookupStamp,
    binary_id: String,
    address: u64,
    analyzer_version: String,
    loader_profile: String,
    requested: Option<Limits>,
    artifact_id: String,
}

fn lock_lookup(dir: &Path) -> Result<(PathBuf, File)> {
    let lookup = dir.join(".lookup-v1");
    // A planted link in place of the function directory, of `.lookup-v1`
    // or of the lock itself would make this create a file elsewhere.
    io_stats::timed(Op::Mkdir, || ensure_function_directory(dir, &lookup))?;
    let path = lookup.join("lock");
    let lock = io_stats::timed(Op::Create, || -> Result<File> {
        match fs::symlink_metadata(&path) {
            Ok(metadata) => ensure!(
                metadata.is_file() && !is_redirect(&metadata),
                "function lookup lock is not a regular file"
            ),
            Err(error) if error.kind() == ErrorKind::NotFound => {
                match private_file_options().read(true).open(&path) {
                    Ok(lock) => return Ok(lock),
                    // Another writer created it between the two calls.
                    Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
                    Err(error) => return Err(error.into()),
                }
            }
            Err(error) => return Err(error.into()),
        }
        Ok(OpenOptions::new().read(true).write(true).open(&path)?)
    })?;
    #[cfg(windows)]
    crate::windows_path_trust::windows_profile::verify_private_file(&lock)?;
    io_stats::timed(Op::Lock, || lock.lock())?;
    Ok((lookup, lock))
}

fn lookup_stamp(dir: &Path, lookup: &Path) -> Result<LookupStamp> {
    let generation_path = lookup.join("generation");
    let generation = match File::open(&generation_path) {
        Ok(file) => {
            #[cfg(windows)]
            admit_function_cached_file(&generation_path, &file)?;
            let mut value = String::new();
            file.take(65).read_to_string(&mut value)?;
            validate_binary_id(&value)?;
            Some(value)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(error.into()),
    };
    Ok(LookupStamp {
        generation,
        modified: fs::metadata(dir)?.modified()?,
    })
}

fn replace_record_file(dir: &Path, name: &str, bytes: &[u8]) -> Result<()> {
    let temporary = unique_temp_path(dir, name)?;
    let result = write_bytes_sync(&temporary, bytes).and_then(|()| {
        #[cfg(target_os = "macos")]
        let _directory_guard = mac_private_container(dir)?;
        #[cfg(target_os = "macos")]
        let temporary_guard = mac_private_existing_file(&temporary)?;
        let published = dir.join(name);
        io_stats::timed(Op::Rename, || fs::rename(&temporary, &published))?;
        #[cfg(target_os = "macos")]
        mac_same_file(&temporary_guard, &published)?;
        Ok(())
    });
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

fn graph_stage(manifest: &Manifest) -> bool {
    matches!(
        manifest.stage.as_str(),
        "reachable_disassembly" | "disassembly"
    )
}

fn satisfies_budget(manifest: &Manifest, requested: Option<Limits>, exact_limits: bool) -> bool {
    requested.is_none_or(|limits| {
        graph_stage(manifest)
            && manifest.instruction_count <= limits.max_instructions
            && manifest.block_count <= limits.max_blocks
            && (manifest.limits == limits || !exact_limits && manifest.status == "complete")
    })
}

fn current_manifest(
    manifest: &Manifest,
    binary_id: &str,
    address: u64,
    profile: Option<AnalysisProfile>,
) -> bool {
    manifest.binary_id == binary_id
        && manifest.entry == address
        && profile.map_or(
            matches!(
                manifest.analyzer_version.as_str(),
                DIRECT_ANALYZER
                    | X86_TABLE_ANALYZER
                    | AARCH64_TABLE_ANALYZER
                    | MACHO_TABLE_ANALYZER
                    | PE_TABLE_ANALYZER
                    | GO_CALL_ANALYZER
                    | PE_GO_CALL_ANALYZER
                    | PE_IMPORT_ANALYZER
                    | I386_GO_CALL_ANALYZER
                    | THUMB_IT_ANALYZER
                    | ARM32_TRANSFERS_ANALYZER
                    | ARM32_PARALLEL_ANALYZER
                    | FUNCTION_BOUNDS_ANALYZER
                    | BOUNDED_DISPATCH_ANALYZER
                    | EXTENDED_DISPATCH_ANALYZER
                    | MACHO_CLEANUP_ANALYZER
                    | GO_PANIC_RECOVERY_ANALYZER
                    | MACHO_TYPED_LSDA_ANALYZER
                    | MACHO_ACTION_PAD_ANALYZER
                    | MACHO_CALLEE_WRITES_ANALYZER
                    | XBE_KERNEL_IMPORT_ANALYZER
                    | R5900_ANALYZER
                    | RISCV_ANALYZER
                    | POWER_ANALYZER
                    | MIPS_ANALYZER
                    | SPARC_ANALYZER
                    | AVR_ANALYZER
                    | XTENSA_ANALYZER
                    | MACHO_EARLY_STACK_FAILURE_ANALYZER
                    | MIPS_DELAY_ANALYZER
                    | MIPS_O32_ANALYZER
                    | PE_EXCEPTION_ANALYZER
                    | VERIFIED_PE_HANDLER_ANALYZER
                    | PE_FH4_ANALYZER
                    | PE_HANDLER_KIND_ANALYZER
                    | PE_FH4_RETHROW_ANALYZER
                    | PE_AARCH64_ANALYZER
                    | PE_I386_ABI_ANALYZER
                    | PE_UNWIND_IN_CODE_ANALYZER
                    | ELF_NORETURN_CLOSURE_ANALYZER
                    | ELF_PLT_EXPORTS_ANALYZER
                    | PE_ANY_SIZE_DIRECTORY_ANALYZER
                    | ARM32_ELF_CORE_ANALYZER
                    | ELF_X64_UNOPTIMIZED_DISPATCH_ANALYZER
                    | PE_SWITCH_BOUNDS_ANALYZER
                    | PE_REMAPPED_SWITCH_ANALYZER
                    | PE_DISPATCH_REENTRY_ANALYZER
            ),
            |profile| {
                manifest.analyzer_version
                    == analyzer_version(
                        profile,
                        &manifest.format,
                        &manifest.architecture,
                        manifest.arm_mode,
                    )
                    || (matches!(profile, AnalysisProfile::Current)
                        && resolves_every_dispatch(manifest))
            },
        )
        && manifest.loader_profile == executable_loader_profile(&manifest.format)
}

/// Whether an ELF x86-64 graph of the PLT export analyzer (sweep v132) is
/// also the graph `Current` makes: every indirect jump it met was resolved,
/// so the unoptimized dispatch forms `Current` adds, which are tried only
/// at a jump the other rules leave unresolved, find nothing more.
/// One-function commands then reuse a swept function's graph and its pins
/// as before.
fn resolves_every_dispatch(manifest: &Manifest) -> bool {
    manifest.format == "elf"
        && manifest.architecture == "x86_64"
        && manifest.analyzer_version == ELF_PLT_EXPORTS_ANALYZER
        && !manifest.warnings_truncated
        && !manifest
            .warnings
            .iter()
            .any(|warning| warning.starts_with("unresolved indirect branch at "))
}

fn read_lookup(path: &Path) -> Result<LookupRecord> {
    let mut encoded = Vec::new();
    let opened = File::open(path)?;
    #[cfg(windows)]
    admit_function_cached_file(path, &opened)?;
    opened
        .take(MAX_LOOKUP_BYTES + 1)
        .read_to_end(&mut encoded)?;
    if encoded.len() as u64 > MAX_LOOKUP_BYTES || encoded.len() < 32 {
        bail!("invalid function lookup record length");
    }
    let (checksum, payload) = encoded.split_at(32);
    if checksum != &Sha256::digest(payload)[..] {
        bail!("function lookup record failed SHA-256 verification");
    }
    Ok(serde_json::from_slice(payload)?)
}

fn write_lookup(dir: &Path, name: &str, record: &LookupRecord) -> Result<()> {
    let payload = serde_json::to_vec(record)?;
    let mut encoded = Sha256::digest(&payload).to_vec();
    encoded.extend(payload);
    replace_record_file(dir, name, &encoded)
}

fn best_manifest_with_limits(
    dir: &Path,
    binary_id: &str,
    address: u64,
    requested: Option<Limits>,
    profile: Option<AnalysisProfile>,
    exact_limits: bool,
) -> Result<Option<StoredGraph>> {
    let legacy =
        best_function_dir_manifest(dir, binary_id, address, requested, profile, exact_limits)?;
    let batch = best_batch_manifest(dir, binary_id, address, requested, profile, exact_limits)?;
    Ok(match (legacy, batch) {
        (Some(legacy), Some(batch)) => {
            Some(if quality(&batch.manifest) > quality(&legacy.manifest) {
                batch
            } else {
                legacy
            })
        }
        (legacy, batch) => legacy.or(batch),
    })
}

/// The best current graph among the per-function files of one address.
fn best_function_dir_manifest(
    dir: &Path,
    binary_id: &str,
    address: u64,
    requested: Option<Limits>,
    profile: Option<AnalysisProfile>,
    exact_limits: bool,
) -> Result<Option<StoredGraph>> {
    if !dir.exists() {
        return Ok(None);
    }
    #[cfg(windows)]
    if let Some(root) = function_dir_root(dir)
        && trust::admit_local_cached_directory(root, dir).is_err()
    {
        return Ok(None);
    }
    let version = match profile {
        Some(AnalysisProfile::Direct) => DIRECT_ANALYZER,
        Some(AnalysisProfile::X86Tables) => X86_TABLE_ANALYZER,
        Some(AnalysisProfile::ElfTables) => AARCH64_TABLE_ANALYZER,
        Some(AnalysisProfile::MachoTables) => MACHO_TABLE_ANALYZER,
        Some(AnalysisProfile::PreGoCalls) => PE_TABLE_ANALYZER,
        Some(AnalysisProfile::PrePeGoCalls) => GO_CALL_ANALYZER,
        Some(AnalysisProfile::PrePeImports) => PE_GO_CALL_ANALYZER,
        Some(AnalysisProfile::PreI386GoCalls) => PE_IMPORT_ANALYZER,
        Some(AnalysisProfile::PreThumbIt) => I386_GO_CALL_ANALYZER,
        Some(AnalysisProfile::PreArm32Transfers) => THUMB_IT_ANALYZER,
        Some(AnalysisProfile::PreArm32Parallel) => ARM32_TRANSFERS_ANALYZER,
        Some(AnalysisProfile::PreFunctionBounds) => ARM32_PARALLEL_ANALYZER,
        Some(AnalysisProfile::PreBoundedDispatch) => FUNCTION_BOUNDS_ANALYZER,
        Some(AnalysisProfile::PreExtendedDispatch) => BOUNDED_DISPATCH_ANALYZER,
        Some(AnalysisProfile::PreMachoCleanup) => EXTENDED_DISPATCH_ANALYZER,
        Some(AnalysisProfile::MachoEarlyStackFailure) => MACHO_EARLY_STACK_FAILURE_ANALYZER,
        Some(AnalysisProfile::PreAarch64CalleeWrites) => MACHO_ACTION_PAD_ANALYZER,
        Some(AnalysisProfile::PrePeFh4Rethrows) => PE_HANDLER_KIND_ANALYZER,
        Some(AnalysisProfile::I386Abi) => PE_I386_ABI_ANALYZER,
        Some(
            AnalysisProfile::PreMipsO32
            | AnalysisProfile::PrePeExceptionScopes
            | AnalysisProfile::PreVerifiedPeHandlers
            | AnalysisProfile::PrePeFh4
            | AnalysisProfile::PrePeSwitchBounds
            | AnalysisProfile::PrePeRemappedSwitches
            | AnalysisProfile::PrePeDispatchReentry
            | AnalysisProfile::PreGoPanicRecovery
            | AnalysisProfile::PreMachoTypedLsda
            | AnalysisProfile::PreXbeKernelImports
            | AnalysisProfile::PrePeUnwindInCode
            | AnalysisProfile::PreElfPltExports
            | AnalysisProfile::PreUnoptimizedDispatch
            | AnalysisProfile::PrePeAnySizeDirectory
            | AnalysisProfile::PeAnySizeDirectory
            | AnalysisProfile::Current,
        ) => MACHO_CLEANUP_ANALYZER,
        None => concat!(identity_version!(), "+reachable-disassembly-unpinned-v17"),
    };
    // Readers of legacy or read-only stores can still verify manifests directly.
    let lookup = lock_lookup(dir).ok();
    let stamp = lookup
        .as_ref()
        .and_then(|(lookup, _)| lookup_stamp(dir, lookup).ok());
    let slot = match requested {
        Some(limits) => {
            let mut key = Sha256::new();
            key.update(limits.max_instructions.to_le_bytes());
            key.update(limits.max_blocks.to_le_bytes());
            let prefix = if exact_limits {
                "exact-budget"
            } else {
                "budget"
            };
            format!("{prefix}-{}", key.finalize()[0] % LOOKUP_SLOTS)
        }
        None => "unrestricted".to_owned(),
    };
    let lookup_dir = lookup.as_ref().map(|(path, _)| path);
    if let Some((lookup_dir, stamp)) = lookup_dir.zip(stamp.as_ref()) {
        for (name, budget) in [(slot.as_str(), requested), ("preferred-graph", None)] {
            if name == "preferred-graph" && requested.is_none() {
                break;
            }
            let Ok(record) = read_lookup(&lookup_dir.join(name)) else {
                continue;
            };
            if &record.stamp != stamp
                || record.binary_id != binary_id
                || record.address != address
                || record.analyzer_version != version
                || record.loader_profile != LOADER_PROFILE
                || record.requested != budget
                || validate_binary_id(&record.artifact_id).is_err()
            {
                continue;
            }
            if let Ok(path) = pinned_graph_path(dir, &record.artifact_id)
                && let Ok(saved) = open_graph(path, false)
                && current_manifest(&saved.manifest, binary_id, address, profile)
                && satisfies_budget(&saved.manifest, requested, exact_limits)
                && saved.contains_blocks(dir)
            {
                return Ok(Some(saved));
            }
        }
    }

    let mut best = None;
    let mut preferred_graph = None;
    let mut verified = true;
    let mut current_manifests = 0_usize;
    for entry in io_stats::timed(Op::ReadDir, || fs::read_dir(dir))? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("manifest-") || !(name.ends_with(".pack") || name.ends_with(".json")) {
            continue;
        }
        let path = entry.path();
        let Ok(artifact_id) = manifest_id(&path) else {
            verified = false;
            continue;
        };
        let Ok(canonical) = pinned_graph_path(dir, &artifact_id) else {
            verified = false;
            continue;
        };
        // A packed file supersedes a loose copy of the same ID.
        if canonical != path {
            continue;
        }
        let Ok(saved) = open_graph(path, false) else {
            verified = false;
            continue;
        };
        let manifest = &saved.manifest;
        if !current_manifest(manifest, binary_id, address, profile) {
            continue;
        }
        if !saved.contains_blocks(dir) {
            verified = false;
            continue;
        }
        current_manifests += 1;
        let rank = quality(manifest);
        if graph_stage(manifest) && preferred_graph.as_ref().is_none_or(|(old, _)| rank > *old) {
            preferred_graph = Some((rank, artifact_id));
        }
        if satisfies_budget(manifest, requested, exact_limits)
            && best
                .as_ref()
                .is_none_or(|old: &StoredGraph| rank > quality(&old.manifest))
        {
            best = Some(saved);
        }
    }
    // With a single current manifest, an index still has to open and verify
    // that same manifest. Skip the durable hint writes for this common case.
    if current_manifests > 1
        && verified
        && let Some((lookup_dir, stamp)) = lookup_dir.zip(stamp)
        && lookup_stamp(dir, lookup_dir).is_ok_and(|end| end == stamp)
    {
        let publish = |name: &str, budget, artifact_id| {
            let record = LookupRecord {
                stamp: LookupStamp {
                    generation: stamp.generation.clone(),
                    modified: stamp.modified,
                },
                binary_id: binary_id.to_owned(),
                address,
                analyzer_version: version.to_owned(),
                loader_profile: LOADER_PROFILE.to_owned(),
                requested: budget,
                artifact_id,
            };
            let _ = write_lookup(lookup_dir, name, &record);
        };
        if let Some((_, artifact_id)) = preferred_graph {
            publish("preferred-graph", None, artifact_id);
        }
        if let Some(saved) = &best {
            publish(&slot, requested, saved.artifact_id.clone());
        }
    }
    Ok(best)
}

/// Return a persisted graph that satisfies the requested analysis budget.
/// A complete reachable traversal can satisfy a budget that contains its
/// actual result. Partial traversals require the same limits to avoid
/// returning a graph from a different truncation point.
pub fn cached_function(
    root: &Path,
    binary_id: &str,
    address: u64,
    limits: Limits,
) -> Result<Option<SavedFunction>> {
    cached_graph_with_profile(root, binary_id, address, limits, AnalysisProfile::Current)?
        .map(|saved| saved_from_manifest(&saved.manifest, &saved.artifact_id, &saved.path))
        .transpose()
}

pub(crate) fn cached_graph_with_profile(
    root: &Path,
    binary_id: &str,
    address: u64,
    limits: Limits,
    profile: AnalysisProfile,
) -> Result<Option<StoredGraph>> {
    let profile = resolved_profile(root, binary_id, profile);
    let dir = function_dir(root, binary_id, address)?;
    Ok(
        best_manifest_with_limits(&dir, binary_id, address, Some(limits), Some(profile), false)?
            .filter(|found| trust::admits(root, &found.artifact_id)),
    )
}

/// Look up a graph whose persisted provenance includes the exact requested
/// limits, even if a complete graph from a different budget also fits.
pub(crate) fn cached_graph_with_exact_limits(
    root: &Path,
    binary_id: &str,
    address: u64,
    limits: Limits,
    profile: AnalysisProfile,
) -> Result<Option<StoredGraph>> {
    let profile = resolved_profile(root, binary_id, profile);
    let dir = function_dir(root, binary_id, address)?;
    // Under the recompute policy a graph of a store this installation did
    // not produce is a miss unless this process computed it: the caller
    // analyses the input bytes again (see `trust`).
    Ok(
        best_manifest_with_limits(&dir, binary_id, address, Some(limits), Some(profile), true)?
            .filter(|found| trust::admits(root, &found.artifact_id)),
    )
}

fn saved_from_manifest(
    manifest: &Manifest,
    artifact_id: &str,
    path: &Path,
) -> Result<SavedFunction> {
    Ok(SavedFunction {
        binary_id: manifest.binary_id.clone(),
        address: manifest.entry,
        artifact_id: artifact_id.to_owned(),
        stage: manifest.stage.clone(),
        analyzer_version: manifest.analyzer_version.clone(),
        status: manifest.status.clone(),
        block_count: manifest.block_count,
        instruction_count: manifest.instruction_count,
        manifest_path: path.display().to_string(),
    })
}

struct StagedGraph(PathBuf);

impl Drop for StagedGraph {
    fn drop(&mut self) {
        let _ = io_stats::timed(Op::Remove, || fs::remove_file(&self.0));
    }
}

pub(crate) struct UnflushedFunction {
    // Close the file before the staging guard removes an abandoned pack.
    file: File,
    staged: StagedFunction,
}

impl UnflushedFunction {
    pub(crate) fn artifact_id(&self) -> &str {
        self.staged.artifact_id()
    }

    pub(crate) fn sync(self) -> Result<StagedFunction> {
        io_stats::timed(Op::FileSync, || self.file.sync_all())?;
        drop(self.file);
        Ok(self.staged)
    }

    /// Sync the graph pack while staging a companion on the calling thread.
    pub(crate) fn sync_with<T>(
        self,
        stage: impl FnOnce(&StagedFunction) -> T,
    ) -> Result<(StagedFunction, T)> {
        let file = &self.file;
        let companion = std::thread::scope(|scope| -> Result<T> {
            match io_stats::timed(Op::Spawn, || {
                std::thread::Builder::new()
                    .spawn_scoped(scope, || io_stats::timed(Op::FileSync, || file.sync_all()))
            }) {
                Ok(sync) => {
                    let companion = stage(&self.staged);
                    sync.join()
                        .map_err(|_| anyhow!("graph pack sync worker panicked"))??;
                    Ok(companion)
                }
                Err(_) => {
                    io_stats::timed(Op::FileSync, || file.sync_all())?;
                    Ok(stage(&self.staged))
                }
            }
        })?;
        drop(self.file);
        Ok((self.staged, companion))
    }
}

pub(crate) struct StagedFunction {
    directory: PathBuf,
    temporary: StagedGraph,
    manifest: Manifest,
    manifest_digest: String,
    block_digest: String,
}

impl StagedFunction {
    pub(crate) fn artifact_id(&self) -> &str {
        &self.manifest_digest
    }

    /// Load the exact private pack with the same verification and budgets as a pin.
    pub(crate) fn load(&self, max_instructions: usize, max_blocks: usize) -> Result<FunctionGraph> {
        open_graph_as(
            self.temporary.0.clone(),
            self.manifest_digest.clone(),
            true,
            false,
        )?
        .load(max_instructions, max_blocks)
        .map(|(graph, _)| graph)
    }

    pub(crate) fn publish(self) -> Result<SavedFunction> {
        self.publish_with(|| ()).map(|(saved, ())| saved)
    }

    /// Publish an already staged companion in this function directory before
    /// making the graph discoverable. One directory sync covers both names.
    /// The graph still commits when the companion returns an error.
    pub(crate) fn publish_with<T>(
        self,
        publish_companion: impl FnOnce() -> T,
    ) -> Result<(SavedFunction, T)> {
        let Self {
            directory,
            temporary,
            manifest,
            manifest_digest,
            block_digest,
        } = self;
        #[cfg(target_os = "macos")]
        let _directory_guard = mac_private_container(&directory)?;
        #[cfg(target_os = "macos")]
        let temporary_guard = mac_private_existing_file(&temporary.0)?;
        let manifest_path = graph_pack_path(&directory, &manifest_digest);
        let (lookup, _lock) = lock_lookup(&directory)?;
        let install = match fs::symlink_metadata(&manifest_path) {
            Ok(metadata) => {
                if !metadata.is_file() || is_redirect(&metadata) {
                    bail!("packed graph is not a regular file");
                }
                #[cfg(target_os = "macos")]
                let _existing_guard = mac_private_existing_file(&manifest_path)?;
                verify_existing_graph(manifest_path.clone(), &block_digest)?;
                false
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {
                invalidate_lookup_hints(&lookup)?;
                true
            }
            Err(error) => return Err(error.into()),
        };
        let companion = publish_companion();
        if install {
            io_stats::timed(Op::Rename, || fs::rename(&temporary.0, &manifest_path))?;
            #[cfg(target_os = "macos")]
            mac_same_file(&temporary_guard, &manifest_path)?;
        }
        drop(temporary);
        sync_directory(&directory)?;
        Ok((
            saved_from_manifest(&manifest, &manifest_digest, &manifest_path)?,
            companion,
        ))
    }
}

fn invalidate_lookup_hints(lookup: &Path) -> Result<()> {
    for entry in fs::read_dir(lookup)? {
        let entry = entry?;
        if entry.file_name() == "lock" || entry.file_name() == "generation" {
            continue;
        }
        // A clean directory has no selection to invalidate. Existing hints may
        // carry a generation of None, so check for hints under the lookup lock.
        let generation = format!("{:x}", Sha256::digest(unique_suffix()?.as_bytes()));
        replace_record_file(lookup, "generation", generation.as_bytes())?;
        sync_directory(lookup)?;
        return Ok(());
    }
    Ok(())
}

pub fn save_function(root: &Path, binary_id: &str, graph: &FunctionGraph) -> Result<SavedFunction> {
    stage_function(root, binary_id, graph, AnalysisProfile::Current)?.publish()
}

pub(crate) fn stage_function(
    root: &Path,
    binary_id: &str,
    graph: &FunctionGraph,
    profile: AnalysisProfile,
) -> Result<StagedFunction> {
    stage_function_unflushed(root, binary_id, graph, profile)?.sync()
}

pub(crate) fn stage_function_unflushed(
    root: &Path,
    binary_id: &str,
    graph: &FunctionGraph,
    profile: AnalysisProfile,
) -> Result<UnflushedFunction> {
    let profile = resolved_profile(root, binary_id, profile);
    validate_graph_metadata(graph)?;
    let dir = function_dir(root, binary_id, graph.entry)?;
    io_stats::timed(Op::Mkdir, || ensure_store_directory(root, &dir))?;
    #[cfg(target_os = "macos")]
    let _directory_guard = mac_private_container(&dir)?;
    let temporary_path = unique_temp_path(&dir, "graph")?;
    let file = io_stats::timed(Op::Create, || create_private_store_file(&temporary_path))?;
    let temporary = StagedGraph(temporary_path);
    #[cfg(target_os = "macos")]
    mac_private_created_file(&file)?;

    let mut writer = BufWriter::new(file);
    let encoded = encode_graph(&mut writer, binary_id, graph, profile)?;
    // This process computed the graph, so its ID authenticates the pack.
    trust::attest(&encoded.manifest_digest);
    semantic_pack::append_graph_manifest(
        &mut writer,
        encoded.payload_bytes,
        &encoded.encoded_manifest,
    )?;
    let file = writer.into_inner().map_err(|error| error.into_error())?;

    Ok(UnflushedFunction {
        file,
        staged: StagedFunction {
            directory: dir,
            temporary,
            manifest: encoded.manifest,
            manifest_digest: encoded.manifest_digest,
            block_digest: encoded.block_digest,
        },
    })
}

/// Encode a graph for a batch container instead of its own pack file. The
/// manifest and payload bytes, and so the artifact ID, are those of
/// [`stage_function_unflushed`]. Returns `None` for the staged pack when the
/// function directory already holds a verified pack with this ID.
#[cfg(test)]
pub(crate) fn stage_function_batch(
    root: &Path,
    binary_id: &str,
    graph: &FunctionGraph,
    profile: AnalysisProfile,
) -> Result<(String, Option<batch_pack::Staged>)> {
    stage_function_in_batch(root, binary_id, graph, profile, true)
}

pub(crate) fn stage_function_in_batch(
    root: &Path,
    binary_id: &str,
    graph: &FunctionGraph,
    profile: AnalysisProfile,
    check_published: bool,
) -> Result<(String, Option<batch_pack::Staged>)> {
    let profile = resolved_profile(root, binary_id, profile);
    validate_graph_metadata(graph)?;
    // Graphs of the function-bounds profile (sweeps v46 and later) are
    // stored in the compact encoding of `graph_codec`, from which a reader
    // rebuilds the pack without the input.
    let compact = profile.recovers_function_bounds();
    let mut encoder = batch_pack::EntryEncoder::new();
    let encoded = if compact {
        encode_graph(&mut std::io::sink(), binary_id, graph, profile)?
    } else {
        encode_graph(&mut encoder, binary_id, graph, profile)?
    };
    trust::attest(&encoded.manifest_digest);
    // A pack file with this ID is read before any container. Publish
    // nothing that a damaged file would shadow.
    if check_published {
        let dir = function_dir(root, binary_id, graph.entry)?;
        let existing = pinned_graph_path(&dir, &encoded.manifest_digest)?;
        if fs::symlink_metadata(&existing).is_ok() {
            verify_existing_graph(existing, &encoded.block_digest)?;
            return Ok((encoded.manifest_digest, None));
        }
    }
    if compact {
        if graph.exception_cleanup.is_some()
            && derived::within_limits(graph)
            && let Some(staged) = indexed_graph::stage(graph, &encoded)?
        {
            return Ok((encoded.manifest_digest, Some(staged)));
        }
        if let Some(staged) = derived::stage(graph, &encoded.manifest_digest)? {
            return Ok((encoded.manifest_digest, Some(staged)));
        }
        // A graph the encoding does not reproduce is stored as its pack.
        encode_graph(&mut encoder, binary_id, graph, profile)?;
    }
    let staged = encoder.finish(
        graph.entry,
        batch_pack::Kind::Graph,
        encoded.encoded_manifest,
    )?;
    Ok((encoded.manifest_digest, Some(staged)))
}

fn verify_existing_graph(path: PathBuf, block_digest: &str) -> Result<()> {
    let mut existing = open_graph(path, false)?;
    let (mut file, length) = existing.open_blocks()?;
    file.seek(SeekFrom::Start(0))?;
    let mut hasher = Sha256::new();
    let read = std::io::copy(&mut file.take(length), &mut hasher)?;
    if read != length || format!("{:x}", hasher.finalize()) != block_digest {
        bail!("existing packed graph payload failed SHA-256 verification");
    }
    Ok(())
}

fn validate_graph_metadata(graph: &FunctionGraph) -> Result<()> {
    if let Some(cleanup) = &graph.exception_cleanup
        && cleanup.evidence.ordinary_block_count != graph.blocks.len()
    {
        bail!("exception cleanup has an inconsistent block partition");
    }
    if graph.call_targets.len() > MAX_CALL_TARGETS {
        bail!("call target count exceeds current store limit {MAX_CALL_TARGETS}");
    }
    if graph.warnings.len() > MAX_WARNINGS
        || graph
            .warnings
            .iter()
            .any(|warning| warning.len() > MAX_WARNING_BYTES)
    {
        bail!("warnings exceed current store metadata limits");
    }
    Ok(())
}

struct EncodedGraph {
    manifest: Manifest,
    encoded_manifest: Vec<u8>,
    manifest_digest: String,
    block_digest: String,
    payload_bytes: u64,
}

/// Write the block payload to `writer` and build the manifest that indexes it.
fn encode_graph(
    writer: &mut impl Write,
    binary_id: &str,
    graph: &FunctionGraph,
    profile: AnalysisProfile,
) -> Result<EncodedGraph> {
    let new_status = serde_json::to_value(&graph.status)?;
    let mut block_index = Vec::with_capacity(graph.block_count());
    let mut offset = 0_u64;
    let mut hasher = Sha256::new();
    let mut encoded = Vec::new();
    for block in graph.all_blocks() {
        encoded.clear();
        serde_json::to_writer(&mut encoded, block)?;
        let length = u64::try_from(encoded.len()).context("block size exceeds u64")?;
        let next_offset = offset
            .checked_add(length)
            .and_then(|end| end.checked_add(1))
            .context("block file offset overflow")?;
        if next_offset > semantic_pack::MAX_PACK_BYTES {
            bail!("packed graph payload exceeds the pack size limit");
        }
        writer.write_all(&encoded)?;
        writer.write_all(b"\n")?;
        hasher.update(&encoded);
        hasher.update(b"\n");
        block_index.push(BlockLocation {
            start: block.start,
            offset,
            length,
            sha256: format!("{:x}", Sha256::digest(&encoded)),
        });
        offset = next_offset;
    }
    let block_digest = format!("{:x}", hasher.finalize());
    let block_file = format!("blocks-{block_digest}.jsonl");
    let manifest = Manifest {
        store_version: STORE_VERSION,
        binary_id: binary_id.to_owned(),
        analyzer_version: analyzer_version(
            profile,
            &graph.format,
            &graph.architecture,
            graph.arm_mode,
        )
        .to_owned(),
        loader_profile: executable_loader_profile(&graph.format).to_owned(),
        limits: graph.limits,
        schema_version: graph.schema_version,
        stage: graph.stage.clone(),
        format: graph.format.clone(),
        architecture: graph.architecture.clone(),
        arm_mode: graph.arm_mode,
        entry: graph.entry,
        status: new_status,
        boundary_confidence: serde_json::to_value(&graph.boundary_confidence)?,
        instruction_count: graph.instruction_count,
        block_count: graph.block_count(),
        call_targets: graph.call_targets.clone(),
        call_targets_truncated: false,
        warnings: graph.warnings.clone(),
        warnings_truncated: false,
        block_file,
        block_index,
        exception_cleanup: graph
            .exception_cleanup
            .as_ref()
            .map(|cleanup| cleanup.evidence.clone()),
    };
    let encoded_manifest = serde_json::to_vec(&manifest)?;
    if encoded_manifest.len() as u64 > MAX_MANIFEST_BYTES {
        bail!("manifest exceeds {MAX_MANIFEST_BYTES} bytes");
    }
    let manifest_digest = format!("{:x}", Sha256::digest(&encoded_manifest));
    Ok(EncodedGraph {
        manifest,
        encoded_manifest,
        manifest_digest,
        block_digest,
        payload_bytes: offset,
    })
}

pub(crate) fn pinned_graph_semantic_profile(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
    complete_base: bool,
) -> Result<&'static crate::decompile::profile::SemanticProfile> {
    let directory = function_dir(root, binary_id, address)?;
    let saved = requested_graph(&directory, binary_id, address, Some(artifact_id), true)?;
    let (graph, _) = saved.load(1 << 20, 1 << 16)?;
    // A Mach-O graph gets the Objective-C message twin of the selection, as
    // `current()` selects it (`profile::with_objc_messages_for_graph`).
    pinned_selection(root, binary_id, address, artifact_id, complete_base, &graph)
        .map(|selected| crate::decompile::profile::with_objc_messages_for_graph(selected, &graph))
}

fn pinned_selection(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
    complete_base: bool,
    graph: &crate::analysis::FunctionGraph,
) -> Result<&'static crate::decompile::profile::SemanticProfile> {
    use crate::decompile::profile;
    // The current dispatcher selects row 83 for this graph (the System V
    // AMD64 and AAPCS64 floating-point presentation, or an AArch64 row it
    // supersedes): its full twin is the answer. The caller's layers are
    // already set, so its replay of them is a no-op. A Mach-O graph with an
    // ARC or stack-check callee candidate is selected with the image's
    // callees, as a fresh decompile selects it: without them a call-bearing
    // Mach-O AArch64 graph reaches row 83 and would lose its ARC or
    // stack-check row.
    let current = if profile::has_macho_callee_candidates(graph) {
        let callees = crate::decompile::callees::for_binary(root, binary_id, None);
        profile::for_graph_with_callees(profile::current(), graph, callees.as_ref())
    } else {
        profile::for_graph(profile::current(), graph)
    };
    if profile::base_profile_id(current.id) == profile::SYSTEM_FLOAT_VALUES_PROFILE {
        return Ok(current);
    }
    let precise_noreturn = profile::graph_has_terminal_call(&graph);
    let precise = |base| {
        if precise_noreturn {
            profile::with_precise_noreturn(base)
        } else {
            base
        }
    };
    let with_call_site_evidence = |base| precise(profile::with_call_site_evidence(base));
    let macho_arm64 = graph.format == "macho" && graph.architecture == "aarch64";
    let arm = crate::aarch64::is_aarch64(&graph.architecture);
    if arm
        && profile::with_aarch64_signed_add_for_graph(profile::native(), &graph)
            .has_aarch64_signed_add()
    {
        let requested = profile::with_aarch64_signed_add(profile::aarch64_system_dispatch());
        let selected = if profile::has_macho_callee_candidates(&graph) {
            let callees = crate::decompile::callees::for_binary(root, binary_id, None);
            profile::for_graph_with_callees(requested, &graph, callees.as_ref())
        } else {
            profile::for_graph(requested, &graph)
        };
        return Ok(with_call_site_evidence(selected));
    }
    // The verified indirect stack-check call has a partial base lift.
    // A complete base without direct ARC candidates can still return here.
    // A PE x64 graph that selects row 72 is not answered by a complete
    // base artifact: the row may report a floating-point result that the
    // base text does not show.
    // Nor is a graph with a continuation that only an exception reaches:
    // row 73 renders it. Nor is a graph with a call: row 75 may show a
    // carried return register (a guard dispatch target) that the base text
    // leaves out, and row 82 names the resource a resource loader's call
    // loads. (Row 74 is selected only where row 72 would be.)
    let row_72 = profile::with_x86_float_values(profile::native(), &graph) != profile::native()
        || crate::decompile::pe_catch::has_continuations(&graph)
        || profile::graph_has_pe_x64_call(&graph)
        || crate::decompile::resource_calls::graph_calls_resource_loader(&graph);
    if complete_base && !row_72 && (!macho_arm64 || graph.call_targets.is_empty()) {
        return Ok(with_call_site_evidence(profile::native()));
    }
    match graph.architecture.as_str() {
        "cell_ppu" => return Ok(with_call_site_evidence(profile::ppu_condition())),
        "cell_spu" => return Ok(with_call_site_evidence(profile::spu_local_store())),
        crate::mips::R5900_ARCHITECTURE => {
            return Ok(with_call_site_evidence(profile::r5900_quadword_memory()));
        }
        _ => {}
    }
    if arm
        || graph.architecture == "mipsel"
        || (graph.architecture == "x86_64" && graph.format == "pe")
    {
        // A graph with an A64 system instruction gets today's system twin
        // (IR schema 47); no earlier profile's answer is the current one.
        if crate::ir::graph_has_aarch64_system(
            &graph,
            profile::for_graph(profile::x86_vex_extract(), &graph).ir_schema,
        ) {
            let requested = profile::aarch64_system_dispatch();
            let selected = if profile::has_macho_callee_candidates(&graph) {
                let callees = crate::decompile::callees::for_binary(root, binary_id, None);
                profile::for_graph_with_callees(requested, &graph, callees.as_ref())
            } else {
                profile::for_graph(requested, &graph)
            };
            return Ok(with_call_site_evidence(selected));
        }
        let requested = profile::x86_vex_extract();
        let base = profile::for_graph(requested, &graph);
        let arc_candidates = profile::has_macho_arc_call_candidates(&graph);
        let stack_candidates = profile::darwin_stack_check_variant(requested, base).is_some()
            && profile::has_darwin_stack_check_candidates(&graph);
        if arc_candidates || stack_candidates {
            let arc = arc_candidates.then(|| profile::arc_variant(base)).flatten();
            let is_cached = |candidate: &'static profile::SemanticProfile| {
                crate::decomp_store::cached_decompilation_for_profile(
                    root,
                    binary_id,
                    address,
                    artifact_id,
                    candidate,
                )
                .is_ok_and(|saved| saved.is_some())
            };
            let stack_profiles = |requested| {
                [arc, Some(base)]
                    .into_iter()
                    .flatten()
                    .filter_map(move |candidate| {
                        profile::darwin_stack_check_variant(requested, candidate)
                    })
            };
            if !stack_candidates
                && let Some(candidate) = arc
                    .map(with_call_site_evidence)
                    .filter(|candidate| is_cached(candidate))
            {
                return Ok(candidate);
            }
            if stack_candidates
                && let Some(candidate) = stack_profiles(requested)
                    .map(with_call_site_evidence)
                    .find(|candidate| is_cached(candidate))
            {
                return Ok(candidate);
            }
            let callees = crate::decompile::callees::for_binary(root, binary_id, None);
            let selected = profile::for_graph_with_callees(requested, &graph, callees.as_ref());
            if stack_candidates && !profile::has_darwin_stack_check(selected.id) {
                // Retain a previously saved v86 answer when its source is detached.
                if let Some(candidate) =
                    stack_profiles(profile::macho_darwin_stack_check_dispatch())
                        .find(|candidate| is_cached(candidate))
                {
                    return Ok(precise(candidate));
                }
                if let Some(candidate) = arc.filter(|candidate| is_cached(candidate)) {
                    return Ok(precise(candidate));
                }
            }
            if selected == base
                && let Some(candidate) = arc.filter(|candidate| is_cached(candidate))
            {
                // The previously saved ARC contract may need detached source.
                return Ok(precise(candidate));
            }
            return Ok(with_call_site_evidence(selected));
        }
        // A PE x64 graph with a packed conversion gets today's row 72 (IR
        // schema 48), one with an exception continuation row 73, one with a
        // floating-point value row 74, one with a call row 81 (row 75 before
        // sweep v122), and one that calls a resource loader row 82, as
        // `current()` selects them.
        return Ok(with_call_site_evidence(profile::with_pe_resource_calls(
            profile::with_x86_guard_dispatch(
                profile::with_x86_carried_load(
                    profile::with_x86_float_values(
                        profile::with_pe_catch_continuation(
                            profile::with_x86_packed_convert(base, &graph),
                            &graph,
                        ),
                        &graph,
                    ),
                    &graph,
                ),
                &graph,
            ),
            &graph,
        )));
    }
    let has_recovery = graph
        .exception_cleanup
        .as_ref()
        .is_some_and(|cleanup| cleanup.evidence.go_recovery.is_some());
    Ok(with_call_site_evidence(if has_recovery {
        profile::go_recovery()
    } else {
        profile::native()
    }))
}

fn requested_graph(
    dir: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: Option<&str>,
    cache_pinned_manifest: bool,
) -> Result<StoredGraph> {
    // A pin names exactly one graph, but under the recompute policy only a
    // pin this process computed is known to describe the input bytes.
    let admit = |artifact_id: &str| match function_dir_root(dir) {
        Some(root) => trust::require(root, artifact_id, "graph"),
        None => Ok(()),
    };
    let saved = if let Some(artifact_id) = artifact_id {
        admit(artifact_id)?;
        let path = pinned_graph_path(dir, artifact_id)?;
        // A graph's own file is read first. Sweep output has none and is
        // read from the batch container that holds it.
        let batch = match fs::symlink_metadata(&path) {
            Ok(_) => None,
            Err(error) if error.kind() == ErrorKind::NotFound => batch_directory(dir)
                .map(|directory| {
                    batch_pack::find(
                        &directory,
                        address,
                        batch_pack::Kind::Graph,
                        Some(artifact_id),
                    )
                })
                .transpose()?
                .filter(|found| !found.is_empty()),
            Err(error) => return Err(error.into()),
        };
        match batch {
            // Several containers may hold the pin, such as an entry an
            // earlier build could not finish and the one a later sweep
            // wrote. The first that reads is served; if none does, the
            // first error is reported.
            Some(found) => {
                let mut first_error = None;
                let mut opened = None;
                for located in found {
                    match open_batch_graph(located, cache_pinned_manifest) {
                        Ok(graph) => {
                            opened = Some(graph);
                            break;
                        }
                        Err(error) => {
                            first_error.get_or_insert(error);
                        }
                    }
                }
                match (opened, first_error) {
                    (Some(graph), _) => graph,
                    (None, Some(error)) => return Err(error),
                    (None, None) => bail!("no container holds graph {artifact_id}"),
                }
            }
            None => open_graph(path, cache_pinned_manifest)?,
        }
    } else {
        let found = best_manifest(dir, binary_id, address)?
            .with_context(|| format!("no stored function at 0x{address:x} for {binary_id}"))?;
        admit(&found.artifact_id)?;
        found
    };
    if saved.manifest.binary_id != binary_id || saved.manifest.entry != address {
        bail!("stored function identity does not match request");
    }
    Ok(saved)
}

enum GraphBlockReader {
    Bytes(BlockReader),
    Indexed(Box<indexed_graph::BlockSource>),
}

impl GraphBlockReader {
    fn read(&mut self, index: usize, location: &BlockLocation, record_end: u64) -> Result<Block> {
        match self {
            Self::Bytes(reader) => reader.read(location, record_end),
            Self::Indexed(source) => source.read_verified_block(index),
        }
    }
}

struct BlockReader {
    file: BufReader<PackSource>,
    position: Option<u64>,
    encoded: Vec<u8>,
    /// A packed payload is tiled by blocks that each end in one newline. The
    /// manifest check proves the tiling, and the per-block digests cover the
    /// blocks. The separators are the only payload bytes neither covers, so
    /// they are verified as they are passed.
    packed: bool,
}

impl BlockReader {
    fn new(file: PackSource, multiple_blocks: bool, packed: bool) -> Self {
        Self {
            file: if multiple_blocks {
                BufReader::new(file)
            } else {
                BufReader::with_capacity(0, file)
            },
            position: None,
            encoded: Vec::new(),
            packed,
        }
    }

    fn read(&mut self, location: &BlockLocation, record_end: u64) -> Result<Block> {
        let delta = self
            .position
            .and_then(|position| location.offset.checked_sub(position))
            .and_then(|delta| i64::try_from(delta).ok());
        match delta {
            Some(0) => {}
            // Packed blocks normally have a one-byte separator. Relative
            // seeks within the buffer retain unread bytes for the next block.
            Some(delta) => self.file.seek_relative(delta)?,
            None => {
                self.file.seek(SeekFrom::Start(location.offset))?;
            }
        }
        self.encoded.resize(
            usize::try_from(location.length).context("block too large for this host")?,
            0,
        );
        self.file.read_exact(&mut self.encoded)?;
        self.position = Some(record_end);
        if format!("{:x}", Sha256::digest(&self.encoded)) != location.sha256 {
            bail!("stored block failed SHA-256 verification");
        }
        if self.packed {
            let mut separator = [0_u8; 1];
            self.file.read_exact(&mut separator)?;
            self.position = record_end.checked_add(1);
            if separator != *b"\n" {
                bail!("packed graph block separator failed verification");
            }
        }
        let block: Block = serde_json::from_slice(&self.encoded)?;
        if block.start != location.start {
            bail!("stored block index address mismatch");
        }
        Ok(block)
    }
}

pub fn read_function_page(
    root: &Path,
    binary_id: &str,
    address: u64,
    offset: usize,
    limit: usize,
) -> Result<FunctionPage> {
    read_function_page_artifact(root, binary_id, address, offset, limit, None)
}

/// Read a page from one immutable manifest generation. Pass the returned
/// `artifact_id` for every page after the first so a new analysis cannot mix
/// blocks from different generations during pagination.
pub fn read_function_page_artifact(
    root: &Path,
    binary_id: &str,
    address: u64,
    offset: usize,
    limit: usize,
    artifact_id: Option<&str>,
) -> Result<FunctionPage> {
    if limit == 0 || limit > MAX_PAGE_BLOCKS {
        bail!("limit must be between 1 and {MAX_PAGE_BLOCKS} blocks");
    }
    if offset > 0 && artifact_id.is_none() {
        bail!("artifact_id is required for continuation pages");
    }
    let dir = function_dir(root, binary_id, address)?;
    let mut saved = requested_graph(&dir, binary_id, address, artifact_id, true)?;
    let requested_end = offset.saturating_add(limit).min(saved.manifest.block_count);
    let (mut reader, file_len) =
        saved.open_block_reader(requested_end.saturating_sub(offset) > 1)?;
    let StoredGraph {
        manifest,
        artifact_id,
        ..
    } = saved;
    let mut blocks = Vec::with_capacity(requested_end.saturating_sub(offset));
    let mut page_bytes = 0_usize;
    for (relative_index, location) in manifest
        .block_index
        .get(offset..requested_end)
        .unwrap_or(&[])
        .iter()
        .enumerate()
    {
        let record_end = location
            .offset
            .checked_add(location.length)
            .context("stored block offset overflow")?;
        if record_end > file_len {
            bail!("stored block exceeds block file");
        }
        let size = usize::try_from(location.length).context("block too large for this host")?;
        if size > MAX_PAGE_BYTES {
            bail!("stored block exceeds {MAX_PAGE_BYTES} byte page limit");
        }
        if page_bytes + size > MAX_PAGE_BYTES {
            break;
        }
        page_bytes += size;
        blocks.push(reader.read(offset + relative_index, location, record_end)?);
    }
    let end = offset
        .saturating_add(blocks.len())
        .min(manifest.block_count);
    Ok(FunctionPage {
        binary_id: manifest.binary_id.clone(),
        address: manifest.entry,
        artifact_id,
        schema_version: manifest.schema_version,
        analyzer_version: manifest.analyzer_version.clone(),
        loader_profile: manifest.loader_profile.clone(),
        limits: manifest.limits,
        stage: manifest.stage.clone(),
        status: manifest.status.clone(),
        boundary_confidence: manifest.boundary_confidence.clone(),
        format: manifest.format.clone(),
        architecture: manifest.architecture.clone(),
        arm_mode: manifest.arm_mode,
        instruction_count: manifest.instruction_count,
        block_count: manifest.block_count,
        call_targets: manifest.call_targets.clone(),
        call_targets_truncated: manifest.call_targets_truncated,
        warnings: manifest.warnings.clone(),
        warnings_truncated: manifest.warnings_truncated,
        offset,
        blocks,
        exception_cleanup: manifest.exception_cleanup.clone(),
        next_offset: (end < manifest.block_count).then_some(end),
    })
}

/// Load a pinned graph for deeper semantic analysis. Explicit caller caps keep
/// whole-function work from materializing an unbounded artifact in memory.
pub fn load_function_graph(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: Option<&str>,
    max_instructions: usize,
    max_blocks: usize,
) -> Result<(FunctionGraph, String)> {
    if max_instructions == 0 || max_blocks == 0 {
        bail!("graph load limits must be positive");
    }
    let dir = function_dir(root, binary_id, address)?;
    let saved = requested_graph(&dir, binary_id, address, artifact_id, false)?;
    saved.load(max_instructions, max_blocks)
}

impl StoredGraph {
    pub(crate) fn load(
        mut self,
        max_instructions: usize,
        max_blocks: usize,
    ) -> Result<(FunctionGraph, String)> {
        if max_instructions == 0 || max_blocks == 0 {
            bail!("graph load limits must be positive");
        }
        let manifest = &self.manifest;
        if manifest.instruction_count > max_instructions || manifest.block_count > max_blocks {
            bail!(
                "stored graph exceeds load limits: {} instructions, {} blocks",
                manifest.instruction_count,
                manifest.block_count
            );
        }
        let encoded_bytes = manifest
            .block_index
            .iter()
            .try_fold(0_u64, |total, block| {
                total
                    .checked_add(block.length)
                    .context("stored graph size overflow")
            })?;
        if encoded_bytes > MAX_GRAPH_LOAD_BYTES {
            bail!("stored graph exceeds {MAX_GRAPH_LOAD_BYTES} byte load limit");
        }
        let multiple_blocks = manifest.block_count > 1;
        let (mut reader, file_len) = self.open_block_reader(multiple_blocks)?;
        let StoredGraph {
            manifest,
            artifact_id,
            ..
        } = self;
        let mut blocks = Vec::with_capacity(manifest.block_count);
        let mut instruction_count = 0_usize;
        for (index, location) in manifest.block_index.iter().enumerate() {
            let end = location
                .offset
                .checked_add(location.length)
                .context("stored block offset overflow")?;
            if end > file_len || location.length > MAX_PAGE_BYTES as u64 {
                bail!("stored block exceeds file or per-block size limit");
            }
            let block = reader.read(index, location, end)?;
            instruction_count = instruction_count
                .checked_add(block.instructions.len())
                .context("stored instruction count overflow")?;
            if instruction_count > max_instructions {
                bail!("stored graph exceeds instruction load limit");
            }
            blocks.push(block);
        }
        if instruction_count != manifest.instruction_count {
            bail!("stored graph instruction count does not match manifest");
        }
        let exception_cleanup = if let Some(evidence) = &manifest.exception_cleanup {
            let cleanup_blocks = blocks.split_off(evidence.ordinary_block_count);
            Some(Box::new(crate::analysis::ExceptionCleanup {
                evidence: evidence.clone(),
                blocks: cleanup_blocks,
            }))
        } else {
            None
        };
        let graph = FunctionGraph {
            schema_version: manifest.schema_version,
            exception_cleanup,
            stage: manifest.stage.clone(),
            format: manifest.format.clone(),
            architecture: manifest.architecture.clone(),
            arm_mode: manifest.arm_mode,
            entry: manifest.entry,
            limits: manifest.limits,
            status: serde_json::from_value::<AnalysisStatus>(manifest.status.clone())?,
            boundary_confidence: serde_json::from_value::<BoundaryConfidence>(
                manifest.boundary_confidence.clone(),
            )?,
            instruction_count: manifest.instruction_count,
            blocks,
            call_targets: manifest.call_targets.clone(),
            warnings: manifest.warnings.clone(),
        };
        Ok((graph, artifact_id))
    }
}

/// Return a pinned graph as the bytes of its own pack file: the block
/// payload, the manifest, and the footer. The result is the same for a graph
/// stored in a pack file and for one stored in a batch container, so it can
/// compare stores that use different layouts.
pub fn export_function_pack(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
    max_bytes: u64,
) -> Result<Vec<u8>> {
    let dir = function_dir(root, binary_id, address)?;
    let mut saved = requested_graph(&dir, binary_id, address, Some(artifact_id), false)?;
    if saved.packed.is_none() {
        bail!("stored graph predates packed graphs");
    }
    let encoded = serde_json::to_vec(&*saved.manifest)?;
    if format!("{:x}", Sha256::digest(&encoded)) != artifact_id {
        bail!("manifest failed SHA-256 verification");
    }
    let (mut source, length) = saved.open_blocks()?;
    if length.saturating_add(encoded.len() as u64) > max_bytes {
        bail!("stored graph pack exceeds {max_bytes} bytes");
    }
    let mut pack = Vec::new();
    source.seek(SeekFrom::Start(0))?;
    let read = (&mut source).take(length).read_to_end(&mut pack)?;
    if read as u64 != length {
        bail!("stored graph payload is truncated");
    }
    semantic_pack::append_graph_manifest(&mut pack, length, &encoded)?;
    Ok(pack)
}

pub use crate::batch_pack::{PruneReport, prune_staging};

/// One graph or decompilation pack held by a store.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct StoredPack {
    pub address: u64,
    /// True for a function graph, false for a decompilation.
    pub graph: bool,
    pub artifact_id: String,
    /// True when a batch container holds the pack, false for a pack file.
    pub container: bool,
}

/// List the graph and decompilation packs of one binary in both layouts:
/// the pack files in function directories and the entries of batch
/// containers. Read a listed pack with [`export_function_pack`] or
/// `decomp_store::export_decompilation_pack`. The listing fails beyond `max`
/// packs instead of returning a partial inventory.
pub fn stored_packs(root: &Path, binary_id: &str, max: usize) -> Result<Vec<StoredPack>> {
    validate_binary_id(binary_id)?;
    let object = root.join("objects").join(&binary_id[..2]).join(binary_id);
    let mut packs = Vec::new();
    let functions_path = object.join("functions");
    let functions = match fs::read_dir(&functions_path) {
        Ok(entries) => {
            #[cfg(windows)]
            trust::admit_local_cached_directory(root, &functions_path)?;
            Some(entries)
        }
        Err(error) if error.kind() == ErrorKind::NotFound => None,
        Err(error) => return Err(error.into()),
    };
    for entry in functions.into_iter().flatten() {
        let entry = entry?;
        let name = entry.file_name();
        let Some(address) = name
            .to_str()
            .filter(|name| name.len() == 16)
            .and_then(|name| u64::from_str_radix(name, 16).ok())
        else {
            continue;
        };
        if !entry.file_type()?.is_dir() {
            continue;
        }
        #[cfg(windows)]
        trust::admit_local_cached_directory(root, &entry.path())?;
        for file in fs::read_dir(entry.path())? {
            let file = file?;
            let name = file.file_name();
            let Some(stem) = name.to_str().and_then(|name| name.strip_suffix(".pack")) else {
                continue;
            };
            let (graph, id) = match (
                stem.strip_prefix("manifest-"),
                stem.strip_prefix("decompilation-"),
            ) {
                (Some(id), _) => (true, id),
                (_, Some(id)) => (false, id),
                _ => continue,
            };
            if validate_binary_id(id).is_ok() {
                #[cfg(windows)]
                {
                    let opened = File::open(file.path())?;
                    trust::admit_local_cached_file(root, &file.path(), &opened)?;
                }
                packs.push(StoredPack {
                    address,
                    graph,
                    artifact_id: id.to_owned(),
                    container: false,
                });
            }
            if packs.len() > max {
                bail!("the store holds more than {max} packs for {binary_id}");
            }
        }
    }
    for (address, kind, artifact_id) in batch_pack::entries(&batch_pack::directory_in(&object))? {
        packs.push(StoredPack {
            address,
            graph: kind == batch_pack::Kind::Graph,
            artifact_id,
            container: true,
        });
        if packs.len() > max {
            bail!("the store holds more than {max} packs for {binary_id}");
        }
    }
    packs.sort();
    Ok(packs)
}

/// Count the function addresses of one binary that have a saved graph, in
/// function directories and in batch containers. The count stops at `max`;
/// the flag is set when it stopped there or when a container was unreadable,
/// so the count is then a lower bound.
pub fn saved_function_count(root: &Path, binary_id: &str, max: usize) -> Result<(usize, bool)> {
    validate_binary_id(binary_id)?;
    let object = root.join("objects").join(&binary_id[..2]).join(binary_id);
    let mut addresses = std::collections::BTreeSet::new();
    let mut truncated = false;
    let functions_path = object.join("functions");
    match fs::read_dir(&functions_path) {
        Ok(entries) => {
            #[cfg(windows)]
            trust::admit_local_cached_directory(root, &functions_path)?;
            for entry in entries {
                let entry = entry?;
                if !entry.file_type()?.is_dir() {
                    continue;
                }
                #[cfg(windows)]
                trust::admit_local_cached_directory(root, &entry.path())?;
                if addresses.len() > max {
                    break;
                }
                if let Some(address) = entry
                    .file_name()
                    .to_str()
                    .filter(|name| name.len() == 16)
                    .and_then(|name| u64::from_str_radix(name, 16).ok())
                {
                    addresses.insert(address);
                }
            }
        }
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    if addresses.len() <= max {
        truncated |=
            !batch_pack::graph_addresses(&batch_pack::directory_in(&object), max, &mut addresses)?;
    }
    truncated |= addresses.len() > max;
    Ok((addresses.len().min(max), truncated))
}

/// Graphs a sweep of profile v46 or later publishes are stored in the
/// compact encoding of [`crate::graph_codec`]. A batch container keeps the
/// graph's artifact ID, a header with the stream lengths, and the streams.
/// A reader decodes the graph, writes its JSON manifest and blocks again,
/// and serves them only if the manifest has the pinned artifact ID. Neither
/// the input binary nor its snapshot is read, and the bytes served are those
/// the graph's own pack file would hold. A mismatch means the container was
/// damaged (or that the external decoder of the encoding's instruction
/// model now spells an instruction differently, which a test of that model
/// guards); it is reported, never served.
/// A stored graph an earlier Zword release made, which this build does not
/// read.
///
/// A graph's artifact ID is the digest of its manifest, which names the
/// analyzer with the package version, so a graph of another release does
/// not reproduce its pin under this build's analyzer names. Where it does
/// under an earlier release's name, the graph is intact and the answer is
/// this explicit state rather than a damaged container; the stored graph is
/// left as it is, and analyzing the function again makes one of this build.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactFromOtherVersion {
    /// The release whose analyzer name reproduces the pin.
    pub made_by: String,
    pub artifact_id: String,
    pub address: u64,
}

impl std::fmt::Display for ArtifactFromOtherVersion {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "the graph {} at 0x{:x} was made by an older Zword version ({}) than this one \
             ({}), which does not read it; analyze the function again (`decompile`, \
             `analyze` or a new sweep) for a graph of this version. The stored graph is left \
             as it is",
            self.artifact_id,
            self.address,
            self.made_by,
            identity_version!()
        )
    }
}

impl std::error::Error for ArtifactFromOtherVersion {}

/// The artifact of an earlier release an error reports, if it reports one.
pub fn other_version_artifact(error: &anyhow::Error) -> Option<&ArtifactFromOtherVersion> {
    error
        .chain()
        .find_map(|cause| cause.downcast_ref::<ArtifactFromOtherVersion>())
}

/// The major, minor and patch numbers of a package version.
pub(crate) fn release_number(version: &str) -> Option<(u64, u64, u64)> {
    let core = version.split('-').next()?;
    let mut parts = core.split('.').map(|part| part.parse::<u64>().ok());
    let number = (parts.next()??, parts.next()??, parts.next()??);
    parts.next().is_none().then_some(number)
}

/// Every release number below this build's, with at most 64 minor and 64
/// patch releases under each major and minor one, newest first.
fn earlier_releases() -> Vec<String> {
    let Some((major, minor, patch)) = release_number(identity_version!()) else {
        return Vec::new();
    };
    let mut releases = Vec::new();
    for earlier_major in (0..=major).rev() {
        let minors = if earlier_major == major { minor } else { 63 };
        for earlier_minor in (0..=minors).rev() {
            let patches = if (earlier_major, earlier_minor) == (major, minor) {
                patch
            } else {
                64
            };
            for earlier_patch in (0..patches).rev() {
                releases.push(format!("{earlier_major}.{earlier_minor}.{earlier_patch}"));
            }
        }
    }
    releases
}

/// The earlier release under whose name for one of the `tried` analyzers
/// `manifest` has the digest `artifact_id`.
fn earlier_release_of(
    manifest: &mut Manifest,
    tried: &[String],
    artifact_id: &str,
) -> Result<Option<String>> {
    let ours = concat!(identity_version!(), "+");
    for release in earlier_releases() {
        for analyzer in tried {
            let Some(suffix) = analyzer.strip_prefix(ours) else {
                continue;
            };
            manifest.analyzer_version = format!("{release}+{suffix}");
            if format!("{:x}", Sha256::digest(serde_json::to_vec(manifest)?)) == artifact_id {
                return Ok(Some(release));
            }
        }
    }
    Ok(None)
}

mod derived {
    use std::collections::VecDeque;
    use std::sync::Mutex;

    use anyhow::ensure;

    use super::*;
    use crate::graph_codec;

    /// The header byte of the analysis recipes an unreleased build wrote in
    /// place of a graph's encoding.
    const RECIPE_VERSION: u8 = 1;
    /// Rebuilt graphs kept for paged reads of the same artifacts.
    const MAX_CACHED_GRAPHS: usize = 4;
    const MAX_CACHED_GRAPH_BYTES: usize = 16 * 1024 * 1024;

    /// The container a graph was rebuilt from, its artifact ID, and the graph.
    type CachedGraph = (PathBuf, String, Arc<Manifest>, Arc<Vec<u8>>);
    static GRAPHS: Mutex<VecDeque<CachedGraph>> = Mutex::new(VecDeque::new());

    pub(super) fn digest(artifact_id: &str) -> Result<[u8; 32]> {
        validate_binary_id(artifact_id)?;
        let mut digest = [0; 32];
        for (index, byte) in digest.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&artifact_id[index * 2..index * 2 + 2], 16)?;
        }
        Ok(digest)
    }

    /// Whether a decoded graph keeps the bounds every analysis keeps: limits
    /// a sweep may analyze with, and no more blocks or instructions than
    /// they allow. A reader checks this before it writes any JSON, so the
    /// work a damaged or hostile entry can cause is bounded by the limits.
    pub(super) fn within_limits(graph: &FunctionGraph) -> bool {
        let Limits {
            max_instructions,
            max_blocks,
        } = graph.limits;
        (1..=1 << 20).contains(&max_instructions)
            && (1..=1 << 16).contains(&max_blocks)
            && graph.block_count() <= max_blocks
            && graph
                .all_blocks()
                .map(|block| block.instructions.len())
                .sum::<usize>()
                <= max_instructions
    }

    /// The container entry of a graph in the compact encoding, or `None`
    /// when decoding it would not reproduce `artifact_id`: the writer checks
    /// what a reader will rebuild before it relies on the encoding.
    pub(super) fn stage(
        graph: &FunctionGraph,
        artifact_id: &str,
    ) -> Result<Option<batch_pack::Staged>> {
        if !within_limits(graph) {
            return Ok(None);
        }
        let encoded = graph_codec::encode(graph)?;
        let header = encoded.header();
        if graph_codec::parse_header(&header, MAX_GRAPH_LOAD_BYTES).is_err() {
            return Ok(None);
        }
        // The encoder compared every text the model spells; the rest of
        // the encoding is checked by decoding it. Equal values write equal
        // JSON, so the reader rebuilds the pin.
        let rebuilt = graph_codec::decode_unspelled_versioned(
            encoded.version(),
            &encoded.structure,
            &encoded.bytes,
            &encoded.text,
            &encoded.extra,
        );
        if !rebuilt.is_ok_and(|decoded| graph_codec::same_graph(&decoded, graph, false)) {
            return Ok(None);
        }
        let mut encoder = batch_pack::EntryEncoder::new();
        for (column, stream) in [
            (batch_pack::COLUMN_GRAPH_STRUCTURE, encoded.structure),
            (batch_pack::COLUMN_BYTES, encoded.bytes),
            (batch_pack::COLUMN_GRAPH_TEXT, encoded.text),
            (batch_pack::COLUMN_EXTRA, encoded.extra),
        ] {
            encoder.write_owned_column(column, stream)?;
        }
        Ok(Some(encoder.finish_derived(
            graph.entry,
            batch_pack::Kind::Graph,
            digest(artifact_id)?,
            &header,
        )))
    }

    /// Decode the graph a container entry holds and write its pack again.
    fn rebuild(
        located: &batch_pack::Located,
        binary_id: &str,
        artifact_id: &str,
        header: &[u8],
        mut payload: batch_pack::PayloadReader,
    ) -> Result<(Manifest, Vec<u8>)> {
        let address = located.address();
        ensure!(
            header.first() != Some(&RECIPE_VERSION),
            "the graph at 0x{address:x} was stored as an analysis recipe by an unreleased \
             build and cannot be read without its input; analyze the function again"
        );
        let stored = located.payload_bytes();
        ensure!(
            stored <= MAX_GRAPH_LOAD_BYTES,
            "the graph at 0x{address:x} exceeds the {MAX_GRAPH_LOAD_BYTES} byte load limit"
        );
        let lengths = graph_codec::parse_header(header, stored)?;
        ensure!(
            lengths.iter().sum::<u64>() == stored,
            "the graph encoding header does not match its container entry"
        );
        let mut streams = Vec::with_capacity(4);
        for length in lengths {
            let mut stream = Vec::new();
            stream
                .try_reserve_exact(length as usize)
                .context("allocating a graph encoding stream")?;
            let read = (&mut payload).take(length).read_to_end(&mut stream)?;
            ensure!(read as u64 == length, "the graph encoding is truncated");
            streams.push(stream);
        }
        // parse_header has already checked that the version byte is present.
        let graph = graph_codec::decode_versioned(
            header[0],
            &streams[0],
            &streams[1],
            &streams[2],
            &streams[3],
        )
        .with_context(|| format!("decoding the graph stored at 0x{address:x}"))?;
        ensure!(
            graph.entry == address,
            "the graph stored at 0x{address:x} describes another function"
        );
        validate_graph_metadata(&graph)?;
        ensure!(
            within_limits(&graph),
            "the graph stored at 0x{address:x} exceeds its analysis limits"
        );
        let mut pack = Vec::new();
        let mut encoded = encode_graph(&mut pack, binary_id, &graph, AnalysisProfile::Current)?;
        // Compact graphs store the block payload independently of the analyzer
        // name. Only an exact manifest digest can select an alternate profile.
        if encoded.manifest_digest != artifact_id {
            let alternatives: &[AnalysisProfile] = match encoded.manifest.analyzer_version.as_str()
            {
                FUNCTION_BOUNDS_ANALYZER
                    if graph.format == "macho" && graph.architecture == "x86_64" =>
                {
                    &[AnalysisProfile::MachoEarlyStackFailure]
                }
                EXTENDED_DISPATCH_ANALYZER
                | MACHO_CLEANUP_ANALYZER
                | GO_PANIC_RECOVERY_ANALYZER
                | MACHO_TYPED_LSDA_ANALYZER
                | MACHO_ACTION_PAD_ANALYZER
                | MACHO_CALLEE_WRITES_ANALYZER
                | XBE_KERNEL_IMPORT_ANALYZER
                | MIPS_O32_ANALYZER
                | PE_EXCEPTION_ANALYZER
                | VERIFIED_PE_HANDLER_ANALYZER
                | PE_FH4_ANALYZER
                | PE_HANDLER_KIND_ANALYZER
                | PE_FH4_RETHROW_ANALYZER
                | PE_UNWIND_IN_CODE_ANALYZER
                // `Current` names an ELF x86-64 or AArch64 graph with the
                // PLT export analyzer; a graph of sweeps v130 and v131 keeps
                // the closure analyzer's name (`PreElfPltExports`), and one
                // of an earlier sweep the name `PreXbeKernelImports` and the
                // profiles before it give.
                // `Current` names an ELF x86-64 graph with the
                // unoptimized-dispatch analyzer; a graph of sweep v132 keeps
                // the PLT export analyzer's name (`PreUnoptimizedDispatch`).
                | ELF_X64_UNOPTIMIZED_DISPATCH_ANALYZER
                | ELF_NORETURN_CLOSURE_ANALYZER
                | ELF_PLT_EXPORTS_ANALYZER
                | PE_SWITCH_BOUNDS_ANALYZER
                | PE_REMAPPED_SWITCH_ANALYZER
                | PE_DISPATCH_REENTRY_ANALYZER
                // `Current` names an ARM32 ELF graph with its own analyzer;
                // a v70 graph of it keeps the function-bounds name.
                | ARM32_ELF_CORE_ANALYZER
                // `Current` names a PE i386 graph with the i386 ABI analyzer;
                // a v70 graph of it keeps the function-bounds name.
                | PE_I386_ABI_ANALYZER => &[
                    AnalysisProfile::PreUnoptimizedDispatch,
                    AnalysisProfile::PreElfPltExports,
                    AnalysisProfile::PeAnySizeDirectory,
                    AnalysisProfile::PrePeUnwindInCode,
                    AnalysisProfile::I386Abi,
                    AnalysisProfile::PreAarch64CalleeWrites,
                    AnalysisProfile::PrePeFh4Rethrows,
                    AnalysisProfile::PreXbeKernelImports,
                    AnalysisProfile::PreMachoTypedLsda,
                    AnalysisProfile::PreGoPanicRecovery,
                    AnalysisProfile::PrePeFh4,
                    AnalysisProfile::PrePeSwitchBounds,
                    AnalysisProfile::PrePeRemappedSwitches,
                    AnalysisProfile::PrePeDispatchReentry,
                    AnalysisProfile::PreVerifiedPeHandlers,
                    AnalysisProfile::PrePeExceptionScopes,
                    AnalysisProfile::PreMipsO32,
                    AnalysisProfile::PreMachoCleanup,
                    AnalysisProfile::PreExtendedDispatch,
                    AnalysisProfile::PreBoundedDispatch,
                ],
                _ => &[],
            };
            let mut tried = vec![encoded.manifest.analyzer_version.clone()];
            for &profile in alternatives {
                let version =
                    analyzer_version(profile, &graph.format, &graph.architecture, graph.arm_mode);
                if encoded.manifest.analyzer_version == version {
                    continue;
                }
                tried.push(version.to_owned());
                encoded.manifest.analyzer_version = version.to_owned();
                encoded.encoded_manifest = serde_json::to_vec(&encoded.manifest)?;
                encoded.manifest_digest =
                    format!("{:x}", Sha256::digest(&encoded.encoded_manifest));
                if encoded.manifest_digest == artifact_id {
                    break;
                }
            }
            // An intact graph an earlier release stored: its pin is the
            // digest of the same manifest under that release's analyzer
            // name, which this build does not read.
            if encoded.manifest_digest != artifact_id
                && let Some(made_by) =
                    earlier_release_of(&mut encoded.manifest, &tried, artifact_id)?
            {
                return Err(ArtifactFromOtherVersion {
                    made_by,
                    artifact_id: artifact_id.to_owned(),
                    address,
                }
                .into());
            }
        }
        ensure!(
            encoded.manifest_digest == artifact_id,
            "the graph stored at 0x{address:x} does not reproduce its pinned artifact ID \
             {artifact_id}: the batch container is damaged"
        );
        // We just serialized this typed manifest and authenticated its digest.
        // Validate the layout as for a loaded pack without parsing it again.
        validate_manifest(&encoded.manifest, Some(pack.len() as u64))?;
        Ok((encoded.manifest, pack))
    }

    pub(super) fn open(
        located: &batch_pack::Located,
        artifact_id: String,
        use_cache: bool,
    ) -> Result<StoredGraph> {
        let container = located.container();
        let cached = GRAPHS.lock().ok().and_then(|graphs| {
            graphs
                .iter()
                .find(|(path, id, _, _)| path == container && *id == artifact_id)
                .map(|(_, _, manifest, payload)| (Arc::clone(manifest), Arc::clone(payload)))
        });
        let (manifest, payload) = match cached {
            Some(hit) => hit,
            None => {
                let binary_id = container
                    .parent()
                    .and_then(Path::parent)
                    .and_then(Path::file_name)
                    .and_then(|name| name.to_str())
                    .context("batch container is outside an object directory")?;
                validate_binary_id(binary_id)?;
                let (header, mut payload) = located.open(64, false)?;
                if header.first() == Some(&indexed_graph::VERSION) {
                    payload.enable_indexed_reads(use_cache);
                    let (manifest, source) =
                        indexed_graph::open(located, &artifact_id, &header, payload, use_cache)?;
                    let length = source.len();
                    return Ok(StoredGraph {
                        manifest,
                        path: container.to_owned(),
                        artifact_id,
                        packed: Some((GraphPayload::Indexed(Box::new(source)), length)),
                    });
                }
                let (manifest, payload) =
                    rebuild(located, binary_id, &artifact_id, &header, payload)?;
                let (manifest, payload) = (Arc::new(manifest), Arc::new(payload));
                if payload.len() <= MAX_CACHED_GRAPH_BYTES
                    && let Ok(mut graphs) = GRAPHS.lock()
                {
                    if graphs.len() >= MAX_CACHED_GRAPHS {
                        graphs.pop_front();
                    }
                    graphs.push_back((
                        container.to_owned(),
                        artifact_id.clone(),
                        Arc::clone(&manifest),
                        Arc::clone(&payload),
                    ));
                }
                (manifest, payload)
            }
        };
        let length = payload.len() as u64;
        Ok(StoredGraph {
            manifest,
            path: container.to_owned(),
            artifact_id,
            packed: Some((
                GraphPayload::Bytes(PackSource::Memory(batch_pack::MemorySource::new(payload))),
                length,
            )),
        })
    }

    #[doc(hidden)]
    pub(crate) fn clear_cache() {
        if let Ok(mut graphs) = GRAPHS.lock() {
            graphs.clear();
        }
    }
}

pub(crate) use derived::clear_cache as clear_derived_graphs;

#[cfg(test)]
pub(crate) mod test_links {
    use std::path::Path;

    /// Make `link` lead to the directory `target`: a symbolic link on Unix,
    /// a junction on Windows, which needs no privilege. False when the host
    /// refused.
    pub(crate) fn plant(target: &Path, link: &Path) -> bool {
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(target, link).is_ok()
        }
        #[cfg(windows)]
        {
            use std::process::{Command, Stdio};
            Command::new("cmd")
                .args(["/C", "mklink", "/J"])
                .arg(link)
                .arg(target)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|status| status.success())
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (target, link);
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{AnalysisStatus, Block, BoundaryConfidence, FunctionGraph, Limits};

    #[cfg(unix)]
    #[test]
    fn import_root_anchor_rejects_rebound_path_and_keeps_original_directory() -> Result<()> {
        use std::io::Read;
        use std::os::unix::fs::symlink;

        use crate::strings::fixtures::Scratch;

        let scratch = Scratch::new("import-root-anchor-rebind");
        let root = scratch.0.join("imports");
        let moved = scratch.0.join("moved");
        let outside = scratch.0.join("outside");
        fs::create_dir(&root)?;
        fs::create_dir(&outside)?;
        fs::write(root.join("inside.bin"), b"original")?;
        fs::write(outside.join("inside.bin"), b"outside")?;
        let root = root.canonicalize()?;
        let anchor = ImportRootAnchor::new(&root)?;
        let mut bytes = Vec::new();
        anchor
            .open_file(&root.join("inside.bin"))?
            .read_to_end(&mut bytes)?;
        ensure!(bytes == b"original");
        fs::rename(&root, &moved)?;
        symlink(&outside, &root)?;
        ensure!(anchor.check_current().is_err());
        ensure!(anchor.open_file(&root.join("inside.bin")).is_err());
        ensure!(anchor.matches_directory(&File::open(&moved)?)?);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn size_candidate_probe_checks_repair_files_and_refuses_redirects() -> Result<()> {
        use std::os::unix::fs::symlink;

        use crate::strings::fixtures::Scratch;

        let scratch = Scratch::new("snapshot-size-candidate");
        let root = scratch.0.join("store");
        let id = "a".repeat(64);
        ensure!(!has_snapshot_size_candidate(&root, 5)?);
        let pool = root.join("objects");
        let bucket = pool.join("aa");
        let object = bucket.join(&id);
        fs::create_dir_all(&object)?;
        fs::write(object.join("input.bin"), b"first")?;
        fs::write(object.join("input-repair.bin"), b"different")?;
        ensure!(has_snapshot_size_candidate(&root, 5)?);
        ensure!(has_snapshot_size_candidate(&root, 9)?);
        ensure!(!has_snapshot_size_candidate(&root, 7)?);

        let outside = scratch.0.join("outside");
        fs::create_dir(&outside)?;
        fs::remove_dir_all(&pool)?;
        symlink(&outside, &pool)?;
        ensure!(has_snapshot_size_candidate(&root, 5).is_err());
        fs::remove_file(&pool)?;

        fs::create_dir(&pool)?;
        symlink(&outside, &bucket)?;
        ensure!(has_snapshot_size_candidate(&root, 5).is_err());
        fs::remove_file(&bucket)?;

        fs::create_dir(&bucket)?;
        symlink(&outside, &object)?;
        ensure!(has_snapshot_size_candidate(&root, 5).is_err());
        fs::remove_file(&object)?;

        fs::create_dir(&object)?;
        symlink(outside.join("input.bin"), object.join("input.bin"))?;
        ensure!(has_snapshot_size_candidate(&root, 5).is_err());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn repeat_import_reuses_verified_bytes_without_another_staging_copy() -> Result<()> {
        use std::os::unix::fs::symlink;

        use crate::strings::fixtures::Scratch;

        let scratch = Scratch::new("repeat-import-verified-reuse");
        let imports = scratch.0.join("imports");
        let root = scratch.0.join("store");
        fs::create_dir(&imports)?;
        let source = imports.join("source.bin");
        fs::write(&source, b"original bytes")?;
        let stored = snapshot_input_reusing_verified(&source, &root, 4096)?;
        let duplicate = imports.join("duplicate.bin");
        fs::write(&duplicate, b"original bytes")?;
        fs::rename(root.join("staging"), root.join("staging-disabled"))?;
        fs::write(root.join("staging"), b"cannot stage here")?;
        let reused = snapshot_input_reusing_verified(&duplicate, &root, 4096)?;
        ensure!(reused.binary_id == stored.binary_id);
        ensure!(reused.path == stored.path);
        let mcp_reused = snapshot_input_under_root(
            &duplicate.canonicalize()?,
            &imports.canonicalize()?,
            &root,
            4096,
        )?;
        ensure!(mcp_reused.binary_id == stored.binary_id);
        ensure!(mcp_reused.path == stored.path);
        let different = imports.join("different.bin");
        fs::write(&different, b"changed_ bytes")?;
        ensure!(
            snapshot_input_reusing_verified(&different, &root, 4096).is_err(),
            "same-sized different bytes were incorrectly reused"
        );

        let admitted = open_import_root_file(&imports.canonicalize()?, &duplicate.canonicalize()?)?;
        fs::rename(&duplicate, imports.join("saved.bin"))?;
        let outside = scratch.0.join("outside.bin");
        fs::write(&outside, b"outside secret")?;
        symlink(&outside, &duplicate)?;
        let pinned = snapshot_input_from_file_reusing_verified(&duplicate, admitted, &root, 4096)?;
        ensure!(pinned.binary_id == stored.binary_id);
        ensure!(fs::read(pinned.path)? == b"original bytes");
        Ok(())
    }

    #[test]
    fn admitted_file_hash_stops_at_the_input_limit() -> Result<()> {
        use crate::strings::fixtures::Scratch;

        let scratch = Scratch::new("bounded-admitted-hash");
        let path = scratch.0.join("input.bin");
        fs::write(&path, b"eleven bytes")?;
        let mut file = File::open(&path)?;
        assert!(hash_open_file_bounded(&mut file, 10).is_err());
        assert_eq!(file.stream_position()?, 11);
        assert_eq!(hash_open_file_bounded(&mut file, 12)?, hash_file(&path)?);
        Ok(())
    }

    #[test]
    fn accelerated_stream_hash_keeps_the_existing_content_id() -> Result<()> {
        use crate::strings::fixtures::Scratch;

        let scratch = Scratch::new("accelerated-stream-hash-id");
        let path = scratch.0.join("input.bin");
        let bytes: Vec<u8> = (0..(3 * 64 * 1024 + 17))
            .map(|index| (index as u8).wrapping_mul(37))
            .collect();
        fs::write(&path, &bytes)?;
        let expected = format!("{:x}", Sha256::digest(&bytes));
        assert_eq!(hash_open_file(&mut File::open(&path)?)?, expected);
        assert_eq!(
            hash_open_file_bounded(&mut File::open(&path)?, bytes.len() as u64)?,
            expected
        );
        let snapshot = snapshot_input(&path, &scratch.0.join("store"), bytes.len() as u64)?;
        assert_eq!(snapshot.binary_id, expected);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn import_root_walk_uses_this_architectures_openat_flags() -> Result<()> {
        use crate::strings::fixtures::Scratch;

        let scratch = Scratch::new("import-root-openat-arch-flags");
        let root = scratch.0.join("imports");
        fs::create_dir_all(root.join("nested"))?;
        let target = root.join("nested/file.bin");
        fs::write(&target, b"admitted bytes")?;
        let opened = open_import_root_file(&root.canonicalize()?, &target.canonicalize()?)?;
        let mut bytes = Vec::new();
        (&opened).read_to_end(&mut bytes)?;
        ensure!(bytes == b"admitted bytes");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn transient_key_copy_keeps_admitted_bytes_and_removes_private_file() -> Result<()> {
        use std::os::unix::fs::{PermissionsExt, symlink};

        use crate::strings::fixtures::Scratch;

        let scratch = Scratch::new("transient-key-root-swap");
        let imports = scratch.0.join("imports");
        let store = scratch.0.join("store");
        fs::create_dir(&imports)?;
        let source = imports.join("key.bin");
        let outside = scratch.0.join("outside.bin");
        fs::write(&source, [0x11_u8; 32])?;
        fs::write(&outside, [0x22_u8; 32])?;
        let root = imports.canonicalize()?;
        let canonical = source.canonicalize()?;
        let admitted = open_import_root_file(&root, &canonical)?;
        fs::rename(&source, imports.join("saved.bin"))?;
        symlink(&outside, &source)?;
        ensure!(
            transient_input_under_root(&canonical, &root, &store, 4096).is_err(),
            "outside-root replacement was accepted"
        );
        let captured = transient_input_from_file(admitted, &store, 4096)?;
        let temporary = captured.path().to_owned();
        ensure!(
            fs::read(&temporary)? == [0x11_u8; 32],
            "captured bytes changed after pathname swap"
        );
        ensure!(
            fs::metadata(&temporary)?.permissions().mode() & 0o777 == 0o600,
            "key staging file is not mode 0600"
        );
        ensure!(
            !store.join("objects").exists(),
            "key was persisted as an object"
        );
        drop(captured);
        ensure!(!temporary.exists(), "key staging file survived drop");
        Ok(())
    }

    #[test]
    fn apk_jni_binding_uses_exact_member_bytes_before_publishing() -> Result<()> {
        use crate::strings::fixtures::Scratch;

        let scratch = Scratch::new("apk-jni-origins");
        let archive = scratch.0.join("input.apk");
        let root = scratch.0.join("store");
        let dex = b"not a DEX";
        let elf = [0x6du8; 1024];
        let stored = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        let deflated = stored.compression_method(zip::CompressionMethod::Deflated);
        let mut zip = zip::ZipWriter::new(File::create(&archive)?);
        zip.start_file("AndroidManifest.xml", stored)?;
        zip.write_all(b"<manifest/>")?;
        zip.start_file("classes.dex", stored)?;
        zip.write_all(dex)?;
        zip.start_file("lib/x86_64/libexample.so", deflated)?;
        zip.write_all(&elf)?;
        zip.finish()?;

        let snapshot = snapshot_input(&archive, &root, MAX_JNI_APK_BYTES)?;
        let binding = resolve_android_jni_binding_from_apk(&root, &snapshot.binary_id, 1, 2, 0, 0)?;
        assert_eq!(binding.parent_binary_id, snapshot.binary_id);
        assert_ne!(binding.evidence.status, BindingStatus::Complete);
        assert!(binding.binding_id.is_none());
        let original = fs::read(archive)?;
        for (record, bytes) in [
            (&binding.dex_member, &dex[..]),
            (&binding.elf_member, &elf[..]),
        ] {
            assert_eq!(record.binary_id, format!("{:x}", Sha256::digest(bytes)));
            assert_eq!(record.size, bytes.len() as u64);
            let local = record.local_header_offset as usize;
            let central = record.central_directory_offset as usize;
            assert_eq!(&original[local..local + 4], b"PK\x03\x04");
            assert_eq!(&original[central..central + 4], b"PK\x01\x02");
        }
        assert_eq!(binding.dex_member.index, 1);
        assert_eq!(binding.dex_member.name, "classes.dex");
        assert_eq!(binding.elf_member.index, 2);
        assert_eq!(binding.elf_member.name, "lib/x86_64/libexample.so");
        assert!(binding.elf_member.compressed_size < binding.elf_member.size);
        assert!(
            resolve_android_jni_binding_from_apk(&root, &snapshot.binary_id, 1, 1, 0, 0).is_err()
        );
        assert!(!root.join("android-jni-bindings").exists());
        assert!(!root.join("origins").exists());
        assert!(object_directory(&root, &binding.dex_member.binary_id, false).is_err());
        assert!(object_directory(&root, &binding.elf_member.binary_id, false).is_err());
        Ok(())
    }

    #[test]
    fn persists_pages_and_preserves_complete_analysis() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "zword-store-test-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
        ));
        let binary_id = "a".repeat(64);
        let complete = FunctionGraph {
            schema_version: 1,
            exception_cleanup: None,
            stage: "disassembly".to_owned(),
            format: "elf".to_owned(),
            architecture: "x86_64".to_owned(),
            arm_mode: None,
            entry: 0x1000,
            limits: Limits {
                max_instructions: 100,
                max_blocks: 100,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: 3,
            blocks: (0..3)
                .map(|i| Block {
                    start: 0x1000 + i,
                    instructions: Vec::new(),
                    successors: smallvec::SmallVec::new(),
                })
                .collect(),
            call_targets: vec![0x2000],
            warnings: Vec::new(),
        };
        save_function(&root, &binary_id, &complete)?;
        assert!(
            cached_function(
                &root,
                &binary_id,
                0x1000,
                Limits {
                    max_instructions: 10_000,
                    max_blocks: 10_000,
                },
            )?
            .is_some()
        );
        let first = read_function_page(&root, &binary_id, 0x1000, 0, 1)?;
        let lookup = function_dir(&root, &binary_id, 0x1000)?.join(".lookup-v1");
        assert!(!lookup.join("preferred-graph").exists());
        assert!(!lookup.join("generation").exists());
        assert_eq!(first.blocks.len(), 1);
        assert_eq!(first.blocks[0].start, 0x1000);
        assert_eq!(first.next_offset, Some(1));
        let second =
            read_function_page_artifact(&root, &binary_id, 0x1000, 1, 2, Some(&first.artifact_id))?;
        assert_eq!(second.blocks.len(), 2);
        assert_eq!(second.next_offset, None);
        assert_eq!(second.artifact_id, first.artifact_id);

        let mut partial = complete.clone();
        partial.status = AnalysisStatus::Partial;
        partial.instruction_count = 1;
        partial.blocks.truncate(1);
        partial.limits = Limits {
            max_instructions: 2,
            max_blocks: 1,
        };
        let retained = save_function(&root, &binary_id, &partial)?;
        assert_eq!(retained.block_count, 1);
        assert_eq!(retained.status, "partial");
        assert_eq!(
            read_function_page(&root, &binary_id, 0x1000, 0, 1)?.block_count,
            3
        );
        assert!(
            cached_function(
                &root,
                &binary_id,
                0x1000,
                Limits {
                    max_instructions: 2,
                    max_blocks: 2,
                },
            )?
            .is_none()
        );
        for _ in 0..2 {
            assert_eq!(
                cached_function(&root, &binary_id, partial.entry, partial.limits)?
                    .unwrap()
                    .artifact_id,
                retained.artifact_id
            );
        }
        assert!(
            read_lookup(&lookup.join("preferred-graph"))?
                .stamp
                .generation
                .is_none()
        );

        let mut richer = complete;
        richer.instruction_count = 4;
        richer.blocks.push(Block {
            start: 0x1003,
            instructions: Vec::new(),
            successors: smallvec::SmallVec::new(),
        });
        let newer = save_function(&root, &binary_id, &richer)?;
        let generation = fs::read(lookup.join("generation"))?;
        assert_eq!(
            save_function(&root, &binary_id, &richer)?.artifact_id,
            newer.artifact_id
        );
        assert_eq!(fs::read(lookup.join("generation"))?, generation);
        assert_ne!(newer.artifact_id, first.artifact_id);
        let roomy = Limits {
            max_instructions: 10_000,
            max_blocks: 10_000,
        };
        assert_eq!(
            cached_function(&root, &binary_id, richer.entry, roomy)?
                .unwrap()
                .artifact_id,
            newer.artifact_id
        );
        assert!(
            cached_graph_with_exact_limits(
                &root,
                &binary_id,
                richer.entry,
                roomy,
                AnalysisProfile::Current,
            )?
            .is_none()
        );
        // A different budget can reuse the globally preferred graph when it fits.
        assert_eq!(
            cached_function(
                &root,
                &binary_id,
                richer.entry,
                Limits {
                    max_instructions: 4,
                    max_blocks: 4,
                },
            )?
            .unwrap()
            .artifact_id,
            newer.artifact_id
        );
        fs::write(lookup.join("preferred-graph"), b"damaged lookup record")?;
        assert_eq!(
            cached_function(
                &root,
                &binary_id,
                richer.entry,
                Limits {
                    max_instructions: 5,
                    max_blocks: 5,
                },
            )?
            .unwrap()
            .artifact_id,
            newer.artifact_id
        );
        let pinned =
            read_function_page_artifact(&root, &binary_id, 0x1000, 1, 2, Some(&first.artifact_id))?;
        assert_eq!(pinned.block_count, 3);
        assert_eq!(
            read_function_page(&root, &binary_id, 0x1000, 0, 1)?.block_count,
            4
        );
        fs::write(&newer.manifest_path, b"damaged manifest")?;
        assert_eq!(
            cached_function(&root, &binary_id, richer.entry, roomy)?
                .unwrap()
                .artifact_id,
            first.artifact_id
        );
        assert!(
            read_function_page_artifact(
                &root,
                &binary_id,
                richer.entry,
                0,
                1,
                Some(&newer.artifact_id)
            )
            .is_err()
        );

        let mut exact = partial;
        exact.limits = roomy;
        let exact = save_function(&root, &binary_id, &exact)?;
        for _ in 0..2 {
            let cached = cached_graph_with_exact_limits(
                &root,
                &binary_id,
                richer.entry,
                roomy,
                AnalysisProfile::Current,
            )?
            .context("expected the graph pinned to the requested limits")?;
            assert_eq!(cached.artifact_id()?, exact.artifact_id);
            assert_eq!(
                cached_function(&root, &binary_id, richer.entry, roomy)?
                    .unwrap()
                    .artifact_id,
                first.artifact_id
            );
        }
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn packed_graph_preserves_legacy_records_and_verifies_paged_blocks() -> Result<()> {
        let root = std::env::temp_dir().join(format!("zword-graph-layout-{}", unique_suffix()?));
        let binary_id = "a".repeat(64);
        let address = 0x1000;
        let graph = FunctionGraph {
            schema_version: 1,
            exception_cleanup: None,
            stage: "disassembly".to_owned(),
            format: "elf".to_owned(),
            architecture: "x86_64".to_owned(),
            arm_mode: None,
            entry: address,
            limits: Limits {
                max_instructions: 10,
                max_blocks: 10,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: 0,
            blocks: [address, address + 1]
                .into_iter()
                .map(|start| Block {
                    start,
                    instructions: Vec::new(),
                    successors: smallvec::SmallVec::new(),
                })
                .collect(),
            call_targets: Vec::new(),
            warnings: Vec::new(),
        };
        let saved = save_function(&root, &binary_id, &graph)?;
        let pack = PathBuf::from(&saved.manifest_path);
        let mut file = File::open(&pack)?;
        let (length, manifest_bytes) =
            semantic_pack::read_graph_manifest(&mut file, MAX_MANIFEST_BYTES)?;
        let manifest: Manifest = serde_json::from_slice(&manifest_bytes)?;
        let mut legacy_blocks = Vec::new();
        for block in &graph.blocks {
            legacy_blocks.extend(serde_json::to_vec(block)?);
            legacy_blocks.push(b'\n');
        }
        let mut packed_blocks = vec![0u8; length as usize];
        file.rewind()?;
        file.read_exact(&mut packed_blocks)?;
        drop(file);
        assert_eq!(packed_blocks, legacy_blocks);
        assert_eq!(
            format!("{:x}", Sha256::digest(&manifest_bytes)),
            saved.artifact_id
        );
        let dir = function_dir(&root, &binary_id, address)?;
        fs::write(dir.join(&manifest.block_file), &legacy_blocks)?;
        fs::write(pack.with_extension("json"), &manifest_bytes)?;

        let page = |offset| {
            read_function_page_artifact(
                &root,
                &binary_id,
                address,
                offset,
                1,
                Some(&saved.artifact_id),
            )
        };
        let first_page = serde_json::to_vec(&page(0)?)?;
        assert_eq!(serde_json::to_vec(&page(0)?)?, first_page);

        let original_pack = fs::read(&pack)?;
        let other_binary = "b".repeat(64);
        let other_dir = function_dir(&root, &other_binary, address)?;
        fs::create_dir_all(&other_dir)?;
        fs::write(
            graph_pack_path(&other_dir, &saved.artifact_id),
            &original_pack,
        )?;
        assert!(
            read_function_page_artifact(
                &root,
                &other_binary,
                address,
                0,
                1,
                Some(&saved.artifact_id),
            )
            .err()
            .unwrap()
            .to_string()
            .contains("stored function identity does not match request")
        );
        assert!(
            cached_graph_with_profile(
                &root,
                &other_binary,
                address,
                graph.limits,
                AnalysisProfile::Current,
            )?
            .is_none()
        );

        let mut changed_manifest = original_pack.clone();
        changed_manifest[length as usize] = b' ';
        fs::write(&pack, changed_manifest)?;
        assert!(
            page(0)
                .err()
                .unwrap()
                .to_string()
                .contains("manifest failed SHA-256 verification")
        );

        let mut changed_length = vec![b' '];
        changed_length.extend_from_slice(&original_pack);
        fs::write(&pack, changed_length)?;
        assert!(
            page(0)
                .err()
                .unwrap()
                .to_string()
                .contains("packed graph payload size does not match the manifest")
        );

        let mut changed_neighbor = original_pack.clone();
        changed_neighbor[manifest.block_index[1].offset as usize] = b' ';
        fs::write(&pack, changed_neighbor)?;
        assert_eq!(serde_json::to_vec(&page(0)?)?, first_page);
        let two_blocks =
            read_function_page_artifact(&root, &binary_id, address, 0, 2, Some(&saved.artifact_id));
        assert!(
            two_blocks
                .err()
                .unwrap()
                .to_string()
                .contains("stored block failed SHA-256 verification")
        );

        let mut changed_block = original_pack;
        changed_block[0] = b' ';
        fs::write(&pack, changed_block)?;
        let cached = cached_graph_with_profile(
            &root,
            &binary_id,
            address,
            graph.limits,
            AnalysisProfile::Current,
        )?
        .context("expected graph selection before its block verification")?;
        assert_eq!(cached.artifact_id()?, saved.artifact_id);
        assert!(
            cached
                .load(10, 10)
                .err()
                .unwrap()
                .to_string()
                .contains("stored block failed SHA-256 verification")
        );
        assert_eq!(page(1)?.blocks[0].start, address + 1);
        assert!(
            page(0)
                .err()
                .unwrap()
                .to_string()
                .contains("stored block failed SHA-256 verification")
        );
        assert!(save_function(&root, &binary_id, &graph).is_err());
        fs::remove_file(&pack)?;
        assert_eq!(page(0)?.blocks[0].start, address);
        let (loaded, artifact_id) =
            load_function_graph(&root, &binary_id, address, Some(&saved.artifact_id), 10, 10)?;
        assert_eq!(artifact_id, saved.artifact_id);
        assert_eq!(serde_json::to_vec(&loaded)?, serde_json::to_vec(&graph)?);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn snapshot_id_tracks_stored_bytes_and_rejects_corruption() -> Result<()> {
        #[cfg(windows)]
        let root = trust::tests::scratch("snapshot-id");
        #[cfg(not(windows))]
        let root = std::env::temp_dir().join(format!(
            "zword-snapshot-test-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
        ));
        private_directory_builder(true).create(&root)?;
        #[cfg(windows)]
        crate::windows_path_trust::windows_profile::admit_or_protect_empty_confidential_directory(
            &root,
        )?;
        let input = root.join("source.bin");
        fs::write(&input, b"original binary bytes")?;
        let snapshot = snapshot_input(&input, &root.join("store"), 1024)?;
        assert_eq!(snapshot.binary_id, hash_file(&snapshot.path)?);
        // The sealed import is vouched for at once (no racy record) ...
        assert!(crate::snapshot_verify::vouches(
            &snapshot.path,
            &snapshot.binary_id
        ));
        fs::write(&input, b"changed source bytes")?;
        assert_eq!(
            fs::read(open_snapshot(&root.join("store"), &snapshot.binary_id)?)?,
            b"original binary bytes"
        );

        let mut permissions = fs::metadata(&snapshot.path)?.permissions();
        permissions.set_readonly(false);
        fs::set_permissions(&snapshot.path, permissions)?;
        fs::write(&snapshot.path, b"originaX binary bytes")?;
        // ... and a write right after it, in the same clock tick, is seen.
        assert!(!crate::snapshot_verify::vouches(
            &snapshot.path,
            &snapshot.binary_id
        ));
        assert!(open_snapshot(&root.join("store"), &snapshot.binary_id).is_err());
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn materialized_children_verify_and_concurrently_repair_a_snapshot() -> Result<()> {
        use std::sync::Barrier;

        let write_private = |path: &Path, bytes: &[u8]| -> Result<()> {
            private_file_options().open(path)?.write_all(bytes)?;
            Ok(())
        };
        let root = std::env::temp_dir().join(format!("zword-child-{}", unique_suffix()?));
        let bytes = b"completed materialized child";
        let id = format!("{:x}", Sha256::digest(bytes));
        let dir = object_directory(&root, &id, true)?;
        let canonical = dir.join("input.bin");
        write_private(&canonical, b"damaged input")?;
        let damaged = Materialization::new(&root)?;
        write_private(&damaged.directory().join(&id), b"damaged child")?;
        assert!(adopt_materialized(damaged, &id, bytes.len() as u64).is_err());
        assert!(open_snapshot(&root, &id).is_err());

        let first = Materialization::new(&root)?;
        let second = Materialization::new(&root)?;
        let first_path = first.directory().join(&id);
        let second_path = second.directory().join(&id);
        write_private(&first_path, bytes)?;
        write_private(&second_path, bytes)?;
        #[cfg(unix)]
        let staged_inodes = {
            use std::os::unix::fs::MetadataExt;
            [
                fs::metadata(first_path)?.ino(),
                fs::metadata(second_path)?.ino(),
            ]
        };
        let barrier = Barrier::new(2);
        let paths = std::thread::scope(|scope| -> Result<_> {
            let spawn = |staging| {
                let barrier = &barrier;
                let id = &id;
                scope.spawn(move || -> Result<PathBuf> {
                    barrier.wait();
                    Ok(adopt_materialized(staging, id, bytes.len() as u64)?.path)
                })
            };
            let first = spawn(first);
            let second = spawn(second);
            Ok([first.join().unwrap()?, second.join().unwrap()?])
        })?;
        assert_eq!(paths[0], paths[1]);
        assert_eq!(
            open_snapshot(&root, &id)?.canonicalize()?,
            paths[0].canonicalize()?
        );
        assert_eq!(fs::read(&paths[0])?, bytes);
        let metadata = fs::metadata(&paths[0])?;
        assert!(metadata.permissions().readonly());
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert!(staged_inodes.contains(&metadata.ino()));
        }
        assert_eq!(fs::read(canonical)?, b"damaged input");
        assert_eq!(fs::read_dir(root.join("staging"))?.count(), 0);
        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn materialization_rejects_redirected_store_components_and_children() -> Result<()> {
        use std::os::unix::fs::symlink;

        let root = std::env::temp_dir().join(format!("zword-child-links-{}", unique_suffix()?));
        let outside = root.join("outside");
        private_directory_builder(true).create(&outside)?;
        symlink(&outside, root.join("staging"))?;
        assert!(Materialization::new(&root).is_err());
        assert_eq!(fs::read_dir(&outside)?.count(), 0);
        fs::remove_file(root.join("staging"))?;

        let bytes = b"verified but outside";
        let id = format!("{:x}", Sha256::digest(bytes));
        let source = outside.join(&id);
        fs::write(&source, bytes)?;
        let replaced = Materialization::new(&root)?;
        let replaced_path = replaced.directory().to_owned();
        fs::remove_dir(&replaced_path)?;
        symlink(&outside, &replaced_path)?;
        drop(replaced);
        assert_eq!(fs::read(&source)?, bytes);
        fs::remove_file(&replaced_path)?;

        let staged = Materialization::new(&root)?;
        symlink(&source, staged.directory().join(&id))?;
        assert!(adopt_materialized(staged, &id, bytes.len() as u64).is_err());

        let staged = Materialization::new(&root)?;
        fs::write(staged.directory().join(&id), bytes)?;
        symlink(&outside, root.join("objects"))?;
        assert!(adopt_materialized(staged, &id, bytes.len() as u64).is_err());
        assert!(open_snapshot(&root, &id).is_err());
        assert_eq!(fs::read_dir(outside)?.count(), 1);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn concurrent_writers_publish_one_readable_generation() -> Result<()> {
        use std::sync::{Arc, Barrier};

        let root = std::env::temp_dir().join(format!(
            "zword-concurrent-store-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
        ));
        let binary_id = "b".repeat(64);
        let graph = Arc::new(FunctionGraph {
            schema_version: 2,
            exception_cleanup: None,
            stage: "reachable_disassembly".to_owned(),
            format: "elf".to_owned(),
            architecture: "x86_64".to_owned(),
            arm_mode: None,
            entry: 0x2000,
            limits: Limits {
                max_instructions: 32,
                max_blocks: 8,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: 1,
            blocks: vec![Block {
                start: 0x2000,
                instructions: Vec::new(),
                successors: smallvec::SmallVec::new(),
            }],
            call_targets: Vec::new(),
            warnings: Vec::new(),
        });
        let barrier = Arc::new(Barrier::new(8));
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let root = root.clone();
                let binary_id = binary_id.clone();
                let graph = Arc::clone(&graph);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    save_function(&root, &binary_id, &graph).map(|saved| saved.artifact_id)
                })
            })
            .collect();
        let ids: Vec<String> = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect::<Result<_>>()?;
        assert!(ids.iter().all(|id| id == &ids[0]));
        let page = read_function_page_artifact(&root, &binary_id, 0x2000, 0, 1, Some(&ids[0]))?;
        assert_eq!(page.block_count, 1);

        let initial = cached_function(&root, &binary_id, graph.entry, graph.limits)?.unwrap();
        let mut richer = (*graph).clone();
        richer.instruction_count = 2;
        let updated = std::thread::scope(|scope| -> Result<_> {
            let richer_write = scope.spawn(|| save_function(&root, &binary_id, &richer));
            let original = save_function(&root, &binary_id, &graph)?;
            assert_eq!(original.artifact_id, initial.artifact_id);
            richer_write.join().unwrap()
        })?;
        assert_ne!(updated.artifact_id, initial.artifact_id);
        assert_eq!(
            cached_function(&root, &binary_id, graph.entry, graph.limits)?
                .unwrap()
                .artifact_id,
            updated.artifact_id
        );
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn current_macho_arm64_lookup_rejects_an_older_analyzer_pin() -> Result<()> {
        use crate::strings::{fixtures, import_fixture};
        let scratch = fixtures::Scratch::new("current-macho-arm64-profile");
        let binary = import_fixture(
            &scratch.0,
            include_bytes!("../tests/fixtures/macho_catch/lld-arm64-catch"),
        );
        let snapshot = open_snapshot(&scratch.0, &binary)?;
        let image =
            crate::native_view::ImageSource::resolve_in_store(&scratch.0, &snapshot)?.open()?;
        let address = image.info.entry.context("fixture entry")?;
        let limits = Limits {
            max_instructions: 128,
            max_blocks: 32,
        };
        let old_graph = crate::analysis::analyze_function_with_profile(
            &image,
            address,
            limits,
            AnalysisProfile::PreAarch64CalleeWrites,
            None,
        )?;
        let saved = stage_function(
            &scratch.0,
            &binary,
            &old_graph,
            AnalysisProfile::PreAarch64CalleeWrites,
        )?
        .publish()?;
        let stored_old = cached_graph_with_profile(
            &scratch.0,
            &binary,
            address,
            limits,
            AnalysisProfile::PreAarch64CalleeWrites,
        )?
        .context("old analyzer must still reopen its graph")?;
        assert_eq!(stored_old.artifact_id, saved.artifact_id);
        assert!(cached_function(&scratch.0, &binary, address, limits)?.is_none());

        let current = save_function(
            &scratch.0,
            &binary,
            &crate::analysis::analyze_function(&image, address, limits)?,
        )?;
        assert_ne!(current.artifact_id, saved.artifact_id);
        let cached = cached_function(&scratch.0, &binary, address, limits)?
            .context("current analyzer must find its fresh graph")?;
        assert_eq!(cached.artifact_id, current.artifact_id);
        assert_eq!(
            read_function_page_artifact(
                &scratch.0,
                &binary,
                address,
                0,
                1,
                Some(&saved.artifact_id)
            )?
            .analyzer_version,
            MACHO_ACTION_PAD_ANALYZER
        );
        Ok(())
    }

    #[test]
    fn compact_intel_macho_graphs_reproduce_both_analyzer_pins_without_input() -> Result<()> {
        use crate::strings::{fixtures, import_fixture};
        const ENTRY: u64 = 0x400100;
        let root = fixtures::Scratch::new("compact-macho-profiles");
        let separate = fixtures::Scratch::new("compact-macho-reference");
        let binary_id = import_fixture(&root.0, &fixtures::elf64());
        let snapshot = open_snapshot(&root.0, &binary_id)?;
        let image =
            crate::native_view::ImageSource::resolve_in_store(&root.0, &snapshot)?.open()?;
        // Exercise the same x86-64 instruction payload under the two Mach-O
        // manifest profiles. The compact reader only has this payload and pin.
        let mut graph = crate::analysis::analyze_function_with_profile(
            &image,
            ENTRY,
            Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            AnalysisProfile::Current,
            None,
        )?;
        graph.format = "macho".to_owned();
        drop(image);

        let publish = |staged| -> Result<()> {
            let mut writer = batch_pack::BatchWriter::new(&root.0, &binary_id)?;
            writer.append(staged)?;
            writer.commit()?;
            Ok(())
        };
        let mut rows = Vec::new();
        for (profile, version) in [
            (AnalysisProfile::Current, FUNCTION_BOUNDS_ANALYZER),
            (
                AnalysisProfile::MachoEarlyStackFailure,
                MACHO_EARLY_STACK_FAILURE_ANALYZER,
            ),
        ] {
            let (pin, planned) = stage_function_batch(&root.0, &binary_id, &graph, profile)?;
            publish(planned.context("missing staged compact graph")?)?;
            let expected = stage_function(&separate.0, &binary_id, &graph, profile)?.publish()?;
            assert_eq!(pin, expected.artifact_id);
            let expected_pack = fs::read(expected.manifest_path)?;
            let container = batch_pack::directory(&root.0, &binary_id)?;
            let located = batch_pack::find(&container, ENTRY, batch_pack::Kind::Graph, Some(&pin))?;
            assert_eq!(located.len(), 1);
            assert!(located[0].is_derived());
            rows.push((pin, version, expected_pack));
        }
        assert_ne!(rows[0].0, rows[1].0);

        let damaged_pin = "f".repeat(64);
        publish(derived::stage(&graph, &damaged_pin)?.context("missing staged wrong-pin graph")?)?;
        // The same graph as an earlier release stored it: the pin is the
        // manifest's digest under that release's analyzer name.
        let mut earlier = encode_graph(
            &mut Vec::new(),
            &binary_id,
            &graph,
            AnalysisProfile::Current,
        )?
        .manifest;
        earlier.analyzer_version =
            earlier
                .analyzer_version
                .replacen(concat!(identity_version!(), "+"), "0.0.9+", 1);
        let earlier_pin = format!("{:x}", Sha256::digest(serde_json::to_vec(&earlier)?));
        publish(
            derived::stage(&graph, &earlier_pin)?
                .context("missing staged earlier-release graph")?,
        )?;
        let mut permissions = fs::metadata(&snapshot)?.permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        permissions.set_readonly(false);
        fs::set_permissions(&snapshot, permissions)?;
        fs::remove_file(&snapshot)?;
        assert!(open_snapshot(&root.0, &binary_id).is_err());
        batch_pack::clear_caches();

        for (pin, version, expected_pack) in rows {
            let page = read_function_page_artifact(&root.0, &binary_id, ENTRY, 0, 1, Some(&pin))?;
            assert_eq!(page.artifact_id, pin);
            assert_eq!(page.analyzer_version, version);
            assert_eq!(page.loader_profile, "macho-loader-v2");
            assert_eq!(
                export_function_pack(&root.0, &binary_id, ENTRY, &pin, 1 << 24)?,
                expected_pack
            );
        }
        let error =
            read_function_page_artifact(&root.0, &binary_id, ENTRY, 0, 1, Some(&damaged_pin))
                .err()
                .context("a compact entry with the wrong pin must be rejected")?;
        assert!(format!("{error:#}").contains("does not reproduce its pinned artifact ID"));
        assert!(other_version_artifact(&error).is_none());
        // A graph of an earlier release is no damaged container: it is
        // answered with the release that made it.
        let error =
            read_function_page_artifact(&root.0, &binary_id, ENTRY, 0, 1, Some(&earlier_pin))
                .err()
                .context("a graph of an earlier release must not be served")?;
        assert_eq!(
            other_version_artifact(&error),
            Some(&ArtifactFromOtherVersion {
                made_by: "0.0.9".to_owned(),
                artifact_id: earlier_pin.clone(),
                address: ENTRY,
            })
        );
        assert!(
            error
                .to_string()
                .contains("made by an older Zword version (0.0.9) than this one (0.1.0)"),
            "{error:#}"
        );
        assert_eq!(
            earlier_releases().first().map(String::as_str),
            Some("0.0.63")
        );
        assert!(!earlier_releases().iter().any(|release| release == "0.1.0"));
        Ok(())
    }

    /// ARM32 ELF graphs under `Current` (sweep v134, one-function commands),
    /// which read an ELF's declared Thumb-only core, have their own analyzer
    /// id; v70's (`PreXbeKernelImports`) and every older profile keep the
    /// name they were saved under, and so does every other format and
    /// architecture. Both compact pins of one graph are reproduced from the
    /// container alone.
    #[test]
    fn arm32_elf_core_has_its_own_analyzer_and_v70_pins_still_read() -> Result<()> {
        use crate::arm32::ArmMode;
        use crate::strings::{fixtures, import_fixture};
        const ENTRY: u64 = 0x0800_0038;
        for mode in [None, Some(ArmMode::Thumb), Some(ArmMode::Arm)] {
            assert_eq!(
                analyzer_version(AnalysisProfile::Current, "elf", "arm", mode),
                ARM32_ELF_CORE_ANALYZER
            );
            for profile in [
                AnalysisProfile::PreXbeKernelImports,
                AnalysisProfile::PrePeUnwindInCode,
                AnalysisProfile::PreBoundedDispatch,
                AnalysisProfile::PreMachoCleanup,
            ] {
                assert_eq!(
                    analyzer_version(profile, "elf", "arm", mode),
                    FUNCTION_BOUNDS_ANALYZER
                );
            }
            assert_eq!(
                analyzer_version(AnalysisProfile::Current, "raw_firmware", "arm", mode),
                FUNCTION_BOUNDS_ANALYZER
            );
        }
        for (format, architecture) in [
            ("elf", "x86_64"),
            ("elf", "aarch64"),
            ("pe", "x86_64"),
            ("pe", "i386"),
            ("macho", "aarch64"),
            ("macho", "arm"),
        ] {
            assert_ne!(
                analyzer_version(AnalysisProfile::Current, format, architecture, None),
                ARM32_ELF_CORE_ANALYZER
            );
        }

        let root = fixtures::Scratch::new("compact-arm32-elf-core-profiles");
        let separate = fixtures::Scratch::new("compact-arm32-elf-core-reference");
        let binary_id = import_fixture(
            &root.0,
            include_bytes!("../tests/fixtures/arm32_modes/cortex-m.elf"),
        );
        let snapshot = open_snapshot(&root.0, &binary_id)?;
        let image =
            crate::native_view::ImageSource::resolve_in_store(&root.0, &snapshot)?.open()?;
        let graph = crate::analysis::analyze_function_with_profile(
            &image,
            ENTRY,
            Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            AnalysisProfile::Current,
            None,
        )?;
        assert_eq!(graph.arm_mode, Some(ArmMode::Thumb));
        drop(image);
        let mut rows = Vec::new();
        for (profile, version) in [
            (AnalysisProfile::Current, ARM32_ELF_CORE_ANALYZER),
            (
                AnalysisProfile::PreXbeKernelImports,
                FUNCTION_BOUNDS_ANALYZER,
            ),
        ] {
            let (pin, planned) = stage_function_batch(&root.0, &binary_id, &graph, profile)?;
            let mut writer = batch_pack::BatchWriter::new(&root.0, &binary_id)?;
            writer.append(planned.context("missing staged compact graph")?)?;
            writer.commit()?;
            let expected = stage_function(&separate.0, &binary_id, &graph, profile)?.publish()?;
            assert_eq!(pin, expected.artifact_id);
            rows.push((pin, version));
        }
        assert_ne!(rows[0].0, rows[1].0);
        batch_pack::clear_caches();
        for (pin, version) in rows {
            let page = read_function_page_artifact(&root.0, &binary_id, ENTRY, 0, 1, Some(&pin))?;
            assert_eq!(page.artifact_id, pin);
            assert_eq!(page.analyzer_version, version);
        }
        Ok(())
    }

    /// PE x64 graphs of sweeps v112 to v123 (`PrePeUnwindInCode`) keep the
    /// analyzer id they were saved with; `Current` (sweep v124, one-function
    /// commands), which also reads unwind records in read-only code, has its
    /// own. Both compact pins are reproduced from the container alone. Every
    /// other format and architecture names the same analyzer under both.
    #[test]
    fn pe_x64_unwind_in_code_has_its_own_analyzer_and_earlier_pins_still_read() -> Result<()> {
        use crate::strings::{fixtures, import_fixture};
        const ENTRY: u64 = 0x400100;
        assert_eq!(
            analyzer_version(AnalysisProfile::PrePeUnwindInCode, "pe", "x86_64", None),
            PE_FH4_RETHROW_ANALYZER
        );
        assert_eq!(
            analyzer_version(AnalysisProfile::Current, "pe", "x86_64", None),
            PE_UNWIND_IN_CODE_ANALYZER
        );
        // ELF x86-64 and AArch64 name `Current` graphs with the analyzer
        // that adds the PLT export evidence (issue #25), and the graphs of
        // sweeps v130 and v131 with the one that settles calls that do not
        // return (issue #24); the profile of earlier sweeps keeps the ids
        // it had. On ELF x86-64, one-function graphs (`Current`) also
        // recover the jump tables of unoptimized code under an analyzer of
        // their own, and sweep v132 (`PreUnoptimizedDispatch`) keeps the
        // PLT export analyzer.
        assert_eq!(
            analyzer_version(AnalysisProfile::Current, "elf", "x86_64", None),
            ELF_X64_UNOPTIMIZED_DISPATCH_ANALYZER
        );
        assert_eq!(
            analyzer_version(AnalysisProfile::Current, "elf", "aarch64", None),
            ELF_PLT_EXPORTS_ANALYZER
        );
        for (architecture, earlier) in [
            ("x86_64", EXTENDED_DISPATCH_ANALYZER),
            ("aarch64", GO_PANIC_RECOVERY_ANALYZER),
        ] {
            assert_eq!(
                analyzer_version(
                    AnalysisProfile::PreUnoptimizedDispatch,
                    "elf",
                    architecture,
                    None
                ),
                ELF_PLT_EXPORTS_ANALYZER
            );
            assert_eq!(
                analyzer_version(AnalysisProfile::PreElfPltExports, "elf", architecture, None),
                ELF_NORETURN_CLOSURE_ANALYZER
            );
            for profile in [
                AnalysisProfile::PrePeUnwindInCode,
                AnalysisProfile::PreXbeKernelImports,
            ] {
                assert_eq!(
                    analyzer_version(profile, "elf", architecture, None),
                    earlier,
                    "{architecture}"
                );
            }
        }
        for (format, architecture) in [
            ("pe", "aarch64"),
            ("pe", "i386"),
            ("macho", "aarch64"),
            ("macho", "x86_64"),
            ("xbe", "i386"),
        ] {
            assert_eq!(
                analyzer_version(
                    AnalysisProfile::PrePeUnwindInCode,
                    format,
                    architecture,
                    None
                ),
                analyzer_version(AnalysisProfile::Current, format, architecture, None),
                "{format} {architecture}"
            );
            // `PreElfPltExports` is `Current` outside ELF x86-64 and AArch64.
            assert_eq!(
                analyzer_version(
                    AnalysisProfile::PreElfPltExports,
                    format,
                    architecture,
                    None
                ),
                analyzer_version(AnalysisProfile::Current, format, architecture, None),
                "{format} {architecture}"
            );
        }

        let root = fixtures::Scratch::new("compact-pe-unwind-profiles");
        let separate = fixtures::Scratch::new("compact-pe-unwind-reference");
        let binary_id = import_fixture(&root.0, &fixtures::elf64());
        let snapshot = open_snapshot(&root.0, &binary_id)?;
        let image =
            crate::native_view::ImageSource::resolve_in_store(&root.0, &snapshot)?.open()?;
        let mut graph = crate::analysis::analyze_function_with_profile(
            &image,
            ENTRY,
            Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            AnalysisProfile::Current,
            None,
        )?;
        graph.format = "pe".to_owned();
        drop(image);
        let mut rows = Vec::new();
        for (profile, version) in [
            (AnalysisProfile::Current, PE_UNWIND_IN_CODE_ANALYZER),
            (AnalysisProfile::PrePeUnwindInCode, PE_FH4_RETHROW_ANALYZER),
        ] {
            let (pin, planned) = stage_function_batch(&root.0, &binary_id, &graph, profile)?;
            let mut writer = batch_pack::BatchWriter::new(&root.0, &binary_id)?;
            writer.append(planned.context("missing staged compact graph")?)?;
            writer.commit()?;
            let expected = stage_function(&separate.0, &binary_id, &graph, profile)?.publish()?;
            assert_eq!(pin, expected.artifact_id);
            rows.push((pin, version));
        }
        assert_ne!(rows[0].0, rows[1].0);
        batch_pack::clear_caches();
        for (pin, version) in rows {
            let page = read_function_page_artifact(&root.0, &binary_id, ENTRY, 0, 1, Some(&pin))?;
            assert_eq!(page.artifact_id, pin);
            assert_eq!(page.analyzer_version, version);
        }
        Ok(())
    }

    /// The headers of a PE32+ x64 file that declare `rows` exception rows.
    fn pe_x64_headers(rows: u32) -> Vec<u8> {
        let mut bytes = vec![0_u8; 0x200];
        bytes[..2].copy_from_slice(b"MZ");
        bytes[0x3c..0x40].copy_from_slice(&0x80_u32.to_le_bytes());
        bytes[0x80..0x86].copy_from_slice(b"PE\0\0\x64\x86");
        bytes[0x94..0x96].copy_from_slice(&240_u16.to_le_bytes());
        bytes[0x98..0x9a].copy_from_slice(&0x20b_u16.to_le_bytes());
        bytes[0x98 + 108..0x98 + 112].copy_from_slice(&16_u32.to_le_bytes());
        bytes[0x98 + 112 + 28..0x98 + 112 + 32].copy_from_slice(&(rows * 12).to_le_bytes());
        bytes
    }

    /// `Current` names two analyzers for PE x64. The graphs of an image
    /// whose exception directory is larger than the readers of sweep v124
    /// read in full are saved and looked up under an analyzer of their own,
    /// so a graph one of those readers saved for it (partial: "the exception
    /// directory is not indexed") is not served to a one-function command or
    /// a v129 sweep, while a v124 plan still reads it. Every other PE x64
    /// image keeps the analyzer, and so the graph ids, it had.
    #[test]
    fn a_large_pe_x64_exception_directory_has_its_own_analyzer() -> Result<()> {
        use crate::strings::{fixtures, import_fixture};
        const ENTRY: u64 = 0x400100;
        let limits = Limits {
            max_instructions: 64,
            max_blocks: 16,
        };
        assert_eq!(
            analyzer_version(AnalysisProfile::PeAnySizeDirectory, "pe", "x86_64", None),
            PE_ANY_SIZE_DIRECTORY_ANALYZER
        );
        assert_eq!(
            analyzer_version(AnalysisProfile::PrePeAnySizeDirectory, "pe", "x86_64", None),
            PE_UNWIND_IN_CODE_ANALYZER
        );
        assert_eq!(
            analyzer_version(AnalysisProfile::Current, "pe", "x86_64", None),
            PE_UNWIND_IN_CODE_ANALYZER
        );
        for (format, architecture) in [
            ("pe", "aarch64"),
            ("pe", "i386"),
            ("macho", "aarch64"),
            ("macho", "x86_64"),
            ("xbe", "i386"),
        ] {
            for profile in [
                AnalysisProfile::PrePeAnySizeDirectory,
                AnalysisProfile::PeAnySizeDirectory,
            ] {
                assert_eq!(
                    analyzer_version(profile, format, architecture, None),
                    analyzer_version(AnalysisProfile::Current, format, architecture, None),
                    "{format} {architecture}"
                );
            }
        }
        // On ELF x86-64 and AArch64 `Current` adds the no-return closure and
        // the PLT export evidence (sweeps v130 to v133); the two profiles,
        // like `PrePeUnwindInCode`, keep the name of the sweeps before them.
        for (architecture, earlier) in [
            ("x86_64", EXTENDED_DISPATCH_ANALYZER),
            ("aarch64", GO_PANIC_RECOVERY_ANALYZER),
        ] {
            for profile in [
                AnalysisProfile::PrePeAnySizeDirectory,
                AnalysisProfile::PeAnySizeDirectory,
            ] {
                assert_eq!(
                    analyzer_version(profile, "elf", architecture, None),
                    earlier,
                    "{architecture}"
                );
            }
        }

        let root = fixtures::Scratch::new("pe-any-size-directory");
        let limit = u32::try_from(crate::image::PE_X64_LEGACY_EXCEPTION_ROWS)?;
        let large = import_fixture(&root.0, &pe_x64_headers(limit + 1));
        let small = import_fixture(&root.0, &pe_x64_headers(limit));
        let elf = import_fixture(&root.0, &fixtures::elf64());
        let unknown = "ab".repeat(32);
        let resolved = |binary_id: &str, profile| {
            std::mem::discriminant(&resolved_profile(&root.0, binary_id, profile))
        };
        let any_size = std::mem::discriminant(&AnalysisProfile::PeAnySizeDirectory);
        let current = std::mem::discriminant(&AnalysisProfile::Current);
        assert!(resolved(&large, AnalysisProfile::Current) == any_size);
        assert!(resolved(&small, AnalysisProfile::Current) == current);
        assert!(resolved(&elf, AnalysisProfile::Current) == current);
        assert!(resolved(&unknown, AnalysisProfile::Current) == current);
        // Only `Current` is resolved: a sweep's profile names its analyzer.
        assert!(
            resolved(&large, AnalysisProfile::PrePeAnySizeDirectory)
                == std::mem::discriminant(&AnalysisProfile::PrePeAnySizeDirectory)
        );

        // A graph to save: any complete graph, named as a PE x64 one.
        let snapshot = open_snapshot(&root.0, &elf)?;
        let image =
            crate::native_view::ImageSource::resolve_in_store(&root.0, &snapshot)?.open()?;
        let mut graph = crate::analysis::analyze_function_with_profile(
            &image,
            ENTRY,
            limits,
            AnalysisProfile::Current,
            None,
        )?;
        drop(image);
        graph.format = "pe".to_owned();
        let cached = |binary_id: &str, profile| -> Result<Option<(String, String)>> {
            Ok(
                cached_graph_with_profile(&root.0, binary_id, ENTRY, limits, profile)?
                    .map(|saved| (saved.artifact_id, saved.manifest.analyzer_version.clone())),
            )
        };

        // The large image. What sweep v124 saved for it is its own graph.
        let earlier = stage_function(
            &root.0,
            &large,
            &graph,
            AnalysisProfile::PrePeAnySizeDirectory,
        )?
        .publish()?;
        assert_eq!(
            cached(&large, AnalysisProfile::PrePeAnySizeDirectory)?,
            Some((
                earlier.artifact_id.clone(),
                PE_UNWIND_IN_CODE_ANALYZER.to_owned()
            ))
        );
        // It is not an answer for `Current` or for sweep v129.
        assert_eq!(cached(&large, AnalysisProfile::Current)?, None);
        assert_eq!(cached(&large, AnalysisProfile::PeAnySizeDirectory)?, None);
        assert_eq!(
            cached_function(&root.0, &large, ENTRY, limits)?.map(|_| ()),
            None
        );
        // A one-function command saves under the any-size analyzer, and that
        // graph is what `Current` and sweep v129 both find.
        let saved = save_function(&root.0, &large, &graph)?;
        assert_ne!(saved.artifact_id, earlier.artifact_id);
        let any_size_graph = Some((
            saved.artifact_id.clone(),
            PE_ANY_SIZE_DIRECTORY_ANALYZER.to_owned(),
        ));
        assert_eq!(cached(&large, AnalysisProfile::Current)?, any_size_graph);
        assert_eq!(
            cached(&large, AnalysisProfile::PeAnySizeDirectory)?,
            any_size_graph
        );
        assert_eq!(
            cached(&large, AnalysisProfile::PrePeAnySizeDirectory)?
                .map(|(artifact_id, _)| artifact_id),
            Some(earlier.artifact_id)
        );

        // The image the earlier readers read in full: one analyzer, one
        // graph, whichever of the three profiles asks.
        let saved = save_function(&root.0, &small, &graph)?;
        let one_graph = Some((
            saved.artifact_id.clone(),
            PE_UNWIND_IN_CODE_ANALYZER.to_owned(),
        ));
        assert_eq!(cached(&small, AnalysisProfile::Current)?, one_graph);
        assert_eq!(
            cached(&small, AnalysisProfile::PrePeAnySizeDirectory)?,
            one_graph
        );
        let again = stage_function(
            &root.0,
            &small,
            &graph,
            AnalysisProfile::PrePeAnySizeDirectory,
        )?
        .publish()?;
        assert_eq!(again.artifact_id, saved.artifact_id);
        Ok(())
    }

    /// A sweep graph is stored in the compact encoding and read from the
    /// container alone: with the input snapshot gone or changed, the reader
    /// returns the bytes of the graph's own pack file, as a pack-file store
    /// written from the same analysis holds them. An encoding that does not
    /// rebuild the pinned manifest is damage, never the pin.
    #[test]
    fn a_compact_graph_is_read_without_its_input_and_only_as_its_pin() -> Result<()> {
        use crate::strings::{fixtures, import_fixture};
        // `fixtures::elf64` enters `main` at 0x400100 (its e_entry).
        const MAIN: u64 = 0x400100;
        let limits = Limits {
            max_instructions: 64,
            max_blocks: 16,
        };
        let analyze = |root: &Path, binary_id: &str| -> Result<FunctionGraph> {
            let snapshot = open_snapshot(root, binary_id)?;
            let image =
                crate::native_view::ImageSource::resolve_in_store(root, &snapshot)?.open()?;
            crate::analysis::analyze_function_with_profile(
                &image,
                MAIN,
                limits,
                AnalysisProfile::Current,
                None,
            )
        };
        let publish = |root: &Path, binary_id: &str, staged: batch_pack::Staged| -> Result<()> {
            let mut writer = batch_pack::BatchWriter::new(root, binary_id)?;
            writer.append(staged)?;
            writer.commit()?;
            Ok(())
        };
        let load = |root: &Path, binary_id: &str, pin: &str| {
            load_function_graph(root, binary_id, MAIN, Some(pin), 1 << 20, 1 << 16)
        };

        // The reference: the same analysis saved as a pack file.
        let files = fixtures::Scratch::new("compact-files");
        let binary_id = import_fixture(&files.0, &fixtures::elf64());
        let graph = analyze(&files.0, &binary_id)?;
        let saved =
            stage_function(&files.0, &binary_id, &graph, AnalysisProfile::Current)?.publish()?;
        let pack_file = fs::read(graph_pack_path(
            &function_dir(&files.0, &binary_id, MAIN)?,
            &saved.artifact_id,
        ))?;

        let intact = fixtures::Scratch::new("compact-intact");
        assert_eq!(import_fixture(&intact.0, &fixtures::elf64()), binary_id);
        let (pin, staged) =
            stage_function_batch(&intact.0, &binary_id, &graph, AnalysisProfile::Current)?;
        assert_eq!(pin, saved.artifact_id);
        let staged = staged.context("a new graph is staged")?;
        publish(&intact.0, &binary_id, staged)?;
        let stored = stored_packs(&intact.0, &binary_id, 16)?;
        assert_eq!(stored.len(), 1);
        assert!(stored[0].container && stored[0].graph);
        // The container holds the compact encoding, not the pack's JSON.
        let container = batch_pack::directory(&intact.0, &binary_id)?;
        let located = batch_pack::find(&container, MAIN, batch_pack::Kind::Graph, Some(&pin))?;
        assert!(located[0].is_derived());
        assert!(located[0].payload_bytes() < pack_file.len() as u64 / 2);

        // Remove the snapshot: every read answers from the container.
        let snapshot = open_snapshot(&intact.0, &binary_id)?;
        let original = fs::read(&snapshot)?;
        let mut permissions = fs::metadata(&snapshot)?.permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        permissions.set_readonly(false);
        fs::set_permissions(&snapshot, permissions)?;
        fs::remove_file(&snapshot)?;
        assert!(open_snapshot(&intact.0, &binary_id).is_err());
        batch_pack::clear_caches();
        assert_eq!(
            export_function_pack(&intact.0, &binary_id, MAIN, &pin, 1 << 24)?,
            pack_file
        );
        let (loaded, loaded_id) = load(&intact.0, &binary_id, &pin)?;
        assert_eq!(loaded_id, pin);
        assert_eq!(
            serde_json::to_value(&loaded)?,
            serde_json::to_value(&graph)?
        );
        let paged = read_function_page_artifact(&intact.0, &binary_id, MAIN, 0, 1, Some(&pin))?;
        let reference = read_function_page_artifact(&files.0, &binary_id, MAIN, 0, 1, Some(&pin))?;
        assert_eq!(
            serde_json::to_value(&paged)?,
            serde_json::to_value(&reference)?
        );
        // A changed input does not change what the pin serves.
        let mut changed = original.clone();
        changed[0x100] ^= 0xff;
        fs::write(&snapshot, &changed)?;
        batch_pack::clear_caches();
        assert_eq!(load(&intact.0, &binary_id, &pin)?.1, pin);

        // The same pin over the encoding of another graph: it decodes, but
        // its manifest has another digest.
        let other = fixtures::Scratch::new("compact-mismatch");
        let other_id = import_fixture(&other.0, &fixtures::elf64());
        let mut altered = graph.clone();
        altered
            .warnings
            .push("a warning the analysis did not write".to_owned());
        let encoded = crate::graph_codec::encode(&altered)?;
        let mut encoder = batch_pack::EntryEncoder::new();
        encoder.write_column(batch_pack::COLUMN_GRAPH_STRUCTURE, &encoded.structure)?;
        encoder.write_column(batch_pack::COLUMN_BYTES, &encoded.bytes)?;
        encoder.write_column(batch_pack::COLUMN_GRAPH_TEXT, &encoded.text)?;
        encoder.write_column(batch_pack::COLUMN_EXTRA, &encoded.extra)?;
        publish(
            &other.0,
            &other_id,
            encoder.finish_derived(
                MAIN,
                batch_pack::Kind::Graph,
                derived::digest(&pin)?,
                &encoded.header(),
            ),
        )?;
        batch_pack::clear_caches();
        let error = load(&other.0, &other_id, &pin)
            .expect_err("a graph other than the pin must not be served");
        assert!(
            format!("{error:#}").contains("does not reproduce its pinned artifact ID"),
            "{error:#}"
        );
        // Nor does an unpinned lookup serve it as a graph of that function.
        batch_pack::clear_caches();
        assert!(
            cached_graph_with_profile(&other.0, &other_id, MAIN, limits, AnalysisProfile::Current)
                .map_or(true, |saved| saved.is_none())
        );

        // The analysis recipe an unreleased build stored is refused with an
        // explicit error: it cannot be read without the input.
        let recipe = fixtures::Scratch::new("compact-recipe");
        let recipe_id = import_fixture(&recipe.0, &fixtures::elf64());
        publish(
            &recipe.0,
            &recipe_id,
            batch_pack::EntryEncoder::derived(
                MAIN,
                batch_pack::Kind::Graph,
                derived::digest(&pin)?,
                &[1, 64, 16, 0],
            ),
        )?;
        batch_pack::clear_caches();
        let error = load(&recipe.0, &recipe_id, &pin).expect_err("a recipe is not a graph");
        assert!(
            format!("{error:#}").contains("analysis recipe"),
            "{error:#}"
        );
        Ok(())
    }

    #[test]
    fn compact_fh4_graph_rebuilds_its_pin_and_every_page_offline() -> Result<()> {
        use crate::analysis::{
            AnalysisStatus, ExceptionCleanup, ExceptionCleanupEvidence, PeExceptionScopeEvidence,
            PeExceptionScopeWitness, PeFh4Catch, PeFh4Evidence, PeFh4UnwindAction,
        };
        use crate::strings::{fixtures, import_fixture};

        const ENTRY: u64 = 0x1000;
        const CONTINUATION: u64 = 0x1040;
        const ACTION: u64 = 0x1400;
        let fixture = fixtures::elf64_code(&[0xc3]);
        let files = fixtures::Scratch::new("fh4-raw-graph");
        let binary_id = import_fixture(&files.0, &fixture);
        let source = open_snapshot(&files.0, &binary_id)?;
        let mut graph = crate::analysis::analyze_function(
            &crate::image::Image::open(&source)?,
            ENTRY,
            Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
        )?;
        assert_eq!(graph.blocks.len(), 1);
        assert_eq!(graph.blocks[0].instructions.len(), 1);
        let relocated = |entry| {
            let mut block = graph.blocks[0].clone();
            block.start = entry;
            block.instructions[0].address = entry;
            block
        };
        let detached = vec![relocated(ACTION), relocated(CONTINUATION)];
        let witness = |address, file_offset, bytes: &str| PeExceptionScopeWitness {
            address,
            file_offset,
            bytes: bytes.to_owned(),
        };
        graph.format = "pe".to_owned();
        graph.status = AnalysisStatus::Partial;
        graph.instruction_count = 3;
        graph.exception_cleanup = Some(Box::new(ExceptionCleanup {
            evidence: ExceptionCleanupEvidence {
                ordinary_block_count: 1,
                code_end: 0x1100,
                descriptor_file_offset: 0x100,
                descriptor_bytes: "001000000011000000200000".to_owned(),
                lsda_address: None,
                lsda_file_offset: None,
                macho_lsda_type_table: None,
                go_recovery: None,
                pe_scope_table: Some(PeExceptionScopeEvidence {
                    kind: "fh4".to_owned(),
                    language_data_address: 0x2008,
                    language_data_file_offset: 0x208,
                    language_handler_address: 0x1200,
                    handler_slot_address: None,
                    termination_callbacks: vec![],
                    witnesses: vec![witness(0x2008, 0x208, "00210000")],
                    fh4: Some(PeFh4Evidence {
                        function_info_address: 0x2100,
                        unwind_actions: vec![PeFh4UnwindAction {
                            callback_address: ACTION,
                            record: witness(0x2200, 0x400, "0600140000"),
                            body_end: Some(ACTION + 1),
                        }],
                        catch_continuations: vec![PeFh4Catch {
                            catch_function_address: 0x1500,
                            continuation_address: CONTINUATION,
                            protected_ranges: vec![ENTRY..ENTRY + 1],
                            record: witness(0x2300, 0x500, "180015000040100000"),
                        }],
                        unsupported: vec!["exception entry state is unmodeled".to_owned()],
                    }),
                }),
                call_sites: vec![],
                status: AnalysisStatus::Partial,
                call_targets: vec![],
            },
            blocks: detached,
        }));

        let mut invalid = graph.clone();
        invalid
            .exception_cleanup
            .as_mut()
            .unwrap()
            .evidence
            .ordinary_block_count = 0;
        assert!(save_function(&files.0, &binary_id, &invalid).is_err());
        assert!(
            stage_function_batch(&files.0, &binary_id, &invalid, AnalysisProfile::Current).is_err()
        );

        let pinned = save_function(&files.0, &binary_id, &graph)?.artifact_id;
        let reference = export_function_pack(&files.0, &binary_id, ENTRY, &pinned, 1 << 24)?;
        let batch = fixtures::Scratch::new("fh4-compact-graph");
        assert_eq!(import_fixture(&batch.0, &fixture), binary_id);
        let (id, staged) =
            stage_function_batch(&batch.0, &binary_id, &graph, AnalysisProfile::Current)?;
        assert_eq!(id, pinned);
        let mut writer = batch_pack::BatchWriter::new(&batch.0, &binary_id)?;
        writer.append(staged.context("compact FH4 graph was staged")?)?;
        writer.commit()?;
        let store = batch_pack::directory(&batch.0, &binary_id)?;
        let located = batch_pack::find(&store, ENTRY, batch_pack::Kind::Graph, Some(&id))?;
        assert_eq!(located.len(), 1);
        assert!(located[0].is_derived());
        let (header, _) = located[0].open(64, false)?;
        assert_eq!(header[0], indexed_graph::VERSION);

        let snapshot = open_snapshot(&batch.0, &binary_id)?;
        let mut permissions = fs::metadata(&snapshot)?.permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        permissions.set_readonly(false);
        fs::set_permissions(&snapshot, permissions)?;
        fs::remove_file(&snapshot)?;
        assert!(open_snapshot(&batch.0, &binary_id).is_err());
        batch_pack::clear_caches();

        assert_eq!(
            export_function_pack(&batch.0, &binary_id, ENTRY, &id, 1 << 24)?,
            reference
        );
        let (loaded, loaded_id) =
            load_function_graph(&batch.0, &binary_id, ENTRY, Some(&id), 64, 16)?;
        assert_eq!(loaded_id, pinned);
        assert_eq!(serde_json::to_vec(&loaded)?, serde_json::to_vec(&graph)?);
        for offset in 0..graph.block_count() {
            let a = read_function_page_artifact(&files.0, &binary_id, ENTRY, offset, 1, Some(&id))?;
            let b = read_function_page_artifact(&batch.0, &binary_id, ENTRY, offset, 1, Some(&id))?;
            assert_eq!(serde_json::to_vec(&a)?, serde_json::to_vec(&b)?);
        }
        let reference_page =
            read_function_page_artifact(&files.0, &binary_id, ENTRY, 0, 2, Some(&id))?;
        let crossing_page =
            read_function_page_artifact(&batch.0, &binary_id, ENTRY, 0, 2, Some(&id))?;
        assert_eq!(crossing_page.blocks.len(), 2);
        assert_eq!(crossing_page.next_offset, Some(2));
        assert_eq!(
            serde_json::to_vec(&crossing_page)?,
            serde_json::to_vec(&reference_page)?
        );
        assert!(load_function_graph(&batch.0, &binary_id, ENTRY, Some(&id), 2, 16).is_err());
        assert!(load_function_graph(&batch.0, &binary_id, ENTRY, Some(&id), 64, 2).is_err());
        Ok(())
    }

    #[test]
    fn arm64_compact_graphs_reopen_with_all_dispatch_analyzer_manifests() -> Result<()> {
        use crate::strings::{fixtures, import_fixture};

        let mut elf = fixtures::elf64_code(&0xd65f_03c0u32.to_le_bytes());
        elf[18..20].copy_from_slice(&183u16.to_le_bytes());
        let scratch = fixtures::Scratch::new("compact-legacy-arm64");
        let id = import_fixture(&scratch.0, &elf);
        let snapshot = open_snapshot(&scratch.0, &id)?;
        let graph = crate::analysis::analyze_function(
            &crate::image::Image::open(&snapshot)?,
            0x1000,
            Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
        )?;
        let mut pins = Vec::new();
        for (profile, version) in [
            (
                AnalysisProfile::PreBoundedDispatch,
                FUNCTION_BOUNDS_ANALYZER,
            ),
            (
                AnalysisProfile::PreExtendedDispatch,
                BOUNDED_DISPATCH_ANALYZER,
            ),
            (
                AnalysisProfile::PreGoPanicRecovery,
                EXTENDED_DISPATCH_ANALYZER,
            ),
            (
                AnalysisProfile::PreXbeKernelImports,
                GO_PANIC_RECOVERY_ANALYZER,
            ),
            // Sweeps v130 and v131: the analyzer that settles calls that do
            // not return (issue #24).
            (
                AnalysisProfile::PreElfPltExports,
                ELF_NORETURN_CLOSURE_ANALYZER,
            ),
            // `Current`: with the PLT export evidence (issue #25).
            (AnalysisProfile::Current, ELF_PLT_EXPORTS_ANALYZER),
        ] {
            let (pin, staged) = stage_function_batch(&scratch.0, &id, &graph, profile)?;
            let mut writer = batch_pack::BatchWriter::new(&scratch.0, &id)?;
            writer.append(staged.context("ARM64 graph should use the compact encoding")?)?;
            writer.commit()?;
            pins.push((pin, version));
        }
        assert_eq!(
            pins.iter()
                .map(|(pin, _)| pin)
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            pins.len()
        );
        let mut permissions = fs::metadata(&snapshot)?.permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        permissions.set_readonly(false);
        fs::set_permissions(&snapshot, permissions)?;
        fs::remove_file(&snapshot)?;
        for (pin, version) in pins {
            let (loaded, loaded_pin) =
                load_function_graph(&scratch.0, &id, graph.entry, Some(&pin), 64, 16)?;
            assert_eq!(loaded_pin, pin);
            assert!(crate::graph_codec::same_graph(&loaded, &graph, true));
            assert_eq!(
                read_function_page_artifact(&scratch.0, &id, graph.entry, 0, 16, Some(&pin))?
                    .analyzer_version,
                version
            );
        }
        Ok(())
    }

    #[test]
    fn mips_compact_graph_reopens_v53_and_v54_pins_offline() -> Result<()> {
        use crate::strings::{fixtures, import_fixture};

        let scratch = fixtures::Scratch::new("compact-mips-o32");
        let mut content = vec![0; crate::psx::HEADER_SIZE * 2];
        content[..8].copy_from_slice(crate::psx::MAGIC);
        for (offset, value) in [(0x10, 0x8001_0000_u32), (0x18, 0x8001_0000), (0x1c, 0x800)] {
            content[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        for (index, word) in [0x0c00_4004_u32, 0, 0x03e0_0008, 0, 0x03e0_0008, 0]
            .into_iter()
            .enumerate()
        {
            let offset = crate::psx::HEADER_SIZE + 4 * index;
            content[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
        }
        let id = import_fixture(&scratch.0, &content);
        let snapshot = open_snapshot(&scratch.0, &id)?;
        let image = crate::image::Image::open(&snapshot)?;
        let limits = Limits {
            max_instructions: 64,
            max_blocks: 16,
        };
        let mut pins = Vec::new();
        for (profile, version) in [
            (AnalysisProfile::PreMipsO32, MIPS_DELAY_ANALYZER),
            (AnalysisProfile::Current, MIPS_O32_ANALYZER),
        ] {
            let graph = crate::analysis::analyze_function_with_profile(
                &image,
                0x8001_0000,
                limits,
                profile,
                None,
            )?;
            let (pin, staged) = stage_function_batch(&scratch.0, &id, &graph, profile)?;
            let mut writer = batch_pack::BatchWriter::new(&scratch.0, &id)?;
            writer.append(staged.context("MIPS graph should use the compact encoding")?)?;
            writer.commit()?;
            pins.push((pin, version, graph));
        }
        drop(image);
        assert_ne!(pins[0].0, pins[1].0);
        let mut permissions = fs::metadata(&snapshot)?.permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        permissions.set_readonly(false);
        fs::set_permissions(&snapshot, permissions)?;
        fs::remove_file(&snapshot)?;
        for (pin, version, graph) in pins {
            let (loaded, loaded_pin) =
                load_function_graph(&scratch.0, &id, graph.entry, Some(&pin), 64, 16)?;
            assert_eq!(loaded_pin, pin);
            assert!(crate::graph_codec::same_graph(&loaded, &graph, true));
            assert_eq!(
                read_function_page_artifact(&scratch.0, &id, graph.entry, 0, 16, Some(&pin))?
                    .analyzer_version,
                version
            );
        }
        Ok(())
    }

    /// Time of the compact graph encoding over every graph of a swept store:
    /// what a sweep adds per graph (encode, the verifying decode and
    /// comparison) next to the JSON encoding it already does, and what a
    /// fresh read of one graph costs. Run with `ZWORD_GRAPH_BENCH=<store>,
    /// <binary id> cargo test --release --lib graph_codec_cost -- --ignored
    /// --nocapture`.
    #[test]
    #[ignore]
    fn graph_codec_cost() -> Result<()> {
        use std::time::{Duration, Instant};
        let Some(spec) = std::env::var_os("ZWORD_GRAPH_BENCH") else {
            return Ok(());
        };
        let spec = spec.to_string_lossy().into_owned();
        let (root, binary) = spec.split_once(',').context("store,binary")?;
        let root = PathBuf::from(root);
        let mut graphs = Vec::new();
        for pack in stored_packs(&root, binary, 1 << 20)? {
            if pack.graph {
                let (graph, _) = load_function_graph(
                    &root,
                    binary,
                    pack.address,
                    Some(&pack.artifact_id),
                    1 << 20,
                    1 << 16,
                )?;
                graphs.push(graph);
            }
        }
        let instructions: usize = graphs.iter().map(|graph| graph.instruction_count).sum();
        let mut times = [Duration::ZERO; 4];
        for graph in &graphs {
            let start = Instant::now();
            let encoded = encode_graph(
                &mut std::io::sink(),
                binary,
                graph,
                AnalysisProfile::Current,
            )?;
            times[0] += start.elapsed();
            let start = Instant::now();
            let compact = crate::graph_codec::encode(graph)?;
            times[1] += start.elapsed();
            let start = Instant::now();
            let decoded = crate::graph_codec::decode_unspelled(
                &compact.structure,
                &compact.bytes,
                &compact.text,
                &compact.extra,
            )?;
            times[2] += start.elapsed();
            let start = Instant::now();
            assert!(crate::graph_codec::same_graph(&decoded, graph, false));
            times[3] += start.elapsed();
            let _ = encoded;
        }
        println!(
            "{} graphs, {instructions} instructions: JSON encode {:?}, compact encode {:?}, decode {:?}, compare {:?}",
            graphs.len(),
            times[0],
            times[1],
            times[2],
            times[3]
        );
        Ok(())
    }

    fn small_graph(entry: u64, call_target: u64) -> FunctionGraph {
        FunctionGraph {
            schema_version: 1,
            exception_cleanup: None,
            stage: "disassembly".to_owned(),
            format: "elf".to_owned(),
            architecture: "x86_64".to_owned(),
            arm_mode: None,
            entry,
            limits: Limits {
                max_instructions: 100,
                max_blocks: 100,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: 0,
            blocks: (0..3)
                .map(|i| Block {
                    start: entry + i,
                    instructions: Vec::new(),
                    successors: smallvec::SmallVec::new(),
                })
                .collect(),
            call_targets: vec![call_target],
            warnings: Vec::new(),
        }
    }

    const WIDE_LIMITS: Limits = Limits {
        max_instructions: 10_000,
        max_blocks: 10_000,
    };

    /// Security review M1: a received store can hold a link in place of
    /// `functions`, of a function directory or of its lookup directory.
    /// A graph writer must not create its files behind it.
    #[test]
    fn graph_writers_do_not_follow_links_planted_below_the_object_directory() -> Result<()> {
        let binary_id = "b".repeat(64);
        for planted in ["functions", "function", "lookup"] {
            let scratch = trust::tests::scratch(&format!("graph-link-{planted}"));
            let (root, outside) = (scratch.join("store"), scratch.join("outside"));
            fs::create_dir_all(&outside)?;
            let dir = function_dir(&root, &binary_id, 0x1000)?;
            let link = match planted {
                "functions" => dir.parent().context("function directory")?.to_owned(),
                "function" => dir.clone(),
                _ => dir.join(".lookup-v1"),
            };
            private_directory_builder(true).create(link.parent().context("link parent")?)?;
            assert!(
                test_links::plant(&outside, &link),
                "this host could not create a directory link"
            );
            let refusal = save_function(&root, &binary_id, &small_graph(0x1000, 0x2000))
                .err()
                .with_context(|| format!("{planted}: the writer went through the link"))?;
            assert!(
                format!("{refusal:#}").contains("redirected"),
                "{planted}: {refusal:#}"
            );
            assert_eq!(
                fs::read_dir(&outside)?.count(),
                0,
                "{planted}: entries were created behind the link"
            );
            let _ = fs::remove_dir_all(&scratch);
        }
        Ok(())
    }

    /// The lookup lock is opened by name: a link under that name must not
    /// make the writer create or open a file somewhere else.
    #[cfg(unix)]
    #[test]
    fn the_lookup_lock_is_not_created_through_a_planted_link() -> Result<()> {
        let binary_id = "b".repeat(64);
        let scratch = trust::tests::scratch("lookup-lock-link");
        let (root, outside) = (scratch.join("store"), scratch.join("outside"));
        fs::create_dir_all(&outside)?;
        let lookup = function_dir(&root, &binary_id, 0x1000)?.join(".lookup-v1");
        private_directory_builder(true).create(&lookup)?;
        std::os::unix::fs::symlink(outside.join("created-elsewhere"), lookup.join("lock"))?;
        let refusal = save_function(&root, &binary_id, &small_graph(0x1000, 0x2000))
            .err()
            .context("the lock was opened through the link")?;
        assert!(
            format!("{refusal:#}").contains("not a regular file"),
            "{refusal:#}"
        );
        assert_eq!(fs::read_dir(&outside)?.count(), 0);
        let _ = fs::remove_dir_all(&scratch);
        Ok(())
    }

    /// Stores hold proprietary binaries: what a writer creates is for the
    /// user only. (Windows: see `private_directory_builder`.)
    #[cfg(unix)]
    #[test]
    fn imported_inputs_graphs_and_their_directories_are_private() -> Result<()> {
        use std::os::unix::fs::MetadataExt;
        let scratch = trust::tests::scratch("private-store");
        private_directory_builder(true).create(&scratch)?;
        let input = scratch.join("source.bin");
        fs::write(&input, b"a proprietary binary")?;
        let root = scratch.join("deep").join("store");
        let snapshot = snapshot_input(&input, &root, 1024)?;
        let saved = save_function(&root, &snapshot.binary_id, &small_graph(0x1000, 0x2000))?;
        let mode = |path: &Path| fs::metadata(path).map(|metadata| metadata.mode() & 0o777);
        // Read-only after publication, and never readable by others.
        assert_eq!(mode(&snapshot.path)?, 0o400);
        assert_eq!(mode(Path::new(&saved.manifest_path))?, 0o600);
        let mut pending = vec![root.clone()];
        while let Some(directory) = pending.pop() {
            assert_eq!(mode(&directory)?, 0o700, "{}", directory.display());
            for entry in fs::read_dir(&directory)? {
                let entry = entry?;
                if entry.file_type()?.is_dir() {
                    pending.push(entry.path());
                } else {
                    assert_eq!(
                        mode(&entry.path())? & 0o077,
                        0,
                        "{}",
                        entry.path().display()
                    );
                }
            }
        }
        let _ = fs::remove_dir_all(&scratch);
        Ok(())
    }

    #[cfg(windows)]
    fn grant_world_read_to_directory(path: &Path) -> Result<()> {
        let output = std::process::Command::new("icacls")
            .arg(path)
            .arg("/grant")
            .arg("*S-1-1-0:(OI)(CI)(R)")
            .output()?;
        ensure!(
            output.status.success(),
            "icacls failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    }

    #[cfg(windows)]
    fn grant_world_read_to_file(path: &Path) -> Result<()> {
        let output = std::process::Command::new("icacls")
            .arg(path)
            .arg("/grant")
            .arg("*S-1-1-0:(R)")
            .output()?;
        ensure!(
            output.status.success(),
            "icacls failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn local_public_graph_cache_is_a_miss_but_received_remains_labelled() -> Result<()> {
        let scratch = trust::tests::scratch("windows-local-cache-dir");
        fs::create_dir(&scratch)?;
        let root = scratch.join("store");
        let binary_id = "b".repeat(64);
        let graph = small_graph(0x1000, 0x2000);
        let saved = save_function(&root, &binary_id, &graph)?;
        assert!(cached_function(&root, &binary_id, graph.entry, graph.limits)?.is_some());
        let dir = PathBuf::from(&saved.manifest_path)
            .parent()
            .context("manifest has no directory")?
            .to_owned();
        grant_world_read_to_directory(&dir)?;
        assert!(cached_function(&root, &binary_id, graph.entry, graph.limits)?.is_none());
        for refused in [
            stored_packs(&root, &binary_id, 16).map(|_| ()),
            saved_function_count(&root, &binary_id, 16).map(|_| ()),
        ] {
            let refusal = refused.err().context("public Local inventory was served")?;
            ensure!(
                refusal.downcast_ref::<trust::UnsafeLocalCache>().is_some(),
                "unexpected refusal: {refusal:#}"
            );
        }
        let refused = load_function_graph(
            &root,
            &binary_id,
            graph.entry,
            Some(&saved.artifact_id),
            100,
            100,
        )
        .err()
        .context("public Local graph was served")?;
        ensure!(
            refused.downcast_ref::<trust::UnsafeLocalCache>().is_some(),
            "unexpected refusal: {refused:#}"
        );
        trust::register_store(&root, trust::Origin::Received)?;
        assert!(!trust::provenance(&root).authenticated);
        assert!(cached_function(&root, &binary_id, graph.entry, graph.limits)?.is_some());
        assert!(!stored_packs(&root, &binary_id, 16)?.is_empty());
        assert_eq!(saved_function_count(&root, &binary_id, 16)?.0, 1);
        load_function_graph(
            &root,
            &binary_id,
            graph.entry,
            Some(&saved.artifact_id),
            100,
            100,
        )?;
        fs::remove_dir_all(scratch)?;
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn local_public_graph_file_is_not_a_cache_hit() -> Result<()> {
        let scratch = trust::tests::scratch("windows-local-cache-file");
        fs::create_dir(&scratch)?;
        let root = scratch.join("store");
        let binary_id = "b".repeat(64);
        let graph = small_graph(0x1000, 0x2000);
        let saved = save_function(&root, &binary_id, &graph)?;
        grant_world_read_to_file(Path::new(&saved.manifest_path))?;
        assert!(cached_function(&root, &binary_id, graph.entry, graph.limits)?.is_none());
        let refused = read_function_page_artifact(
            &root,
            &binary_id,
            graph.entry,
            0,
            1,
            Some(&saved.artifact_id),
        )
        .err()
        .context("public Local graph file was served")?;
        ensure!(
            refused.downcast_ref::<trust::UnsafeLocalCache>().is_some(),
            "unexpected refusal: {refused:#}"
        );
        fs::remove_dir_all(scratch)?;
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn local_public_lookup_file_is_refused_and_received_lookup_remains_readable() -> Result<()> {
        let scratch = trust::tests::scratch("windows-local-lookup-file");
        fs::create_dir(&scratch)?;
        let root = scratch.join("store");
        let binary_id = "b".repeat(64);
        let graph = small_graph(0x1000, 0x2000);
        let saved = save_function(&root, &binary_id, &graph)?;
        let dir = PathBuf::from(&saved.manifest_path)
            .parent()
            .context("manifest has no directory")?
            .to_owned();
        let lookup = dir.join(".lookup-v1");
        ensure_function_directory(&dir, &lookup)?;
        let record = LookupRecord {
            stamp: LookupStamp {
                generation: None,
                modified: SystemTime::UNIX_EPOCH,
            },
            binary_id: binary_id.clone(),
            address: graph.entry,
            analyzer_version: "test".to_owned(),
            loader_profile: "test".to_owned(),
            requested: None,
            artifact_id: saved.artifact_id,
        };
        write_lookup(&lookup, "hint", &record)?;
        let hint = lookup.join("hint");
        read_lookup(&hint)?;
        grant_world_read_to_file(&hint)?;
        let refused = read_lookup(&hint)
            .err()
            .context("public Local hint was read")?;
        ensure!(
            refused.downcast_ref::<trust::UnsafeLocalCache>().is_some(),
            "unexpected refusal: {refused:#}"
        );
        trust::register_store(&root, trust::Origin::Received)?;
        assert!(!trust::provenance(&root).authenticated);
        read_lookup(&hint)?;
        fs::remove_dir_all(scratch)?;
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn local_public_child_origin_refuses_explicit_pin() -> Result<()> {
        let scratch = trust::tests::scratch("windows-local-child-origin");
        fs::create_dir(&scratch)?;
        let root = scratch.join("store");
        let origin = serde_json::json!({"source": "fixture"});
        let id = save_child_origin(&root, &origin)?;
        let path = root
            .join("origins")
            .join(&id[..2])
            .join(format!("{id}.json"));
        grant_world_read_to_file(&path)?;
        let refused = read_child_origin(&root, &id)
            .err()
            .context("public Local child origin was served")?;
        ensure!(
            refused.downcast_ref::<trust::UnsafeLocalCache>().is_some(),
            "unexpected refusal: {refused:#}"
        );
        trust::register_store(&root, trust::Origin::Received)?;
        assert_eq!(read_child_origin(&root, &id)?, origin);
        fs::remove_dir_all(scratch)?;
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn public_nonempty_staging_refuses_transient_key_bytes() -> Result<()> {
        let scratch = trust::tests::scratch("windows-public-staging");
        fs::create_dir(&scratch)?;
        let source = scratch.join("source.bin");
        fs::write(&source, b"private key material")?;
        let root = scratch.join("store");
        let staging = store_directory(&root, &["staging"], true)?;
        fs::write(staging.join("existing"), b"fixture")?;
        grant_world_read_to_directory(&staging)?;
        assert!(store_directory(&root, &["staging"], false).is_ok());
        let refusal = transient_input_from_file(File::open(&source)?, &root, 1024)
            .err()
            .context("public staging was admitted")?;
        ensure!(format!("{refusal:#}").contains("public ACL"), "{refusal:#}");
        assert_eq!(fs::read_dir(&staging)?.count(), 1);
        fs::remove_dir_all(scratch)?;
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn empty_public_staging_is_repaired_before_transient_bytes() -> Result<()> {
        let scratch = trust::tests::scratch("windows-empty-public-staging");
        fs::create_dir(&scratch)?;
        let source = scratch.join("source.bin");
        fs::write(&source, b"private key material")?;
        let root = scratch.join("store");
        let staging = store_directory(&root, &["staging"], true)?;
        grant_world_read_to_directory(&staging)?;
        let captured = transient_input_from_file(File::open(&source)?, &root, 1024)?;
        crate::windows_path_trust::windows_profile::verify_confidential_directory(&staging)?;
        crate::windows_path_trust::windows_profile::verify_private_file(&File::open(
            captured.path(),
        )?)?;
        assert_eq!(fs::read(captured.path())?, b"private key material");
        let child = Materialization::new(&root)?;
        crate::windows_path_trust::windows_profile::verify_confidential_directory(
            child.directory(),
        )?;
        fs::write(child.directory().join("laid-out"), b"layout bytes")?;
        crate::windows_path_trust::windows_profile::verify_private_file(&File::open(
            child.directory().join("laid-out"),
        )?)?;
        drop(child);
        drop(captured);
        fs::remove_dir_all(scratch)?;
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn public_nonempty_function_directory_refuses_graph_write() -> Result<()> {
        let scratch = trust::tests::scratch("windows-public-function");
        fs::create_dir(&scratch)?;
        let root = scratch.join("store");
        let binary_id = "b".repeat(64);
        let dir = function_dir(&root, &binary_id, 0x1000)?;
        ensure_store_directory(&root, &dir)?;
        fs::write(dir.join("existing"), b"fixture")?;
        grant_world_read_to_directory(&dir)?;
        let refusal = save_function(&root, &binary_id, &small_graph(0x1000, 0x2000))
            .err()
            .context("public function directory was admitted")?;
        ensure!(format!("{refusal:#}").contains("public ACL"), "{refusal:#}");
        assert_eq!(fs::read_dir(&dir)?.count(), 1);
        fs::remove_dir_all(scratch)?;
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn add_inherited_read_acl(path: &Path) -> Result<()> {
        let output = std::process::Command::new("chmod")
            .arg("+a")
            .arg("_www allow read,file_inherit")
            .arg(path)
            .output()?;
        ensure!(
            output.status.success(),
            "adding test ACL: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn inherited_read_acl_refuses_snapshot_before_secret_bytes() -> Result<()> {
        let scratch = trust::tests::scratch("mac-private-snapshot-acl");
        private_directory_builder(true).create(&scratch)?;
        let source = scratch.join("source.bin");
        fs::write(&source, b"private input")?;
        let root = scratch.join("store");
        let staging = store_directory(&root, &["staging"], true)?;
        add_inherited_read_acl(&staging)?;
        ensure!(snapshot_input(&source, &root, 1024).is_err());
        ensure!(fs::read_dir(&staging)?.next().is_none());
        fs::remove_dir_all(scratch)?;
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn inherited_read_acl_refuses_graph_before_analysis_bytes() -> Result<()> {
        let scratch = trust::tests::scratch("mac-private-graph-acl");
        private_directory_builder(true).create(&scratch)?;
        let source = scratch.join("source.bin");
        fs::write(&source, b"private input")?;
        let root = scratch.join("store");
        let snapshot = snapshot_input(&source, &root, 1024)?;
        let graph = small_graph(0x1000, 0x2000);
        let directory = function_dir(&root, &snapshot.binary_id, graph.entry)?;
        ensure_store_directory(&root, &directory)?;
        add_inherited_read_acl(&directory)?;
        ensure!(save_function(&root, &snapshot.binary_id, &graph).is_err());
        ensure!(fs::read_dir(&directory)?.next().is_none());
        fs::remove_dir_all(scratch)?;
        Ok(())
    }

    /// Security review M5: every request for an ID hashed every file named
    /// like a snapshot candidate, in full, again.
    #[test]
    fn snapshot_candidates_that_are_not_the_input_are_hashed_once() -> Result<()> {
        let scratch = trust::tests::scratch("snapshot-candidates");
        private_directory_builder(true).create(&scratch)?;
        let input = scratch.join("source.bin");
        fs::write(&input, b"the real input")?;
        let root = scratch.join("store");
        let snapshot = snapshot_input(&input, &root, 1024)?;
        let id = snapshot.binary_id.clone();
        let object = snapshot
            .path
            .parent()
            .context("object directory")?
            .to_owned();
        let padding: Vec<PathBuf> = (0..4_u8)
            .map(|n| object.join(format!("input-{n}.bin")))
            .collect();
        for (n, path) in padding.iter().enumerate() {
            private_file_options()
                .open(path)?
                .write_all(&vec![n as u8; 4096])?;
        }
        // With the record this installation wrote, the input is found
        // without hashing the padding: none of it is remembered as tried.
        assert_eq!(open_snapshot(&root, &id)?, snapshot.path);
        let stamp = |path: &Path| fs::symlink_metadata(path).map(|m| MismatchStamp::of(&m));
        for path in &padding {
            assert!(!known_mismatch(path, &id, &stamp(path)?));
        }
        // A limit below a candidate's size is reported, not passed over.
        let refusal = open_snapshot_with_max_bytes(&root, &id, Some(8))
            .err()
            .context("oversized candidates were read")?;
        assert!(
            refusal.to_string().contains("exceed the input size limit"),
            "{refusal:#}"
        );
        // Without the input, each padding file is hashed, fails, and is
        // remembered for as long as its size and times stay the same.
        let mut permissions = fs::metadata(&snapshot.path)?.permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        permissions.set_readonly(false);
        fs::set_permissions(&snapshot.path, permissions)?;
        fs::remove_file(&snapshot.path)?;
        assert!(open_snapshot(&root, &id).is_err());
        for path in &padding {
            assert!(
                known_mismatch(path, &id, &stamp(path)?),
                "{}",
                path.display()
            );
        }
        assert!(open_snapshot(&root, &id).is_err());
        // A remembered mismatch never hides a file that has changed: the
        // input restored under a candidate name is found and verified.
        fs::write(&padding[2], b"the real input")?;
        assert!(!known_mismatch(&padding[2], &id, &stamp(&padding[2])?));
        assert_eq!(open_snapshot(&root, &id)?, padding[2]);
        let _ = fs::remove_dir_all(&scratch);
        Ok(())
    }

    /// Security review MCP-L4: the default store lies inside the default
    /// import root, so a single-file import could read store files raw.
    #[test]
    fn a_file_import_can_exclude_the_store_inside_the_import_root() -> Result<()> {
        let scratch = trust::tests::scratch("import-excludes-store");
        let imports = scratch.join("imports");
        let store = imports.join(".zword");
        let objects = store.join("objects");
        fs::create_dir_all(&objects)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for directory in [&store, &objects] {
                fs::set_permissions(directory, fs::Permissions::from_mode(0o700))?;
            }
        }
        fs::write(objects.join("record"), b"stored")?;
        fs::write(imports.join("sample.bin"), b"input")?;
        let imports = imports.canonicalize()?;
        let store = imports.join(".zword");
        let anchor = ImportRootAnchor::new(&imports)?;
        let inside = store.join("objects").join("record");
        // Before: the plain policy admits it.
        anchor.resolve_file(&inside)?;
        let refusal = anchor
            .resolve_file_outside_store(&inside, &store)
            .err()
            .context("a store file was admitted as an import")?;
        assert!(
            format!("{refusal:#}").contains("snapshot store"),
            "{refusal:#}"
        );
        anchor.resolve_file_outside_store(&imports.join("sample.bin"), &store)?;
        anchor.resolve_file_outside_store(&imports.join("sample.bin"), &scratch.join("absent"))?;
        let _ = fs::remove_dir_all(&scratch);
        Ok(())
    }

    #[test]
    fn a_store_appearing_during_import_is_reopened_for_exclusion() -> Result<()> {
        let scratch = trust::tests::scratch("import-store-appearance");
        fs::create_dir(&scratch)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&scratch, fs::Permissions::from_mode(0o700))?;
        }
        let scratch = scratch.canonicalize()?;
        let imports = scratch.join("imports");
        fs::create_dir(&imports)?;
        let source = imports.join("sample.bin");
        fs::write(&source, b"input")?;
        let anchor = ImportRootAnchor::new(&imports)?;
        // A concurrent request's first write creates the store, either after
        // this resolution failed to open it or after it resolved without one.
        let steps = [
            #[cfg(not(target_os = "macos"))]
            StoreExclusionStep::OpenFailed,
            StoreExclusionStep::ResolvedWithoutStore,
        ];
        for (index, appears_at) in steps.into_iter().enumerate() {
            let store = imports.join(format!("store-{index}"));
            let private = store.join("private.bin");
            let mut appearances = 0;
            let (resolved, _) = anchor
                .resolve_file_outside_store_with(&source, &store, |step| {
                    if step != appears_at || appearances > 0 {
                        return;
                    }
                    appearances += 1;
                    fs::create_dir(&store).expect("create the store during resolution");
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        fs::set_permissions(&store, fs::Permissions::from_mode(0o700))
                            .expect("make the store private");
                    }
                    fs::write(&private, b"stored").expect("write a store file");
                })
                .with_context(|| format!("store created at {appears_at:?}"))?;
            assert_eq!(appearances, 1, "{appears_at:?}");
            assert_eq!(resolved, source, "{appears_at:?}");
            let refusal = anchor
                .resolve_file_outside_store(&private, &store)
                .err()
                .with_context(|| {
                    format!("store content was admitted after the retry ({appears_at:?})")
                })?;
            assert!(
                format!("{refusal:#}").contains("snapshot store"),
                "{appears_at:?}: {refusal:#}"
            );
        }
        drop(anchor);
        fs::remove_dir_all(scratch)?;
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn an_import_handle_is_discarded_if_its_parent_becomes_the_store() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;

        let scratch = trust::tests::scratch("import-store-rebind");
        fs::create_dir(&scratch)?;
        fs::set_permissions(&scratch, fs::Permissions::from_mode(0o700))?;
        let scratch = scratch.canonicalize()?;
        let imports = scratch.join("imports");
        fs::create_dir(&imports)?;
        let slot = imports.join("slot");
        fs::create_dir(&slot)?;
        fs::set_permissions(&slot, fs::Permissions::from_mode(0o700))?;
        let source = slot.join("private.bin");
        fs::write(&source, b"private")?;
        let store = imports.join("store");
        let anchor = ImportRootAnchor::new(&imports)?;
        anchor
            .resolve_file_outside_store_with(&source, &store, |step| {
                if step == StoreExclusionStep::ResolvedWithoutStore {
                    fs::rename(&slot, &store).expect("move the resolved file under the store");
                }
            })
            .err()
            .context("a file moved into the store was admitted")?;
        assert!(store.join("private.bin").exists());
        assert!(
            anchor
                .resolve_file_outside_store(&store.join("private.bin"), &store)
                .is_err()
        );
        fs::remove_dir_all(scratch)?;
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn a_trusted_store_alias_reopens_for_exclusion_after_creation() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;

        let scratch = trust::tests::scratch("mac-store-alias-exclusion");
        fs::create_dir(&scratch)?;
        fs::set_permissions(&scratch, fs::Permissions::from_mode(0o700))?;
        let scratch = scratch.canonicalize()?;
        let imports = scratch.join("imports");
        fs::create_dir(&imports)?;
        let alias = scratch.join("alias");
        std::os::unix::fs::symlink(&imports, &alias)?;
        let source = imports.join("sample.bin");
        fs::write(&source, b"sample")?;
        let anchor = ImportRootAnchor::new(&imports)?;
        let spelled_store = alias.join("store");
        anchor.resolve_file_outside_store(&source, &spelled_store)?;

        let store = imports.join("store");
        let private = store.join("private.bin");
        let mut appearances = 0;
        anchor.resolve_file_outside_store_with(&source, &spelled_store, |_| {
            appearances += 1;
            fs::create_dir(&store).expect("create the store through the alias");
            fs::set_permissions(&store, fs::Permissions::from_mode(0o700))
                .expect("make the store private");
            fs::write(&private, b"store data").expect("write a store file");
        })?;
        assert_eq!(appearances, 1);
        anchor.resolve_file_outside_store(&source, &spelled_store)?;
        let refused = anchor
            .resolve_file_outside_store(&private, &spelled_store)
            .err()
            .context("store content was admitted through a trusted alias")?;
        ensure!(
            format!("{refused:#}").contains("snapshot store"),
            "unexpected store exclusion error: {refused:#}"
        );

        let shared = scratch.join("shared");
        fs::create_dir(&shared)?;
        fs::set_permissions(&shared, fs::Permissions::from_mode(0o777))?;
        std::os::unix::fs::symlink(&imports, shared.join("alias"))?;
        let untrusted = shared.join("alias/store");
        ensure!(
            anchor
                .resolve_file_outside_store(&source, &untrusted)
                .is_err(),
            "an alias in a nonsticky writable parent was trusted"
        );
        fs::remove_dir_all(scratch)?;
        Ok(())
    }

    /// Security review L11: an ID has one spelling.
    #[test]
    fn a_binary_id_is_lowercase_hexadecimal_only() {
        assert!(validate_binary_id(&"0123456789abcdef".repeat(4)).is_ok());
        for refused in [
            "0123456789ABCDEF".repeat(4),
            "0123456789abcdeF".repeat(4),
            "g".repeat(64),
            "a".repeat(63),
            "a".repeat(65),
            format!("{}/", "a".repeat(63)),
        ] {
            assert!(validate_binary_id(&refused).is_err(), "{refused}");
        }
    }

    /// Security review H1(b): a store this installation did not produce can
    /// hold fabricated graphs filed under a real binary ID, every hash in
    /// agreement. By default they are served and the store's provenance
    /// says what they are; under the recompute policy they are not served
    /// at all, and only what this process computes is.
    #[test]
    fn graphs_of_a_received_store_are_labelled_or_recomputed_never_verified() -> Result<()> {
        let scratch = trust::tests::scratch("received-graphs");
        let binary_id = "c".repeat(64);
        // The store as it arrives: already filled when first opened here.
        let received = scratch.join("received");
        private_directory_builder(true).create(received.join("objects"))?;
        let planted = save_function(&received, &binary_id, &small_graph(0x1000, 0xbad))?;
        // A store this installation creates, written before the policy is
        // chosen, so that nothing in it is attested by this process.
        let local = scratch.join("local");
        let own = save_function(&local, &binary_id, &small_graph(0x5000, 0x7777))?;
        assert_eq!(trust::origin(&local), trust::Origin::Local);

        assert_eq!(trust::origin(&received), trust::Origin::Unknown);
        let label = trust::provenance(&received);
        assert!(!label.authenticated);
        assert_eq!(
            label.cache_label,
            "cached, unauthenticated: integrity-checked only"
        );
        let served = cached_function(&received, &binary_id, 0x1000, WIDE_LIMITS)?
            .context("the default policy serves and labels")?;
        assert_eq!(served.artifact_id, planted.artifact_id);

        let guard = trust::tests::recompute_policy();
        assert!(
            cached_function(&received, &binary_id, 0x1000, WIDE_LIMITS)?.is_none(),
            "an unauthenticated graph was served as a cache hit"
        );
        for refused in [
            read_function_page_artifact(
                &received,
                &binary_id,
                0x1000,
                0,
                1,
                Some(&planted.artifact_id),
            ),
            read_function_page(&received, &binary_id, 0x1000, 0, 1),
        ] {
            let refusal = refused.err().context("an unauthenticated graph was read")?;
            let refusal = refusal
                .downcast_ref::<trust::UnauthenticatedCache>()
                .with_context(|| format!("another error: {refusal:#}"))?;
            assert_eq!(refusal.origin, trust::Origin::Unknown);
        }
        // The caller analyses the input again; what it computes is served.
        let computed = save_function(&received, &binary_id, &small_graph(0x1000, 0x2000))?;
        assert_ne!(computed.artifact_id, planted.artifact_id);
        let page = read_function_page_artifact(
            &received,
            &binary_id,
            0x1000,
            0,
            3,
            Some(&computed.artifact_id),
        )?;
        assert_eq!(page.call_targets, vec![0x2000]);
        if let Some(found) = cached_function(&received, &binary_id, 0x1000, WIDE_LIMITS)? {
            assert_eq!(found.artifact_id, computed.artifact_id);
        }
        // The planted graph stays refused, and a store this installation
        // created is served as before.
        assert!(
            load_function_graph(
                &received,
                &binary_id,
                0x1000,
                Some(&planted.artifact_id),
                100,
                100
            )
            .is_err()
        );
        let cached = cached_function(&local, &binary_id, 0x5000, WIDE_LIMITS)?
            .context("a store this installation created was not served")?;
        assert_eq!(cached.artifact_id, own.artifact_id);
        read_function_page_artifact(&local, &binary_id, 0x5000, 0, 1, Some(&own.artifact_id))?;
        drop(guard);
        let _ = fs::remove_dir_all(&scratch);
        Ok(())
    }

    /// A pinned Mach-O AArch64 graph whose call target is a verified ARC
    /// import stub selects the ARC row a fresh decompile selects with the
    /// image's callees, not row 83, which the selection without callees
    /// reaches for a call-bearing Mach-O graph.
    #[test]
    fn a_pinned_macho_graph_with_an_arc_callee_keeps_its_arc_row() -> Result<()> {
        use crate::analysis::InstructionRecord;
        use crate::decompile::profile;

        let root = std::env::temp_dir().join(format!(
            "zword-store-arc-pin-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
        ));
        let binary_id = "c".repeat(64);
        let record =
            |address: u64, bytes: &str, text: &str, flow: &str, next: &[u64]| InstructionRecord {
                address,
                size: 4,
                bytes: crate::analysis::RecordBytes::from_hex(&bytes.to_owned()).unwrap(),
                text: text.to_owned(),
                flow: flow.to_owned().into(),
                successors: next.into(),
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            };
        let graph = FunctionGraph {
            schema_version: 1,
            exception_cleanup: None,
            stage: "reachable_disassembly".to_owned(),
            format: "macho".to_owned(),
            architecture: "aarch64".to_owned(),
            arm_mode: None,
            entry: 0x1000,
            limits: Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Verified,
            instruction_count: 2,
            blocks: vec![Block {
                start: 0x1000,
                instructions: vec![
                    record(0x1000, "00200094", "bl 0x9000", "call", &[0x1004]),
                    record(0x1004, "c0035fd6", "ret", "return", &[]),
                ],
                successors: smallvec::SmallVec::new(),
            }],
            call_targets: vec![0x9000],
            warnings: Vec::new(),
        };
        crate::decompile::callees::prime_macho_arc_stub_for_tests(
            &root,
            &binary_id,
            0x9000,
            "_objc_retain_x2",
        );
        let callees = crate::decompile::callees::for_binary(&root, &binary_id, None);
        let fresh = profile::with_objc_messages_for_graph(
            profile::for_graph_with_callees(profile::current(), &graph, callees.as_ref()),
            &graph,
        );
        // Without callees the call-bearing Mach-O graph reaches row 83.
        assert_eq!(
            profile::base_profile_id(profile::for_graph(profile::current(), &graph).id),
            profile::SYSTEM_FLOAT_VALUES_PROFILE
        );
        assert!(
            profile::has_objc_arc_register_profile(fresh.id),
            "{}",
            fresh.id
        );
        let saved = save_function(&root, &binary_id, &graph)?;
        for complete_base in [false, true] {
            let pinned = pinned_graph_semantic_profile(
                &root,
                &binary_id,
                0x1000,
                &saved.artifact_id,
                complete_base,
            )?;
            assert!(
                profile::has_objc_arc_register_profile(pinned.id),
                "complete base {complete_base}: {:#x} selected, {:#x} fresh",
                pinned.id,
                fresh.id
            );
            assert_eq!(
                profile::base_profile_id(pinned.id),
                profile::base_profile_id(fresh.id)
            );
        }
        let _ = fs::remove_dir_all(&root);
        Ok(())
    }
}
