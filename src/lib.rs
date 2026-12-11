// `unsafe` is denied for the whole package by `[lints.rust]` in Cargo.toml.
// Test builds are exempt: the emulator tests run fixed instruction bytes on
// the host CPU and the import-path tests call libc to set up fixtures.
#![cfg_attr(test, allow(unsafe_code))]
// Shared test fixtures are included with `#[path]` by more than one test
// module in this crate; each inclusion is a distinct module by design.
#![cfg_attr(test, allow(clippy::duplicate_mod))]

/// With the `mimalloc` feature, mimalloc is the global allocator of every
/// zword executable. Allocation is a quarter to a third of a whole-binary
/// sweep's cycles under the system allocator (benchmarks/results/
/// speed-profile-1); mimalloc cuts sweep CPU by 10 to 17% and raises peak
/// RSS by 24 to 46% (speed-batch7), so it is off by default. It is compiled
/// from the C source vendored in `libmimalloc-sys`, with no network access
/// at build time. Analysis output does not depend on the allocator. The
/// fuzz crate does not enable the feature, so the sanitizers see every
/// allocation there.
#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// The version that is part of every stored identity: the analyzer version
/// in a manifest, the name of a semantic cache entry, a graph analyzer name
/// and a sweep profile name. An artifact ID is a digest over these, so it
/// changes with this string.
///
/// A build of the package uses the package version. The unit tests of this
/// library use `RECORDED_UNDER` instead, the package version their recorded
/// artifact IDs, sweep keys and manifests were made with, so those tests
/// compare real IDs whatever the package version is now. The names are
/// compile-time constants joined with `concat!`, which is why the version
/// is chosen here and not passed to each derivation as an argument.
/// `a_real_build_names_its_artifacts_after_the_package_version` in
/// `tests/sweep_run_to_completion.rs` checks the names a real build stores.
#[cfg(not(test))]
macro_rules! identity_version {
    () => {
        env!("CARGO_PKG_VERSION")
    };
}
#[cfg(test)]
macro_rules! identity_version {
    () => {
        "0.1.0"
    };
}

/// The package version the recorded artifact IDs in this library's unit
/// tests were made with. Changing it invalidates every one of them.
#[cfg(test)]
pub(crate) const RECORDED_UNDER: &str = identity_version!();

mod aarch64;
mod aarch64_jump_table;
pub mod aea;
pub mod aea_crypto;
pub mod aea_reader;
pub mod analysis;
pub mod android_jni;
pub mod android_jni_ioctl;
pub mod android_jni_render;
pub mod android_resource_store;
pub mod android_resources;
pub mod apfs;
pub mod apfs_file;
pub mod apple_archive;
pub mod ar_archive;
mod arm32;
pub mod artifact;
pub mod batch_pack;
pub mod callee_effects;
#[cfg(target_os = "macos")]
pub mod macos_path_trust;
// Uses FFI the standard library does not cover (SUP-A1).
#[allow(unsafe_code)]
pub mod capsule;
pub mod catalog;
mod cell_decode;
mod cell_ppu;
mod cell_spu;
mod cil_pseudocode;
pub mod cil_pseudocode_store;
pub mod cil_store;
pub mod cil_sweep;
pub mod clr;
pub mod coff_obj;
pub mod cryptex;
pub mod cryptex_agent;
mod dalvik_calls;
mod dalvik_exceptions;
mod dalvik_float;
mod dalvik_flow;
mod dalvik_pseudocode;
mod dalvik_refs;
pub mod decmpfs;
pub mod decomp_store;
pub mod decompile;
pub mod demangle_msvc;
pub mod demangle_swift;
pub mod dex;
pub mod dex_pseudocode_store;
pub mod dex_store;
pub mod dex_sweep;
pub mod discovery;
pub mod dmg;
mod dyld_analysis;
pub mod dyld_cache;
pub mod dyld_cli;
pub mod dyld_code;
pub mod dyld_inplace;
pub mod dyld_macho;
pub mod dyld_meta;
pub mod dyld_objc;
pub mod dyld_query;
pub mod dyld_reader;
pub mod dyld_slide;
pub mod dyld_sparse;
pub mod dyld_symbols;
pub mod dyld_view;
mod dyld_warm;
pub mod elf_rel;
pub mod fileset_view;
pub mod function_definitions;
pub mod function_index;
mod go_moduledata;
pub mod go_pclntab;
mod go_pe;
mod graph_codec;
pub mod hfs;
pub mod ident;
pub mod image;
pub mod img4;
pub mod img4_decode;
// Apple boot-chain, SEP and platform firmware formats.
pub mod build_manifest;
pub mod build_manifest_plist;
pub mod devicetree;
pub mod firmware_base;
pub mod iboot;
pub mod iboot_symbols;
pub mod im4m;
mod im4m_der;
mod im4m_digest;
pub mod img4_crypt;
mod img4_crypt_aes;
pub mod instruction_window;
mod io_stats;
pub mod ipsw;
pub mod ir;
pub mod iso9660;
pub mod isolation;
pub mod jump_table;
pub mod jvm;
mod jvm_archive;
mod jvm_dynamic;
mod jvm_ops;
mod jvm_pseudocode;
pub mod jvm_store;
pub mod jvm_sweep;
pub mod kernel_fixups;
pub mod kernel_query;
pub mod kernel_symbols;
pub mod kernelcache;
mod leb128;
mod libid;
mod line_codec;
pub mod lookup;
pub mod lzbitmap;
pub mod lzvn;
pub mod macho_fileset;
pub mod macho_fixups;
mod macho_unwind;
pub mod mcp_json;
mod mips;
mod mips_ir;
pub mod orbis_pkg;
pub mod playstation_pkg;
pub mod playstation_sfo;
mod prospero_fixups;
pub mod ps_tim;
pub mod ps_vag;
mod psx;
pub mod xa_audio;
// Objective-C and Swift metadata (objc-swift track).
/// Saved annotations (batch 10, track annot).
pub mod annotations;
/// C++ class recovery (batch 10b, track cpp).
pub mod classes;
pub mod data_refs;
pub mod emulate;
pub mod macho_meta;
pub mod macho_meta_query;
pub mod macho_slice_view;
pub mod native_preview;
pub mod native_view;
mod nav_file;
mod nav_format;
pub mod objc;
pub mod objc_types;
pub mod onecall;
pub mod overlay;
pub mod pbzx;
pub mod pbzx_xz;
pub mod pe_header;
pub mod pe_import_calls;
pub mod pe_metadata;
pub mod pe_resource_links;
pub mod pe_resources;
pub mod quick_refs;
mod r5900;
pub mod raw_firmware;
pub mod raw_firmware_cli;
#[cfg(test)]
mod recursion_probe;
pub mod references;
mod riscv;
mod riscv_ir;
mod riscv_jump_table;
pub mod rtkit;
pub mod secret;
mod selector_trace;
mod semantic_pack;
pub mod sep;
pub mod slb2;
pub mod snapshot_verify;
// Uses FFI the standard library does not cover (SUP-A1).
#[allow(unsafe_code)]
pub mod source_index;
mod source_rust;
pub mod source_symbols;
pub mod ssa;
// Uses FFI the standard library does not cover (SUP-A1).
#[allow(unsafe_code)]
pub mod store;
pub mod strings;
pub mod sweep;
mod sweep_results;
pub mod swift;
pub mod symbols;
pub mod thread_starts;
mod thumb_it;
pub mod trustcache;
mod unwind_fragments;
pub mod wasm;
mod wasm_pseudocode;
mod wasm_scalar;
pub mod wasm_store;
pub mod wasm_sweep;
// The principal rules and the operator override compile everywhere; the
// checks themselves are Windows only.
pub mod windows_path_trust;
pub mod x86_32_abi;
pub mod xbe;
pub mod xdvdfs;
pub mod xnu_plist;
pub mod xnu_tables;
// Code and data search (batch 10, search track).
pub mod search;

// Comparing two builds (batch 10 diff track).
pub mod bindiff;
// IDA and Ghidra interchange (batch 10, interop track).
pub mod interop;
// Types and debug info (batch 10, types track).
pub mod types;

// A client of a live debug server (batch 10b, debug track).
pub mod debugger;
// More processors: PowerPC (batch 10b, procs track).
mod power;
mod power_ir;

// Patching a binary (batch 10b, patch track).
// Uses FFI the standard library does not cover (SUP-A1).
#[allow(unsafe_code)]
pub mod patch;
// More processors: SPARC (batch 10b, sparcetc track).
mod sparc;
mod sparc_ir;
// More processors: AVR (batch 10b, sparcetc track).
mod avr;
mod avr_ir;
// More processors: Xtensa (batch 10b, sparcetc track).
mod xtensa;
mod xtensa_ir;
// More processors: big-endian MIPS, 32 and 64 bit (batch 10b, mipsbe track).
mod mips64;
mod mips64_ir;
// Library function signatures (batch 10b, libsig track).
pub mod libsig;
// Text inside long string runs (batch 12, losses track).
pub mod string_runs;
