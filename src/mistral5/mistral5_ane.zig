//! Apple Neural Engine (ANE) Static INT8 W8A16 prefill offload for Mistral 5 (fast6_g1).
//!
//! FAST6-G1 weights decode bit-exactly into signed int8 (BOOK_G1C_SIGNED_I8) with one
//! per-channel FP32 scale sc[n], so ANE constexpr_blockwise_shift_scale executes the exact
//! quantized weight matrix with zero re-quantization loss.
//!
//! Two complementary dual-ANE offload paths (32 multi-procedure banks << 120-slot limit):
//! 1. MoE shared_experts (36 layers): H-split across ANE0 (H/2) + ANE1 (H/2), each running
//!    fused w1_half -> 16*tanh(h/16) -> relu -> sq -> H128 -> w2_half (~21 ms, 100% hidden
//!    behind GPU routed MXFP4 smat_gemm), then summed on GPU.
//! 2. Large dense K<=8192 projections (GDP in_proj, Dense FFN w1, DSA qkv_proj, DSA wo):
//!    N-split across GPU (~62%) + ANE0 (~19%, Bank A) + ANE1 (~19%, Bank B) concurrently,
//!    with separate input IOSurfaces per ANE to eliminate driver surface-lock serialization.
//!
//! Runtime gate: SUSHI_M5_ANE_PREFILL=auto|0|1 (auto = dual-ANE + non-NAX + >=192 GiB RAM).
//! Optional tuning: SUSHI_M5_ANE_SPLIT_PCT=34 (0..80), SUSHI_M5_ANE_SHARED=1|0, SUSHI_M5_ANE_PROF=1.
const std = @import("std");
const api = @import("../tensor/api.zig");
const Arr = api.Arr;
const fast6 = @import("../fast6_dense.zig");
const fast6_tables = @import("../kernels/fast6_g1_tables.zig");
const nax_gate = @import("../nax_gate.zig");
const status = @import("../status.zig");
const W = @import("mistral5_weights.zig");
const cfg = @import("mistral5_config.zig");
const mlp = @import("mistral5_mlp.zig");
const ane_msl = @import("mistral5_ane_msl.zig");

pub const tile_rows: c_int = 2048;
const shared_procs_per_bank: usize = 6;
const split_procs_per_bank: usize = 8;
const scale_boost_w1: f32 = 16.0;
const scale_boost_out: f32 = 64.0;
const auto_min_ram_bytes: u64 = 192 * 1024 * 1024 * 1024;
const default_split_pct_gdp: usize = 34;
const default_split_pct_gdp_wo: usize = 25;
const default_split_pct_dsa: usize = 38;
const default_split_pct_dsa_wo: usize = 36;
const default_split_pct_dense: usize = 38;
const default_split_pct_dense_w2: usize = 0;
const min_split_n: usize = 5632;
const max_split_k: usize = 8192;
const min_split_macs: u64 = 10_000_000;

// ── C ABI to lib/ane_bridge.m ────────────────────────────────────────────────────────────────────

pub const AneProcKind = enum(i32) {
    conv_int8 = 0,
    shared_mlp_int8 = 1,
};

pub const AneProcSpec = extern struct {
    kind: i32,
    s: i32,
    k: i32,
    n: i32,
    w1: [*]const i8,
    s1: [*]const u16,
    w2: ?[*]const i8 = null,
    s2: ?[*]const u16 = null,
    clamp_scale: f32 = 16.0,
    boost1: f32 = 1.0,
    h128_col_offset: i32 = 0,
    inv_c1: ?[*]const u16 = null,
};

pub const AneOwner = opaque {};
pub const AneSurface = opaque {};
pub const AneBank = opaque {};
pub const AneJob = opaque {};

extern "c" fn sushi_ane_probe_count() i32;
extern "c" fn sushi_ane_owner_create() ?*AneOwner;
extern "c" fn sushi_ane_owner_shutdown(owner: *AneOwner) void;
extern "c" fn sushi_ane_owner_abort_slot(owner: *AneOwner, slot: i32, sig_val: u64) void;
extern "c" fn sushi_ane_owner_is_poisoned(owner: *AneOwner) i32;
extern "c" fn sushi_ane_owner_has_failed(owner: *AneOwner) i32;
extern "c" fn sushi_ane_owner_active_workers(owner: *AneOwner) i32;
extern "c" fn sushi_ane_owner_wait_seq(owner: *AneOwner, slot: i32, sig_val: u64, timeout_ms: u64) i32;
extern "c" fn sushi_ane_owner_wait_idle(owner: *AneOwner, timeout_ms: u64) i32;
extern "c" fn sushi_ane_owner_release(owner: *AneOwner) void;
extern "c" fn sushi_ane_set_test_timeout_ms(timeout_ms: u64) void;
extern "c" fn sushi_ane_debug_live_counts(owners: ?*i32, banks: ?*i32, surfaces: ?*i32, ctxs: ?*i32) void;
extern "c" fn sushi_ane_surface_create(bytes: usize) ?*AneSurface;
extern "c" fn sushi_ane_surface_ptr(s: *AneSurface) ?[*]u8;
extern "c" fn sushi_ane_surface_alloc_size(s: *AneSurface) usize;
extern "c" fn sushi_ane_surface_free(s: *AneSurface) void;
extern "c" fn sushi_ane_bank_create(specs: [*]const AneProcSpec, count: i32) ?*AneBank;
extern "c" fn sushi_ane_bank_free(bank: *AneBank) void;
extern "c" fn sushi_ane_eval_one(bank: *AneBank, proc_idx: i32, in_s: *AneSurface, out_s: *AneSurface) i32;
extern "c" fn sushi_ane_eval_async(
    owner: *AneOwner,
    bank0: *AneBank,
    proc0: i32,
    in0: *AneSurface,
    out0: *AneSurface,
    bank1: ?*AneBank,
    proc1: i32,
    in1: ?*AneSurface,
    out1: ?*AneSurface,
) ?*AneJob;
const ane_status_timeout: i32 = -10;
extern "c" fn sushi_ane_job_wait(job: *AneJob) i32;
extern "c" fn sushi_ane_prof_dump_and_reset() void;
extern "c" fn sushi_ane_eval_on_event(
    owner: *AneOwner,
    slot: i32,
    wait_ev_raw: ?*anyopaque,
    wait_val: u64,
    sig_ev_raw: ?*anyopaque,
    sig_val: u64,
    status_surf: ?*AneSurface,
    bank0: *AneBank,
    proc0: i32,
    in0: *AneSurface,
    out0: *AneSurface,
    bank1: ?*AneBank,
    proc1: i32,
    in1: ?*AneSurface,
    out1: ?*AneSurface,
) i32;

// ── Runtime Gating & Tuning ──────────────────────────────────────────────────────────────────────

pub fn probeCount() i32 {
    return sushi_ane_probe_count();
}

pub fn isEnabled() bool {
    const mode = std.c.getenv("SUSHI_M5_ANE_PREFILL");
    if (mode) |ptr| {
        const s = std.mem.span(ptr);
        if (std.ascii.eqlIgnoreCase(s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false")) {
            return false;
        }
        if (std.ascii.eqlIgnoreCase(s, "1") or std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "true")) {
            return probeCount() >= 1;
        }
    }
    if (@import("build_options").host_tier) return false;
    if (nax_gate.verifyQmmNaxAvailable()) return false;
    if (status.getTotalMemBytes() < auto_min_ram_bytes) return false;
    return probeCount() >= 2;
}

fn sharedEnabled() bool {
    const v = std.c.getenv("SUSHI_M5_ANE_SHARED") orelse return true;
    const s = std.mem.span(v);
    return !(std.ascii.eqlIgnoreCase(s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false"));
}

fn asyncEnabled() bool {
    const v = std.c.getenv("SUSHI_M5_ANE_ASYNC") orelse return true;
    const s = std.mem.span(v);
    return !(std.ascii.eqlIgnoreCase(s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false"));
}

fn defaultSplitPctForKind(kind: ProjKind) usize {
    return switch (kind) {
        .gdp_in_proj => default_split_pct_gdp,
        .gdp_wo => default_split_pct_gdp_wo,
        .dsa_qkv_proj => default_split_pct_dsa,
        .dsa_wo => default_split_pct_dsa_wo,
        .dense_w1 => default_split_pct_dense,
        .dense_w2 => default_split_pct_dense_w2,
    };
}

fn parseEnvPct(name: [*:0]const u8) ?usize {
    const v = std.c.getenv(name) orelse return null;
    const parsed = std.fmt.parseInt(usize, std.mem.span(v), 10) catch return null;
    return @min(parsed, 80);
}

fn configuredSplitPctForKind(kind: ProjKind) usize {
    const per_op: ?usize = switch (kind) {
        .gdp_in_proj => parseEnvPct("SUSHI_M5_ANE_SPLIT_GDP"),
        .gdp_wo => parseEnvPct("SUSHI_M5_ANE_SPLIT_GDP_WO"),
        .dsa_qkv_proj => parseEnvPct("SUSHI_M5_ANE_SPLIT_DSA"),
        .dsa_wo => parseEnvPct("SUSHI_M5_ANE_SPLIT_DSA_WO"),
        .dense_w1 => parseEnvPct("SUSHI_M5_ANE_SPLIT_DENSE"),
        .dense_w2 => parseEnvPct("SUSHI_M5_ANE_SPLIT_DENSE_W2"),
    };
    return per_op orelse parseEnvPct("SUSHI_M5_ANE_SPLIT_PCT") orelse defaultSplitPctForKind(kind);
}

fn configuredMinSplitN() usize {
    const v = std.c.getenv("SUSHI_M5_ANE_MIN_N") orelse return min_split_n;
    return std.fmt.parseInt(usize, std.mem.span(v), 10) catch min_split_n;
}

pub const ProjKind = enum(u8) {
    gdp_in_proj = 0,
    gdp_wo = 1,
    dsa_qkv_proj = 2,
    dsa_wo = 3,
    dense_w1 = 4,
    dense_w2 = 5,
};
const proj_kind_count: usize = 6;

// ── Exact FAST6-G1 -> INT8 Weight Extraction ─────────────────────────────────────────────────────

fn f32ToF16Bits(v: f32) u16 {
    const h: f16 = @floatCast(v);
    return @bitCast(h);
}

fn f16BitsToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

/// Bit-exact decode of fast6_g1 rows [row0 .. row0 + n_rows) and K-slice [k0 .. k0 + k_len)
/// (where k0 and k_len are multiples of 128) into signed i8 [n_rows, k_len].
pub fn decodeFast6Slice(
    w_arr: Arr,
    sc_arr: Arr,
    row0: usize,
    n_rows: usize,
    k0: usize,
    k_len: usize,
    boost: f32,
    out_w: []i8,
    out_s_f16: []u16,
    out_corr_f32: ?[]f32,
) !void {
    const w_sh = api.getShape(w_arr);
    if (w_sh.len != 2 or api.dtype(w_arr) != .int32 or api.dtype(sc_arr) != .float32) return error.TensorShape;
    const total_n: usize = @intCast(w_sh[0]);
    const k_words: usize = @intCast(w_sh[1]);
    const k = fast6_tables.kFromWords(k_words) orelse return error.TensorShape;
    if (row0 + n_rows > total_n or (k0 % 128) != 0 or (k_len % 128) != 0 or k0 + k_len > k) return error.TensorShape;
    if (out_w.len != n_rows * k_len or out_s_f16.len != n_rows) return error.TensorShape;
    if (out_corr_f32) |c| if (c.len != n_rows) return error.TensorShape;

    const w_i32 = try api.data(i32, w_arr);
    const w_u32: []const u32 = @ptrCast(w_i32);
    const sc_f32 = try api.data(f32, sc_arr);
    if (sc_f32.len < total_n) return error.TensorShape;

    const total_groups = @divExact(k, 128);
    const g0 = @divExact(k0, 128);
    const g_len = @divExact(k_len, 128);
    const meta_word_off = total_groups * 24;

    for (0..n_rows) |i| {
        const r = row0 + i;
        const w_row = w_u32[r * k_words ..][0..k_words];
        const meta_bytes = std.mem.sliceAsBytes(w_row[meta_word_off..]);
        const meta_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, meta_bytes));
        const dst_row = out_w[i * k_len ..][0..k_len];
        for (0..g_len) |gi| {
            const g = g0 + gi;
            fast6_tables.decodeBlock128(
                w_row[g * 24 ..][0..24],
                meta_u16[g],
                dst_row[gi * 128 ..][0..128],
            );
        }
        const s_true = sc_f32[r];
        if (!std.math.isFinite(s_true)) return error.AneScaleOutOfRange;
        if (s_true == 0.0) {
            out_s_f16[i] = 0;
            if (out_corr_f32) |corr| corr[i] = 1.0;
            continue;
        }
        const boosted = s_true * boost;
        const s_bits = f32ToF16Bits(boosted);
        const s_ane = f16BitsToF32(s_bits);
        if (!std.math.isFinite(s_ane) or s_ane == 0.0) {
            const corr = out_corr_f32 orelse return error.AneScaleOutOfRange;
            // Exact power-of-2 fallback scale (1/128) preserves s_ane * corr == s_true without silent zeroing.
            const fallback_s: f32 = 1.0 / 128.0;
            const corr_val = s_true / fallback_s;
            if (!std.math.isFinite(corr_val)) return error.AneScaleOutOfRange;
            out_s_f16[i] = f32ToF16Bits(fallback_s);
            corr[i] = corr_val;
            continue;
        }
        const corr_val = s_true / s_ane;
        if (!std.math.isFinite(corr_val)) return error.AneScaleOutOfRange;
        out_s_f16[i] = s_bits;
        if (out_corr_f32) |corr| corr[i] = corr_val;
    }
}

pub fn decodeFast6Rows(
    w_arr: Arr,
    sc_arr: Arr,
    row0: usize,
    n_rows: usize,
    boost: f32,
    out_w: []i8,
    out_s_f16: []u16,
    out_corr_f32: ?[]f32,
) !void {
    const k = fast6_tables.kFromWords(@intCast(api.getShape(w_arr)[1])) orelse return error.TensorShape;
    return decodeFast6Slice(w_arr, sc_arr, row0, n_rows, 0, k, boost, out_w, out_s_f16, out_corr_f32);
}

// ── Zero-Copy IOSurface <-> Metal Wrapper ────────────────────────────────────────────────────────

fn noopRelease(_: ?*anyopaque) callconv(.c) void {}

pub const SurfaceBuf = struct {
    surf: *AneSurface,
    ptr: [*]u8,
    cap_bytes: usize,

    pub fn init(bytes: usize) !SurfaceBuf {
        const surf = sushi_ane_surface_create(bytes) orelse return error.AneSurfaceCreateFailed;
        const ptr = sushi_ane_surface_ptr(surf) orelse {
            sushi_ane_surface_free(surf);
            return error.AneSurfaceCreateFailed;
        };
        return .{
            .surf = surf,
            .ptr = ptr,
            .cap_bytes = sushi_ane_surface_alloc_size(surf),
        };
    }

    pub fn deinit(self: *SurfaceBuf) void {
        sushi_ane_surface_free(self.surf);
        self.* = undefined;
    }

    pub fn wrapF16(self: *const SurfaceBuf, rows: c_int, cols: c_int) !Arr {
        const need = @as(usize, @intCast(rows)) * @as(usize, @intCast(cols)) * 2;
        if (need > self.cap_bytes) return error.TensorShape;
        return api.wrapOwned(self.ptr, &.{ rows, cols }, .float16, null, noopRelease);
    }

    pub fn wrapI32(self: *const SurfaceBuf, len: c_int) !Arr {
        const need = @as(usize, @intCast(len)) * 4;
        if (need > self.cap_bytes) return error.TensorShape;
        return api.wrapOwned(self.ptr, &.{len}, .int32, null, noopRelease);
    }
};

// ── GPU Pack / Unpack Metal Kernels ──────────────────────────────────────────────────────────────

pub fn packIn(x: Arr, dst_io: Arr) !void {
    const sh = api.getShape(x);
    const dsh = api.getShape(dst_io);
    if (sh.len != 2 or dsh.len != 2 or dsh[1] != sh[0] or dsh[0] < sh[1]) return error.TensorShape;
    const s = sh[0];
    const k = sh[1];
    const dt = api.dtype(x);
    if (dt != .bfloat16 and dt != .float16) return error.TensorDtype;
    var kcfg: api.KernelConfig = .{
        .grid = .{ @divTrunc(k + 15, 16) * 16, @divTrunc(s + 15, 16) * 16, 1 },
        .group = .{ 16, 16, 1 },
    };
    try kcfg.addOutput(dsh, .float16);
    try kcfg.addTemplate("T", .{ .dtype = dt });
    const key0 = api.core_mod.storeKey(dst_io);
    try api.launchInPlace(try mlp.kernel(ane_msl.specs[0]), &.{x}, &kcfg, &.{dst_io});
    if (api.core_mod.storeKey(dst_io) != key0) return error.AneSurfaceDetached;
}

pub fn unpackOutInto(src_io: Arr, corr: Arr, n0: c_int, ld: c_int, into: Arr, status_arr: Arr, expected_seq: u64) !Arr {
    const sh = api.getShape(src_io);
    if (sh.len != 2) return error.TensorShape;
    const n_ane = sh[0];
    const s = sh[1];
    const exp_lo: i32 = @bitCast(@as(u32, @truncate(expected_seq)));
    const exp_hi: i32 = @bitCast(@as(u32, @truncate(expected_seq >> 32)));
    const off_vals = [_]i32{ n0, ld, exp_lo, exp_hi };
    const off_arr = try api.newData(&off_vals, &.{4}, .int32);
    defer api.free(off_arr);

    var dummy_status: Arr = api.none;
    defer if (dummy_status.ctx != null) api.free(dummy_status);
    const st_arg = if (status_arr.ctx != null) status_arr else blk: {
        const z = [_]i32{ 0, 0 };
        dummy_status = try api.newData(&z, &.{2}, .int32);
        break :blk dummy_status;
    };

    var kcfg: api.KernelConfig = .{
        .grid = .{ @divTrunc(s + 15, 16) * 16, @divTrunc(n_ane + 15, 16) * 16, 1 },
        .group = .{ 16, 16, 1 },
    };
    try kcfg.addOutput(&.{ s, ld }, .bfloat16);
    return api.launchInto(try mlp.kernel(ane_msl.specs[1]), &.{ src_io, corr, off_arr, st_arg }, &kcfg, into);
}

pub fn packInDual(x: Arr, dst0: Arr, dst1: Arr) !void {
    const sh = api.getShape(x);
    const d0 = api.getShape(dst0);
    const d1 = api.getShape(dst1);
    if (sh.len != 2 or d0.len != 2 or d1.len != 2) return error.TensorShape;
    if (d0[1] != sh[0] or d1[1] != sh[0] or d0[0] < sh[1] or d1[0] < sh[1]) return error.TensorShape;
    const s = sh[0];
    const k = sh[1];
    const dt = api.dtype(x);
    if (dt != .bfloat16 and dt != .float16) return error.TensorDtype;
    var kcfg: api.KernelConfig = .{
        .grid = .{ @divTrunc(k + 15, 16) * 16, @divTrunc(s + 15, 16) * 16, 1 },
        .group = .{ 16, 16, 1 },
    };
    try kcfg.addOutput(d0, .float16);
    try kcfg.addOutput(d1, .float16);
    try kcfg.addTemplate("T", .{ .dtype = dt });
    const key0 = api.core_mod.storeKey(dst0);
    const key1 = api.core_mod.storeKey(dst1);
    try api.launchInPlace(try mlp.kernel(ane_msl.specs[2]), &.{x}, &kcfg, &.{ dst0, dst1 });
    if (api.core_mod.storeKey(dst0) != key0 or api.core_mod.storeKey(dst1) != key1) return error.AneSurfaceDetached;
}

pub fn unpackAdd(src0: Arr, src1: Arr, corr: Arr, status_arr: Arr, expected_seq: u64) !Arr {
    const sh = api.getShape(src0);
    if (sh.len != 2) return error.TensorShape;
    const d = sh[0];
    const s = sh[1];
    const exp_lo: i32 = @bitCast(@as(u32, @truncate(expected_seq)));
    const exp_hi: i32 = @bitCast(@as(u32, @truncate(expected_seq >> 32)));
    const exp_vals = [_]i32{ exp_lo, exp_hi };
    const exp_arr = try api.newData(&exp_vals, &.{2}, .int32);
    defer api.free(exp_arr);

    var dummy_status: Arr = api.none;
    defer if (dummy_status.ctx != null) api.free(dummy_status);
    const st_arg = if (status_arr.ctx != null) status_arr else blk: {
        const z = [_]i32{ 0, 0 };
        dummy_status = try api.newData(&z, &.{2}, .int32);
        break :blk dummy_status;
    };

    var kcfg: api.KernelConfig = .{
        .grid = .{ @divTrunc(s + 15, 16) * 16, @divTrunc(d + 15, 16) * 16, 1 },
        .group = .{ 16, 16, 1 },
    };
    try kcfg.addOutput(&.{ s, d }, .bfloat16);
    return api.launchInto(try mlp.kernel(ane_msl.specs[3]), &.{ src0, src1, corr, exp_arr, st_arg }, &kcfg, api.none);
}

// ── Split Sizing Helper ──────────────────────────────────────────────────────────────────────────

pub const SplitPlan = struct {
    n_gpu: usize,
    n_a: usize,
    n_b: usize,
};

pub fn planSplit(n_total: usize, k_dim: usize, split_pct: usize, dual_ane: bool) ?SplitPlan {
    if (split_pct == 0 or split_pct > 80 or n_total < configuredMinSplitN() or (n_total % 32) != 0 or k_dim == 0 or k_dim > max_split_k) return null;
    const macs = std.math.mul(u64, @intCast(n_total), @intCast(k_dim)) catch return null;
    if (macs < min_split_macs) return null;
    const want_u64 = (std.math.mul(u64, @intCast(n_total), @intCast(split_pct)) catch return null) / 100;
    const want_ane: usize = std.math.cast(usize, want_u64) orelse return null;
    if (dual_ane) {
        // Both ANE slices are strictly 128-aligned; since n_total % 32 == 0, n_gpu stays 32-aligned for gemmG1W16Tile.
        const half = (want_ane / 2) & ~@as(usize, 127);
        const total_ane = std.math.mul(usize, half, 2) catch return null;
        if (half < 256 or total_ane + 256 > n_total) return null;
        return .{ .n_gpu = n_total - total_ane, .n_a = half, .n_b = half };
    } else {
        const n_a = want_ane & ~@as(usize, 127);
        if (n_a < 256 or n_a + 256 > n_total) return null;
        return .{ .n_gpu = n_total - n_a, .n_a = n_a, .n_b = 0 };
    }
}

// ── Mistral 5 ANE Prefill Engine ─────────────────────────────────────────────────────────────────

pub const SharedSlot = struct {
    bank_a_idx: u16,
    proc_a: i32,
    bank_b_idx: u16,
    proc_b: i32,
    dual_split: bool,
    dim: c_int,
    corr: Arr,
};

const RingSlot = struct {
    in_surf_a: ?SurfaceBuf = null,
    in_surf_b: ?SurfaceBuf = null,
    out_surf_a: ?SurfaceBuf = null,
    out_surf_b: ?SurfaceBuf = null,
    in_arr_full_a: Arr = api.none,
    in_arr_full_b: Arr = api.none,
    out_arr_full_a: Arr = api.none,
    out_arr_full_b: Arr = api.none,
    out_arr_dim_a: Arr = api.none,
    out_arr_dim_b: Arr = api.none,
    status_surf: ?SurfaceBuf = null,
    status_arr: Arr = api.none,
    gpu_pack_ev: ?api.SharedEvent = null,
    ane_done_ev: ?api.SharedEvent = null,
    seq: u64 = 0,
    unpack_epoch: u64 = 0,

    fn freeArrs(self: *RingSlot) void {
        Engine.freeArrIfSet(&self.out_arr_dim_a);
        Engine.freeArrIfSet(&self.out_arr_dim_b);
        Engine.freeArrIfSet(&self.in_arr_full_a);
        Engine.freeArrIfSet(&self.in_arr_full_b);
        Engine.freeArrIfSet(&self.out_arr_full_a);
        Engine.freeArrIfSet(&self.out_arr_full_b);
        Engine.freeArrIfSet(&self.status_arr);
    }

    fn freeHw(self: *RingSlot) void {
        if (self.in_surf_a) |*sf| sf.deinit();
        if (self.in_surf_b) |*sf| sf.deinit();
        if (self.out_surf_a) |*sf| sf.deinit();
        if (self.out_surf_b) |*sf| sf.deinit();
        if (self.status_surf) |*sf| sf.deinit();
        if (self.gpu_pack_ev) |ev| ev.release();
        if (self.ane_done_ev) |ev| ev.release();
        self.in_surf_a = null;
        self.in_surf_b = null;
        self.out_surf_a = null;
        self.out_surf_b = null;
        self.status_surf = null;
        self.gpu_pack_ev = null;
        self.ane_done_ev = null;
    }
};

pub const SharedJob = struct {
    engine: *Engine,
    job: ?*AneJob = null,
    ring_idx: usize = 0,
    seq: u64 = 0,
    slot: SharedSlot,
    active: bool = true,
};

pub const SplitSlot = struct {
    bank_a_idx: u16,
    proc_a: i32,
    bank_b_idx: u16,
    proc_b: i32,
    has_b: bool,
    k: c_int,
    n_total: c_int,
    n_gpu: c_int,
    n_a: c_int,
    n_b: c_int,
    corr_a: Arr,
    corr_b: Arr,
    out_a: [2]Arr = .{ api.none, api.none },
    out_b: [2]Arr = .{ api.none, api.none },
};

const SplitCandidate = struct {
    blk_idx: usize,
    kind: ProjKind,
    lin: W.DenseLin,
    k: usize,
    n: usize,
    plan: SplitPlan,
};

const KindStat = struct {
    calls: u64 = 0,
    sync_ns: u64 = 0,
    gpu_sub_ns: u64 = 0,
    wait_ns: u64 = 0,
    unpack_ns: u64 = 0,
    fails: u64 = 0,
};

pub const Engine = struct {
    const state_idle: u8 = 0;
    const state_busy: u8 = 1;
    const state_shutting_down: u8 = 2;
    const state_poisoned: u8 = 3;

    allocator: std.mem.Allocator,
    owner: ?*AneOwner = null,
    banks: std.ArrayList(*AneBank) = .empty,
    shared_slots: []?SharedSlot = &.{},
    split_slots: [][proj_kind_count]?SplitSlot = &.{},
    ring: [2]RingSlot = .{ .{}, .{} },
    ring_count: usize = 1,
    next_ring: usize = 0,
    last_ext_wait_seq: u64 = 0,
    async_enabled: bool = false,
    dim: c_int,
    prof_on: bool = false,
    prof_shared: KindStat = .{},
    prof_split: [proj_kind_count]KindStat = @splat(.{}),
    prof_evictions_base: u64 = 0,
    state: std.atomic.Value(u8) = std.atomic.Value(u8).init(state_idle),
    ready: bool = false,

    pub fn init(allocator: std.mem.Allocator, config: *const cfg.Config, weights: *const W.ModelWeights) !*Engine {
        const eng = try allocator.create(Engine);
        const want_async = asyncEnabled();
        eng.* = .{
            .allocator = allocator,
            .ring_count = if (want_async) 2 else 1,
            .async_enabled = want_async,
            .dim = @intCast(config.dim),
            .prof_on = std.c.getenv("SUSHI_M5_ANE_PROF") != null,
        };
        // Single ownership cleanup point: deinit() safely releases every partially initialized field.
        errdefer eng.deinit();

        eng.owner = sushi_ane_owner_create() orelse return error.OutOfMemory;

        const dim = eng.dim;
        const split_gdp = configuredSplitPctForKind(.gdp_in_proj);
        const split_gdp_wo = configuredSplitPctForKind(.gdp_wo);
        const split_dsa = configuredSplitPctForKind(.dsa_qkv_proj);
        const split_dsa_wo = configuredSplitPctForKind(.dsa_wo);
        const split_dense = configuredSplitPctForKind(.dense_w1);
        const split_dense_w2 = configuredSplitPctForKind(.dense_w2);
        const dual_ane = probeCount() >= 2;

        var by_kind: [proj_kind_count]std.ArrayList(SplitCandidate) = @splat(.empty);
        defer for (&by_kind) |*l| l.deinit(allocator);
        var max_k: usize = @intCast(dim);
        var max_n_half: usize = @intCast(dim);

        for (weights.blocks, 0..) |*blk, idx| {
            switch (blk.attention) {
                .gdp => |g| {
                    if (split_gdp > 0) if (g.in_proj) |pr| try appendSplitCandidate(allocator, &by_kind[@intFromEnum(ProjKind.gdp_in_proj)], idx, .gdp_in_proj, pr, split_gdp, dual_ane, &max_k, &max_n_half);
                    if (split_gdp_wo > 0) try appendSplitCandidate(allocator, &by_kind[@intFromEnum(ProjKind.gdp_wo)], idx, .gdp_wo, g.wo, split_gdp_wo, dual_ane, &max_k, &max_n_half);
                },
                .dsa => |d| {
                    if (split_dsa > 0) if (d.qkv_proj) |pr| try appendSplitCandidate(allocator, &by_kind[@intFromEnum(ProjKind.dsa_qkv_proj)], idx, .dsa_qkv_proj, pr, split_dsa, dual_ane, &max_k, &max_n_half);
                    if (split_dsa_wo > 0) try appendSplitCandidate(allocator, &by_kind[@intFromEnum(ProjKind.dsa_wo)], idx, .dsa_wo, d.wo, split_dsa_wo, dual_ane, &max_k, &max_n_half);
                },
            }
            if (blk.ffn == .dense) {
                if (split_dense > 0) try appendSplitCandidate(allocator, &by_kind[@intFromEnum(ProjKind.dense_w1)], idx, .dense_w1, blk.ffn.dense.w1, split_dense, dual_ane, &max_k, &max_n_half);
                if (split_dense_w2 > 0) try appendSplitCandidate(allocator, &by_kind[@intFromEnum(ProjKind.dense_w2)], idx, .dense_w2, blk.ffn.dense.w2, split_dense_w2, dual_ane, &max_k, &max_n_half);
            }
        }

        const tile_u: usize = @intCast(tile_rows);
        const max_k_i: c_int = @intCast(max_k);
        const max_n_i: c_int = @intCast(max_n_half);
        for (0..eng.ring_count) |ri| {
            const r = &eng.ring[ri];
            r.in_surf_a = try SurfaceBuf.init(max_k * tile_u * 2);
            r.out_surf_a = try SurfaceBuf.init(max_n_half * tile_u * 2);
            r.in_arr_full_a = try r.in_surf_a.?.wrapF16(max_k_i, tile_rows);
            r.out_arr_full_a = try r.out_surf_a.?.wrapF16(max_n_i, tile_rows);
            r.out_arr_dim_a = try api.slice(r.out_arr_full_a, &.{ 0, 0 }, &.{ dim, tile_rows }, &.{ 1, 1 });
            if (dual_ane) {
                r.in_surf_b = try SurfaceBuf.init(max_k * tile_u * 2);
                r.out_surf_b = try SurfaceBuf.init(max_n_half * tile_u * 2);
                r.in_arr_full_b = try r.in_surf_b.?.wrapF16(max_k_i, tile_rows);
                r.out_arr_full_b = try r.out_surf_b.?.wrapF16(max_n_i, tile_rows);
                r.out_arr_dim_b = try api.slice(r.out_arr_full_b, &.{ 0, 0 }, &.{ dim, tile_rows }, &.{ 1, 1 });
            }
            r.status_surf = try SurfaceBuf.init(16384);
            @memset(r.status_surf.?.ptr[0..16], 0);
            r.status_arr = try r.status_surf.?.wrapI32(2);
            if (eng.async_enabled) {
                r.gpu_pack_ev = try api.newSharedEvent();
                r.ane_done_ev = try api.newSharedEvent();
            }
        }

        const n_blocks = weights.blocks.len;
        eng.shared_slots = try allocator.alloc(?SharedSlot, n_blocks);
        @memset(eng.shared_slots, null);
        eng.split_slots = try allocator.alloc([proj_kind_count]?SplitSlot, n_blocks);
        for (eng.split_slots) |*row| row.* = @splat(null);

        if (sharedEnabled()) try eng.compileSharedBanks(config, weights, dual_ane);
        for (&by_kind) |*list| {
            if (list.items.len > 0) try eng.compileSplitBanks(list.items);
        }
        eng.ready = eng.banks.items.len > 0;
        return eng;
    }

    fn appendSplitCandidate(
        allocator: std.mem.Allocator,
        list: *std.ArrayList(SplitCandidate),
        blk_idx: usize,
        kind: ProjKind,
        lin: W.DenseLin,
        split_pct: usize,
        dual_ane: bool,
        max_k: *usize,
        max_n_half: *usize,
    ) !void {
        if (lin.mode != .fast6_g1) return;
        const k = fast6.inDimFor(lin.weight, lin.scales) orelse return;
        const n = fast6.outDim(lin.weight);
        const plan = planSplit(n, k, split_pct, dual_ane) orelse return;
        try list.append(allocator, .{ .blk_idx = blk_idx, .kind = kind, .lin = lin, .k = k, .n = n, .plan = plan });
        if (k > max_k.*) max_k.* = k;
        if (plan.n_a > max_n_half.*) max_n_half.* = plan.n_a;
        if (plan.n_b > max_n_half.*) max_n_half.* = plan.n_b;
    }

    fn freeArrIfSet(a: *Arr) void {
        if (a.ctx != null) {
            api.free(a.*);
            a.* = api.none;
        }
    }

    fn appendBankPair(self: *Engine, specs_a: []const AneProcSpec, specs_b: []const AneProcSpec, dual: bool) !?[2]u16 {
        try self.banks.ensureUnusedCapacity(self.allocator, 2);
        const bank_a = sushi_ane_bank_create(specs_a.ptr, @intCast(specs_a.len)) orelse return null;
        const bank_b: ?*AneBank = if (dual) sushi_ane_bank_create(specs_b.ptr, @intCast(specs_b.len)) else null;
        if (dual and bank_b == null) {
            sushi_ane_bank_free(bank_a);
            return null;
        }
        const idx_a: u16 = @intCast(self.banks.items.len);
        self.banks.appendAssumeCapacity(bank_a);
        var idx_b: u16 = 0;
        if (bank_b) |bb| {
            idx_b = @intCast(self.banks.items.len);
            self.banks.appendAssumeCapacity(bb);
        }
        return .{ idx_a, idx_b };
    }

    fn decodeSharedW1(
        allocator: std.mem.Allocator,
        lin: W.DenseLin,
        row0: usize,
        n_rows: usize,
        d_u: usize,
        clamp_scale: f32,
        out_w: []i8,
        out_s: []u16,
        out_inv_c: []u16,
    ) !void {
        const corr1 = try allocator.alloc(f32, n_rows);
        defer allocator.free(corr1);
        try decodeFast6Slice(lin.weight, lin.scales, row0, n_rows, 0, d_u, scale_boost_w1, out_w, out_s, corr1);
        for (0..n_rows) |i| {
            const ic = corr1[i] / clamp_scale;
            if (!std.math.isFinite(ic)) return error.AneScaleOutOfRange;
            const ic_bits = f32ToF16Bits(ic);
            if (!std.math.isFinite(f16BitsToF32(ic_bits))) return error.AneScaleOutOfRange;
            out_inv_c[i] = ic_bits;
            // Pruned dead ReLU^2 neurons (|s_true| ~ 1e-21..3e-9) have ic_bits == 0; zero s1 to avoid Inf*0.
            if ((ic_bits & 0x7fff) == 0) out_s[i] = 0;
        }
    }

    fn compileSharedBanks(self: *Engine, config: *const cfg.Config, weights: *const W.ModelWeights, dual_ane: bool) !void {
        var eligible: std.ArrayList(usize) = .empty;
        defer eligible.deinit(self.allocator);
        for (weights.blocks, 0..) |*blk, idx| {
            if (blk.ffn != .moe) continue;
            const sh = blk.ffn.moe.shared_experts;
            if (sh.w1.mode != .fast6_g1 or sh.w2.mode != .fast6_g1) continue;
            const k1 = fast6.inDimFor(sh.w1.weight, sh.w1.scales) orelse continue;
            const n1 = fast6.outDim(sh.w1.weight);
            const k2 = fast6.inDimFor(sh.w2.weight, sh.w2.scales) orelse continue;
            const n2 = fast6.outDim(sh.w2.weight);
            if (k1 != @as(usize, @intCast(self.dim)) or n2 != k1 or k2 != n1 or (n1 % 128) != 0) continue;
            try eligible.append(self.allocator, idx);
        }
        if (eligible.items.len == 0) return;

        const h_first = fast6.outDim(weights.blocks[eligible.items[0]].ffn.moe.shared_experts.w1.weight);
        const dual_split = dual_ane and (h_first % 256) == 0;

        var start: usize = 0;
        while (start < eligible.items.len) : (start = @min(start + shared_procs_per_bank, eligible.items.len)) {
            const end = @min(start + shared_procs_per_bank, eligible.items.len);
            const batch = eligible.items[start..end];
            const n_procs = batch.len;

            const specs_a = try self.allocator.alloc(AneProcSpec, n_procs);
            defer self.allocator.free(specs_a);
            const specs_b = try self.allocator.alloc(AneProcSpec, n_procs);
            defer self.allocator.free(specs_b);

            const w1a = try self.allocator.alloc([]i8, n_procs);
            defer self.allocator.free(w1a);
            const s1a = try self.allocator.alloc([]u16, n_procs);
            defer self.allocator.free(s1a);
            const ic1a = try self.allocator.alloc([]u16, n_procs);
            defer self.allocator.free(ic1a);
            const w2a = try self.allocator.alloc([]i8, n_procs);
            defer self.allocator.free(w2a);
            const s2a = try self.allocator.alloc([]u16, n_procs);
            defer self.allocator.free(s2a);
            const w1b = try self.allocator.alloc([]i8, n_procs);
            defer self.allocator.free(w1b);
            const s1b = try self.allocator.alloc([]u16, n_procs);
            defer self.allocator.free(s1b);
            const ic1b = try self.allocator.alloc([]u16, n_procs);
            defer self.allocator.free(ic1b);
            const w2b = try self.allocator.alloc([]i8, n_procs);
            defer self.allocator.free(w2b);
            const s2b = try self.allocator.alloc([]u16, n_procs);
            defer self.allocator.free(s2b);
            const corr_arrs = try self.allocator.alloc(Arr, n_procs);
            defer self.allocator.free(corr_arrs);

            for (0..n_procs) |j| {
                w1a[j] = &.{}; s1a[j] = &.{}; ic1a[j] = &.{}; w2a[j] = &.{}; s2a[j] = &.{};
                w1b[j] = &.{}; s1b[j] = &.{}; ic1b[j] = &.{}; w2b[j] = &.{}; s2b[j] = &.{};
                corr_arrs[j] = api.none;
            }
            defer for (0..n_procs) |j| {
                if (w1a[j].len > 0) self.allocator.free(w1a[j]);
                if (s1a[j].len > 0) self.allocator.free(s1a[j]);
                if (ic1a[j].len > 0) self.allocator.free(ic1a[j]);
                if (w2a[j].len > 0) self.allocator.free(w2a[j]);
                if (s2a[j].len > 0) self.allocator.free(s2a[j]);
                if (w1b[j].len > 0) self.allocator.free(w1b[j]);
                if (s1b[j].len > 0) self.allocator.free(s1b[j]);
                if (ic1b[j].len > 0) self.allocator.free(ic1b[j]);
                if (w2b[j].len > 0) self.allocator.free(w2b[j]);
                if (s2b[j].len > 0) self.allocator.free(s2b[j]);
                freeArrIfSet(&corr_arrs[j]);
            };

            var batch_ok = true;
            for (batch, 0..) |blk_idx, j| {
                const sh = weights.blocks[blk_idx].ffn.moe.shared_experts;
                const d_u: usize = @intCast(self.dim);
                const h_u: usize = fast6.outDim(sh.w1.weight);
                const h_half: usize = if (dual_split) @divExact(h_u, 2) else h_u;

                w1a[j] = try self.allocator.alloc(i8, h_half * d_u);
                s1a[j] = try self.allocator.alloc(u16, h_half);
                ic1a[j] = try self.allocator.alloc(u16, h_half);
                w2a[j] = try self.allocator.alloc(i8, d_u * h_half);
                s2a[j] = try self.allocator.alloc(u16, d_u);
                const corr_f32 = try self.allocator.alloc(f32, d_u);
                defer self.allocator.free(corr_f32);

                decodeSharedW1(self.allocator, sh.w1, 0, h_half, d_u, config.clamp_scale, w1a[j], s1a[j], ic1a[j]) catch |err| {
                    if (err == error.AneScaleOutOfRange) { batch_ok = false; break; }
                    return err;
                };
                decodeFast6Slice(sh.w2.weight, sh.w2.scales, 0, d_u, 0, h_half, scale_boost_out, w2a[j], s2a[j], corr_f32) catch |err| {
                    if (err == error.AneScaleOutOfRange) { batch_ok = false; break; }
                    return err;
                };

                if (dual_split) {
                    w1b[j] = try self.allocator.alloc(i8, h_half * d_u);
                    s1b[j] = try self.allocator.alloc(u16, h_half);
                    ic1b[j] = try self.allocator.alloc(u16, h_half);
                    w2b[j] = try self.allocator.alloc(i8, d_u * h_half);
                    s2b[j] = try self.allocator.alloc(u16, d_u);
                    const corr_b_f32 = try self.allocator.alloc(f32, d_u);
                    defer self.allocator.free(corr_b_f32);
                    decodeSharedW1(self.allocator, sh.w1, h_half, h_half, d_u, config.clamp_scale, w1b[j], s1b[j], ic1b[j]) catch |err| {
                        if (err == error.AneScaleOutOfRange) { batch_ok = false; break; }
                        return err;
                    };
                    // Both halves pass corr so s2b matches s2a identically on fallback scales.
                    decodeFast6Slice(sh.w2.weight, sh.w2.scales, 0, d_u, h_half, h_half, scale_boost_out, w2b[j], s2b[j], corr_b_f32) catch |err| {
                        if (err == error.AneScaleOutOfRange) { batch_ok = false; break; }
                        return err;
                    };
                }

                corr_arrs[j] = try api.newData(corr_f32.ptr, &.{self.dim}, .float32);
                specs_a[j] = .{
                    .kind = @intFromEnum(AneProcKind.shared_mlp_int8),
                    .s = tile_rows, .k = self.dim, .n = @intCast(h_half),
                    .w1 = w1a[j].ptr, .s1 = s1a[j].ptr, .w2 = w2a[j].ptr, .s2 = s2a[j].ptr,
                    .clamp_scale = config.clamp_scale, .boost1 = scale_boost_w1, .h128_col_offset = 0,
                    .inv_c1 = ic1a[j].ptr,
                };
                if (dual_split) {
                    specs_b[j] = .{
                        .kind = @intFromEnum(AneProcKind.shared_mlp_int8),
                        .s = tile_rows, .k = self.dim, .n = @intCast(h_half),
                        .w1 = w1b[j].ptr, .s1 = s1b[j].ptr, .w2 = w2b[j].ptr, .s2 = s2b[j].ptr,
                        .clamp_scale = config.clamp_scale, .boost1 = scale_boost_w1, .h128_col_offset = @intCast(h_half),
                        .inv_c1 = ic1b[j].ptr,
                    };
                }
            }
            if (!batch_ok) continue;

            const bank_ids = (try self.appendBankPair(specs_a, specs_b, dual_split)) orelse return;
            for (batch, 0..) |blk_idx, j| {
                self.shared_slots[blk_idx] = .{
                    .bank_a_idx = bank_ids[0], .proc_a = @intCast(j),
                    .bank_b_idx = bank_ids[1], .proc_b = @intCast(j),
                    .dual_split = dual_split, .dim = self.dim, .corr = corr_arrs[j],
                };
                corr_arrs[j] = api.none;
            }
        }
    }

    fn compileSplitBanks(self: *Engine, candidates: []const SplitCandidate) !void {
        var start: usize = 0;
        while (start < candidates.len) : (start = @min(start + split_procs_per_bank, candidates.len)) {
            const end = @min(start + split_procs_per_bank, candidates.len);
            const batch = candidates[start..end];
            const n_procs = batch.len;
            const has_b = batch[0].plan.n_b > 0;

            const specs_a = try self.allocator.alloc(AneProcSpec, n_procs);
            defer self.allocator.free(specs_a);
            const specs_b = try self.allocator.alloc(AneProcSpec, n_procs);
            defer self.allocator.free(specs_b);
            const wa_bufs = try self.allocator.alloc([]i8, n_procs);
            defer self.allocator.free(wa_bufs);
            const sa_bufs = try self.allocator.alloc([]u16, n_procs);
            defer self.allocator.free(sa_bufs);
            const wb_bufs = try self.allocator.alloc([]i8, n_procs);
            defer self.allocator.free(wb_bufs);
            const sb_bufs = try self.allocator.alloc([]u16, n_procs);
            defer self.allocator.free(sb_bufs);
            const corr_a_arrs = try self.allocator.alloc(Arr, n_procs);
            defer self.allocator.free(corr_a_arrs);
            const corr_b_arrs = try self.allocator.alloc(Arr, n_procs);
            defer self.allocator.free(corr_b_arrs);

            for (0..n_procs) |j| {
                wa_bufs[j] = &.{}; sa_bufs[j] = &.{}; wb_bufs[j] = &.{}; sb_bufs[j] = &.{};
                corr_a_arrs[j] = api.none; corr_b_arrs[j] = api.none;
            }
            defer for (0..n_procs) |j| {
                if (wa_bufs[j].len > 0) self.allocator.free(wa_bufs[j]);
                if (sa_bufs[j].len > 0) self.allocator.free(sa_bufs[j]);
                if (wb_bufs[j].len > 0) self.allocator.free(wb_bufs[j]);
                if (sb_bufs[j].len > 0) self.allocator.free(sb_bufs[j]);
                freeArrIfSet(&corr_a_arrs[j]);
                freeArrIfSet(&corr_b_arrs[j]);
            };

            var batch_ok = true;
            for (batch, 0..) |cand, j| {
                wa_bufs[j] = try self.allocator.alloc(i8, cand.plan.n_a * cand.k);
                sa_bufs[j] = try self.allocator.alloc(u16, cand.plan.n_a);
                const ca_f32 = try self.allocator.alloc(f32, cand.plan.n_a);
                defer self.allocator.free(ca_f32);
                decodeFast6Rows(cand.lin.weight, cand.lin.scales, cand.plan.n_gpu, cand.plan.n_a, scale_boost_out, wa_bufs[j], sa_bufs[j], ca_f32) catch |err| {
                    if (err == error.AneScaleOutOfRange) { batch_ok = false; break; }
                    return err;
                };
                corr_a_arrs[j] = try api.newData(ca_f32.ptr, &.{@intCast(cand.plan.n_a)}, .float32);
                specs_a[j] = .{
                    .kind = @intFromEnum(AneProcKind.conv_int8),
                    .s = tile_rows, .k = @intCast(cand.k), .n = @intCast(cand.plan.n_a),
                    .w1 = wa_bufs[j].ptr, .s1 = sa_bufs[j].ptr,
                };
                if (has_b) {
                    wb_bufs[j] = try self.allocator.alloc(i8, cand.plan.n_b * cand.k);
                    sb_bufs[j] = try self.allocator.alloc(u16, cand.plan.n_b);
                    const cb_f32 = try self.allocator.alloc(f32, cand.plan.n_b);
                    defer self.allocator.free(cb_f32);
                    decodeFast6Rows(cand.lin.weight, cand.lin.scales, cand.plan.n_gpu + cand.plan.n_a, cand.plan.n_b, scale_boost_out, wb_bufs[j], sb_bufs[j], cb_f32) catch |err| {
                        if (err == error.AneScaleOutOfRange) { batch_ok = false; break; }
                        return err;
                    };
                    corr_b_arrs[j] = try api.newData(cb_f32.ptr, &.{@intCast(cand.plan.n_b)}, .float32);
                    specs_b[j] = .{
                        .kind = @intFromEnum(AneProcKind.conv_int8),
                        .s = tile_rows, .k = @intCast(cand.k), .n = @intCast(cand.plan.n_b),
                        .w1 = wb_bufs[j].ptr, .s1 = sb_bufs[j].ptr,
                    };
                }
            }
            if (!batch_ok) continue;

            const out_a_v = try self.allocator.alloc([2]Arr, n_procs);
            defer self.allocator.free(out_a_v);
            const out_b_v = try self.allocator.alloc([2]Arr, n_procs);
            defer self.allocator.free(out_b_v);
            for (0..n_procs) |j| { out_a_v[j] = .{ api.none, api.none }; out_b_v[j] = .{ api.none, api.none }; }
            defer for (0..n_procs) |j| {
                for (0..2) |ri| { freeArrIfSet(&out_a_v[j][ri]); freeArrIfSet(&out_b_v[j][ri]); }
            };
            for (batch, 0..) |cand, j| {
                for (0..self.ring_count) |ri| {
                    out_a_v[j][ri] = try api.slice(self.ring[ri].out_arr_full_a, &.{ 0, 0 }, &.{ @intCast(cand.plan.n_a), tile_rows }, &.{ 1, 1 });
                    if (has_b) out_b_v[j][ri] = try api.slice(self.ring[ri].out_arr_full_b, &.{ 0, 0 }, &.{ @intCast(cand.plan.n_b), tile_rows }, &.{ 1, 1 });
                }
            }

            const bank_ids = (try self.appendBankPair(specs_a, specs_b, has_b)) orelse return;
            for (batch, 0..) |cand, j| {
                self.split_slots[cand.blk_idx][@intFromEnum(cand.kind)] = .{
                    .bank_a_idx = bank_ids[0], .proc_a = @intCast(j),
                    .bank_b_idx = bank_ids[1], .proc_b = @intCast(j),
                    .has_b = has_b, .k = @intCast(cand.k), .n_total = @intCast(cand.n),
                    .n_gpu = @intCast(cand.plan.n_gpu), .n_a = @intCast(cand.plan.n_a), .n_b = @intCast(cand.plan.n_b),
                    .corr_a = corr_a_arrs[j], .corr_b = corr_b_arrs[j], .out_a = out_a_v[j], .out_b = out_b_v[j],
                };
                corr_a_arrs[j] = api.none; corr_b_arrs[j] = api.none;
                out_a_v[j] = .{ api.none, api.none }; out_b_v[j] = .{ api.none, api.none };
            }
        }
    }

    pub fn dumpProf(self: *Engine) void {
        if (!self.prof_on) return;
        var total_calls: u64 = self.prof_shared.calls;
        for (self.prof_split) |st| total_calls += st.calls;
        if (total_calls == 0) return;
        sushi_ane_prof_dump_and_reset();
        const names = [_][]const u8{ "gdp_in", "gdp_wo", "dsa_qkv", "dsa_wo", "dense_w1", "dense_w2" };
        const log = @import("../log.zig");
        const cur_ev = api.core_mod.stats().pool_evictions;
        const d_ev = cur_ev -| self.prof_evictions_base;
        self.prof_evictions_base = cur_ev;
        log.info("[ane-prof] pool_evictions={d} | shared: calls={d} sync={d:.1}ms wait={d:.1}ms unpack={d:.1}ms fails={d}\n", .{
            d_ev,
            self.prof_shared.calls,
            @as(f64, @floatFromInt(self.prof_shared.sync_ns)) / 1e6,
            @as(f64, @floatFromInt(self.prof_shared.wait_ns)) / 1e6,
            @as(f64, @floatFromInt(self.prof_shared.unpack_ns)) / 1e6,
            self.prof_shared.fails,
        });
        for (self.prof_split, names) |st, nm| {
            if (st.calls == 0) continue;
            log.info("[ane-prof] {s}: calls={d} sync={d:.1}ms gpu_sub={d:.1}ms wait={d:.1}ms unpack={d:.1}ms fails={d}\n", .{
                nm, st.calls,
                @as(f64, @floatFromInt(st.sync_ns)) / 1e6,
                @as(f64, @floatFromInt(st.gpu_sub_ns)) / 1e6,
                @as(f64, @floatFromInt(st.wait_ns)) / 1e6,
                @as(f64, @floatFromInt(st.unpack_ns)) / 1e6,
                st.fails,
            });
        }
        self.prof_shared = .{};
        self.prof_split = @splat(.{});
    }

    fn ownerPoisoned(self: *const Engine) bool {
        const ow = self.owner orelse return true;
        return sushi_ane_owner_is_poisoned(ow) != 0;
    }

    fn ownerFailed(self: *const Engine) bool {
        const ow = self.owner orelse return true;
        return sushi_ane_owner_has_failed(ow) != 0 or sushi_ane_owner_is_poisoned(ow) != 0;
    }

    fn tryAcquireSlot(self: *Engine) bool {
        if (!self.ready or self.ownerFailed()) return false;
        return self.state.cmpxchgStrong(state_idle, state_busy, .acquire, .monotonic) == null;
    }

    fn releaseSlot(self: *Engine, poisoned: bool) void {
        if (poisoned) {
            self.state.store(state_poisoned, .release);
            return;
        }
        _ = self.state.cmpxchgStrong(state_busy, state_idle, .release, .monotonic);
    }

    fn waitAndRecord(self: *Engine, job: *AneJob) i32 {
        const rc = sushi_ane_job_wait(job);
        if (rc == ane_status_timeout) {
            self.state.store(state_poisoned, .release);
        }
        return rc;
    }

    fn waitRingFree(self: *Engine, ring_idx: usize) !void {
        if (self.ownerFailed()) return error.AneEvalFailed;
        const r = &self.ring[ring_idx];
        if (r.unpack_epoch > 0 and r.unpack_epoch == self.last_ext_wait_seq) {
            // Consecutive reuse of the same ring slot with no intervening waitForEvent(m4.done_event):
            // force a GPU-side queue fence so the prior unpack finishes before packInDual overwrites in_surf.
            const ev = r.ane_done_ev orelse return error.AneEvalFailed;
            try api.flushEncoderAndWaitEvent(ev, r.seq);
            self.last_ext_wait_seq += 1;
        }
    }

    /// Transactional async ring submission:
    /// 1. Register event listener + arm watchdog FIRST (before GPU can signal pack_ev).
    /// 2. Encode GPU external signal; if encoding fails, abort the registered slot cleanly.
    /// 3. Commit r.seq and next_ring ONLY after both succeed.
    fn scheduleAsyncRing(
        self: *Engine,
        ring_idx: usize,
        bank_a: *AneBank,
        proc_a: i32,
        bank_b: ?*AneBank,
        proc_b: i32,
    ) !u64 {
        const ow = self.owner orelse return error.AneEvalFailed;
        if (self.ownerFailed()) return error.AneEvalFailed;
        const r = &self.ring[ring_idx];
        const pack_ev = r.gpu_pack_ev orelse return error.AneEvalFailed;
        const done_ev = r.ane_done_ev orelse return error.AneEvalFailed;
        const seq = r.seq + 1;
        const rc = sushi_ane_eval_on_event(
            ow,
            @intCast(ring_idx),
            pack_ev.raw,
            seq,
            done_ev.raw,
            seq,
            if (r.status_surf) |sf| sf.surf else null,
            bank_a,
            proc_a,
            r.in_surf_a.?.surf,
            r.out_surf_a.?.surf,
            bank_b,
            proc_b,
            if (bank_b != null) r.in_surf_b.?.surf else null,
            if (bank_b != null) r.out_surf_b.?.surf else null,
        );
        if (rc != 0) {
            if (self.ownerPoisoned()) self.state.store(state_poisoned, .release);
            return error.AneEvalFailed;
        }
        api.encodeExternalSignal(pack_ev, seq) catch |err| {
            sushi_ane_owner_abort_slot(ow, @intCast(ring_idx), seq);
            return err;
        };
        r.seq = seq;
        self.next_ring = (ring_idx + 1) % self.ring_count;
        return seq;
    }

    fn waitAsyncDoneCpu(self: *Engine, ring_idx: usize, seq: u64) void {
        const ow = self.owner orelse return;
        const rc = sushi_ane_owner_wait_seq(ow, @intCast(ring_idx), seq, 20_000);
        if (rc == ane_status_timeout or self.ownerPoisoned()) {
            self.state.store(state_poisoned, .release);
        }
    }

    /// Called after chunk readout: drains in-flight async ANE events (zero GPU stall),
    /// surfaces any per-engine sticky asynchronous ANE error/timeout, and dumps prof stats.
    pub fn finishChunk(self: *Engine) !void {
        if (self.async_enabled) {
            const ow = self.owner orelse return error.AneAsyncFailed;
            var any_async = false;
            for (self.ring[0..self.ring_count]) |r| {
                if (r.seq > 0) any_async = true;
            }
            if (any_async) {
                api.core_mod.submit() catch {};
                for (self.ring[0..self.ring_count], 0..) |r, ri| {
                    if (r.seq > 0) {
                        const rc = sushi_ane_owner_wait_seq(ow, @intCast(ri), r.seq, 20_000);
                        if (rc != 0) {
                            if (self.ownerPoisoned()) self.state.store(state_poisoned, .release);
                            self.dumpProf();
                            return error.AneAsyncFailed;
                        }
                    }
                }
            }
            if (self.ownerFailed()) {
                if (self.ownerPoisoned()) self.state.store(state_poisoned, .release);
                self.dumpProf();
                return error.AneAsyncFailed;
            }
        }
        self.dumpProf();
    }

    pub fn deinit(self: *Engine) void {
        // Block new submissions; flush Metal queue if healthy so pending gpu_pack_ev signals fire,
        // then cancel any pre-wait listeners and wait for THIS engine's active workers to exit.
        // ARC-retained ObjC wrappers ensure deferred reclamation with zero UAF and zero leaks even on timeout.
        _ = self.state.swap(state_shutting_down, .acq_rel);
        if (self.owner) |ow| {
            if (sushi_ane_owner_is_poisoned(ow) == 0 and sushi_ane_owner_has_failed(ow) == 0) {
                api.core_mod.sync() catch {};
            }
            sushi_ane_owner_shutdown(ow);
            _ = sushi_ane_owner_wait_idle(ow, 5_000);
        }

        for (self.shared_slots) |maybe_slot| {
            if (maybe_slot) |slot| api.free(slot.corr);
        }
        if (self.shared_slots.len > 0) self.allocator.free(self.shared_slots);
        for (self.split_slots) |*row| {
            for (row) |*maybe_slot| {
                if (maybe_slot.*) |*slot| {
                    api.free(slot.corr_a);
                    for (0..2) |ri| freeArrIfSet(&slot.out_a[ri]);
                    if (slot.has_b) {
                        api.free(slot.corr_b);
                        for (0..2) |ri| freeArrIfSet(&slot.out_b[ri]);
                    }
                }
            }
        }
        if (self.split_slots.len > 0) self.allocator.free(self.split_slots);

        for (&self.ring) |*r| r.freeArrs();
        for (self.banks.items) |bank| sushi_ane_bank_free(bank);
        for (&self.ring) |*r| r.freeHw();
        if (self.owner) |ow| {
            sushi_ane_owner_release(ow);
            self.owner = null;
        }
        self.banks.deinit(self.allocator);
        self.allocator.destroy(self);
    }

    pub fn hasSharedSlot(self: *const Engine, block_idx: usize, rows: c_int) bool {
        if (!self.ready or rows != tile_rows or block_idx >= self.shared_slots.len) return false;
        if (self.state.load(.acquire) != state_idle or self.ownerFailed()) return false;
        return self.shared_slots[block_idx] != null;
    }

    /// Launches ANE shared_experts MLP; returns null on any transient error so caller falls back to GPU.
    pub fn beginSharedMlp(self: *Engine, s: api.Stream, block_idx: usize, shared_in: Arr) ?SharedJob {
        const sh = api.getShape(shared_in);
        if (sh.len != 2 or sh[0] != tile_rows or sh[1] != self.dim) return null;
        if (block_idx >= self.shared_slots.len) return null;
        const slot = self.shared_slots[block_idx] orelse return null;
        if (!self.tryAcquireSlot()) return null;

        const t0 = if (self.prof_on) api.core_mod.nowNs() else 0;
        const ring_idx: usize = if (self.async_enabled) self.next_ring else 0;
        const r = &self.ring[ring_idx];
        if (self.async_enabled) {
            self.waitRingFree(ring_idx) catch {
                self.releaseSlot(false);
                return null;
            };
        }
        const x_rot = fast6.rotateA16Rows(s, shared_in, .zero) catch {
            self.releaseSlot(false);
            return null;
        };
        defer api.free(x_rot);
        const pack_ok = if (slot.dual_split)
            packInDual(x_rot, r.in_arr_full_a, r.in_arr_full_b)
        else
            packIn(x_rot, r.in_arr_full_a);
        pack_ok catch {
            self.releaseSlot(false);
            return null;
        };

        const bank_a = self.banks.items[slot.bank_a_idx];
        const bank_b: ?*AneBank = if (slot.dual_split) self.banks.items[slot.bank_b_idx] else null;

        if (self.async_enabled) {
            const seq = self.scheduleAsyncRing(ring_idx, bank_a, slot.proc_a, bank_b, slot.proc_b) catch {
                self.releaseSlot(self.ownerPoisoned());
                return null;
            };
            if (self.prof_on) {
                self.prof_shared.calls += 1;
                self.prof_shared.sync_ns += api.core_mod.nowNs() - t0;
            }
            return .{
                .engine = self,
                .job = null,
                .ring_idx = ring_idx,
                .seq = seq,
                .slot = slot,
                .active = true,
            };
        }

        api.synchronize(s) catch {
            self.releaseSlot(false);
            return null;
        };
        if (self.prof_on) {
            self.prof_shared.calls += 1;
            self.prof_shared.sync_ns += api.core_mod.nowNs() - t0;
        }
        const ow = self.owner orelse {
            self.releaseSlot(true);
            return null;
        };
        const job = sushi_ane_eval_async(
            ow,
            bank_a,
            slot.proc_a,
            r.in_surf_a.?.surf,
            r.out_surf_a.?.surf,
            bank_b,
            slot.proc_b,
            if (slot.dual_split) r.in_surf_b.?.surf else null,
            if (slot.dual_split) r.out_surf_b.?.surf else null,
        ) orelse {
            self.releaseSlot(self.ownerPoisoned());
            return null;
        };
        return .{
            .engine = self,
            .job = job,
            .ring_idx = 0,
            .seq = 0,
            .slot = slot,
            .active = true,
        };
    }

    pub fn abortSharedMlp(job: *SharedJob) void {
        if (!job.active) return;
        job.active = false;
        if (job.job) |j| {
            const rc = job.engine.waitAndRecord(j);
            job.engine.releaseSlot(rc == ane_status_timeout);
        } else {
            job.engine.waitAsyncDoneCpu(job.ring_idx, job.seq);
            job.engine.releaseSlot(job.engine.ownerPoisoned());
        }
    }

    /// Joins ANE shared_experts MLP; returns null on eval/timeout/unpack error so caller falls back to GPU.
    /// Contract (async): returned tensor is speculative until finishChunk() succeeds (propagated by mistral5_forward.run).
    pub fn finishSharedMlp(self: *Engine, job: *SharedJob) ?Arr {
        if (!job.active) return null;
        job.active = false;
        const r = &self.ring[job.ring_idx];
        const t0 = if (self.prof_on) api.core_mod.nowNs() else 0;

        if (job.job == null) {
            var unpacked = false;
            defer {
                if (!unpacked) self.waitAsyncDoneCpu(job.ring_idx, job.seq);
                self.releaseSlot(self.ownerPoisoned());
            }
            // P0/P1 #2: check per-engine sticky failure/poison BEFORE encoding GPU wait or unpack!
            if (self.ownerFailed()) return null;
            const done_ev = r.ane_done_ev orelse return null;
            api.flushEncoderAndWaitEvent(done_ev, job.seq) catch return null;
            self.last_ext_wait_seq += 1;
            const t1 = if (self.prof_on) api.core_mod.nowNs() else 0;
            const out = if (!job.slot.dual_split)
                unpackOutInto(r.out_arr_dim_a, job.slot.corr, 0, job.slot.dim, api.none, r.status_arr, job.seq) catch return null
            else
                unpackAdd(r.out_arr_dim_a, r.out_arr_dim_b, job.slot.corr, r.status_arr, job.seq) catch return null;
            r.unpack_epoch = self.last_ext_wait_seq;
            unpacked = true;
            if (self.prof_on) {
                self.prof_shared.wait_ns += t1 - t0;
                self.prof_shared.unpack_ns += api.core_mod.nowNs() - t1;
            }
            return out;
        }

        const rc = self.waitAndRecord(job.job.?);
        const poisoned = (rc == ane_status_timeout);
        defer self.releaseSlot(poisoned);
        const t1 = if (self.prof_on) api.core_mod.nowNs() else 0;
        if (self.prof_on) {
            self.prof_shared.wait_ns += t1 - t0;
            if (rc != 0) self.prof_shared.fails += 1;
        }
        if (rc != 0) return null;
        const out = if (!job.slot.dual_split)
            unpackOutInto(r.out_arr_dim_a, job.slot.corr, 0, job.slot.dim, api.none, r.status_arr, 0) catch return null
        else
            unpackAdd(r.out_arr_dim_a, r.out_arr_dim_b, job.slot.corr, r.status_arr, 0) catch return null;
        if (self.prof_on) self.prof_shared.unpack_ns += api.core_mod.nowNs() - t1;
        return out;
    }

    /// Executes 2xANE + GPU N-split projection; returns null on ANY error so caller runs full GPU path on original x.
    pub fn trySplitLinear(
        self: *Engine,
        s: api.Stream,
        block_idx: usize,
        kind: ProjKind,
        x: Arr,
        w: Arr,
        sc: Arr,
    ) ?Arr {
        if (block_idx >= self.split_slots.len) return null;
        const slot = self.split_slots[block_idx][@intFromEnum(kind)] orelse return null;
        const sh = api.getShape(x);
        if (sh.len != 2 or sh[1] != slot.k or sh[0] < tile_rows or @rem(sh[0], tile_rows) != 0) return null;
        if (!self.tryAcquireSlot()) return null;
        var poisoned = false;
        defer self.releaseSlot(poisoned or self.ownerPoisoned());

        if (sh[0] == tile_rows) {
            return self.splitLinearTile(s, kind, slot, x, w, sc, &poisoned) catch null;
        }

        const n_tiles: usize = @intCast(@divExact(sh[0], tile_rows));
        const parts = self.allocator.alloc(Arr, n_tiles) catch return null;
        defer self.allocator.free(parts);
        var done: usize = 0;
        defer for (0..done) |i| api.free(parts[i]);
        for (0..n_tiles) |ti| {
            const r0: c_int = @intCast(ti * @as(usize, @intCast(tile_rows)));
            const x_tile = api.slice(x, &.{ r0, 0 }, &.{ r0 + tile_rows, slot.k }, &.{ 1, 1 }) catch return null;
            defer api.free(x_tile);
            const xc = api.contiguous(x_tile) catch return null;
            defer api.free(xc);
            parts[ti] = self.splitLinearTile(s, kind, slot, xc, w, sc, &poisoned) catch return null;
            done = ti + 1;
        }
        return api.concat(parts, 0) catch null;
    }

    /// Contract (async): returned tensor is speculative until finishChunk() succeeds (propagated by mistral5_forward.run).
    fn splitLinearTile(self: *Engine, s: api.Stream, kind: ProjKind, slot: SplitSlot, x: Arr, w: Arr, sc: Arr, poisoned: *bool) !Arr {
        const st = &self.prof_split[@intFromEnum(kind)];
        const t0 = if (self.prof_on) api.core_mod.nowNs() else 0;
        const ring_idx: usize = if (self.async_enabled) self.next_ring else 0;
        const r = &self.ring[ring_idx];
        if (self.async_enabled) try self.waitRingFree(ring_idx);
        const x_rot = try fast6.rotateA16Rows(s, x, .zero);
        defer api.free(x_rot);

        if (slot.has_b) {
            try packInDual(x_rot, r.in_arr_full_a, r.in_arr_full_b);
        } else {
            try packIn(x_rot, r.in_arr_full_a);
        }
        const bank_a = self.banks.items[slot.bank_a_idx];
        const bank_b: ?*AneBank = if (slot.has_b) self.banks.items[slot.bank_b_idx] else null;

        if (self.async_enabled) {
            const seq = try self.scheduleAsyncRing(ring_idx, bank_a, slot.proc_a, bank_b, slot.proc_b);
            var unpacked = false;
            errdefer if (!unpacked) self.waitAsyncDoneCpu(ring_idx, seq);
            const t1 = if (self.prof_on) api.core_mod.nowNs() else 0;

            var y = try fast6.linearRotatedSliceN(s, x_rot, w, sc, 0, slot.n_gpu, slot.n_total, .bfloat16, api.none);
            errdefer api.free(y);
            const t2 = if (self.prof_on) api.core_mod.nowNs() else 0;

            // P0/P1 #2: check per-engine sticky failure/poison BEFORE encoding GPU wait or unpack!
            if (self.ownerFailed()) return error.AneEvalFailed;
            const done_ev = r.ane_done_ev orelse return error.AneEvalFailed;
            try api.flushEncoderAndWaitEvent(done_ev, seq);
            self.last_ext_wait_seq += 1;
            const t3 = if (self.prof_on) api.core_mod.nowNs() else 0;

            const y1 = try unpackOutInto(slot.out_a[ring_idx], slot.corr_a, slot.n_gpu, slot.n_total, y, r.status_arr, seq);
            api.free(y);
            y = y1;
            if (slot.has_b) {
                const y2 = try unpackOutInto(slot.out_b[ring_idx], slot.corr_b, slot.n_gpu + slot.n_a, slot.n_total, y, r.status_arr, seq);
                api.free(y);
                y = y2;
            }
            r.unpack_epoch = self.last_ext_wait_seq;
            unpacked = true;
            if (self.prof_on) {
                st.calls += 1;
                st.sync_ns += t1 - t0;
                st.gpu_sub_ns += t2 - t1;
                st.wait_ns += t3 - t2;
                st.unpack_ns += api.core_mod.nowNs() - t3;
            }
            return y;
        }

        try api.synchronize(s);
        const t1 = if (self.prof_on) api.core_mod.nowNs() else 0;

        const ow = self.owner orelse return error.AneEvalFailed;
        const job = sushi_ane_eval_async(
            ow,
            bank_a,
            slot.proc_a,
            r.in_surf_a.?.surf,
            r.out_surf_a.?.surf,
            bank_b,
            slot.proc_b,
            if (slot.has_b) r.in_surf_b.?.surf else null,
            if (slot.has_b) r.out_surf_b.?.surf else null,
        ) orelse return error.AneEvalFailed;
        var job_active = true;
        errdefer if (job_active) {
            if (self.waitAndRecord(job) == ane_status_timeout) poisoned.* = true;
        };

        var y = try fast6.linearRotatedSliceN(s, x_rot, w, sc, 0, slot.n_gpu, slot.n_total, .bfloat16, api.none);
        errdefer api.free(y);
        try api.asyncEval(&.{y});
        const t2 = if (self.prof_on) api.core_mod.nowNs() else 0;

        job_active = false;
        const rc = self.waitAndRecord(job);
        if (rc == ane_status_timeout) poisoned.* = true;
        const t3 = if (self.prof_on) api.core_mod.nowNs() else 0;
        if (self.prof_on) {
            st.calls += 1;
            st.sync_ns += t1 - t0;
            st.gpu_sub_ns += t2 - t1;
            st.wait_ns += t3 - t2;
            if (rc != 0) st.fails += 1;
        }
        if (rc != 0) return error.AneEvalFailed;

        const t4 = if (self.prof_on) api.core_mod.nowNs() else 0;
        const y1 = try unpackOutInto(slot.out_a[0], slot.corr_a, slot.n_gpu, slot.n_total, y, r.status_arr, 0);
        api.free(y);
        y = y1;

        if (slot.has_b) {
            const y2 = try unpackOutInto(slot.out_b[0], slot.corr_b, slot.n_gpu + slot.n_a, slot.n_total, y, r.status_arr, 0);
            api.free(y);
            y = y2;
        }
        if (self.prof_on) st.unpack_ns += api.core_mod.nowNs() - t4;
        return y;
    }
};

// ── Unit Tests ───────────────────────────────────────────────────────────────────────────────────

fn makeSyntheticFast6(allocator: std.mem.Allocator, n: c_int, k: c_int, seed: u64) !struct { w: Arr, sc: Arr } {
    const k_words = fast6_tables.wordsForK(@intCast(k));
    const n_u: usize = @intCast(n);
    const words = try allocator.alloc(i32, n_u * k_words);
    defer allocator.free(words);
    const scales = try allocator.alloc(f32, n_u);
    defer allocator.free(scales);

    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const groups = @divExact(@as(usize, @intCast(k)), 128);
    for (0..n_u) |r| {
        const row = words[r * k_words ..][0..k_words];
        for (0..groups * 24) |j| row[j] = @bitCast(rnd.int(u32));
        const meta_bytes = std.mem.sliceAsBytes(row[groups * 24 ..]);
        const meta_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, meta_bytes));
        for (0..groups) |g| meta_u16[g] = rnd.int(u16);
        scales[r] = 3.0e-4 + rnd.float(f32) * 5.0e-4;
    }
    const w = try api.newData(words.ptr, &.{ n, @intCast(k_words) }, .int32);
    errdefer api.free(w);
    const sc = try api.newData(scales.ptr, &.{ 1, n }, .float32);
    return .{ .w = w, .sc = sc };
}

fn relL2AndMaxAbs(got: []const f32, ref: []const f32) struct { rel_l2: f64, max_abs: f64 } {
    var err2: f64 = 0;
    var ref2: f64 = 0;
    var max_abs: f64 = 0;
    for (got, ref) |g, r| {
        const d = @abs(@as(f64, g) - @as(f64, r));
        if (d > max_abs) max_abs = d;
        err2 += d * d;
        ref2 += @as(f64, r) * @as(f64, r);
    }
    return .{ .rel_l2 = @sqrt(err2 / (ref2 + 1e-30)), .max_abs = max_abs };
}

test "mistral5_ane: INT8 conv and dual-split shared_mlp match GPU fast6_g1" {
    if (probeCount() < 1) return;
    const alloc = std.testing.allocator;
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const S: c_int = 256;
    const D: c_int = 256;
    const H: c_int = 256;
    const H_half: c_int = 128;

    const p1 = try makeSyntheticFast6(alloc, H, D, 101);
    defer api.free(p1.w);
    defer api.free(p1.sc);
    const p2 = try makeSyntheticFast6(alloc, D, H, 202);
    defer api.free(p2.w);
    defer api.free(p2.sc);

    const x_f32 = try alloc.alloc(f32, @intCast(S * D));
    defer alloc.free(x_f32);
    var prng = std.Random.DefaultPrng.init(303);
    const rnd = prng.random();
    for (x_f32) |*v| v.* = (rnd.float(f32) - 0.5) * 8.0;
    const x_tmp = try api.newData(x_f32.ptr, &.{ S, D }, .float32);
    defer api.free(x_tmp);
    const x = try api.astype(x_tmp, .bfloat16);
    defer api.free(x);

    const y1_gpu = try fast6.linear(s, x, p1.w, p1.sc, .zero);
    defer api.free(y1_gpu);
    const act_gpu = try mlp.activateScaled(y1_gpu, 16.0);
    defer api.free(act_gpu);
    const y2_gpu = try fast6.linear(s, act_gpu, p2.w, p2.sc, .zero);
    defer api.free(y2_gpu);

    const y1_ref_arr = try api.astype(y1_gpu, .float32);
    defer api.free(y1_ref_arr);
    const y2_ref_arr = try api.astype(y2_gpu, .float32);
    defer api.free(y2_ref_arr);
    const y1_ref = try api.data(f32, y1_ref_arr);
    const y2_ref = try api.data(f32, y2_ref_arr);

    // Full conv check + dual H-split shared_mlp check (H_half=128 on Bank A + H_half=128 w/ h128_col_offset=128 on Bank B).
    const w1_full = try alloc.alloc(i8, @intCast(H * D));
    defer alloc.free(w1_full);
    const s1_conv = try alloc.alloc(u16, @intCast(H));
    defer alloc.free(s1_conv);
    const corr1 = try alloc.alloc(f32, @intCast(H));
    defer alloc.free(corr1);
    try decodeFast6Rows(p1.w, p1.sc, 0, @intCast(H), scale_boost_out, w1_full, s1_conv, corr1);

    const w1a = try alloc.alloc(i8, @intCast(H_half * D));
    defer alloc.free(w1a);
    const s1a = try alloc.alloc(u16, @intCast(H_half));
    defer alloc.free(s1a);
    const w2a = try alloc.alloc(i8, @intCast(D * H_half));
    defer alloc.free(w2a);
    const s2a = try alloc.alloc(u16, @intCast(D));
    defer alloc.free(s2a);
    const corr2 = try alloc.alloc(f32, @intCast(D));
    defer alloc.free(corr2);
    const w1b = try alloc.alloc(i8, @intCast(H_half * D));
    defer alloc.free(w1b);
    const s1b = try alloc.alloc(u16, @intCast(H_half));
    defer alloc.free(s1b);
    const w2b = try alloc.alloc(i8, @intCast(D * H_half));
    defer alloc.free(w2b);
    const s2b = try alloc.alloc(u16, @intCast(D));
    defer alloc.free(s2b);

    const ic1a = try alloc.alloc(u16, @intCast(H_half));
    defer alloc.free(ic1a);
    const ic1b = try alloc.alloc(u16, @intCast(H_half));
    defer alloc.free(ic1b);
    const lin1: W.DenseLin = .{ .weight = p1.w, .scales = p1.sc, .mode = .fast6_g1 };
    try Engine.decodeSharedW1(alloc, lin1, 0, @intCast(H_half), @intCast(D), 16.0, w1a, s1a, ic1a);
    try decodeFast6Slice(p2.w, p2.sc, 0, @intCast(D), 0, @intCast(H_half), scale_boost_out, w2a, s2a, corr2);
    try Engine.decodeSharedW1(alloc, lin1, @intCast(H_half), @intCast(H_half), @intCast(D), 16.0, w1b, s1b, ic1b);
    const corr2b = try alloc.alloc(f32, @intCast(D));
    defer alloc.free(corr2b);
    try decodeFast6Slice(p2.w, p2.sc, 0, @intCast(D), @intCast(H_half), @intCast(H_half), scale_boost_out, w2b, s2b, corr2b);
    try std.testing.expectEqualSlices(u16, s2a, s2b);

    const specs_a = [_]AneProcSpec{
        .{ .kind = @intFromEnum(AneProcKind.conv_int8), .s = S, .k = D, .n = H, .w1 = w1_full.ptr, .s1 = s1_conv.ptr },
        .{ .kind = @intFromEnum(AneProcKind.shared_mlp_int8), .s = S, .k = D, .n = H_half, .w1 = w1a.ptr, .s1 = s1a.ptr, .w2 = w2a.ptr, .s2 = s2a.ptr, .clamp_scale = 16.0, .boost1 = scale_boost_w1, .h128_col_offset = 0, .inv_c1 = ic1a.ptr },
    };
    const specs_b = [_]AneProcSpec{
        .{ .kind = @intFromEnum(AneProcKind.shared_mlp_int8), .s = S, .k = D, .n = H_half, .w1 = w1b.ptr, .s1 = s1b.ptr, .w2 = w2b.ptr, .s2 = s2b.ptr, .clamp_scale = 16.0, .boost1 = scale_boost_w1, .h128_col_offset = H_half, .inv_c1 = ic1b.ptr },
    };
    const bank_a = sushi_ane_bank_create(&specs_a, specs_a.len) orelse return error.AneBankCreateFailed;
    defer sushi_ane_bank_free(bank_a);
    const bank_b = sushi_ane_bank_create(&specs_b, specs_b.len) orelse return error.AneBankCreateFailed;
    defer sushi_ane_bank_free(bank_b);

    var in_a = try SurfaceBuf.init(@intCast(D * S * 2));
    defer in_a.deinit();
    var in_b = try SurfaceBuf.init(@intCast(D * S * 2));
    defer in_b.deinit();
    var out_a = try SurfaceBuf.init(@intCast(H * S * 2));
    defer out_a.deinit();
    var out_b = try SurfaceBuf.init(@intCast(H * S * 2));
    defer out_b.deinit();

    const in_arr_a = try in_a.wrapF16(D, S);
    defer api.free(in_arr_a);
    const in_arr_b = try in_b.wrapF16(D, S);
    defer api.free(in_arr_b);
    const out_arr_a = try out_a.wrapF16(H, S);
    defer api.free(out_arr_a);
    const out_arr_b = try out_b.wrapF16(D, S);
    defer api.free(out_arr_b);

    const x_rot = try fast6.rotateA16Rows(s, x, .zero);
    defer api.free(x_rot);
    try packIn(x_rot, in_arr_a);
    try api.copyInto(in_arr_b, in_arr_a);
    try api.synchronize(s);

    try std.testing.expectEqual(@as(i32, 0), sushi_ane_eval_one(bank_a, 0, in_a.surf, out_a.surf));
    const corr1_arr = try api.newData(corr1.ptr, &.{H}, .float32);
    defer api.free(corr1_arr);
    const y1_ane = try unpackOutInto(out_arr_a, corr1_arr, 0, H, api.none, api.none, 0);
    defer api.free(y1_ane);
    const y1_ane_f32 = try api.astype(y1_ane, .float32);
    defer api.free(y1_ane_f32);
    const m1 = relL2AndMaxAbs(try api.data(f32, y1_ane_f32), y1_ref);
    try std.testing.expect(m1.rel_l2 < 0.003);

    const test_owner = sushi_ane_owner_create() orelse return error.OutOfMemory;
    defer {
        sushi_ane_owner_shutdown(test_owner);
        _ = sushi_ane_owner_wait_idle(test_owner, 5_000);
        sushi_ane_owner_release(test_owner);
    }
    const job = sushi_ane_eval_async(test_owner, bank_a, 1, in_a.surf, out_a.surf, bank_b, 0, in_b.surf, out_b.surf) orelse return error.AneEvalFailed;
    try std.testing.expectEqual(@as(i32, 0), sushi_ane_job_wait(job));
    const corr2_arr = try api.newData(corr2.ptr, &.{D}, .float32);
    defer api.free(corr2_arr);
    const y2_ane = try unpackAdd(out_arr_a, out_arr_b, corr2_arr, api.none, 0);
    defer api.free(y2_ane);
    const y2_ane_f32 = try api.astype(y2_ane, .float32);
    defer api.free(y2_ane_f32);
    const m2 = relL2AndMaxAbs(try api.data(f32, y2_ane_f32), y2_ref);
    try std.testing.expect(m2.rel_l2 < 0.006);
}

test "mistral5_ane: GPU + 2xANE N-split linearRotatedSliceN matches GPU fast6_g1" {
    if (probeCount() < 1) return;
    const alloc = std.testing.allocator;
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const S: c_int = 256;
    const K: c_int = 256;
    const N_total: c_int = 512;
    const N_gpu: c_int = 256;
    const N_a: c_int = 128;
    const N_b: c_int = 128;

    const p = try makeSyntheticFast6(alloc, N_total, K, 404);
    defer api.free(p.w);
    defer api.free(p.sc);

    const x_f32 = try alloc.alloc(f32, @intCast(S * K));
    defer alloc.free(x_f32);
    var prng = std.Random.DefaultPrng.init(505);
    const rnd = prng.random();
    for (x_f32) |*v| v.* = (rnd.float(f32) - 0.5) * 4.0;
    const x_tmp = try api.newData(x_f32.ptr, &.{ S, K }, .float32);
    defer api.free(x_tmp);
    const x = try api.astype(x_tmp, .bfloat16);
    defer api.free(x);

    const y_ref_bf = try fast6.linear(s, x, p.w, p.sc, .zero);
    defer api.free(y_ref_bf);
    const y_ref_arr = try api.astype(y_ref_bf, .float32);
    defer api.free(y_ref_arr);
    const y_ref = try api.data(f32, y_ref_arr);

    const wa = try alloc.alloc(i8, @intCast(N_a * K));
    defer alloc.free(wa);
    const sa = try alloc.alloc(u16, @intCast(N_a));
    defer alloc.free(sa);
    const ca = try alloc.alloc(f32, @intCast(N_a));
    defer alloc.free(ca);
    const wb = try alloc.alloc(i8, @intCast(N_b * K));
    defer alloc.free(wb);
    const sb = try alloc.alloc(u16, @intCast(N_b));
    defer alloc.free(sb);
    const cb = try alloc.alloc(f32, @intCast(N_b));
    defer alloc.free(cb);

    try decodeFast6Rows(p.w, p.sc, @intCast(N_gpu), @intCast(N_a), scale_boost_out, wa, sa, ca);
    try decodeFast6Rows(p.w, p.sc, @intCast(N_gpu + N_a), @intCast(N_b), scale_boost_out, wb, sb, cb);

    const spec_a = [_]AneProcSpec{.{ .kind = @intFromEnum(AneProcKind.conv_int8), .s = S, .k = K, .n = N_a, .w1 = wa.ptr, .s1 = sa.ptr }};
    const spec_b = [_]AneProcSpec{.{ .kind = @intFromEnum(AneProcKind.conv_int8), .s = S, .k = K, .n = N_b, .w1 = wb.ptr, .s1 = sb.ptr }};
    const bank_a = sushi_ane_bank_create(&spec_a, 1) orelse return error.AneBankCreateFailed;
    defer sushi_ane_bank_free(bank_a);
    const bank_b = sushi_ane_bank_create(&spec_b, 1) orelse return error.AneBankCreateFailed;
    defer sushi_ane_bank_free(bank_b);

    var in_a = try SurfaceBuf.init(@intCast(K * S * 2));
    defer in_a.deinit();
    var in_b = try SurfaceBuf.init(@intCast(K * S * 2));
    defer in_b.deinit();
    var out_a = try SurfaceBuf.init(@intCast(N_a * S * 2));
    defer out_a.deinit();
    var out_b = try SurfaceBuf.init(@intCast(N_b * S * 2));
    defer out_b.deinit();

    const x_rot = try fast6.rotateA16Rows(s, x, .zero);
    defer api.free(x_rot);
    const in_arr_a = try in_a.wrapF16(K, S);
    defer api.free(in_arr_a);
    const in_arr_b = try in_b.wrapF16(K, S);
    defer api.free(in_arr_b);
    try packIn(x_rot, in_arr_a);
    try api.copyInto(in_arr_b, in_arr_a);
    try api.synchronize(s);

    const test_owner = sushi_ane_owner_create() orelse return error.OutOfMemory;
    defer {
        sushi_ane_owner_shutdown(test_owner);
        _ = sushi_ane_owner_wait_idle(test_owner, 5_000);
        sushi_ane_owner_release(test_owner);
    }
    const job = sushi_ane_eval_async(test_owner, bank_a, 0, in_a.surf, out_a.surf, bank_b, 0, in_b.surf, out_b.surf) orelse return error.AneEvalFailed;
    var y = try fast6.linearRotatedSliceN(s, x_rot, p.w, p.sc, 0, N_gpu, N_total, .bfloat16, api.none);
    defer api.free(y);
    try api.asyncEval(&.{y});
    try std.testing.expectEqual(@as(i32, 0), sushi_ane_job_wait(job));

    const ca_arr = try api.newData(ca.ptr, &.{N_a}, .float32);
    defer api.free(ca_arr);
    const cb_arr = try api.newData(cb.ptr, &.{N_b}, .float32);
    defer api.free(cb_arr);
    const oa_arr = try out_a.wrapF16(N_a, S);
    defer api.free(oa_arr);
    const ob_arr = try out_b.wrapF16(N_b, S);
    defer api.free(ob_arr);

    const y1 = try unpackOutInto(oa_arr, ca_arr, N_gpu, N_total, y, api.none, 0);
    api.free(y);
    y = y1;
    const y2 = try unpackOutInto(ob_arr, cb_arr, N_gpu + N_a, N_total, y, api.none, 0);
    api.free(y);
    y = y2;

    const y_got_arr = try api.astype(y, .float32);
    defer api.free(y_got_arr);
    const m = relL2AndMaxAbs(try api.data(f32, y_got_arr), y_ref);
    try std.testing.expect(m.rel_l2 < 0.003);
}

test "mistral5_ane: decodeFast6Slice rejects scale underflow, overflow, and non-finite scales" {
    const alloc = std.testing.allocator;
    const k: c_int = 128;
    const n: c_int = 4;
    const k_words = fast6_tables.wordsForK(@intCast(k));
    const words = try alloc.alloc(i32, @as(usize, @intCast(n)) * k_words);
    defer alloc.free(words);
    @memset(words, 0);
    const w = try api.newData(words.ptr, &.{ n, @intCast(k_words) }, .int32);
    defer api.free(w);

    var out_w: [4 * 128]i8 = undefined;
    var out_s: [4]u16 = undefined;
    var out_c: [4]f32 = undefined;

    // Pruned/tiny scale with FP32 corr uses exact 1/128 fallback scale instead of silent zeroing.
    const sc_under = [_]f32{ 1e-4, 4.2e-21, 1e-4, 1e-4 };
    const scu = try api.newData(&sc_under, &.{ 1, n }, .float32);
    defer api.free(scu);
    try decodeFast6Slice(w, scu, 0, 4, 0, 128, scale_boost_out, &out_w, &out_s, &out_c);
    try std.testing.expectApproxEqAbs(@as(f32, 4.2e-21), f16BitsToF32(out_s[1]) * out_c[1], 1e-26);

    // Without FP32 corr (shared w1), FP16 overflow and non-negligible underflow must reject.
    const sc_over = [_]f32{ 1e-4, 5000.0, 1e-4, 1e-4 };
    const sco = try api.newData(&sc_over, &.{ 1, n }, .float32);
    defer api.free(sco);
    try @import("../test_expect.zig").expectError(error.AneScaleOutOfRange, decodeFast6Slice(w, sco, 0, 4, 0, 128, scale_boost_w1, &out_w, &out_s, null));

    const sc_bad_under = [_]f32{ 1e-4, 1e-6, 1e-4, 1e-4 };
    const scbu = try api.newData(&sc_bad_under, &.{ 1, n }, .float32);
    defer api.free(scbu);
    try @import("../test_expect.zig").expectError(error.AneScaleOutOfRange, decodeFast6Slice(w, scbu, 0, 4, 0, 128, 1.0e-4, &out_w, &out_s, null));
    // Tiny nonzero scale (4.2e-21, 1e-12) MUST reject without corr (never silently zeroed), and preserve with corr.
    try @import("../test_expect.zig").expectError(error.AneScaleOutOfRange, decodeFast6Slice(w, scu, 0, 4, 0, 128, scale_boost_w1, &out_w, &out_s, null));
    const sc_tiny12 = [_]f32{ 1e-4, 1.0e-12, 1e-4, 1e-4 };
    const sct12 = try api.newData(&sc_tiny12, &.{ 1, n }, .float32);
    defer api.free(sct12);
    try @import("../test_expect.zig").expectError(error.AneScaleOutOfRange, decodeFast6Slice(w, sct12, 0, 4, 0, 128, scale_boost_w1, &out_w, &out_s, null));
    try decodeFast6Slice(w, sct12, 0, 4, 0, 128, scale_boost_w1, &out_w, &out_s, &out_c);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0e-12), f16BitsToF32(out_s[1]) * out_c[1], 1e-18);

    const sc_nan = [_]f32{ 1e-4, std.math.nan(f32), 1e-4, 1e-4 };
    const scn = try api.newData(&sc_nan, &.{ 1, n }, .float32);
    defer api.free(scn);
    try @import("../test_expect.zig").expectError(error.AneScaleOutOfRange, decodeFast6Slice(w, scn, 0, 4, 0, 128, scale_boost_out, &out_w, &out_s, &out_c));

    const sc_zero = [_]f32{ 0.0, 5e-4, 0.0, 5e-4 };
    const scz = try api.newData(&sc_zero, &.{ 1, n }, .float32);
    defer api.free(scz);
    try decodeFast6Slice(w, scz, 0, 4, 0, 128, scale_boost_out, &out_w, &out_s, &out_c);
    try std.testing.expectEqual(@as(u16, 0), out_s[0]);
    try std.testing.expectEqual(@as(f32, 1.0), out_c[0]);
}

test "mistral5_ane: planSplit enforces 128-align on both ANE slices, 64-align on GPU, and checked math" {
    try std.testing.expect(planSplit(30720, 5632, 0, true) == null);
    try std.testing.expect(planSplit(30720, 16384, 34, true) == null);
    const pgdp_wo = planSplit(5632, 2560, 44, true).?;
    try std.testing.expectEqual(@as(usize, 5632), pgdp_wo.n_gpu + pgdp_wo.n_a + pgdp_wo.n_b);
    const pdsa_wo = planSplit(5632, 8192, 44, true).?;
    try std.testing.expectEqual(@as(usize, 5632), pdsa_wo.n_gpu + pdsa_wo.n_a + pdsa_wo.n_b);
    try std.testing.expect(planSplit(30880, 5632, 95, true) == null);
    try std.testing.expect(planSplit(std.math.maxInt(usize) - 63, 5632, 34, true) == null);
    try std.testing.expect(planSplit(30896, 5632, 34, true) == null); // not 32-aligned

    // Exact NemoChonk-Flash gdp_in fused width (30880 = 64*482 + 32): both ANE slices stay 128-aligned.
    const pgdp = planSplit(30880, 5632, 34, true).?;
    try std.testing.expectEqual(@as(usize, 0), pgdp.n_a % 128);
    try std.testing.expectEqual(@as(usize, 0), pgdp.n_b % 128);
    try std.testing.expectEqual(pgdp.n_a, pgdp.n_b);
    try std.testing.expectEqual(@as(usize, 30880), pgdp.n_gpu + pgdp.n_a + pgdp.n_b);
}

test "mistral5_ane: packIn and packInDual clamp BF16 outliers to finite FP16 bounds" {
    const x_f32 = try api.newData(&[_]f32{ 1.0e10, -1.0e10, 12.5, -0.25 }, &.{ 2, 2 }, .float32);
    defer api.free(x_f32);
    const x_bf = try api.astype(x_f32, .bfloat16);
    defer api.free(x_bf);

    const out0 = try api.zeros(&.{ 2, 2 }, .float16);
    defer api.free(out0);
    const out1 = try api.zeros(&.{ 2, 2 }, .float16);
    defer api.free(out1);
    try packInDual(x_bf, out0, out1);
    try api.core_mod.sync();

    const o0_f32 = try api.astype(out0, .float32);
    defer api.free(o0_f32);
    const o1_f32 = try api.astype(out1, .float32);
    defer api.free(o1_f32);
    const d0 = try api.data(f32, o0_f32);
    const d1 = try api.data(f32, o1_f32);
    for (d0, d1) |v0, v1| {
        try std.testing.expect(std.math.isFinite(v0));
        try std.testing.expectEqual(v0, v1);
    }
    try std.testing.expectEqual(@as(f32, 65504.0), d0[0]);
    try std.testing.expectEqual(@as(f32, -65504.0), d0[2]);
}

test "mistral5_ane: single-flight and poisoned state cleanly fall back to null without error" {
    const alloc = std.testing.allocator;
    const eng = try alloc.create(Engine);
    eng.* = .{ .allocator = alloc, .owner = sushi_ane_owner_create(), .dim = 128, .ready = true };
    defer eng.deinit();

    try std.testing.expect(eng.tryAcquireSlot());
    try std.testing.expect(!eng.tryAcquireSlot());
    eng.releaseSlot(false);
    try std.testing.expect(eng.tryAcquireSlot());

    eng.releaseSlot(true);
    try std.testing.expect(!eng.tryAcquireSlot());
}

test "mistral5_ane: oversized IOSurface packInDual writes in-place (zero detach) and sliced out views match GPU" {
    if (probeCount() < 1) return;
    const alloc = std.testing.allocator;
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const S: c_int = 256;
    const K: c_int = 256;
    const max_K: c_int = 512;
    const N_total: c_int = 512;
    const N_gpu: c_int = 256;
    const N_a: c_int = 128;
    const N_b: c_int = 128;
    const max_N: c_int = 256;

    const p = try makeSyntheticFast6(alloc, N_total, K, 777);
    defer api.free(p.w);
    defer api.free(p.sc);

    const x_f32 = try alloc.alloc(f32, @intCast(S * K));
    defer alloc.free(x_f32);
    var prng = std.Random.DefaultPrng.init(888);
    const rnd = prng.random();
    for (x_f32) |*v| v.* = (rnd.float(f32) - 0.5) * 4.0;
    const x_tmp = try api.newData(x_f32.ptr, &.{ S, K }, .float32);
    defer api.free(x_tmp);
    const x = try api.astype(x_tmp, .bfloat16);
    defer api.free(x);

    const y_ref_bf = try fast6.linear(s, x, p.w, p.sc, .zero);
    defer api.free(y_ref_bf);
    const y_ref_arr = try api.astype(y_ref_bf, .float32);
    defer api.free(y_ref_arr);
    const y_ref = try api.data(f32, y_ref_arr);

    const wa = try alloc.alloc(i8, @intCast(N_a * K));
    defer alloc.free(wa);
    const sa = try alloc.alloc(u16, @intCast(N_a));
    defer alloc.free(sa);
    const ca = try alloc.alloc(f32, @intCast(N_a));
    defer alloc.free(ca);
    const wb = try alloc.alloc(i8, @intCast(N_b * K));
    defer alloc.free(wb);
    const sb = try alloc.alloc(u16, @intCast(N_b));
    defer alloc.free(sb);
    const cb = try alloc.alloc(f32, @intCast(N_b));
    defer alloc.free(cb);

    try decodeFast6Rows(p.w, p.sc, @intCast(N_gpu), @intCast(N_a), scale_boost_out, wa, sa, ca);
    try decodeFast6Rows(p.w, p.sc, @intCast(N_gpu + N_a), @intCast(N_b), scale_boost_out, wb, sb, cb);

    const spec_a = [_]AneProcSpec{.{ .kind = @intFromEnum(AneProcKind.conv_int8), .s = S, .k = K, .n = N_a, .w1 = wa.ptr, .s1 = sa.ptr }};
    const spec_b = [_]AneProcSpec{.{ .kind = @intFromEnum(AneProcKind.conv_int8), .s = S, .k = K, .n = N_b, .w1 = wb.ptr, .s1 = sb.ptr }};
    const bank_a = sushi_ane_bank_create(&spec_a, 1) orelse return error.AneBankCreateFailed;
    defer sushi_ane_bank_free(bank_a);
    const bank_b = sushi_ane_bank_create(&spec_b, 1) orelse return error.AneBankCreateFailed;
    defer sushi_ane_bank_free(bank_b);

    // Oversized IOSurfaces matching Engine.init() layout: SOLE in_arr_full_a/b (refcount=1), SLICED out views!
    var in_a = try SurfaceBuf.init(@intCast(max_K * S * 2));
    defer in_a.deinit();
    var in_b = try SurfaceBuf.init(@intCast(max_K * S * 2));
    defer in_b.deinit();
    var out_a = try SurfaceBuf.init(@intCast(max_N * S * 2));
    defer out_a.deinit();
    var out_b = try SurfaceBuf.init(@intCast(max_N * S * 2));
    defer out_b.deinit();

    const in_full_a = try in_a.wrapF16(max_K, S);
    defer api.free(in_full_a);
    const in_full_b = try in_b.wrapF16(max_K, S);
    defer api.free(in_full_b);
    const out_full_a = try out_a.wrapF16(max_N, S);
    defer api.free(out_full_a);
    const out_full_b = try out_b.wrapF16(max_N, S);
    defer api.free(out_full_b);

    const out_view_a = try api.slice(out_full_a, &.{ 0, 0 }, &.{ N_a, S }, &.{ 1, 1 });
    defer api.free(out_view_a);
    const out_view_b = try api.slice(out_full_b, &.{ 0, 0 }, &.{ N_b, S }, &.{ 1, 1 });
    defer api.free(out_view_b);

    const x_rot = try fast6.rotateA16Rows(s, x, .zero);
    defer api.free(x_rot);
    // Must succeed without AneSurfaceDetached!
    try packInDual(x_rot, in_full_a, in_full_b);
    try api.synchronize(s);

    const test_owner = sushi_ane_owner_create() orelse return error.OutOfMemory;
    defer {
        sushi_ane_owner_shutdown(test_owner);
        _ = sushi_ane_owner_wait_idle(test_owner, 5_000);
        sushi_ane_owner_release(test_owner);
    }
    const job = sushi_ane_eval_async(test_owner, bank_a, 0, in_a.surf, out_a.surf, bank_b, 0, in_b.surf, out_b.surf) orelse return error.AneEvalFailed;
    var y = try fast6.linearRotatedSliceN(s, x_rot, p.w, p.sc, 0, N_gpu, N_total, .bfloat16, api.none);
    defer api.free(y);
    try api.asyncEval(&.{y});
    try std.testing.expectEqual(@as(i32, 0), sushi_ane_job_wait(job));

    const ca_arr = try api.newData(ca.ptr, &.{N_a}, .float32);
    defer api.free(ca_arr);
    const cb_arr = try api.newData(cb.ptr, &.{N_b}, .float32);
    defer api.free(cb_arr);
    const y1 = try unpackOutInto(out_view_a, ca_arr, N_gpu, N_total, y, api.none, 0);
    api.free(y);
    y = y1;
    const y2 = try unpackOutInto(out_view_b, cb_arr, N_gpu + N_a, N_total, y, api.none, 0);
    api.free(y);
    y = y2;

    const y_got_arr = try api.astype(y, .float32);
    defer api.free(y_got_arr);
    const m = relL2AndMaxAbs(try api.data(f32, y_got_arr), y_ref);
    try std.testing.expect(m.rel_l2 < 0.003);
}

test "mistral5_ane: compileSharedBanks and compileSplitBanks terminate on AneScaleOutOfRange without hanging" {
    const alloc = std.testing.allocator;
    const D: c_int = 128;
    const H: c_int = 256;
    const k_words_d = fast6_tables.wordsForK(@intCast(D));
    const k_words_h = fast6_tables.wordsForK(@intCast(H));
    const wd_zeros = try alloc.alloc(i32, @as(usize, @intCast(H)) * k_words_d);
    defer alloc.free(wd_zeros);
    @memset(wd_zeros, 0);
    const wh_zeros = try alloc.alloc(i32, @as(usize, @intCast(D)) * k_words_h);
    defer alloc.free(wh_zeros);
    @memset(wh_zeros, 0);
    const w1_arr = try api.newData(wd_zeros.ptr, &.{ H, @intCast(k_words_d) }, .int32);
    defer api.free(w1_arr);
    const w2_arr = try api.newData(wh_zeros.ptr, &.{ D, @intCast(k_words_h) }, .int32);
    defer api.free(w2_arr);

    const sc_ok_h = try alloc.alloc(f32, @intCast(H));
    defer alloc.free(sc_ok_h);
    @memset(sc_ok_h, 5e-4);
    const sc_nan_d = try alloc.alloc(f32, @intCast(D));
    defer alloc.free(sc_nan_d);
    @memset(sc_nan_d, 5e-4);
    sc_nan_d[3] = std.math.nan(f32);
    const s1_arr = try api.newData(sc_ok_h.ptr, &.{ 1, H }, .float32);
    defer api.free(s1_arr);
    const s2_nan_arr = try api.newData(sc_nan_d.ptr, &.{ 1, D }, .float32);
    defer api.free(s2_nan_arr);

    // 1. compileSharedBanks: NaN scale in w2 triggers AneScaleOutOfRange; loop must advance and leave slot null.
    var eng = try alloc.create(Engine);
    eng.* = .{ .allocator = alloc, .dim = D };
    defer eng.deinit();
    eng.shared_slots = try alloc.alloc(?SharedSlot, 1);
    eng.shared_slots[0] = null;
    eng.split_slots = try alloc.alloc([proj_kind_count]?SplitSlot, 1);
    eng.split_slots[0] = @splat(null);

    const sh_w: W.DenseMlpW = .{
        .w1 = .{ .weight = w1_arr, .scales = s1_arr, .mode = .fast6_g1 },
        .w2 = .{ .weight = w2_arr, .scales = s2_nan_arr, .mode = .fast6_g1 },
    };
    var blk_storage: [1]W.BlockW = undefined;
    blk_storage[0].ffn = .{ .moe = .{
        .shortcut_moe_pre_norm = null,
        .shortcut_read_logit = null,
        .gate = .{ .weight = api.none, .scales = api.none, .mode = .bf16 },
        .router_biases = api.none,
        .routed_expert_down_proj = .{ .weight = api.none, .scales = api.none, .mode = .bf16 },
        .routed_expert_up_proj = .{ .weight = api.none, .scales = api.none, .mode = .bf16 },
        .routed_expert_norm = api.none,
        .bank = .{ .streamed = 0 },
        .shared_experts = sh_w,
    } };
    var weights_stub: W.ModelWeights = undefined;
    weights_stub.blocks = &blk_storage;
    var cfg_stub: cfg.Config = undefined;
    cfg_stub.clamp_scale = 16.0;

    try eng.compileSharedBanks(&cfg_stub, &weights_stub, true);
    try std.testing.expect(eng.shared_slots[0] == null);
    try std.testing.expectEqual(@as(usize, 0), eng.banks.items.len);

    // 2. compileSplitBanks: NaN scale in candidate triggers AneScaleOutOfRange; loop must advance and leave slot null.
    const n_big: c_int = 768;
    const w_big = try alloc.alloc(i32, @as(usize, @intCast(n_big)) * k_words_d);
    defer alloc.free(w_big);
    @memset(w_big, 0);
    const sc_big = try alloc.alloc(f32, @intCast(n_big));
    defer alloc.free(sc_big);
    @memset(sc_big, 5e-4);
    sc_big[300] = std.math.nan(f32);
    const wb_arr = try api.newData(w_big.ptr, &.{ n_big, @intCast(k_words_d) }, .int32);
    defer api.free(wb_arr);
    const sb_arr = try api.newData(sc_big.ptr, &.{ 1, n_big }, .float32);
    defer api.free(sb_arr);
    const cands = [_]SplitCandidate{.{
        .blk_idx = 0, .kind = .dense_w1,
        .lin = .{ .weight = wb_arr, .scales = sb_arr, .mode = .fast6_g1 },
        .k = @intCast(D), .n = @intCast(n_big),
        .plan = .{ .n_gpu = 256, .n_a = 256, .n_b = 256 },
    }};
    try eng.compileSplitBanks(&cands);
    try std.testing.expect(eng.split_slots[0][@intFromEnum(ProjKind.dense_w1)] == null);
    try std.testing.expectEqual(@as(usize, 0), eng.banks.items.len);

    // 3. Dual shared_experts w2 tiny-scale Bank A/B symmetry: both halves get identical 1/128 fallback s2.
    const sc_tiny_d = try alloc.alloc(f32, @intCast(D));
    defer alloc.free(sc_tiny_d);
    @memset(sc_tiny_d, 5e-4);
    sc_tiny_d[5] = 4.2e-21;
    const s2_tiny = try api.newData(sc_tiny_d.ptr, &.{ 1, D }, .float32);
    defer api.free(s2_tiny);
    const w2a_t = try alloc.alloc(i8, @as(usize, @intCast(D)) * 128);
    defer alloc.free(w2a_t);
    const w2b_t = try alloc.alloc(i8, @as(usize, @intCast(D)) * 128);
    defer alloc.free(w2b_t);
    const s2a_t = try alloc.alloc(u16, @intCast(D));
    defer alloc.free(s2a_t);
    const s2b_t = try alloc.alloc(u16, @intCast(D));
    defer alloc.free(s2b_t);
    const ca_t = try alloc.alloc(f32, @intCast(D));
    defer alloc.free(ca_t);
    const cb_t = try alloc.alloc(f32, @intCast(D));
    defer alloc.free(cb_t);
    try decodeFast6Slice(w2_arr, s2_tiny, 0, @intCast(D), 0, 128, scale_boost_out, w2a_t, s2a_t, ca_t);
    try decodeFast6Slice(w2_arr, s2_tiny, 0, @intCast(D), 128, 128, scale_boost_out, w2b_t, s2b_t, cb_t);
    try std.testing.expectEqualSlices(u16, s2a_t, s2b_t);
    try std.testing.expect(s2a_t[5] != 0);
    try std.testing.expectApproxEqAbs(@as(f32, 4.2e-21), f16BitsToF32(s2b_t[5]) * cb_t[5], 1e-26);
}

test "mistral5_ane: defaultSplitPctForKind uses M3 Ultra per-op ratios" {
    try std.testing.expectEqual(@as(usize, 34), defaultSplitPctForKind(.gdp_in_proj));
    try std.testing.expectEqual(@as(usize, 25), defaultSplitPctForKind(.gdp_wo));
    try std.testing.expectEqual(@as(usize, 38), defaultSplitPctForKind(.dsa_qkv_proj));
    try std.testing.expectEqual(@as(usize, 36), defaultSplitPctForKind(.dsa_wo));
    try std.testing.expectEqual(@as(usize, 38), defaultSplitPctForKind(.dense_w1));
    try std.testing.expectEqual(@as(usize, 0), defaultSplitPctForKind(.dense_w2));
}

test "mistral5_ane: Engine.scheduleAsyncRing ring[2] pipeline matches GPU fast6_g1" {
    if (probeCount() < 2) return;
    const alloc = std.testing.allocator;
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const S: c_int = 256;
    const K: c_int = 256;
    const N_total: c_int = 512;
    const N_gpu: c_int = 256;
    const N_a: c_int = 128;
    const N_b: c_int = 128;

    const p = try makeSyntheticFast6(alloc, N_total, K, 777);
    defer api.free(p.w);
    defer api.free(p.sc);

    const wa = try alloc.alloc(i8, @intCast(N_a * K)); defer alloc.free(wa);
    const sa = try alloc.alloc(u16, @intCast(N_a)); defer alloc.free(sa);
    const ca = try alloc.alloc(f32, @intCast(N_a)); defer alloc.free(ca);
    try decodeFast6Slice(p.w, p.sc, @intCast(N_gpu), @intCast(N_a), 0, @intCast(K), scale_boost_out, wa, sa, ca);

    const wb = try alloc.alloc(i8, @intCast(N_b * K)); defer alloc.free(wb);
    const sb = try alloc.alloc(u16, @intCast(N_b)); defer alloc.free(sb);
    const cb = try alloc.alloc(f32, @intCast(N_b)); defer alloc.free(cb);
    try decodeFast6Slice(p.w, p.sc, @intCast(N_gpu + N_a), @intCast(N_b), 0, @intCast(K), scale_boost_out, wb, sb, cb);

    const ca_arr = try api.newData(ca.ptr, &.{N_a}, .float32); defer api.free(ca_arr);
    const cb_arr = try api.newData(cb.ptr, &.{N_b}, .float32); defer api.free(cb_arr);

    const spec_a = [_]AneProcSpec{.{ .kind = @intFromEnum(AneProcKind.conv_int8), .s = S, .k = K, .n = N_a, .w1 = wa.ptr, .s1 = sa.ptr }};
    const spec_b = [_]AneProcSpec{.{ .kind = @intFromEnum(AneProcKind.conv_int8), .s = S, .k = K, .n = N_b, .w1 = wb.ptr, .s1 = sb.ptr }};
    const bank_a = sushi_ane_bank_create(&spec_a, 1) orelse return error.AneBankCreateFailed;
    const bank_b = sushi_ane_bank_create(&spec_b, 1) orelse {
        sushi_ane_bank_free(bank_a);
        return error.AneBankCreateFailed;
    };

    const eng = try alloc.create(Engine);
    eng.* = .{
        .allocator = alloc,
        .owner = sushi_ane_owner_create() orelse {
            sushi_ane_bank_free(bank_a);
            sushi_ane_bank_free(bank_b);
            alloc.destroy(eng);
            return error.OutOfMemory;
        },
        .ring_count = 2,
        .async_enabled = true,
        .dim = K,
        .ready = true,
    };
    defer eng.deinit();
    try eng.banks.append(alloc, bank_a);
    try eng.banks.append(alloc, bank_b);

    for (0..2) |ri| {
        const r = &eng.ring[ri];
        r.in_surf_a = try SurfaceBuf.init(@intCast(K * S * 2));
        r.in_surf_b = try SurfaceBuf.init(@intCast(K * S * 2));
        r.out_surf_a = try SurfaceBuf.init(@intCast(N_a * S * 2));
        r.out_surf_b = try SurfaceBuf.init(@intCast(N_b * S * 2));
        r.in_arr_full_a = try r.in_surf_a.?.wrapF16(K, S);
        r.in_arr_full_b = try r.in_surf_b.?.wrapF16(K, S);
        r.out_arr_full_a = try r.out_surf_a.?.wrapF16(N_a, S);
        r.out_arr_full_b = try r.out_surf_b.?.wrapF16(N_b, S);
        r.status_surf = try SurfaceBuf.init(16384);
        @memset(r.status_surf.?.ptr[0..16], 0);
        r.status_arr = try r.status_surf.?.wrapI32(2);
        r.gpu_pack_ev = try api.newSharedEvent();
        r.ane_done_ev = try api.newSharedEvent();
    }

    var xs: [4]Arr = @splat(api.none);
    var ys_async: [4]Arr = @splat(api.none);
    var ys_ref: [4]Arr = @splat(api.none);
    var x_built: usize = 0;
    var y_built: usize = 0;
    var ref_built: usize = 0;
    defer for (0..x_built) |i| api.free(xs[i]);
    defer for (0..y_built) |i| api.free(ys_async[i]);
    defer for (0..ref_built) |i| api.free(ys_ref[i]);

    const x_buf = try alloc.alloc(f32, @intCast(S * K));
    defer alloc.free(x_buf);
    for (0..4) |step| {
        var prng = std.Random.DefaultPrng.init(900 + step);
        for (x_buf) |*v| v.* = (prng.random().float(f32) - 0.5) * 4.0;
        const xt = try api.newData(x_buf.ptr, &.{ S, K }, .float32);
        defer api.free(xt);
        xs[step] = try api.astype(xt, .bfloat16);
        x_built = step + 1;
        ys_ref[step] = try fast6.linear(s, xs[step], p.w, p.sc, .zero);
        ref_built = step + 1;
    }
    try api.synchronize(s);

    for (0..4) |step| {
        const ri = eng.next_ring;
        const r = &eng.ring[ri];
        try eng.waitRingFree(ri);
        const x_rot = try fast6.rotateA16Rows(s, xs[step], .zero);
        defer api.free(x_rot);
        try packInDual(x_rot, r.in_arr_full_a, r.in_arr_full_b);
        const seq = try eng.scheduleAsyncRing(ri, bank_a, 0, bank_b, 0);
        try std.testing.expectEqual(@as(u64, step / 2 + 1), seq);
        var y = try fast6.linearRotatedSliceN(s, x_rot, p.w, p.sc, 0, N_gpu, N_total, .bfloat16, api.none);
        errdefer api.free(y);
        try api.flushEncoderAndWaitEvent(r.ane_done_ev.?, seq);
        eng.last_ext_wait_seq += 1;
        const y1 = try unpackOutInto(r.out_arr_full_a, ca_arr, N_gpu, N_total, y, r.status_arr, seq);
        api.free(y);
        y = y1;
        const y2 = try unpackOutInto(r.out_arr_full_b, cb_arr, N_gpu + N_a, N_total, y, r.status_arr, seq);
        api.free(y);
        y = y2;
        r.unpack_epoch = eng.last_ext_wait_seq;
        ys_async[step] = y;
        y_built = step + 1;
    }

    try eng.finishChunk();
    try api.synchronize(s);
    try std.testing.expect(!eng.ownerFailed());
    for (0..4) |step| {
        const gf = try api.astype(ys_async[step], .float32); defer api.free(gf);
        const rf = try api.astype(ys_ref[step], .float32); defer api.free(rf);
        try api.evalAll(&.{ gf, rf });
        const m = relL2AndMaxAbs(try api.data(f32, gf), try api.data(f32, rf));
        try std.testing.expect(m.rel_l2 < 0.003);
    }
}

test "mistral5_ane: multi-engine isolated sticky failure (A fails, B unaffected, no cross-theft)" {
    if (probeCount() < 1) return;
    const alloc = std.testing.allocator;
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const S: c_int = 128;
    const K: c_int = 128;
    const N: c_int = 128;
    const w = try alloc.alloc(i8, @intCast(N * K)); defer alloc.free(w); @memset(w, 1);
    const sc = try alloc.alloc(u16, @intCast(N)); defer alloc.free(sc); @memset(sc, 0x3C00);
    const spec = [_]AneProcSpec{.{ .kind = @intFromEnum(AneProcKind.conv_int8), .s = S, .k = K, .n = N, .w1 = w.ptr, .s1 = sc.ptr }};
    const bank = sushi_ane_bank_create(&spec, 1) orelse return error.AneBankCreateFailed;
    defer sushi_ane_bank_free(bank);
    var in_s = try SurfaceBuf.init(@intCast(K * S * 2)); defer in_s.deinit();
    var out_s = try SurfaceBuf.init(@intCast(N * S * 2)); defer out_s.deinit();

    const owner_a = sushi_ane_owner_create() orelse return error.OutOfMemory;
    defer {
        sushi_ane_owner_shutdown(owner_a);
        _ = sushi_ane_owner_wait_idle(owner_a, 5_000);
        sushi_ane_owner_release(owner_a);
    }
    const owner_b = sushi_ane_owner_create() orelse return error.OutOfMemory;
    defer {
        sushi_ane_owner_shutdown(owner_b);
        _ = sushi_ane_owner_wait_idle(owner_b, 5_000);
        sushi_ane_owner_release(owner_b);
    }

    const pack_a = try api.newSharedEvent(); defer pack_a.release();
    const done_a = try api.newSharedEvent(); defer done_a.release();
    const pack_b = try api.newSharedEvent(); defer pack_b.release();
    const done_b = try api.newSharedEvent(); defer done_b.release();

    // Owner A: op 1 fails (invalid proc=999) + pre-queued op 2 cascades safely.
    try std.testing.expectEqual(@as(i32, 0), sushi_ane_eval_on_event(owner_a, 0, pack_a.raw, 1, done_a.raw, 1, null, bank, 999, in_s.surf, out_s.surf, null, 0, null, null));
    try std.testing.expectEqual(@as(i32, 0), sushi_ane_eval_on_event(owner_a, 0, pack_a.raw, 2, done_a.raw, 2, null, bank, 0, in_s.surf, out_s.surf, null, 0, null, null));
    try api.encodeExternalSignal(pack_a, 1);
    try api.flushEncoderAndWaitEvent(done_a, 1);
    try api.encodeExternalSignal(pack_a, 2);
    try api.flushEncoderAndWaitEvent(done_a, 2);
    try api.synchronize(s);

    try std.testing.expectEqual(@as(i32, 1), sushi_ane_owner_has_failed(owner_a));
    try std.testing.expect(sushi_ane_owner_wait_seq(owner_a, 0, 2, 1_000) != 0);
    try std.testing.expect(sushi_ane_eval_on_event(owner_a, 0, pack_a.raw, 3, done_a.raw, 3, null, bank, 0, in_s.surf, out_s.surf, null, 0, null, null) != 0);

    // Owner B MUST remain completely healthy and unaffected by Owner A's sticky failure!
    try std.testing.expectEqual(@as(i32, 0), sushi_ane_owner_has_failed(owner_b));
    try std.testing.expectEqual(@as(i32, 0), sushi_ane_owner_is_poisoned(owner_b));
    try std.testing.expectEqual(@as(i32, 0), sushi_ane_eval_on_event(owner_b, 0, pack_b.raw, 1, done_b.raw, 1, null, bank, 0, in_s.surf, out_s.surf, null, 0, null, null));
    try api.encodeExternalSignal(pack_b, 1);
    try api.flushEncoderAndWaitEvent(done_b, 1);
    try api.synchronize(s);
    try std.testing.expectEqual(@as(i32, 0), sushi_ane_owner_wait_seq(owner_b, 0, 1, 5_000));
    try std.testing.expectEqual(@as(i32, 0), sushi_ane_owner_has_failed(owner_b));
    try std.testing.expectEqual(@as(i32, 1), sushi_ane_owner_has_failed(owner_a));
}

test "mistral5_ane: pre-wait watchdog unblocks GPU wait and skips unpack without stranding (P0/P1 #2)" {
    if (probeCount() < 1) return;
    const alloc = std.testing.allocator;
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    sushi_ane_set_test_timeout_ms(60);
    defer sushi_ane_set_test_timeout_ms(0);

    const S: c_int = 128;
    const K: c_int = 128;
    const N: c_int = 128;
    const w = try alloc.alloc(i8, @intCast(N * K)); defer alloc.free(w); @memset(w, 1);
    const sc = try alloc.alloc(u16, @intCast(N)); defer alloc.free(sc); @memset(sc, 0x3C00);
    const spec = [_]AneProcSpec{.{ .kind = @intFromEnum(AneProcKind.conv_int8), .s = S, .k = K, .n = N, .w1 = w.ptr, .s1 = sc.ptr }};
    const bank = sushi_ane_bank_create(&spec, 1) orelse return error.AneBankCreateFailed;
    defer sushi_ane_bank_free(bank);
    var in_s = try SurfaceBuf.init(@intCast(K * S * 2)); defer in_s.deinit();
    var out_s = try SurfaceBuf.init(@intCast(N * S * 2)); defer out_s.deinit();
    // Fill out_s with non-zero garbage (FP16 2.0 = 0x4000) to prove unpack never reads/writes it on timeout!
    const out_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, out_s.ptr[0..@intCast(N * S * 2)]));
    @memset(out_u16, 0x4000);
    const out_arr = try out_s.wrapF16(N, S); defer api.free(out_arr);

    var st_s = try SurfaceBuf.init(16384); defer st_s.deinit();
    @memset(st_s.ptr[0..16], 0);
    const st_arr = try st_s.wrapI32(2); defer api.free(st_arr);

    const corr_host = try alloc.alloc(f32, @intCast(N)); defer alloc.free(corr_host);
    @memset(corr_host, 1.0);
    const corr_arr = try api.newData(corr_host.ptr, &.{N}, .float32); defer api.free(corr_arr);

    // Pre-fill y with sentinel 3.5 so we verify unpackOutInto skips writing on status mismatch.
    const y_host = try alloc.alloc(f32, @intCast(S * N)); defer alloc.free(y_host);
    @memset(y_host, 3.5);
    const y_f32 = try api.newData(y_host.ptr, &.{ S, N }, .float32); defer api.free(y_f32);
    const y_in = try api.astype(y_f32, .bfloat16); defer api.free(y_in);

    const owner = sushi_ane_owner_create() orelse return error.OutOfMemory;
    defer {
        sushi_ane_owner_shutdown(owner);
        _ = sushi_ane_owner_wait_idle(owner, 5_000);
        sushi_ane_owner_release(owner);
    }
    const pack_ev = try api.newSharedEvent(); defer pack_ev.release();
    const done_ev = try api.newSharedEvent(); defer done_ev.release();

    // Register async op + encode GPU wait + unpack WITHOUT ever signaling pack_ev!
    try std.testing.expectEqual(@as(i32, 0), sushi_ane_eval_on_event(owner, 0, pack_ev.raw, 1, done_ev.raw, 1, st_s.surf, bank, 0, in_s.surf, out_s.surf, null, 0, null, null));
    try api.flushEncoderAndWaitEvent(done_ev, 1);
    const y_out = try unpackOutInto(out_arr, corr_arr, 0, N, y_in, st_arr, 1);
    defer api.free(y_out);
    // Must complete cleanly once 60ms watchdog fires (zero GPU deadlock!).
    try api.synchronize(s);

    const rc = sushi_ane_owner_wait_seq(owner, 0, 1, 2_000);
    try std.testing.expect(rc != 0);
    try std.testing.expectEqual(@as(i32, 1), sushi_ane_owner_is_poisoned(owner));
    try std.testing.expectEqual(@as(i32, 1), sushi_ane_owner_has_failed(owner));
    try std.testing.expectEqual(@as(u64, 1), done_ev.signaledValue());

    // Verify sentinel y_out is 100% untouched (GPU unpack skipped on status mismatch!).
    const y_got_arr = try api.astype(y_out, .float32); defer api.free(y_got_arr);
    const y_got = try api.data(f32, y_got_arr);
    for (y_got) |v| try std.testing.expectEqual(@as(f32, 3.5), v);
}

test "mistral5_ane: eval_err leaves GPU unpack skipped while unblocking done_ev (P0 #1)" {
    if (probeCount() < 1) return;
    const alloc = std.testing.allocator;
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const S: c_int = 128;
    const K: c_int = 128;
    const N: c_int = 128;
    const w = try alloc.alloc(i8, @intCast(N * K)); defer alloc.free(w); @memset(w, 1);
    const sc = try alloc.alloc(u16, @intCast(N)); defer alloc.free(sc); @memset(sc, 0x3C00);
    const spec = [_]AneProcSpec{.{ .kind = @intFromEnum(AneProcKind.conv_int8), .s = S, .k = K, .n = N, .w1 = w.ptr, .s1 = sc.ptr }};
    const bank = sushi_ane_bank_create(&spec, 1) orelse return error.AneBankCreateFailed;
    defer sushi_ane_bank_free(bank);
    var in_s = try SurfaceBuf.init(@intCast(K * S * 2)); defer in_s.deinit();
    var out_s = try SurfaceBuf.init(@intCast(N * S * 2)); defer out_s.deinit();
    const out_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, out_s.ptr[0..@intCast(N * S * 2)]));
    @memset(out_u16, 0x4000);
    const out_arr = try out_s.wrapF16(N, S); defer api.free(out_arr);

    var st_s = try SurfaceBuf.init(16384); defer st_s.deinit();
    @memset(st_s.ptr[0..16], 0);
    const st_arr = try st_s.wrapI32(2); defer api.free(st_arr);

    const corr_host = try alloc.alloc(f32, @intCast(N)); defer alloc.free(corr_host);
    @memset(corr_host, 1.0);
    const corr_arr = try api.newData(corr_host.ptr, &.{N}, .float32); defer api.free(corr_arr);

    const y_host = try alloc.alloc(f32, @intCast(S * N)); defer alloc.free(y_host);
    @memset(y_host, 2.25);
    const y_f32 = try api.newData(y_host.ptr, &.{ S, N }, .float32); defer api.free(y_f32);
    const y_in = try api.astype(y_f32, .bfloat16); defer api.free(y_in);

    const owner = sushi_ane_owner_create() orelse return error.OutOfMemory;
    defer {
        sushi_ane_owner_shutdown(owner);
        _ = sushi_ane_owner_wait_idle(owner, 5_000);
        sushi_ane_owner_release(owner);
    }
    const pack_ev = try api.newSharedEvent(); defer pack_ev.release();
    const done_ev = try api.newSharedEvent(); defer done_ev.release();

    // Invalid proc=999 triggers eval_err inside ANE worker; done_ev must unblock while unpack skips!
    try std.testing.expectEqual(@as(i32, 0), sushi_ane_eval_on_event(owner, 0, pack_ev.raw, 1, done_ev.raw, 1, st_s.surf, bank, 999, in_s.surf, out_s.surf, null, 0, null, null));
    try api.encodeExternalSignal(pack_ev, 1);
    try api.flushEncoderAndWaitEvent(done_ev, 1);
    const y_out = try unpackOutInto(out_arr, corr_arr, 0, N, y_in, st_arr, 1);
    defer api.free(y_out);
    try api.synchronize(s);

    try std.testing.expectEqual(@as(i32, 1), sushi_ane_owner_has_failed(owner));
    try std.testing.expectEqual(@as(u64, 1), done_ev.signaledValue());
    const y_got_arr = try api.astype(y_out, .float32); defer api.free(y_got_arr);
    const y_got = try api.data(f32, y_got_arr);
    for (y_got) |v| try std.testing.expectEqual(@as(f32, 2.25), v);
}

test "mistral5_ane: abort_slot & unhealthy recheck release all ARC objects without signaling pack_ev (P1 #3 & #5)" {
    if (probeCount() < 1) return;
    const alloc = std.testing.allocator;

    var base_o: i32 = 0;
    var base_b: i32 = 0;
    var base_s: i32 = 0;
    var base_c: i32 = 0;
    sushi_ane_debug_live_counts(&base_o, &base_b, &base_s, &base_c);

    // Keep pack_ev & done_ev ALIVE and UNSIGNALED past resource teardown to verify notifyListener holds NO strong refs!
    const pack_ev = try api.newSharedEvent(); defer pack_ev.release();
    const done_ev = try api.newSharedEvent(); defer done_ev.release();

    {
        const S: c_int = 128;
        const K: c_int = 128;
        const N: c_int = 128;
        const w = try alloc.alloc(i8, @intCast(N * K)); defer alloc.free(w); @memset(w, 1);
        const sc = try alloc.alloc(u16, @intCast(N)); defer alloc.free(sc); @memset(sc, 0x3C00);
        const spec = [_]AneProcSpec{.{ .kind = @intFromEnum(AneProcKind.conv_int8), .s = S, .k = K, .n = N, .w1 = w.ptr, .s1 = sc.ptr }};
        const bank = sushi_ane_bank_create(&spec, 1) orelse return error.AneBankCreateFailed;
        var in_s = try SurfaceBuf.init(@intCast(K * S * 2));
        var out_s = try SurfaceBuf.init(@intCast(N * S * 2));
        var st_s = try SurfaceBuf.init(16384);
        const owner = sushi_ane_owner_create() orelse {
            sushi_ane_bank_free(bank);
            in_s.deinit();
            out_s.deinit();
            st_s.deinit();
            return error.OutOfMemory;
        };

        // Case A (P1 #5): register listener then abort_slot (simulating encodeExternalSignal failure).
        try std.testing.expectEqual(@as(i32, 0), sushi_ane_eval_on_event(owner, 0, pack_ev.raw, 1, done_ev.raw, 1, st_s.surf, bank, 0, in_s.surf, out_s.surf, null, 0, null, null));
        sushi_ane_owner_abort_slot(owner, 0, 1);

        // Case B (P1 #3): shut down owner and call eval_on_event (must cleanly reject without dropping a suspended timer).
        sushi_ane_owner_shutdown(owner);
        try std.testing.expect(sushi_ane_eval_on_event(owner, 0, pack_ev.raw, 2, done_ev.raw, 2, st_s.surf, bank, 0, in_s.surf, out_s.surf, null, 0, null, null) < 0);
        try std.testing.expectEqual(@as(i32, 0), sushi_ane_owner_wait_idle(owner, 5_000));

        // Release Zig's refs while pack_ev is STILL ALIVE and UNSIGNALED!
        sushi_ane_bank_free(bank);
        in_s.deinit();
        out_s.deinit();
        st_s.deinit();
        sushi_ane_owner_release(owner);
    }

    var after_o: i32 = 0;
    var after_b: i32 = 0;
    var after_s: i32 = 0;
    var after_c: i32 = 0;
    sushi_ane_debug_live_counts(&after_o, &after_b, &after_s, &after_c);
    try std.testing.expectEqual(base_o, after_o);
    try std.testing.expectEqual(base_b, after_b);
    try std.testing.expectEqual(base_s, after_s);
    try std.testing.expectEqual(base_c, after_c);
}

test "mistral5_ane: decodeSharedW1 rejects FP16 overflow on inv_c1 (ic_bits Inf)" {
    const alloc = std.testing.allocator;
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const N: c_int = 128;
    const K: c_int = 128;
    const p = try makeSyntheticFast6(alloc, N, K, 4242);
    defer api.free(p.w);
    defer api.free(p.sc);
    const huge_sc = try alloc.alloc(f32, @intCast(N));
    defer alloc.free(huge_sc);
    @memset(huge_sc, 1.0e-3);
    huge_sc[7] = 1.0e12;
    const sc_arr = try api.newData(huge_sc.ptr, &.{ 1, N }, .float32);
    defer api.free(sc_arr);

    const out_w = try alloc.alloc(i8, @intCast(N * K)); defer alloc.free(out_w);
    const out_s = try alloc.alloc(u16, @intCast(N)); defer alloc.free(out_s);
    const out_ic = try alloc.alloc(u16, @intCast(N)); defer alloc.free(out_ic);
    const lin: W.DenseLin = .{ .weight = p.w, .scales = sc_arr, .mode = .fast6_g1 };
    const test_expect = @import("../test_expect.zig");
    try test_expect.expectError(
        error.AneScaleOutOfRange,
        Engine.decodeSharedW1(alloc, lin, 0, @intCast(N), @intCast(K), 16.0, out_w, out_s, out_ic),
    );
}

test "mistral5_ane: deferred teardown while job is in flight (zero UAF, zero leak)" {
    if (probeCount() < 1) return;
    const alloc = std.testing.allocator;
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const S: c_int = 256;
    const K: c_int = 256;
    const N: c_int = 256;
    const w = try alloc.alloc(i8, @intCast(N * K)); defer alloc.free(w); @memset(w, 1);
    const sc = try alloc.alloc(u16, @intCast(N)); defer alloc.free(sc); @memset(sc, 0x3C00);
    const spec = [_]AneProcSpec{.{ .kind = @intFromEnum(AneProcKind.conv_int8), .s = S, .k = K, .n = N, .w1 = w.ptr, .s1 = sc.ptr }};
    const bank = sushi_ane_bank_create(&spec, 1) orelse return error.AneBankCreateFailed;
    const in_s = try SurfaceBuf.init(@intCast(K * S * 2));
    const out_s = try SurfaceBuf.init(@intCast(N * S * 2));
    const owner = sushi_ane_owner_create() orelse {
        sushi_ane_bank_free(bank);
        sushi_ane_surface_free(in_s.surf);
        sushi_ane_surface_free(out_s.surf);
        return error.OutOfMemory;
    };
    const pack_ev = try api.newSharedEvent();
    const done_ev = try api.newSharedEvent();

    try std.testing.expectEqual(@as(i32, 0), sushi_ane_eval_on_event(owner, 0, pack_ev.raw, 1, done_ev.raw, 1, null, bank, 0, in_s.surf, out_s.surf, null, 0, null, null));
    try api.encodeExternalSignal(pack_ev, 1);
    try api.core_mod.submit();
    // Release Zig's owning refs immediately while ANE worker is still in flight!
    sushi_ane_bank_free(bank);
    sushi_ane_surface_free(in_s.surf);
    sushi_ane_surface_free(out_s.surf);
    _ = sushi_ane_owner_wait_seq(owner, 0, 1, 5_000);
    sushi_ane_owner_shutdown(owner);
    try std.testing.expectEqual(@as(i32, 0), sushi_ane_owner_wait_idle(owner, 5_000));
    sushi_ane_owner_release(owner);
    pack_ev.release();
    done_ev.release();
}

test "mistral5_ane: oversized input IOSurface (K < max_k) matches GPU fast6_g1" {
    if (probeCount() < 1) return;
    const alloc = std.testing.allocator;
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const S: c_int = 256;
    const K_max: c_int = 512;
    const K_small: c_int = 256;
    const N: c_int = 128;
    const p = try makeSyntheticFast6(alloc, N, K_small, 1234);
    defer { api.free(p.w); api.free(p.sc); }
    const wi = try alloc.alloc(i8, @intCast(N * K_small)); defer alloc.free(wi);
    const si = try alloc.alloc(u16, @intCast(N)); defer alloc.free(si);
    const ci = try alloc.alloc(f32, @intCast(N)); defer alloc.free(ci);
    try decodeFast6Rows(p.w, p.sc, 0, @intCast(N), scale_boost_out, wi, si, ci);
    const c_arr = try api.newData(ci.ptr, &.{N}, .float32); defer api.free(c_arr);

    const spec = [_]AneProcSpec{.{ .kind = @intFromEnum(AneProcKind.conv_int8), .s = S, .k = K_small, .n = N, .w1 = wi.ptr, .s1 = si.ptr }};
    const bank = sushi_ane_bank_create(&spec, 1) orelse return error.AneBankCreateFailed;
    defer sushi_ane_bank_free(bank);

    // Allocate oversized input surface [K_max, S] (2x larger than K_small!) and oversized output [N*2, S].
    var in_s = try SurfaceBuf.init(@intCast(K_max * S * 2)); defer in_s.deinit();
    var out_s = try SurfaceBuf.init(@intCast(N * 2 * S * 2)); defer out_s.deinit();
    const in_arr = try in_s.wrapF16(K_max, S); defer api.free(in_arr);
    const out_full = try out_s.wrapF16(N * 2, S); defer api.free(out_full);
    const out_view = try api.slice(out_full, &.{ 0, 0 }, &.{ N, S }, &.{ 1, 1 }); defer api.free(out_view);

    const xb = try alloc.alloc(f32, @intCast(S * K_small)); defer alloc.free(xb);
    var prng = std.Random.DefaultPrng.init(5678);
    for (xb) |*v| v.* = (prng.random().float(f32) - 0.5) * 4.0;
    const xt = try api.newData(xb.ptr, &.{ S, K_small }, .float32); defer api.free(xt);
    const x = try api.astype(xt, .bfloat16); defer api.free(x);
    const y_ref = try fast6.linear(s, x, p.w, p.sc, .zero); defer api.free(y_ref);
    const x_rot = try fast6.rotateA16Rows(s, x, .zero); defer api.free(x_rot);
    try packIn(x_rot, in_arr);
    try api.synchronize(s);
    try std.testing.expectEqual(@as(i32, 0), sushi_ane_eval_one(bank, 0, in_s.surf, out_s.surf));
    const y_ane = try unpackOutInto(out_view, c_arr, 0, N, api.none, api.none, 0); defer api.free(y_ane);
    const gf = try api.astype(y_ane, .float32); defer api.free(gf);
    const rf = try api.astype(y_ref, .float32); defer api.free(rf);
    try api.evalAll(&.{ gf, rf });
    const m = relL2AndMaxAbs(try api.data(f32, gf), try api.data(f32, rf));
    try std.testing.expect(m.rel_l2 < 0.003);
}

test "mistral5_ane: 64-bit status gate handles 0xFFFFFFFF -> 0x100000000 wraparound tear-free" {
    if (probeCount() < 1) return;
    const alloc = std.testing.allocator;
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const S: c_int = 128;
    const K: c_int = 128;
    const N: c_int = 128;
    const w = try alloc.alloc(i8, @intCast(N * K)); defer alloc.free(w); @memset(w, 1);
    const sc = try alloc.alloc(u16, @intCast(N)); defer alloc.free(sc); @memset(sc, 0x3C00);
    const spec = [_]AneProcSpec{.{ .kind = @intFromEnum(AneProcKind.conv_int8), .s = S, .k = K, .n = N, .w1 = w.ptr, .s1 = sc.ptr }};
    const bank = sushi_ane_bank_create(&spec, 1) orelse return error.AneBankCreateFailed;
    defer sushi_ane_bank_free(bank);

    var in_s = try SurfaceBuf.init(@intCast(K * S * 2)); defer in_s.deinit();
    var out_s = try SurfaceBuf.init(@intCast(N * S * 2)); defer out_s.deinit();
    @memset(in_s.ptr[0..@intCast(K * S * 2)], 0);
    const in_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, in_s.ptr[0..@intCast(K * S * 2)]));
    @memset(in_u16, 0x3C00); // FP16 1.0 -> ANE output = 128.0
    const out_arr = try out_s.wrapF16(N, S); defer api.free(out_arr);

    var st_s = try SurfaceBuf.init(16384); defer st_s.deinit();
    @memset(st_s.ptr[0..16], 0);
    const st_arr = try st_s.wrapI32(2); defer api.free(st_arr);

    const corr_host = try alloc.alloc(f32, @intCast(N)); defer alloc.free(corr_host);
    @memset(corr_host, 1.0);
    const corr_arr = try api.newData(corr_host.ptr, &.{N}, .float32); defer api.free(corr_arr);

    const owner = sushi_ane_owner_create() orelse return error.OutOfMemory;
    defer {
        sushi_ane_owner_shutdown(owner);
        _ = sushi_ane_owner_wait_idle(owner, 5_000);
        sushi_ane_owner_release(owner);
    }
    const pack_ev = try api.newSharedEvent(); defer pack_ev.release();
    const done_ev = try api.newSharedEvent(); defer done_ev.release();

    const seq_lo_max: u64 = 0x0000_0000_FFFF_FFFF;
    const seq_hi_one: u64 = 0x0000_0001_0000_0000;

    // Step 1: publish 0x00000000FFFFFFFF and verify exact unpack match + mismatch rejection.
    try std.testing.expectEqual(@as(i32, 0), sushi_ane_eval_on_event(owner, 0, pack_ev.raw, seq_lo_max, done_ev.raw, seq_lo_max, st_s.surf, bank, 0, in_s.surf, out_s.surf, null, 0, null, null));
    try api.encodeExternalSignal(pack_ev, seq_lo_max);
    try api.flushEncoderAndWaitEvent(done_ev, seq_lo_max);
    const y_ok1 = try unpackOutInto(out_arr, corr_arr, 0, N, api.none, st_arr, seq_lo_max);
    defer api.free(y_ok1);

    const sent_host = try alloc.alloc(f32, @intCast(S * N)); defer alloc.free(sent_host);
    @memset(sent_host, 7.25);
    const sent_f32 = try api.newData(sent_host.ptr, &.{ S, N }, .float32); defer api.free(sent_f32);
    const sent_bf = try api.astype(sent_f32, .bfloat16); defer api.free(sent_bf);
    // Asking for 0x100000000 while status holds 0xFFFFFFFF must skip unpack (sentinel untouched).
    const y_skip = try unpackOutInto(out_arr, corr_arr, 0, N, sent_bf, st_arr, seq_hi_one);
    defer api.free(y_skip);
    try api.synchronize(s);

    const g1_arr = try api.astype(y_ok1, .float32); defer api.free(g1_arr);
    for (try api.data(f32, g1_arr)) |v| try std.testing.expectApproxEqAbs(@as(f32, 128.0), v, 1.0);
    const gs_arr = try api.astype(y_skip, .float32); defer api.free(gs_arr);
    for (try api.data(f32, gs_arr)) |v| try std.testing.expectEqual(@as(f32, 7.25), v);

    // Step 2: advance across the 32-bit boundary to 0x0000000100000000 and verify exact unpack match.
    try std.testing.expectEqual(@as(i32, 0), sushi_ane_eval_on_event(owner, 0, pack_ev.raw, seq_hi_one, done_ev.raw, seq_hi_one, st_s.surf, bank, 0, in_s.surf, out_s.surf, null, 0, null, null));
    try api.encodeExternalSignal(pack_ev, seq_hi_one);
    try api.flushEncoderAndWaitEvent(done_ev, seq_hi_one);
    const y_ok2 = try unpackOutInto(out_arr, corr_arr, 0, N, api.none, st_arr, seq_hi_one);
    defer api.free(y_ok2);
    try api.synchronize(s);
    try std.testing.expectEqual(@as(i32, 0), sushi_ane_owner_wait_seq(owner, 0, seq_hi_one, 5_000));
    const g2_arr = try api.astype(y_ok2, .float32); defer api.free(g2_arr);
    for (try api.data(f32, g2_arr)) |v| try std.testing.expectApproxEqAbs(@as(f32, 128.0), v, 1.0);
}
