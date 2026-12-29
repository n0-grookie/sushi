//! Precompiled Metal kernels for zero-copy GPU <-> ANE IOSurface transpose & FP32 scale correction.
//! Pure MSL specs -- imports ONLY std and ../tensor/metallib_custom.zig.
const custom = @import("../tensor/metallib_custom.zig");

const floats = [_]custom.Dtype{ .bfloat16, .float16 };

/// Coalesced 16x16 TG-tiled transpose: x [S, K] (bf16/f16) -> out [K, S] (f16).
/// Clamps finite BF16 outliers to +/-65504 so ANE never sees Inf -> NaN.
pub const PACK_IN_SOURCE: [:0]const u8 =
    \\const int S = x_shape[0];
    \\const int K = x_shape[1];
    \\const int lx = int(thread_position_in_threadgroup.x);
    \\const int ly = int(thread_position_in_threadgroup.y);
    \\const int k0 = int(threadgroup_position_in_grid.x) * 16;
    \\const int s0 = int(threadgroup_position_in_grid.y) * 16;
    \\threadgroup half tile[16][17];
    \\const int gs = s0 + ly;
    \\const int gk = k0 + lx;
    \\float fv = (gs < S && gk < K) ? float(x[int64_t(gs) * K + gk]) : 0.0f;
    \\tile[ly][lx] = half(clamp(fv, -65504.0f, 65504.0f));
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const int wk = k0 + ly;
    \\const int ws = s0 + lx;
    \\if (wk < K && ws < S) {
    \\    out[int64_t(wk) * S + ws] = tile[lx][ly];
    \\}
;

/// Fused dual-surface 16x16 TG-tiled transpose: x [S, K] -> out0 [K, S], out1 [K, S] (f16).
pub const PACK_IN_DUAL_SOURCE: [:0]const u8 =
    \\const int S = x_shape[0];
    \\const int K = x_shape[1];
    \\const int lx = int(thread_position_in_threadgroup.x);
    \\const int ly = int(thread_position_in_threadgroup.y);
    \\const int k0 = int(threadgroup_position_in_grid.x) * 16;
    \\const int s0 = int(threadgroup_position_in_grid.y) * 16;
    \\threadgroup half tile[16][17];
    \\const int gs = s0 + ly;
    \\const int gk = k0 + lx;
    \\float fv = (gs < S && gk < K) ? float(x[int64_t(gs) * K + gk]) : 0.0f;
    \\tile[ly][lx] = half(clamp(fv, -65504.0f, 65504.0f));
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const int wk = k0 + ly;
    \\const int ws = s0 + lx;
    \\if (wk < K && ws < S) {
    \\    const half v = tile[lx][ly];
    \\    const int64_t idx = int64_t(wk) * S + ws;
    \\    out0[idx] = v;
    \\    out1[idx] = v;
    \\}
;

/// Coalesced 16x16 TG-tiled transpose + FP32 scale correction into y [S, ld] at column offset n0.
/// When exp_seq (off[2..3]) != 0, skips unpack immediately if status[0..1] != exp_seq (fail-closed async gate).
pub const UNPACK_OUT_SOURCE: [:0]const u8 =
    \\const int lx = int(thread_position_in_threadgroup.x);
    \\const int ly = int(thread_position_in_threadgroup.y);
    \\threadgroup uint tg_ok;
    \\if (lx == 0 && ly == 0) {
    \\    const ulong want_seq = ulong(uint(off[2])) | (ulong(uint(off[3])) << 32);
    \\    const ulong got_seq = ((const device ulong *)status)[0];
    \\    tg_ok = (want_seq == 0ul || got_seq == want_seq) ? 1u : 0u;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (tg_ok == 0u) {
    \\    return;
    \\}
    \\const int N_ane = src_shape[0];
    \\const int S = src_shape[1];
    \\const int n0 = off[0];
    \\const int ld = off[1];
    \\const int s0 = int(threadgroup_position_in_grid.x) * 16;
    \\const int r0 = int(threadgroup_position_in_grid.y) * 16;
    \\threadgroup float tile[16][17];
    \\const int rn = r0 + ly;
    \\const int rs = s0 + lx;
    \\const float sc = (rn < N_ane) ? corr[rn] : 0.0f;
    \\tile[ly][lx] = (rn < N_ane && rs < S) ? (float(src[int64_t(rn) * S + rs]) * sc) : 0.0f;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const int ws = s0 + ly;
    \\const int wn = r0 + lx;
    \\if (ws < S && wn < N_ane) {
    \\    y[int64_t(ws) * ld + (n0 + wn)] = bfloat16_t(tile[lx][ly]);
    \\}
;

/// Fused dual-ANE shared_experts unpack + FP32 partial sum + scale correction.
/// When exp_seq != 0, skips unpack immediately if status[0..1] != exp_seq (fail-closed async gate).
pub const UNPACK_ADD_SOURCE: [:0]const u8 =
    \\const int lx = int(thread_position_in_threadgroup.x);
    \\const int ly = int(thread_position_in_threadgroup.y);
    \\threadgroup uint tg_ok;
    \\if (lx == 0 && ly == 0) {
    \\    const ulong want_seq = ulong(uint(exp_seq[0])) | (ulong(uint(exp_seq[1])) << 32);
    \\    const ulong got_seq = ((const device ulong *)status)[0];
    \\    tg_ok = (want_seq == 0ul || got_seq == want_seq) ? 1u : 0u;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (tg_ok == 0u) {
    \\    return;
    \\}
    \\const int D = src0_shape[0];
    \\const int S = src0_shape[1];
    \\const int s0 = int(threadgroup_position_in_grid.x) * 16;
    \\const int r0 = int(threadgroup_position_in_grid.y) * 16;
    \\threadgroup float tile[16][17];
    \\const int rn = r0 + ly;
    \\const int rs = s0 + lx;
    \\const float sc = (rn < D) ? corr[rn] : 0.0f;
    \\const int64_t idx = int64_t(rn) * S + rs;
    \\tile[ly][lx] = (rn < D && rs < S) ? ((float(src0[idx]) + float(src1[idx])) * sc) : 0.0f;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const int ws = s0 + ly;
    \\const int wn = r0 + lx;
    \\if (ws < S && wn < D) {
    \\    y[int64_t(ws) * D + wn] = bfloat16_t(tile[lx][ly]);
    \\}
;

pub const specs = [_]custom.KernelSpec{
    .{
        .name = "sushi_m5_ane_pack_in",
        .header = "",
        .source = PACK_IN_SOURCE,
        .inputs = &.{.{ .name = "x", .ty = .{ .param = "T" } }},
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float16 } }},
        .params = &.{.{ .name = "T", .kind = .ct_dtype, .dtypes = &floats }},
    },
    .{
        .name = "sushi_m5_ane_unpack_out",
        .header = "",
        .source = UNPACK_OUT_SOURCE,
        .inputs = &.{
            .{ .name = "src", .ty = .{ .fixed = .float16 } },
            .{ .name = "corr", .ty = .{ .fixed = .float32 } },
            .{ .name = "off", .ty = .{ .fixed = .int32 } },
            .{ .name = "status", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .fixed = .bfloat16 } }},
    },
    .{
        .name = "sushi_m5_ane_pack_in_dual",
        .header = "",
        .source = PACK_IN_DUAL_SOURCE,
        .inputs = &.{.{ .name = "x", .ty = .{ .param = "T" } }},
        .outputs = &.{
            .{ .name = "out0", .ty = .{ .fixed = .float16 } },
            .{ .name = "out1", .ty = .{ .fixed = .float16 } },
        },
        .params = &.{.{ .name = "T", .kind = .ct_dtype, .dtypes = &floats }},
    },
    .{
        .name = "sushi_m5_ane_unpack_add",
        .header = "",
        .source = UNPACK_ADD_SOURCE,
        .inputs = &.{
            .{ .name = "src0", .ty = .{ .fixed = .float16 } },
            .{ .name = "src1", .ty = .{ .fixed = .float16 } },
            .{ .name = "corr", .ty = .{ .fixed = .float32 } },
            .{ .name = "exp_seq", .ty = .{ .fixed = .int32 } },
            .{ .name = "status", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .fixed = .bfloat16 } }},
    },
};
