//! GPU fixed prepared-domain NNLS. No physical fraction or blur/gain parity is implied.
const std = @import("std");
const gpu = @import("gpu/gpu.zig");
const shaders = @import("shaders");
pub const capacity = 4;
/// ABI: 16 f32, matching WGSL State. Flags: 1 ill-conditioned, 2 flat target,
/// 4 full-Gram spectral condition unassessed, 8 unresolved attribution (NaN
/// joint outputs).
pub const State = extern struct {
    sse: f32 = 0,
    initial_sse: f32 = 0,
    phase: f32 = -1,
    flags: f32 = 0,
    amplitude: [4]f32 = @splat(0),
    single_sse: [4]f32 = @splat(0),
    correlation: f32 = 0,
    condition: f32 = 1,
    best_single_sse: f32 = 0,
    trial_sse: f32 = 0,
};
/// Per-cell controller state.
pub const Progress = extern struct {
    retained_order: u32 = 0,
    proposed_count: u32 = 0,
    active_count: u32 = 0,
    stop_reason: u32 = 0,
    previous_sse: f32 = 0,
    incremental_improvement: f32 = 0,
    boundary_seen: u32 = 0,
    _pad: u32 = 0,
};
pub const Component = extern struct {
    q: [4]f32 = @splat(0),
    amplitude: f32 = 0,
    phase: i32 = -1,
    proposal_ncc: f32 = std.math.nan(f32),
    proposal_nmi: f32 = std.math.nan(f32),
};
const Params = extern struct {
    n: u32,
    px: u32,
    k: u32 = 0,
    phase: u32 = 0,
    mode: u32 = 0,
    grid_x: u32 = 1,
    width: u32 = 1,
    pad: u32 = 0,
    mask: [4]f32 = @splat(0),
};
pub const Fit = struct {
    g: *gpu.Gpu,
    n: u32,
    px: u32,
    width: u32,
    mask: [3]f32,
    original: gpu.Buf = .{},
    bank: gpu.Buf = .{},
    state: gpu.Buf = .{},
    progress: gpu.Buf = .{},
    pub fn init(g: *gpu.Gpu, n: u32, px: u32, width: u32, mask: [3]f32, target: gpu.Buf) Fit {
        var f = allocate(g, n, px, width, mask);
        f.resetTarget(target);
        return f;
    }

    /// Reserve space for n lanes. Set the active length and reset the target
    /// before recording work if fewer lanes are populated.
    pub fn allocate(g: *gpu.Gpu, n: u32, px: u32, width: u32, mask: [3]f32) Fit {
        const f: Fit = .{
            .g = g,
            .n = n,
            .px = px,
            .width = width,
            .mask = mask,
            .original = g.storage(@as(u64, n) * px * 4),
            .bank = g.storage(@as(u64, capacity) * n * px * 4),
            .state = g.storage(@as(u64, n) * @sizeOf(State)),
            .progress = g.storage(@as(u64, n) * @sizeOf(Progress)),
        };
        g.clear(f.bank);
        return f;
    }
    /// Reuse this allocation for another batch of n prepared target rows.
    pub fn resetTarget(self: *Fit, target: gpu.Buf) void {
        if (target.id != self.original.id) self.g.copy(target, 0, self.original, 0, @as(u64, self.n) * self.px * 4);
        self.run("initialize", .{ .n = self.n, .px = self.px }, target);
    }
    pub fn deinit(self: *Fit) void {
        self.g.release(&self.original);
        self.g.release(&self.bank);
        self.g.release(&self.state);
        self.g.release(&self.progress);
    }
    fn run(self: *Fit, comptime entry: []const u8, params: Params, out: gpu.Buf) void {
        var p = params;
        p.width = self.width;
        p.mask = .{ self.mask[0], self.mask[1], self.mask[2], 0 };
        const grid = gpu.Gpu.flat(self.n);
        p.grid_x = grid[0];
        const pipe = self.g.pipeline("overlap/" ++ entry, shaders.overlap, entry) catch gpu.NO_PIPE;
        // Bind only the resources reachable from each entry point: WebGPU infers layouts.
        const u = self.g.uniform(0, std.mem.asBytes(&p));
        if (comptime std.mem.eql(u8, entry, "initialize")) {
            self.g.dispatch(pipe, grid[0], grid[1], 1, &.{ u, self.original.at(1), self.state.at(4), self.progress.at(6) });
        } else if (comptime std.mem.eql(u8, entry, "fit_nuisance")) {
            self.g.dispatch(pipe, grid[0], grid[1], 1, &.{ u, self.original.at(1), self.bank.at(2), self.state.at(4) });
        } else {
            self.g.dispatch(pipe, grid[0], grid[1], 1, &.{ u, self.original.at(1), self.bank.at(2), self.state.at(4), out.at(5) });
        }
    }
    pub fn readProgress(self: *Fit, out: []Progress) void {
        self.g.read(self.progress, 0, std.mem.sliceAsBytes(out));
    }
    pub fn nuisanceTrial(self: *Fit, singleton: bool, k: u32) void {
        std.debug.assert(k > 0);
        self.run("fit_nuisance", .{ .n = self.n, .px = self.px, .mode = if (singleton) 7 else 6, .k = k }, self.original);
    }
    pub fn residual(self: *Fit, k: u32, out: gpu.Buf, normalized: bool) void {
        std.debug.assert(k > 0);
        self.run("make_residual", .{ .n = self.n, .px = self.px, .k = k, .mode = @intFromBool(normalized) }, out);
    }
    pub fn read(self: *Fit, out: []State) void {
        self.g.read(self.state, 0, std.mem.sliceAsBytes(out));
    }
};
