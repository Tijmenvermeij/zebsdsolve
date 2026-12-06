//! Bounded shared blur/gain variable projection. Host schedules trials; images,
//! trial decisions, NNLS and parameter updates remain on the GPU.
const std = @import("std");
const gpu = @import("gpu/gpu.zig");
const shaders = @import("shaders");
const overlap = @import("overlap.zig");
const Prep = @import("prep.zig").Prep;
pub const Theta = [7]f32;
pub const identity: Theta = .{ 0, 0, 1, 1, 1, 0, 0 };
pub const max_evaluations: u32 = 104;
pub const ProfileSeed = extern struct {
    warm: Theta,
    singles: [4]Theta = @splat(identity),
};

// Two Fit workspaces plus the raw, transformed, and selected profile banks.
pub const profile_bytes_per_pixel = (2 * (1 + overlap.capacity) + 6 * overlap.capacity) * @sizeOf(f32);
pub const profile_bytes_per_lane = 2 * (@sizeOf(overlap.State) + @sizeOf(overlap.Progress)) +
    196 * @sizeOf(f32) + @sizeOf(overlap.State) + @sizeOf(ProfileSeed) + @sizeOf([4]f32);
/// End-of-refinement searches share the shader's nuisance parameter bounds.
pub fn clampParameter(value: f32, j: usize) f32 {
    const lower: Theta = .{ 0, -1.38629436, 0.25, 0.6, 0.6, -0.15, -0.15 };
    const upper: Theta = .{ 5, 1.38629436, 8, 1.4, 1.4, 0.15, 0.15 };
    return std.math.clamp(value, lower[j], upper[j]);
}

const P = extern struct {
    n: u32,
    px: u32,
    width: u32,
    grid_x: u32 = 1,
    mode: u32 = 0,
    coord: u32 = 0,
    phase: u32 = 0,
    seed: u32 = 0,
    step: f32 = 0,
    dc: f32 = 0,
    k: u32 = 0,
    contrast: u32 = 0,
    mask: [4]f32 = @splat(0),
};
pub const Model = struct {
    g: *gpu.Gpu,
    prep: *Prep,
    fit: *overlap.Fit,
    trial: overlap.Fit,
    raw: gpu.Buf,
    committed: gpu.Buf,
    centered: gpu.Buf,
    mid: gpu.Buf,
    blurred: gpu.Buf,
    cells: gpu.Buf,
    best: gpu.Buf,
    best_bank: gpu.Buf,
    theta: gpu.Buf,
    norms: gpu.Buf,
    contrast: bool = false,
    optimize_enabled: bool = true,
    warm_is_identity: bool = false,
    k: u32 = 0,
    single_column: u32 = 0,
    pub fn init(g: *gpu.Gpu, prep: *Prep, fit: *overlap.Fit) Model {
        var model = allocate(g, prep, fit);
        model.trial.resetTarget(fit.original);
        g.clear(model.committed);
        model.initializeState();
        return model;
    }

    /// Reserve the workspace; the profile controller stages live targets later.
    pub fn allocate(g: *gpu.Gpu, prep: *Prep, fit: *overlap.Fit) Model {
        const bytes = @as(u64, overlap.capacity) * fit.n * fit.px * @sizeOf(f32);
        return .{
            .g = g,
            .prep = prep,
            .fit = fit,
            .trial = overlap.Fit.allocate(g, fit.n, fit.px, fit.width, fit.mask),
            .raw = g.storage(bytes),
            .committed = g.storage(bytes),
            .centered = g.storage(bytes),
            .mid = g.storage(bytes),
            .blurred = g.storage(bytes),
            .cells = g.storage(@as(u64, fit.n) * 196 * @sizeOf(f32)),
            .best = g.storage(@as(u64, fit.n) * @sizeOf(overlap.State)),
            .best_bank = g.storage(bytes),
            .theta = g.storage(@as(u64, fit.n) * @sizeOf(ProfileSeed)),
            .norms = g.storage(@as(u64, fit.n) * @sizeOf([4]f32)),
        };
    }

    fn initializeState(self: *Model) void {
        self.g.clearRange(self.cells, 0, @as(u64, self.fit.n) * 196 * @sizeOf(f32));
        self.g.clearRange(self.raw, 0, @as(u64, overlap.capacity) * self.fit.n * self.fit.px * @sizeOf(f32));
        self.run("initialize", .{}, &.{ self.cells.at(5), self.fit.state.at(8) }, false);
        self.warm_is_identity = true;
    }
    /// Reuse the fixed-support workspace after the outer fit receives a new target.
    /// The profiled controller never uses the discovery path's committed bank.
    pub fn resetProfileTarget(self: *Model) void {
        self.k = 0;
        self.single_column = 0;
        self.trial.resetTarget(self.fit.original);
        self.initializeState();
    }
    pub fn deinit(self: *Model) void {
        self.trial.deinit();
        inline for (.{ "raw", "committed", "centered", "mid", "blurred", "cells", "best", "best_bank", "theta", "norms" }) |field| self.g.release(&@field(self, field));
    }
    const Args = struct { mode: u32 = 0, coord: u32 = 0, phase: u32 = 0, seed: u32 = 0, step: f32 = 0, dc: f32 = 0, reuse_blur: bool = false, identity_transfer: bool = false };
    fn run(self: *Model, comptime entry: []const u8, a: Args, binds: []const gpu.Bind, pixels: bool) void {
        const f = self.fit;
        const columns: u64 = if (comptime std.mem.eql(u8, entry, "center_raw"))
            (if (a.seed == 1) 1 else overlap.capacity)
        else
            overlap.capacity;
        const count = if (pixels) (columns * f.n * f.px + 255) / 256 else f.n;
        const grid = gpu.Gpu.flat(@intCast(count));
        const p: P = .{ .n = f.n, .px = f.px, .width = f.width, .grid_x = grid[0], .mode = a.mode, .coord = a.coord, .phase = a.phase, .seed = a.seed, .step = a.step, .dc = a.dc, .k = self.k, .contrast = @intFromBool(self.contrast), .mask = .{ f.mask[0], f.mask[1], f.mask[2], 0 } };
        var all: [10]gpu.Bind = undefined;
        all[0] = self.g.uniform(0, std.mem.asBytes(&p));
        @memcpy(all[1..][0..binds.len], binds);
        const pipe = self.g.pipeline("overlap_nuisance/" ++ entry, shaders.overlap_nuisance, entry) catch gpu.NO_PIPE;
        self.g.dispatch(pipe, grid[0], grid[1], 1, all[0 .. binds.len + 1]);
    }
    pub fn begin(self: *Model) void {
        self.run("begin_order", .{}, &.{ self.cells.at(5), self.fit.state.at(8) }, false);
        self.warm_is_identity = false;
    }
    fn transform(self: *Model, singleton: bool) void {
        self.transformWithArgs(.{ .mode = @intFromBool(singleton), .coord = self.single_column }, true);
    }
    fn centerRaw(self: *Model, a: Args) void {
        // A full-image constant shift is exact preconditioning for the
        // constant-preserving Gaussian followed by masked centering. Keep a
        // separate dispatch/buffer so large DC cannot be reassociated into gain.
        if (self.contrast) {
            self.run("raw_median", a, &.{ self.raw.at(1), self.cells.at(5) }, false);
            self.run("center_raw", a, &.{ self.raw.at(1), self.centered.at(15), self.cells.at(5) }, true);
        }
    }
    fn transformWithArgs(self: *Model, a: Args, normalize: bool) void {
        // Fixed-support columns already use the transform kernels' bank layout.
        std.debug.assert(!a.identity_transfer or (self.contrast and self.k > 0 and a.mode == 0 and !a.reuse_blur));
        const source = if (a.identity_transfer) self.centered else self.blurred;
        // The gain kernel uses seed to identify a direct centered input.
        const transfer_args: Args = .{ .mode = a.mode, .coord = a.coord, .seed = @intFromBool(a.identity_transfer) };
        if (!a.reuse_blur) {
            if (!a.identity_transfer) {
                const blur_source = if (self.contrast) self.centered else self.raw;
                self.run("blur_rows", a, &.{ blur_source.at(1), self.mid.at(3), self.cells.at(5), self.fit.progress.at(9) }, true);
                self.run("blur_cols", a, &.{ self.mid.at(3), self.blurred.at(4), self.cells.at(5), self.fit.progress.at(9) }, true);
                self.run("cache_sigma", a, &.{self.cells.at(5)}, false);
            }
            if (self.contrast) self.run("mean_blurred", a, &.{ source.at(4), self.cells.at(5), self.fit.progress.at(9) }, false);
        }
        self.run("gain", transfer_args, &.{ self.trial.bank.at(2), source.at(4), self.cells.at(5), self.fit.progress.at(9) }, true);
        if (normalize) {
            // Profiled trials have a known column count and use only this prefix.
            // Batched discovery may have a different count for each cell.
            const columns = if (self.k == 0) 4 else if (a.mode == 1) 1 else self.k;
            self.prep.normalize(self.trial.bank, columns * self.fit.n, self.fit.px / self.fit.width, self.fit.width, self.fit.mask);
        }
    }
    fn proposeTrial(self: *Model, a: Args) void {
        self.run("propose", a, &.{ self.cells.at(5), self.trial.state.at(6), self.fit.state.at(8), self.fit.progress.at(9) }, false);
    }

    fn evaluate(self: *Model, a: Args, singleton: bool) void {
        self.proposeTrial(a);
        self.transformWithArgs(.{ .mode = @intFromBool(singleton), .coord = self.single_column, .reuse_blur = a.reuse_blur }, true);
        self.trial.contrast = self.contrast;
        self.trial.nuisanceTrial(singleton, self.k);
        self.run("retain", .{ .mode = @intFromBool(singleton), .seed = a.seed }, &.{ self.trial.bank.at(2), self.cells.at(5), self.trial.state.at(6), self.best.at(7), self.fit.progress.at(9), self.best_bank.at(10) }, false);
    }
    // A sigma trial may leave its rejected blur in the cache. Refresh at
    // the first gain trial, then every remaining gain trial uses the same sigma
    // whether or not its gain is retained. Starting from new seeds also refreshes.
    fn coordinatePair(self: *Model, singleton: bool, coord: u32, step: f32, reuse_first: bool) void {
        self.evaluate(.{ .seed = 8, .coord = coord, .step = step, .reuse_blur = reuse_first }, singleton);
        self.evaluate(.{ .seed = 8, .coord = coord, .step = -step, .reuse_blur = coord != 0 }, singleton);
    }
    fn optimize(self: *Model, singleton: bool) void {
        self.run("reset_search", .{}, &.{ self.cells.at(5), self.best.at(7), self.fit.state.at(8) }, false);
        if (!self.optimize_enabled) {
            self.evaluate(.{ .seed = 0 }, singleton);
            return;
        }
        const seeds: u32 = if (singleton) 4 else 8;
        for (0..seeds) |seed| self.evaluate(.{ .seed = @intCast(seed) }, singleton);
        const steps: Theta = .{ 1.5, 0.35, 2, 0.2, 0.2, 0.06, 0.06 };
        for ([_]f32{ 1, 0.5, 0.25 }) |scale| for (0..2) |_| for (steps, 0..) |step, j| {
            self.coordinatePair(singleton, @intCast(j), step * scale, j > 1);
        };
        if (singleton) {
            // Keep the current search's coarse singleton seeds for the joint
            // trajectory; polished singleton scores still define its baseline.
            self.run("save_coarse_single", .{ .coord = self.single_column }, &.{self.cells.at(5)}, false);
        } else {
            // Include every polished singleton as a feasible joint candidate,
            // after preserving the complete coarse joint trajectory.
            for (9..13) |seed| self.evaluate(.{ .seed = @intCast(seed) }, false);
        }
        // Resolve weak radial gain without resetting the achieved NNLS incumbent.
        for ([_]f32{ 0.04375, 0.021875, 0.0109375, 0.00546875 }, 0..) |step, j| {
            self.coordinatePair(singleton, 1, step, j > 0);
        }
    }
    pub fn candidate(self: *Model, patterns: gpu.Buf, phase: u32, dc: f32, seed: bool) void {
        self.candidateWithID(patterns, phase, dc, seed, phase);
    }
    pub fn candidateWithID(self: *Model, patterns: gpu.Buf, phase: u32, dc: f32, seed: bool, candidate_id: u32) void {
        self.g.copy(self.fit.progress, 0, self.trial.progress, 0, @as(u64, self.fit.n) * @sizeOf(overlap.Progress));
        self.run("stage", .{ .dc = dc }, &.{ self.raw.at(1), self.cells.at(5), self.fit.progress.at(9), self.committed.at(11), patterns.at(13) }, false);
        self.run("validate", .{}, &.{ self.raw.at(1), self.cells.at(5) }, false);
        self.centerRaw(.{});
        self.single_column = 0;
        // Discovery singleton is the proposed final column.
        self.run("set_single_column", .{}, &.{ self.cells.at(5), self.fit.progress.at(9) }, false);
        self.optimize(true);
        self.run("save_single", .{}, &.{ self.cells.at(5), self.best.at(7) }, false);
        self.optimize(false);
        self.run("commit", .{ .phase = phase, .seed = @intFromBool(seed), .coord = candidate_id }, &.{ self.raw.at(1), self.cells.at(5), self.best.at(7), self.fit.state.at(8), self.fit.progress.at(9), self.committed.at(11) }, false);
        self.run("commit_pixels", .{}, &.{ self.raw.at(1), self.fit.bank.at(2), self.cells.at(5), self.fit.progress.at(9), self.best_bank.at(10), self.committed.at(11) }, false);
    }
    /// Recompute the unnormalized final contrast norms without touching fit.bank.
    /// Discovery uses only the committed raw bank; rejected staged columns cannot leak.
    pub fn readNorms(self: *Model, out: [][4]f32, committed: bool) void {
        self.run("prepare_final", .{ .seed = @intFromBool(committed) }, &.{ self.raw.at(1), self.cells.at(5), self.fit.progress.at(9), self.committed.at(11) }, false);
        self.run("validate", .{}, &.{ self.raw.at(1), self.cells.at(5) }, false);
        self.centerRaw(.{});
        self.transformWithArgs(.{ .mode = 2 }, false);
        self.run("component_norms", .{ .mode = 2 }, &.{ self.trial.bank.at(2), self.fit.progress.at(9), self.norms.at(14) }, false);
        self.g.read(self.norms, 0, std.mem.sliceAsBytes(out));
    }
    pub fn fixed(self: *Model, templates: []const f32, k: u32) void {
        self.k = k;
        self.g.writeSlice(self.raw, 0, f32, templates);
        self.g.copy(self.fit.progress, 0, self.trial.progress, 0, @as(u64, self.fit.n) * @sizeOf(overlap.Progress));
        self.run("validate", .{}, &.{ self.raw.at(1), self.cells.at(5) }, false);
        self.centerRaw(.{});
        for (0..k) |j| {
            self.single_column = @intCast(j);
            self.optimize(true);
            self.run("store_fixed_single", .{ .coord = @intCast(j) }, &.{ self.cells.at(5), self.best.at(7) }, false);
        }
        self.optimize(false);
        self.run("finish_fixed", .{}, &.{ self.cells.at(5), self.best.at(7), self.fit.state.at(8) }, false);
        self.g.copy(self.best_bank, 0, self.fit.bank, 0, @as(u64, 4) * self.fit.n * self.fit.px * 4);
    }
    pub fn readWinnerIDs(self: *Model, out: []f32) void {
        self.run("read_winner_ids", .{}, &.{ self.cells.at(5), self.theta.at(12) }, false);
        self.g.read(self.theta, 0, std.mem.sliceAsBytes(out));
    }
    pub fn readTheta(self: *Model, out: []Theta) void {
        self.run("read_theta", .{}, &.{ self.cells.at(5), self.theta.at(12) }, false);
        self.g.read(self.theta, 0, std.mem.sliceAsBytes(out));
    }
    // The profiled controller projects into raw at a fixed positive k.
    // Raw and blur-cache
    // invalidation form one operation even if the next theta has the same sigma.
    pub fn profileRawChanged(self: *Model, k: u32) void {
        std.debug.assert(self.contrast and k > 0 and k <= 4);
        self.k = k;
        if (self.fit.n == 1) {
            self.g.writeSlice(self.cells, 65 * 4, f32, &.{-1});
        } else {
            self.run("invalidate_sigma", .{}, &.{self.cells.at(5)}, false);
        }
        self.run("validate", .{}, &.{ self.raw.at(1), self.cells.at(5) }, false);
        self.centerRaw(.{});
    }

    /// Exactly one shared-theta evaluation, with the V4 GPU active-set NNLS.
    /// Both its state and its normalized columns belong to this particular pose.
    pub fn profileFixedTheta(self: *Model, theta: Theta) void {
        self.prepareFixedTheta(theta);
        self.fitPreparedProfile();
    }

    /// Normalize the current support into trial.bank at a shared, fixed theta.
    pub fn prepareFixedTheta(self: *Model, theta: Theta) void {
        self.setWarmTheta(theta);
        self.prepareWarmTheta();
    }

    fn setWarmTheta(self: *Model, theta: Theta) void {
        self.g.writeSlice(self.cells, 24 * 4, f32, &theta);
        self.warm_is_identity = self.fit.n == 1 and std.mem.eql(f32, &theta, &identity);
    }

    pub fn prepareWarmTheta(self: *Model) void {
        self.transformWarmTheta(true);
    }

    fn transformWarmTheta(self: *Model, normalize: bool) void {
        self.proposeTrial(.{ .seed = 1 });
        self.transformWithArgs(.{ .identity_transfer = self.contrast and self.warm_is_identity }, normalize);
    }

    /// Prepare the single packed input column in raw for projection reuse.
    /// This does not update working theta or trial state. No blur cache is read.
    pub fn prepareIdentityColumn(self: *Model) void {
        std.debug.assert(self.contrast);
        self.k = 1;
        // Packed raw contains only column one. Ignore the unused scratch columns.
        const packed_column: Args = .{ .seed = 1 };
        self.run("validate", packed_column, &.{ self.raw.at(1), self.cells.at(5) }, false);
        self.centerRaw(packed_column);
        self.transformWithArgs(.{ .identity_transfer = true }, true);
    }

    /// Apply the same linear detector transfer to the intensity and its three
    /// orientation derivatives. The detector computes masked centering and
    /// differentiation of the NCC norm from the transferred columns.
    pub fn transferJacobian(self: *Model, jacobian: gpu.Buf, theta: Theta) gpu.Buf {
        std.debug.assert(self.fit.n == 1 and self.contrast);
        self.g.copy(jacobian, 0, self.raw, 0, @as(u64, 4) * self.fit.px * @sizeOf(f32));
        self.profileRawChanged(4);
        self.setWarmTheta(theta);
        self.transformWarmTheta(false);
        return self.trial.bank;
    }

    fn fitPreparedProfile(self: *Model) void {
        self.trial.contrast = true;
        self.trial.nuisanceTrial(false, self.k);
    }

    fn optimizePrimaryTheta(self: *Model) void {
        self.single_column = 0;
        self.optimize(true);
        self.run("store_fixed_single", .{}, &.{ self.cells.at(5), self.best.at(7) }, false);
        // K1 uses its own singleton seed in every unoccupied slot.
        self.run("share_primary_theta", .{}, &.{self.cells.at(5)}, false);
        self.optimize(false);
    }

    /// A lane is an independent support, with component-major raw columns
    /// and its own target, warm start and singleton seeds.
    pub fn stageProfileSeeds(self: *Model, seeds: []const ProfileSeed) void {
        std.debug.assert(self.fit.n == seeds.len);
        self.warm_is_identity = for (seeds) |seed| {
            if (!std.mem.eql(f32, &seed.warm, &identity)) break false;
        } else true;
        self.g.writeSlice(self.theta, 0, ProfileSeed, seeds);
        self.run("stage_profile_seeds", .{}, &.{ self.cells.at(5), self.theta.at(12) }, false);
    }

    pub fn fixedProfileBatch(self: *Model, states: []overlap.State) void {
        self.prepareWarmTheta();
        self.fitPreparedProfile();
        self.trial.read(states);
    }

    /// Fit trial.bank as a normalized identity design for the current target.
    pub fn fixedPreparedIdentityBatch(self: *Model, states: []overlap.State) void {
        self.proposeTrial(.{});
        self.fitPreparedProfile();
        self.trial.read(states);
    }

    pub fn optimizeProfileBatch(self: *Model, states: []overlap.State, theta: []Theta) void {
        if (self.k == 1) self.optimizePrimaryTheta() else self.optimize(false);
        self.run("read_theta", .{ .mode = 1 }, &.{ self.cells.at(5), self.theta.at(12) }, false);
        self.g.read(self.best, 0, std.mem.sliceAsBytes(states));
        self.g.read(self.theta, 0, std.mem.sliceAsBytes(theta));
    }

    pub fn readProfileNorms(self: *Model, theta: Theta, out: *[4]f32) void {
        self.g.writeSlice(self.cells, 0, f32, &theta);
        self.transformWithArgs(.{ .identity_transfer = self.contrast and self.fit.n == 1 and std.mem.eql(f32, &theta, &identity) }, false);
        self.run("component_norms", .{}, &.{ self.trial.bank.at(2), self.fit.progress.at(9), self.norms.at(14) }, false);
        self.g.read(self.norms, 0, std.mem.asBytes(out));
    }

    /// Exact inspector transformation with the exported fixed parameters.
    pub fn apply(self: *Model, patterns: gpu.Buf, dc: f32, theta: Theta) gpu.Buf {
        self.k = 1;
        self.g.copy(patterns, 0, self.raw, 0, @as(u64, self.fit.n) * self.fit.px * 4);
        self.g.writeSlice(self.cells, 0, f32, &theta);
        self.g.writeSlice(self.cells, 64 * 4, f32, &.{ dc, -1 });
        self.run("validate", .{}, &.{ self.raw.at(1), self.cells.at(5) }, false);
        self.centerRaw(.{});
        self.transform(false);
        return self.trial.bank;
    }
};
