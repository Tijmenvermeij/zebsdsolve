//! Native GPU probe: open wgpu-native, report the adapter and limits, run one kernel.
//!   zig build probe            (the path to wgpu-native's lib/ is passed by build.zig)
const std = @import("std");
const ze = @import("zebsdsolve");
const gpu = ze.gpu;

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    var args = try init.minimal.args.iterateAllocator(gpa);
    defer args.deinit();
    _ = args.next();
    const lib_path = args.next() orelse ".deps/wgpu-native/win_amd64/lib";

    const dev = try gpu.Backend.Device.init(gpa, lib_path);
    defer dev.deinit();
    var g = try gpu.Gpu.init(gpa, dev);
    defer g.deinit();
    const lim = g.lim;
    std.debug.print("adapter: {s}\nlimits: storage binding {d} MiB, buffer {d} MiB, workgroup storage {d} B, storage/stage {d}, uniform align {d}\n", .{
        dev.info(), lim.max_storage_binding >> 20, lim.max_buffer >> 20, lim.max_workgroup_storage, lim.max_storage_per_stage, lim.uniform_align,
    });

    // fft.wgsl `fft_lines`: the forward FFT of a unit impulse at point 1 of an 8-point line is
    // e^{−2πi k / 8}.
    const pipe = try g.pipeline("fft/fft_lines", ze.shaders.fft, "fft_lines");
    if (dev.takeError()) |e| std.debug.print("error: {s}\n", .{e});
    var data = g.storage(16 * 4);
    defer g.release(&data);
    var tw = g.storage(1024 * 8);
    defer g.release(&tw);
    var line: [16]f32 = @splat(0);
    line[2] = 1;
    g.writeSlice(data, 0, f32, &line);
    var tw_h: [2048]f32 = undefined;
    for (0..1024) |t| {
        const ang = -2.0 * std.math.pi * @as(f64, @floatFromInt(t)) / 1024.0;
        tw_h[2 * t] = @floatCast(@cos(ang));
        tw_h[2 * t + 1] = @floatCast(@sin(ang));
    }
    g.writeSlice(tw, 0, f32, &tw_h);
    const u = [8]u32{ 8, 3, 1, 1, 8, 1, 1024, 0 };
    var ub: [48]u8 = undefined;
    @memcpy(ub[0..32], std.mem.asBytes(&u));
    @memcpy(ub[32..48], std.mem.asBytes(&[4]f32{ -1, 1, 0, 0 }));
    g.dispatch(pipe, 1, 1, 1, &.{ g.uniform(0, &ub), data.at(1), tw.at(2) });
    var host: [16]f32 = undefined;
    g.read(data, 0, std.mem.sliceAsBytes(&host));
    try g.wait();
    if (dev.takeError()) |e| std.debug.print("error: {s}\n", .{e});
    std.debug.print("fft of an impulse: X[1] = {d:.4} {d:.4}i (expect 0.7071 -0.7071i), X[2] = {d:.4} {d:.4}i (expect 0 -1i)\n", .{ host[2], host[3], host[4], host[5] });
    try checkOverlapDictionaryCandidates(&g);
    try checkSphericalSeedPages(&g);
    try checkSphericalAllocationGuards(&g);
    try checkProfileRawCache(&g);
    try checkProfileSupersededJointEvidence();
    try checkOverlapStageComparison();
    try checkProfileGateAndDistinctMembers();
}

/// Exact independent score/index oracle, including chunk and lane boundaries,
/// equal scores and a completely tied experimental pattern. No test ABI.
fn checkOverlapDictionaryCandidates(g: *gpu.Gpu) !void {
    const Detector = @FieldType(ze.engine.Engine, "det");
    const total = 517;
    const n = 3;
    const px = 17;
    var pats: [n * px]f32 = @splat(0);
    pats[0] = 1;
    pats[px + 1] = -1;
    var sims: [total * px]f32 = @splat(0);
    var oracle: [n][total]u32 = undefined;
    for (0..total) |d| {
        sims[d * px] = @as(f32, @floatFromInt(@as(i32, @intCast(d % 7)) - 3)) / 16;
        sims[d * px + 1] = @as(f32, @floatFromInt(@as(i32, @intCast(d % 11)) - 5)) / 32;
        for (0..n) |e| oracle[e][d] = @intCast(d);
    }
    const Context = struct {
        images: []const f32,
        e: usize,
        fn score(self: @This(), d: u32) f32 {
            return if (self.e == 0) self.images[d * px] else if (self.e == 1) -self.images[d * px + 1] else 0;
        }
        fn less(self: @This(), a: u32, b: u32) bool {
            const av = self.score(a);
            const bv = self.score(b);
            return av > bv or (av == bv and a < b);
        }
    };
    for (0..n) |e| std.mem.sort(u32, &oracle[e], Context{ .images = &sims, .e = e }, Context.less);
    var detector = Detector.init(g);
    defer detector.deinit();
    var input = g.storage(n * px * 4);
    defer g.release(&input);
    var chunk = g.storage(total * px * 4);
    defer g.release(&chunk);
    g.writeSlice(input, 0, f32, &pats);
    const top_pipe = try g.pipeline("probe/dict_score_candidates", ze.shaders.detector, "dict_score_candidates");
    for ([_]u32{ 1, 5, 8 }) |keep| for ([_]u32{ 1, 255, 256, 257, 517 }) |chunk_size| {
        try detector.dictBeginCandidates(n, keep);
        var first: u32 = 0;
        while (first < total) : (first += chunk_size) {
            const count = @min(chunk_size, total - first);
            g.writeSlice(chunk, 0, f32, sims[first * px ..][0 .. count * px]);
            var params: [48]u32 = @splat(0); // detector.zig P: 12 words and 9 vec4
            params[1] = 1;
            params[2] = px;
            params[4] = n;
            params[6] = keep;
            params[8] = count;
            params[9] = first;
            params[10] = n;
            g.dispatch(top_pipe, n, 1, 1, &.{ g.uniform(0, std.mem.asBytes(&params)), input.at(3), chunk.at(12), detector.dict_best.at(13) });
        }
        var actual: [n * 8][2]u32 = undefined;
        g.read(detector.dict_best, 0, std.mem.sliceAsBytes(actual[0 .. n * keep]));
        try g.wait();
        for (0..keep) |rank| for (0..n) |e| {
            const hit = actual[rank * n + e];
            if (hit[1] != oracle[e][rank] or @as(f32, @bitCast(hit[0])) != (Context{ .images = &sims, .e = e }).score(oracle[e][rank])) return error.DictionaryCandidatePoolDiffersFromOracle;
        };
    };
    // Fewer dictionary entries than requested ranks stay explicitly missing.
    try detector.dictBeginCandidates(n, 8);
    g.writeSlice(chunk, 0, f32, sims[0 .. 3 * px]);
    var short_params: [48]u32 = @splat(0);
    short_params[1] = 1;
    short_params[2] = px;
    short_params[4] = n;
    short_params[6] = 8;
    short_params[8] = 3;
    short_params[10] = n;
    g.dispatch(top_pipe, n, 1, 1, &.{ g.uniform(0, std.mem.asBytes(&short_params)), input.at(3), chunk.at(12), detector.dict_best.at(13) });
    var short: [n * 8][2]u32 = undefined;
    g.read(detector.dict_best, 0, std.mem.asBytes(&short));
    try g.wait();
    for (3..8) |rank| for (0..n) |e| {
        if (short[rank * n + e][1] != std.math.maxInt(u32)) return error.DictionaryMissingRankWasFilled;
    };
    std.debug.print("overlap DI candidates: exact top1/5/8 CPU oracle across chunks1/255/256/257/517, ties and zero scores\n", .{});
}
/// Native scalar-grid regression for bounded SO(3) candidate lists. The four isolated
/// extrema are specified independently of the GPU implementation, including
/// source aliases at each pole and an exact seam tie. No crystal math here.
fn checkSphericalSeedPages(g: *gpu.Gpu) !void {
    const peak = ze.engine.overlap_peaks;
    for ([_]u32{ 16, 64 }) |n| {
        const nc = n / 2;
        const nb = n / 2 + 1;
        const pixels = @as(usize, nb) * nc * n;
        const num = try g.gpa.alloc(f32, pixels);
        defer g.gpa.free(num);
        const den = try g.gpa.alloc(f32, pixels);
        defer g.gpa.free(den);
        var raw = g.storage(pixels * 4);
        defer g.release(&raw);
        var reciprocal = g.storage(pixels * 4);
        defer g.release(&reciprocal);
        var slab_num: gpu.Buf = .{};
        defer g.release(&slab_num);
        var slab_den: gpu.Buf = .{};
        defer g.release(&slab_den);
        var pages: gpu.Buf = .{};
        defer g.release(&pages);
        var answer = g.storage(64);
        defer g.release(&answer);
        var collected = g.storage(2 * 8 * @sizeOf(peak.Key));
        defer g.release(&collected);
        var selector = peak.Selector.init(g);
        defer selector.deinit();
        const ja = n / 4 - 1;
        const jb = nb - 4;
        const indices = [_]u32{ 3 * n + nc - 1, ja * nc * n, ((nb - 1) * nc + 6) * n + (11 % nc), (jb * nc + 4) * n + n / 2 };
        for (0..8) |fixture| {
            @memset(num, if (fixture >= 2 and fixture <= 4) @as(f32, 0.2) else -1);
            @memset(den, if (fixture == 3 or fixture == 4) @as(f32, 0) else 1);
            var expected: [4]peak.Key = undefined;
            const values = switch (fixture) {
                1 => [_]f32{ -0.05, -0.1, -0.15, -0.2 },
                7 => [_]f32{ 0.95, 0.9, 0.9, 0.8 },
                else => [_]f32{ 0.95, 0.9, 0.85, 0.8 },
            };
            const count: usize = if (fixture == 6) 2 else if (fixture >= 2 and fixture <= 4) 0 else 4;
            if (fixture == 6) {
                @memset(num, 0.5);
                num[nc * n] = 0.4; // first interior ring, c=a=0
                num[indices[1]] = 0.9;
                expected[0] = .{ .value_bits = @bitCast(@as(f32, 0.9)), .index = indices[1] };
                expected[1] = .{ .value_bits = @bitCast(@as(f32, 0.5)), .index = 0 };
            } else for (indices, values, 0..) |index, v, i| {
                expected[i] = .{ .value_bits = @bitCast(v), .index = index };
                if (count != 0) num[index] = v;
            }
            if (fixture == 4) den[indices[1]] = 1;
            if (fixture == 5) num[(ja * nc + nc - 1) * n + n - 1] = values[1];
            if (count != 0 and fixture != 6) {
                const invalid = (jb * nc + nc - 1) * n + n / 4;
                num[invalid] = std.math.inf(f32);
            }
            g.writeSlice(raw, 0, f32, num);
            g.writeSlice(reciprocal, 0, f32, den);
            for ([_]u32{ 1, 3, nb }) |core| {
                const slabs = (nb + core - 1) / core;
                g.ensure(&pages, @as(u64, slabs) * 64);
                // Two paged scans, followed by complete and overflowing collections.
                for (0..4) |pass| {
                    const capacity: u32 = switch (pass) {
                        2 => 8,
                        3 => 2,
                        else => 0,
                    };
                    const skip: usize = if (pass == 1 and count > 0) 2 else 0;
                    const after: ?peak.Key = if (skip > 0) expected[skip - 1] else null;
                    if (capacity == 0) selector.setCursor(after) else selector.beginCollection(2);
                    var first: u32 = 0;
                    var si: u32 = 0;
                    while (first < nb) : (first += core) {
                        const lo = first -| 1;
                        const end = @min(nb, first + core + 1);
                        const rows = end - lo;
                        const bytes = @as(u64, rows) * nc * n * 4;
                        g.ensure(&slab_num, bytes);
                        g.ensure(&slab_den, bytes);
                        g.copy(raw, @as(u64, lo) * nc * n * 4, slab_num, 0, bytes);
                        g.copy(reciprocal, @as(u64, lo) * nc * n * 4, slab_den, 0, bytes);
                        selector.slab(.{
                            .n = n,
                            .nc = nc,
                            .nb = nb,
                            .first = lo,
                            .rows = rows,
                            .core_first = first,
                            .core_rows = @min(core, nb - first),
                            .cursor_set = @intFromBool(after != null),
                            .item = 1,
                            .capacity = capacity,
                        }, slab_num, slab_den, if (capacity == 0) pages else collected, @as(u64, si) * 64);
                        si += 1;
                    }
                    var actual: [8]peak.Key = undefined;
                    if (capacity == 0) {
                        selector.reduce(pages, slabs * 8, answer, 0);
                        g.read(answer, 0, std.mem.sliceAsBytes(&actual));
                        try g.wait();
                    } else {
                        var counts: [2]u32 = undefined;
                        g.read(selector.counts, 0, std.mem.asBytes(&counts));
                        @memset(&actual, peak.missing);
                        if (count != 0) g.read(collected, @as(u64, capacity) * @sizeOf(peak.Key), std.mem.sliceAsBytes(actual[0..@min(count, capacity)]));
                        try g.wait();
                        if (counts[0] != 0 or counts[1] != count) return error.SphericalSeedCollectionWrongCount;
                        if (count > capacity) continue;
                        std.mem.sortUnstable(peak.Key, actual[0..count], {}, peak.Key.before);
                    }
                    for (actual, 0..) |key, i| {
                        if (i < count - skip) {
                            if (key.index != expected[skip + i].index or key.value_bits != expected[skip + i].value_bits) return error.SphericalSeedPageWrongExtremum;
                        } else if (key.index != 0xffffffff) return error.SphericalSeedPageInventedExtremum;
                    }
                }
            }
        }
    }
    std.debug.print("overlap SI seed pages: poles/seams/ties/negative/flat/undefined, compact collection/overflow and cursor/slab reductions pass\n", .{});
}

/// Pure guard checks run before table generation or weight allocations. The
/// independent byte boundaries use native layouts, without allocating them.
fn checkSphericalAllocationGuards(g: *gpu.Gpu) !void {
    const Spherical = @FieldType(ze.engine.Engine, "sp");
    const Tables = @typeInfo(@FieldType(Spherical, "t")).pointer.child;
    const Phase = @typeInfo(@typeInfo(@TypeOf(Spherical.candidatePeaks)).@"fn".params[1].type.?).pointer.child;
    const cap: u64 = 128 << 20;
    try Tables.checkSize(256, cap);
    if (Tables.checkSize(512, cap)) |_| return error.SphericalOversizedTablesWereAllowed else |err| {
        if (err != error.BandwidthExceedsDeviceLimit) return err;
    }
    if (Phase.checkSize(256, 512, 1, cap)) |_| return error.SphericalOversizedPhaseWasAllowed else |err| {
        if (err != error.BandwidthExceedsDeviceLimit) return err;
    }
    // Fold-four Cu fits at L256: spectrum/rden 67,371,008 bytes; each
    // weight table 66,584,576. Equality is supported, one byte less rejected.
    try Phase.checkSize(256, 512, 4, 67_371_008);
    if (Phase.checkSize(256, 512, 4, 67_371_007)) |_| return error.SphericalPhaseBoundaryWasAllowed else |err| {
        if (err != error.BandwidthExceedsDeviceLimit) return err;
    }
    try Tables.checkSize(256, 67_108_864);
    if (Tables.checkSize(256, 67_108_863)) |_| return error.SphericalTableBoundaryWasAllowed else |err| {
        if (err != error.BandwidthExceedsDeviceLimit) return err;
    }
    const actual = @min(g.lim.max_storage_binding, g.lim.max_buffer);
    if (actual >= 269_484_032) try Phase.checkSize(256, 512, 1, actual);
    std.debug.print("overlap SI allocation guards: fake128MiB rejects L256fold1 and L512tables before allocation; foldedCu/equality boundaries and actual limits pass\n", .{});
}

fn checkProfileRawCache(g: *gpu.Gpu) !void {
    const O = ze.engine.overlap;
    const N = ze.engine.overlap_nuisance;
    const Prep = @typeInfo(@FieldType(N.Model, "prep")).pointer.child;
    const a = [_]f32{ 0.5, -0.5, 0.5, -0.5 };
    const b = [_]f32{ 0.5, 0.5, -0.5, -0.5 };
    const negative = [_]f32{ -0.5, -0.5, 0.5, 0.5 };
    var target = g.storage(16);
    defer g.release(&target);
    g.writeSlice(target, 0, f32, &b);
    var prep = Prep.init(g);
    defer prep.deinit();
    var fit = O.Fit.init(g, 1, 4, 2, .{ 0, 0, 0 }, target);
    defer fit.deinit();
    var model = N.Model.init(g, &prep, &fit);
    defer model.deinit();
    var states: [4]O.State = undefined;
    for ([_][4]f32{ a, b, negative, b }, 0..) |raw, i| {
        g.writeSlice(model.raw, 0, f32, &raw);
        if (i == 3) g.writeSlice(model.raw, 16, f32, &b);
        model.profileRawChanged(if (i == 3) 2 else 1);
        model.profileFixedTheta(N.identity);
        g.read(model.trial.state, 0, std.mem.asBytes(&states[i]));
    }
    try g.wait();
    if (@abs(states[0].sse - 1) > 1e-6 or states[1].sse > 1e-10 or states[1].amplitude[0] != 1 or
        states[2].amplitude[0] != 0 or @abs(states[2].sse - 1) > 1e-6 or
        !std.math.isNan(states[3].sse) or (@as(u32, @intFromFloat(states[3].flags)) & 8) == 0)
        return error.ProfileRawInvalidationOrCertificateFailed;
    std.debug.print("Overlap fixed-theta raw invalidation, NNLS zero face and rank deficiency passed\n", .{});
}

/// A restart follows the replacement, while publication keeps the best
/// complete support from every eligible fit encountered during the search.
fn checkProfileSupersededJointEvidence() !void {
    const profile = ze.engine.overlap_profile;
    const Support = @FieldType(profile.Outcome, "support");
    const single: Support = .{ .k = 1, .members = apart(Support), .state = .{ .initial_sse = 1, .sse = 0.04, .amplitude = .{ 1, 0, 0, 0 } } };
    const first_pair: Support = .{ .k = 2, .members = apart(Support), .state = .{ .initial_sse = 1, .sse = 0.011, .amplitude = .{ 0.8, 0.2, 0, 0 } } };
    var out: profile.Outcome = .{ .support = single, .progress = .{} };
    var initial: profile.Competition = .{ .lower = single, .archive = &out.archive };
    if (!initial.offerJoint(1, single, 6)) return error.ProfileSingletonUnassessed;
    var first: profile.Competition = .{ .lower = single, .lower_event = 7, .archive = &out.archive };
    if (!first.offerJoint(0.97, first_pair, 8)) return error.ProfilePositiveProposalUnassessed;
    const replaced = first.selection().?;
    if (!replaced.replacement or replaced.event != 7 or replaced.support.k != 1) return error.ProfileReplacementNotPrioritized;

    var fresh = first_pair;
    fresh.state.sse = 0.021;
    fresh.state.amplitude = .{ 0.7, 0.3, 0, 0 };
    var reopened: profile.Competition = .{ .lower = replaced.support, .archive = &out.archive };
    if (!reopened.offerJoint(replaced.support.state.sse, fresh, 9)) return error.ProfileFreshPairUnassessed;
    const pair = reopened.selection().?;
    if (pair.replacement or pair.support.state.sse != fresh.state.sse) return error.ProfileRestartReusedPriorResidual;
    var invalid = first_pair;
    invalid.state.flags = 8;
    invalid.state.sse = 0.001;
    if (reopened.offerJoint(0.04, invalid, 11)) return error.ProfileUnresolvedDesignEnteredArchive;
    invalid.state.flags = 0;
    invalid.state.amplitude[1] = 0;
    if (reopened.offerJoint(0.04, invalid, 12)) return error.ProfileZeroFaceEnteredWrongArchiveOrder;

    var triple: Support = .{ .k = 3, .members = apart(Support), .state = .{ .initial_sse = 1, .sse = 0.015, .amplitude = .{ 0.6, 0.3, 0.1, 0 } } };
    var next: profile.Competition = .{ .lower = pair.support, .archive = &out.archive };
    if (!next.offerJoint(pair.support.state.sse, triple, 13) or next.selection().?.support.k != 3)
        return error.ProfileThirdOrderUnassessed;
    const winner = out.archive.best(null, 0, 0, profile.min_added_energy).?;
    if (winner.event != 8 or winner.support.k != 2 or winner.support.state.sse != first_pair.state.sse or
        winner.support.state.amplitude[1] != first_pair.state.amplitude[1]) return error.ProfileDiscardedBetterPair;

    triple.state.sse = 0.007;
    if (!next.offerJoint(pair.support.state.sse, triple, 14)) return error.ProfileBetterTripleUnassessed;
    const best = out.archive.best(null, 0, 0, profile.min_added_energy).?;
    if (best.event != 14 or best.support.k != 3) return error.ProfileDiscardedBetterTriple;
    out.support = best.support;
    out.updateEvidence();
    if (out.progress.previous_sse != first_pair.state.sse or @abs(out.progress.incremental_improvement - 0.004) > 1e-7)
        return error.ProfileSupersededPairMissingFromEvidence;
    triple.state.sse = first_pair.state.sse;
    var exact: profile.Archive = .{};
    var pooled: profile.Archive = .{};
    var exact_trial: profile.Competition = .{ .lower = single, .archive = &exact };
    var pooled_trial: profile.Competition = .{ .lower = single, .archive = &pooled };
    if (!exact_trial.offerJoint(1, first_pair, 20) or !pooled_trial.offerJoint(1, first_pair, 21) or
        !pooled_trial.offerJoint(1, triple, 22)) return error.ProfileTiedSupportUnassessed;
    if (exact.best(pooled, 0, 0, profile.min_added_energy).?.event != 20) return error.ProfileArchiveTieBreakFailed;
    exact = .{};
    pooled = .{};
    var tied_single = single;
    tied_single.state.sse = 0.5000007152557373;
    var tied_pair = first_pair;
    tied_pair.state.sse = 0.5000003576278687;
    if (!exact_trial.offerJoint(1, tied_single, 23) or !exact_trial.offerJoint(1, tied_pair, 24))
        return error.ProfileTiedSupportUnassessed;
    tied_pair.state.sse = 0.5;
    if (!pooled_trial.offerJoint(1, tied_pair, 25)) return error.ProfileTiedSupportUnassessed;
    // A chain of ties within the SSE tolerance never adds a component: the pair must explain
    // min_added_energy more than the single.
    if (exact.best(pooled, 0, 0, profile.min_added_energy).?.event != 23) return error.ProfileToleranceChainAdmittedWorseSupport;
    // Without an order-1 model a pair is gated against the empty model, both components added.
    var orphan: profile.Archive = .{};
    var orphan_trial: profile.Competition = .{ .lower = single, .archive = &orphan };
    var weak_pair = first_pair;
    weak_pair.state.sse = 1 - profile.min_added_energy;
    if (!orphan_trial.offerJoint(1, weak_pair, 26)) return error.ProfileTiedSupportUnassessed;
    if (orphan.best(null, 0, 0, profile.min_added_energy) != null) return error.ProfileMissingSingleBypassedGate;
    if (!orphan_trial.offerJoint(1, first_pair, 27) or orphan.best(null, 0, 0, profile.min_added_energy).?.event != 27)
        return error.ProfileMissingSingleRejectedStrongPair;
    std.debug.print("Overlap restarts independently, publishes the best archived payload, and compares against the best lower order\n", .{});
}

fn checkOverlapStageComparison() !void {
    const profile = ze.engine.overlap_profile;
    const Support = @FieldType(profile.Outcome, "support");
    const single: Support = .{ .k = 1, .members = apart(Support), .state = .{ .initial_sse = 2, .sse = 1.0, .amplitude = .{ 1, 0, 0, 0 } } };
    const pair: Support = .{ .k = 2, .members = apart(Support), .state = .{ .initial_sse = 2, .sse = 0.5, .amplitude = .{ 0.8, 0.2, 0, 0 } } };
    const other_single: Support = .{ .k = 1, .members = apart(Support), .state = .{ .initial_sse = 2, .sse = 0.75, .amplitude = .{ 1, 0, 0, 0 } } };
    const event: profile.Event = .{ .cell_index = 0, .branch = 0, .order = 2, .attempt = 0, .phase = 0, .rank = 1, .source_q = .{ 1, 0, 0, 0 }, .baseline_sse = 1 };
    var denied: profile.Archive = .{};
    var battle: profile.Competition = .{ .archive = &denied, .lower = single, .stage_reference_sse = single.state.sse };
    var events = [_]profile.Event{event};
    if (!battle.offerJoint(single.state.sse, pair, 0)) return error.StagePairInvalid;
    battle.offerLower(other_single, 0);
    if (!battle.gateJoint(0.25, &events) or denied.best(null, 0, 0, profile.min_added_energy).?.support.k != 1 or
        events[0].lower_sse != 0.75 or events[0].joint_sse != 0.5 or events[0].flags != profile.flag.stage_checked)
        return error.StageThresholdUsesIncorrectReferenceOrUnits;
    var allowed: profile.Archive = .{};
    var equality: profile.Competition = .{ .archive = &allowed, .lower = single, .stage_reference_sse = single.state.sse };
    events[0] = event;
    if (!equality.offerJoint(single.state.sse, pair, 0)) return error.StagePairInvalid;
    equality.offerLower(other_single, 0);
    if (equality.gateJoint(0.125, &events) or allowed.best(null, 0, 0, profile.min_added_energy).?.support.k != 2 or events[0].flags & profile.flag.stage_passed == 0)
        return error.StageThresholdEqualityNotAccepted;
    std.debug.print("Overlap gate uses normalized original energy and the stronger lower comparator; equality passes\n", .{});
}

fn checkProfileGateAndDistinctMembers() !void {
    const profile = ze.engine.overlap_profile;
    // The gate strength is decoded from the wire and must be finite in [0, 10].
    for ([_]f32{ 0, 1, 10, -1, 11, std.math.nan(f32) }, 0..) |strength, i| {
        const wire: profile.WireOptions = .{ .size = @sizeOf(profile.WireOptions), .flags = 0, .radius_deg = 1, .min_residual_ncc = 0, .noise_gate = strength };
        if ((profile.Options.decode(&wire, 2) != null) != (i < 3)) return error.ProfileNoiseGateRange;
    }
    const Support = @FieldType(profile.Outcome, "support");
    const single: Support = .{ .k = 1, .members = apart(Support), .state = .{ .initial_sse = 1, .sse = 0.5, .amplitude = .{ 1, 0, 0, 0 } } };
    var pair: Support = .{ .k = 2, .members = apart(Support), .state = .{ .initial_sse = 1, .sse = 0.45, .amplitude = .{ 0.8, 0.2, 0, 0 } } };
    var archive: profile.Archive = .{};
    var round: profile.Competition = .{ .lower = single, .archive = &archive };
    if (!round.offerJoint(1, single, 1) or !round.offerJoint(1, pair, 2)) return error.ProfileGateSupportUnassessed;
    // share 0.2: the pair must reach 0.5 * 0.8 = 0.4.
    if (archive.best(null, 1, 0.2 / 64.0, profile.min_added_energy).?.event != 1) return error.ProfileGateAdmittedSmallImprovement;
    if (archive.best(null, 0, 0, profile.min_added_energy).?.event != 2) return error.ProfileGateWithoutShareLostPair;
    pair.state.sse = 0.35;
    if (!round.offerJoint(1, pair, 3) or archive.best(null, 1, 0.2 / 64.0, profile.min_added_energy).?.event != 3) return error.ProfileGateRejectedLargeImprovement;

    try checkChanceCalibratedGate(Support);

    // Two members of one phase at one pose are one crystal: the joint fit is a
    // boundary that neither enters the archive nor steers the search.
    var twin = pair;
    twin.members[1] = twin.members[0];
    twin.state.sse = 0.1;
    var fresh: profile.Archive = .{};
    var guarded: profile.Competition = .{ .lower = single, .archive = &fresh };
    if (guarded.offerJoint(1, twin, 4) or guarded.selection() != null) return error.ProfileRepeatedCrystalSteeredSearch;
    if (fresh.best(null, 0, 0, profile.min_added_energy) != null) return error.ProfileRepeatedCrystalArchived;
    std.debug.print("Overlap gate needs a noise-sized share per component; a repeated crystal never enters a model\n", .{});
}

/// The chance-calibrated gate: share = min(1, gate * 64 * max(1/N, chanceUpper(v_hat))) per added
/// component, limit = min(lower * (1 - share)^added, lower - added * gate * 5e-4 * initial).
fn checkChanceCalibratedGate(comptime Support: type) !void {
    const profile = ze.engine.overlap_profile;
    const pixels: f32 = 3600;
    const floor = 1 / pixels;
    // chance = 0 reproduces the former min(1, gate * 64 / N) bit for bit.
    for ([_]f32{ 0, 0.5, 1, 2, 10 }) |gate| {
        if (profile.addedShare(gate, floor, 0) != @min(1, gate * (64 / pixels))) return error.ProfileChanceFloorChangedShare;
        if (profile.addedShare(gate, floor, floor / 2) != profile.addedShare(gate, floor, 0)) return error.ProfileChanceBelowFloorLowered;
    }
    if (profile.addedShare(1, floor, 4 * floor) != 4 * profile.addedShare(1, floor, 0)) return error.ProfileChanceNotProportional;
    if (profile.addedShare(1, floor, 1) != 1 or profile.addedShare(0, floor, 1) != 0) return error.ProfileChanceShareBounds;

    // The gate passes the two-SD upper bound of the measured estimate: R = 64 gives 1 + 2 sqrt(1/32).
    if (@abs(profile.chance_bound - (1 + 2 * @sqrt(2.0 / @as(f32, profile.chance_draws)))) > 1e-6 or
        @abs(profile.chance_bound - 1.3535534) > 1e-5 or profile.chanceUpper(0) != 0) return error.ProfileChanceBound;

    const lower: f32 = 0.5;
    const single: Support = .{ .k = 1, .members = apart(Support), .state = .{ .initial_sse = 1, .sse = lower, .amplitude = .{ 1, 0, 0, 0 } } };
    // A pair just above / just below lower * (1 - share), found in a round with estimate v_hat.
    const big = 4 * floor;
    for ([_]f32{ 0, big }) |v_hat| {
        const share = profile.addedShare(1, floor, profile.chanceUpper(v_hat));
        for ([_]f32{ 1.0001, 0.9999 }, [_]u32{ 1, 2 }) |scale, expected| {
            const pair: Support = .{ .k = 2, .members = apart(Support), .chance = v_hat, .state = .{ .initial_sse = 1, .sse = lower * (1 - share) * scale, .amplitude = .{ 0.8, 0.2, 0, 0 } } };
            var archive: profile.Archive = .{};
            var round: profile.Competition = .{ .lower = single, .archive = &archive };
            if (!round.offerJoint(1, single, 1) or !round.offerJoint(1, pair, 2)) return error.ProfileChanceSupportUnassessed;
            if (archive.best(null, 1, floor, 0).?.support.k != expected) return error.ProfileChanceShareMisplaced;
        }
    }
    // A pair that passes the floor share (v_hat = 0) and even 4/N unbounded, but not the
    // bounded share of a v_hat = 4/N round (4 * 1.35 = 5.4 floors).
    {
        const sse = lower * (1 - 5 * 64 * floor);
        for ([_]f32{ 0, big }, [_]u32{ 2, 1 }) |v_hat, expected| {
            const pair: Support = .{ .k = 2, .members = apart(Support), .chance = v_hat, .state = .{ .initial_sse = 1, .sse = sse, .amplitude = .{ 0.8, 0.2, 0, 0 } } };
            var archive: profile.Archive = .{};
            var round: profile.Competition = .{ .lower = single, .archive = &archive };
            if (!round.offerJoint(1, single, 1) or !round.offerJoint(1, pair, 2)) return error.ProfileChanceSupportUnassessed;
            if (archive.best(null, 1, floor, 0).?.support.k != expected) return error.ProfileChanceShareNotPerCandidate;
        }
    }
    // Two added components (order 3 over order 1) need (1 - share)^2 of the lower SSE.
    const share = profile.addedShare(1, floor, profile.chanceUpper(big));
    const bound = lower * (1 - share) * (1 - share);
    for ([_]f32{ 1.0001, 0.9999 }, [_]u32{ 1, 3 }) |scale, expected| {
        const triple: Support = .{ .k = 3, .members = apart(Support), .chance = big, .state = .{ .initial_sse = 1, .sse = bound * scale, .amplitude = .{ 0.6, 0.3, 0.1, 0 } } };
        var archive: profile.Archive = .{};
        var round: profile.Competition = .{ .lower = single, .archive = &archive };
        if (!round.offerJoint(1, single, 1) or !round.offerJoint(1, triple, 2)) return error.ProfileChanceSupportUnassessed;
        if (archive.best(null, 1, floor, 0).?.support.k != expected) return error.ProfileChanceAddedExponent;
        // The ungated selection always takes the better triple.
        if (archive.best(null, 0, floor, 0).?.support.k != 3) return error.ProfileChanceUngatedChanged;
    }
    // The energy term stays: lower - added * gate * 5e-4 * initial, even at a tiny share.
    {
        const pair: Support = .{ .k = 2, .members = apart(Support), .state = .{ .initial_sse = 1, .sse = lower - 0.9 * profile.min_added_energy, .amplitude = .{ 0.8, 0.2, 0, 0 } } };
        var archive: profile.Archive = .{};
        var round: profile.Competition = .{ .lower = single, .archive = &archive };
        if (!round.offerJoint(1, single, 1) or !round.offerJoint(1, pair, 2)) return error.ProfileChanceSupportUnassessed;
        if (archive.best(null, 1, 1e-9, profile.min_added_energy).?.support.k != 1) return error.ProfileChanceEnergyTermLost;
    }
    // A fixed, unit, deterministic draw table.
    for (profile.chance_orientations) |q| {
        const norm = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
        if (@abs(norm - 1) > 1e-5 or q[0] < 0) return error.ProfileChanceDrawsNotUnit;
    }
    var mean_w2: f64 = 0;
    for (profile.chance_orientations) |q| mean_w2 += q[0] * q[0];
    mean_w2 /= profile.chance_draws;
    // Uniform rotations: w^2 ~ Beta(1/2, 3/2), mean 1/4, sd 1/4 (0.03 for the mean of 64).
    if (@abs(mean_w2 - 0.25) > 0.06) return error.ProfileChanceDrawsNotUniform;
    std.debug.print("Overlap chance gate: floor reproduces 64/N, share follows the 2-SD bound of v_hat per candidate, added=2 squares (1-share)\n", .{});
}

/// Members of different phases: an archived support never repeats a crystal.
fn apart(comptime S: type) @FieldType(S, "members") {
    var members: @FieldType(S, "members") = @splat(.{});
    for (&members, 0..) |*member, j| member.source.phase = @intCast(j);
    return members;
}
