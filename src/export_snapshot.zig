//! Shared export payload. HDF5 containers are written by established HDF5 runtimes.
const std = @import("std");
const engine = @import("engine.zig");
const rot = @import("rot.zig");
const oxford = @import("oxford.zig");

fn value(w: *std.Io.Writer, v: anytype) !void {
    try std.json.Stringify.value(v, .{}, w);
}

fn finite(w: *std.Io.Writer, v: f64) !void {
    if (std.math.isFinite(v)) try value(w, v) else try w.writeAll("null");
}

fn numbers(w: *std.Io.Writer, data: anytype) !void {
    try w.writeByte('[');
    for (data, 0..) |n, i| {
        if (i != 0) try w.writeByte(',');
        if (@typeInfo(@TypeOf(n)) == .float and !std.math.isFinite(n)) {
            try w.writeAll("null");
        } else try value(w, n);
    }
    try w.writeByte(']');
}

/// The per-cell arrays travel as binary: the JSON names each one as {"binary": type, "offset",
/// "count"}, an offset into the binary part that follows the JSON (see `snapshotImpl`). A
/// scan of a million cells would otherwise make a JSON text longer than a browser's longest
/// string.
const Sections = struct {
    bytes: std.Io.Writer.Allocating,

    fn add(self: *Sections, w: *std.Io.Writer, comptime T: type, data: []const T) !void {
        const b = &self.bytes.writer;
        while (b.end % 8 != 0) try b.writeByte(0);
        try w.print("{{\"binary\":\"{s}\",\"offset\":{d},\"count\":{d}}}", .{ @typeName(T), b.end, data.len });
        try b.writeAll(std.mem.sliceAsBytes(data));
    }
};

/// `data` with the cells outside the indexed region set to `outside`.
fn inRegion(gpa: std.mem.Allocator, data: anytype, region: engine.IndexRegion, n: usize, outside: @TypeOf(data[0])) ![]@TypeOf(data[0]) {
    const out = try gpa.dupe(@TypeOf(data[0]), data);
    for (out, 0..) |*v, i| if (!region.contains(i % n)) {
        v.* = outside;
    };
    return out;
}

fn quat(q: anytype, transform: ?rot.Quat, crystal: rot.Quat) rot.Quat {
    const raw: rot.Quat = .{ q[0], q[1], q[2], q[3] };
    return if (transform) |t| rot.qstd(rot.qmul(rot.qconj(crystal), rot.qmul(raw, rot.qconj(t)))) else raw;
}

pub fn snapshot(e: *engine.Engine, transform: ?rot.Quat) ![]u8 {
    return snapshotImpl(e, transform, false);
}

pub fn snapshotOxford(e: *engine.Engine, transform: ?rot.Quat) ![]u8 {
    return snapshotImpl(e, transform, true);
}

fn snapshotImpl(e: *engine.Engine, requested: ?rot.Quat, is_oxford: bool) ![]u8 {
    const info = try e.info();
    if (!e.res.last_run_consistent) return error.MixedIndexingContextsReindexScan;
    const context = e.res.context orelse return error.NoIndexedResults;
    if (context.phase_generation != e.phase_generation) return error.PhasesChangedReindexScan;
    const geometry = context.geometry;
    const region = engine.IndexRegion.init(info.cols, info.rows, context.settings);
    if (e.phases.items.len == 0) return error.NoPhases;
    for (e.phases.items) |p| if (p.master.lattice == null) return error.MissingPhaseLattice;
    var transform = requested;
    const crystal = try e.gpa.alloc(rot.Quat, e.phases.items.len);
    defer e.gpa.free(crystal);
    @memset(crystal, rot.quat_identity);
    if (is_oxford) {
        if (transform == null or context.calibration.metadata != null) {
            try context.calibration.requireSupported();
            if (geometry.plane_kind == 0 and geometry.px_um != 0) return error.OxfordScanTranslationNotValidated;
        }
        for (geometry.pc) |x| if (!std.math.isFinite(x)) return error.InvalidOxfordGeometry;
        for (geometry.rot) |x| if (!std.math.isFinite(x)) return error.InvalidOxfordGeometry;
        if (!std.math.isFinite(geometry.sample_tilt_deg) or !std.math.isFinite(geometry.detector_tilt_deg)) return error.InvalidOxfordGeometry;
        if (transform == null) {
            transform = oxford.sampleBasis();
        }
        for (e.phases.items, crystal) |p, *c| c.* = try oxford.crystalBasis(p.master.crystal_frame, p.master.lattice.?);
    }
    if (transform) |q| {
        var norm: f64 = 0;
        for (q) |x| {
            if (!std.math.isFinite(x)) return error.InvalidExportFrame;
            norm += x * x;
        }
        if (@abs(norm - 1) > 1e-6) return error.InvalidExportFrame;
        if (is_oxford and requested != null and context.calibration.metadata != null) {
            const fixed = oxford.sampleBasis();
            var dot: f64 = 0;
            for (q, fixed) |a, b| dot += a * b;
            if (@abs(dot) / @sqrt(norm) < 1 - 1e-10) return error.OxfordFrameOverrideConflictsWithAcquisition;
        }
    }
    var out: std.Io.Writer.Allocating = .init(e.gpa);
    defer out.deinit();
    var sections: Sections = .{ .bytes = .init(e.gpa) };
    defer sections.bytes.deinit();
    const w = &out.writer;
    try w.writeAll("{\"schema_version\":1,\"version\":");
    try value(w, engine.version);
    try w.writeAll(",\"scan\":");
    try value(w, .{ .rows = info.rows, .cols = info.cols, .pat_h = info.pat_h, .pat_w = info.pat_w, .format = switch (e.source) {
        .file => |s| s.formatName(),
        else => "memory",
    } });
    try w.writeAll(",\"geometry\":");
    try value(w, geometry);
    try w.writeAll(",\"calibration\":{\"kind\":");
    try value(w, if (context.calibration.metadata != null) "oxford" else "legacy");
    try w.writeAll(",\"status\":");
    try value(w, @tagName(context.calibration.status()));
    if (context.calibration.metadata) |m| {
        try w.writeAll(",\"source_detector_euler_radians\":");
        try numbers(w, m.detector_euler);
        try w.writeAll(",\"source_specimen_euler_radians\":");
        try numbers(w, m.specimen_euler);
        try w.writeAll(",\"source_tilt_radians\":");
        try finite(w, m.original_tilt);
        try w.writeAll(",\"tilt_axis_radians\":");
        try finite(w, m.tilt_axis);
        try w.writeAll(",\"scanning_rotation_radians\":");
        try finite(w, m.scanning_rotation);
        if (context.calibration.status() == .supported) {
            try w.writeAll(",\"detector_attitude_convention\":");
            try value(w, oxford.detector_attitude_convention);
            try w.writeAll(",\"detector_attitude_convention_version\":");
            try value(w, context.calibration.detectorAttitudeVersion());
            try w.writeAll(",\"effective_detector_euler_radians\":");
            try numbers(w, try context.calibration.effectiveDetectorEuler(&geometry));
            try w.writeAll(",\"effective_tilt_radians\":");
            try value(w, std.math.degreesToRadians(geometry.sample_tilt_deg));
        }
    }
    try w.writeByte('}');
    if (is_oxford) {
        try w.writeAll(",\"oxford_frame\":{\"convention_version\":2,\"detector_pose_convention\":");
        try value(w, if (context.calibration.status() == .supported) "oxford-cs3-to-microscope-v2" else "manual-generic");
        try w.writeAll(",\"engine_to_cs1\":");
        try numbers(w, transform.?);
        try w.writeAll(",\"provenance\":");
        try value(w, if (requested == null) "Inherited Oxford acquisition: fixed engine-to-CS1 basis, full detector calibration, phase-specific master crystal conversion" else "Explicit engine-to-CS1 override; phase-specific master crystal conversion");
        try w.writeAll(",\"automatic\":");
        try value(w, requested == null);
        try w.writeAll(",\"phase_generation\":");
        try value(w, context.phase_generation);
        const preserve_source_pc = geometry.plane_kind != 0;
        try w.writeAll(",\"preserve_source_pattern_centres\":");
        try value(w, preserve_source_pc);
        try w.writeAll(",\"warnings\":[");
        if (preserve_source_pc) try value(w, "Orientations were indexed with a fitted source plane. Standard Oxford pattern-centre fields retain acquisition values. Fitted values are stored in /zebsdsolve/PatternCentres.");
        try w.writeAll("],\"phase_crystal_to_master\":[");
        for (crystal, 0..) |c, i| {
            if (i != 0) try w.writeByte(',');
            try numbers(w, c);
        }
        try w.writeAll("],\"master_crystal_convention\":\"X||a,Z||c*\",\"output_crystal_convention\":\"X||a*,Z||c\"}");
    }
    const n = e.res.phase.len;
    const signs = context.scan_signs;
    const pcs = try e.gpa.alloc(f64, 3 * n);
    defer e.gpa.free(pcs);
    for (0..n) |i| {
        const t = geometry.positionForRotation(context.calibration.rotation(&geometry), @floatFromInt(i / info.cols), @floatFromInt(i % info.cols), 0.5 * @as(f64, @floatFromInt(info.rows - 1)), 0.5 * @as(f64, @floatFromInt(info.cols - 1)), signs[0], signs[1], 1, @floatFromInt(info.pat_h), @floatFromInt(info.pat_w));
        pcs[3 * i ..][0..3].* = engine.Geometry.pcOf(context.calibration.rotation(&geometry), t, @floatFromInt(info.pat_h), @floatFromInt(info.pat_w));
    }
    try w.writeAll(",\"pattern_centres\":");
    try sections.add(w, f64, pcs);
    try w.writeAll(",\"settings\":");
    const settings = try context.settings.toJson(e.gpa);
    defer e.gpa.free(settings);
    try w.writeAll(settings);
    try w.writeAll(",\"phases\":[");
    for (e.phases.items, 0..) |p, i| {
        if (i != 0) try w.writeByte(',');
        const laue = p.master.exportLaue();
        try value(w, .{ .name = p.master.name, .space_group = p.master.space_group, .laue = @intFromEnum(laue), .laue_symbol = laue.name(), .lattice = p.master.lattice.?, .master_source = p.master.source, .master_source_format_version = p.master.source_format_version, .master_crystal_convention = p.master.crystal_frame.label() });
    }
    try w.writeAll("],\"results\":{");
    // orientations (and candidates) in the export frame; cells with none hold zeros
    {
        const qs = try e.gpa.alloc(f64, 4 * n);
        defer e.gpa.free(qs);
        const eulers = try e.gpa.alloc(f64, 3 * n);
        defer e.gpa.free(eulers);
        for (0..n) |i| {
            const indexed = region.contains(i) and e.res.phase[i] >= 0;
            const q = if (indexed) quat(e.res.quat[4 * i ..][0..4], transform, crystal[@intCast(e.res.phase[i])]) else rot.quat_identity;
            qs[4 * i ..][0..4].* = if (indexed) q else @splat(0);
            eulers[3 * i ..][0..3].* = if (indexed) rot.toBunge(q) else @splat(0);
        }
        try w.writeAll("\"quaternions\":");
        try sections.add(w, f64, qs);
        try w.writeAll(",\"euler\":");
        try sections.add(w, f64, eulers);
    }
    inline for (.{ "phase", "ncc", "nmi", "z", "sweep" }) |field| {
        const data = try inRegion(e.gpa, @field(e.res, field), region, n, if (comptime std.mem.eql(u8, field, "phase") or std.mem.eql(u8, field, "sweep")) -1 else 0);
        defer e.gpa.free(data);
        try w.print(",\"{s}\":", .{field});
        try sections.add(w, @TypeOf(data[0]), data);
    }
    try w.print("}},\"candidates\":{{\"phase_count\":{d}", .{e.res.candidate_phases});
    {
        const m = e.res.candidate_sweep.len;
        const qs = try e.gpa.alloc(f64, 4 * m);
        defer e.gpa.free(qs);
        const eulers = try e.gpa.alloc(f64, 3 * m);
        defer e.gpa.free(eulers);
        const scores = try e.gpa.alloc(f32, 3 * m);
        defer e.gpa.free(scores);
        for (e.res.candidate_sweep, 0..) |sw, i| {
            const kept = sw >= 0 and region.contains(i % n);
            const c = e.res.candidates[i];
            const q = if (kept) quat(c.q, transform, crystal[i / n]) else rot.quat_identity;
            qs[4 * i ..][0..4].* = if (kept) q else @splat(0);
            eulers[3 * i ..][0..3].* = if (kept) rot.toBunge(q) else @splat(0);
            for ([3]f32{ c.ncc, c.nmi, c.z }, 0..) |x, k| scores[k * m + i] = if (kept and std.math.isFinite(x)) x else 0;
        }
        try w.writeAll(",\"quaternions\":");
        try sections.add(w, f64, qs);
        try w.writeAll(",\"euler\":");
        try sections.add(w, f64, eulers);
        inline for (.{ "ncc", "nmi", "z" }, 0..) |field, k| {
            try w.print(",\"{s}\":", .{field});
            try sections.add(w, f32, scores[k * m ..][0..m]);
        }
        const sweep = try inRegion(e.gpa, e.res.candidate_sweep, region, n, -1);
        defer e.gpa.free(sweep);
        try w.writeAll(",\"sweep\":");
        try sections.add(w, i32, sweep);
    }
    try w.writeAll("}}");
    // u64 length of the JSON, the JSON, zeros to a multiple of 8 bytes, the binary part
    const json = out.written();
    const head = std.mem.alignForward(usize, 8 + json.len, 8);
    const bytes = try e.gpa.alloc(u8, head + sections.bytes.written().len);
    std.mem.writeInt(u64, bytes[0..8], json.len, .little);
    @memcpy(bytes[8..][0..json.len], json);
    @memset(bytes[8 + json.len .. head], 0);
    @memcpy(bytes[head..], sections.bytes.written());
    return bytes;
}
