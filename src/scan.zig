//! An EBSD scan on disk: one interface over every pattern file format, read in ranges of
//! patterns so a scan far larger than memory is streamed.
//!
//! Formats, recognized by content first and file name second:
//!   h5ebsd as written by kikuchipy, Bruker (Esprit), EDAX (OIM) and Oxford (.h5oina);
//!   EMsoft's simulated pattern files (EMEBSD); EDAX .up1 / .up2; Oxford .ebsp (uncompressed);
//!   NORDIF Pattern.dat (with Setting.txt).
//! A scan may be opened from several files (the pattern file first, then side files such as
//! Setting.txt). What a file does not say (map shape of a raw stream, pattern centre) stays
//! unset here and is the caller's to supply: `Hints` for the shape, the engine's geometry for
//! the rest.
//!
//! Patterns are numbered row-major over the map (row · cols + col) and returned as stored:
//! `bytes_per_px` bytes per pixel, top row first; signed 16-bit pixels (an Oxford
//! acquisition's unprocessed patterns) widened to f32, exactly.
const std = @import("std");
const file_mod = @import("io/file.zig");
const File = file_mod.File;
const hdf5 = @import("io/hdf5.zig");
const rot = @import("rot.zig");

const Allocator = std.mem.Allocator;

/// What the HDF5 reader could not handle when the last open failed with UnsupportedHdf5.
pub var last_why: []const u8 = "";

pub const Format = enum {
    h5_kikuchipy,
    h5_bruker,
    h5_edax,
    h5_oxford,
    edax_up,
    oxford_ebsp,
    nordif,
    h5_emsoft,

    /// Oxford h5oina uses the complete rectangular detector. Other formats retain the
    /// circular default, including EDAX's h5ebsd and up1/up2 detector patterns.
    pub fn defaultMask(self: Format) bool {
        return self != .h5_oxford;
    }
};

pub const Pixel = enum(u32) { u8 = 0, u16 = 1, f32 = 2 };

pub const OverviewKind = enum(u32) { none = 0, band_contrast = 1, image_quality = 2, radon_quality = 3, pattern_quality = 4 };

pub const OxfordPatternChoice = enum { auto, ask, processed, unprocessed };

pub const OxfordPatternSource = enum {
    processed,
    unprocessed,

    pub fn datasetName(self: OxfordPatternSource) []const u8 {
        return switch (self) {
            .processed => "Processed Patterns",
            .unprocessed => "Unprocessed Patterns",
        };
    }

    fn backgroundName(self: OxfordPatternSource) []const u8 {
        return switch (self) {
            .processed => "Processed Static Background",
            .unprocessed => "Unprocessed Static Background",
        };
    }
};

/// What the caller knows that the file may not say (0: not given).
pub const Hints = struct {
    rows: u32 = 0,
    cols: u32 = 0,
    pat_h: u32 = 0,
    pat_w: u32 = 0,
    /// which scan of a multi-scan HDF5 file (empty: the first)
    scan_name: []const u8 = "",
    oxford_patterns: OxfordPatternChoice = .auto,
    /// where a file stores the detector's own patterns beside processed ones (an Oxford
    /// acquisition's Unprocessed and Processed Patterns), read the detector's own
    unprocessed: bool = false,
};

/// The kinds of patterns a file stores side by side (Info.pattern_kinds): processed, as the
/// acquisition prepared them, and unprocessed, the detector's own. 0: the file names one kind,
/// or none.
pub const KIND_PROCESSED: u32 = 1;
pub const KIND_UNPROCESSED: u32 = 2;

/// Metadata as the file gives it; NaN where it gives none.
pub const Info = struct {
    rows: u32 = 0,
    cols: u32 = 0,
    pat_h: u32 = 0,
    pat_w: u32 = 0,
    pixel: Pixel = .u8,
    step_x_um: f64 = std.math.nan(f64),
    step_y_um: f64 = std.math.nan(f64),
    sample_tilt_deg: f64 = std.math.nan(f64),
    detector_tilt_deg: f64 = std.math.nan(f64),
    /// size of one stored pattern pixel on the detector
    px_um: f64 = std.math.nan(f64),
    voltage_kv: f64 = std.math.nan(f64),
    /// the file's pattern centre in the Bruker convention (x from the left, y from the top, in
    /// fractions of the pattern's width and height; z in fractions of its height): the mean of
    /// its values where it stores one per map cell
    pc: [3]f64 = @splat(std.math.nan(f64)),
    /// Scalar adapter provenance or why optional ANG PC metadata was not applied.
    pc_note: []const u8 = "",
    /// the detector's rotation from its nominal attitude where the file stores its orientation,
    /// as geometry.rot has it (rotation vector, radians, about the detector's row and column
    /// directions and its normal)
    detector_rot: [3]f64 = @splat(std.math.nan(f64)),
    /// the kinds of patterns the file stores side by side (KIND_*), and whether the ones read
    /// are the unprocessed
    pattern_kinds: u32 = 0,
    unprocessed: bool = false,
    /// −1 where the file's scan was turned half round from the one the settings' scan signs
    /// describe, so that the beam went the other way along both directions; what says so
    /// (`turn_note`)
    scan_turn: i32 = 1,
    turn_note: []const u8 = "",
    /// the scan's rotation as the file stores it (Oxford's Scanning Rotation Angle, radians),
    /// and the specimen's orientation it states (Oxford's Specimen Orientation Euler, Bunge,
    /// radians), neither applied; NaN: not stored
    scan_rotation_rad: f64 = std.math.nan(f64),
    specimen_euler: [3]f64 = @splat(std.math.nan(f64)),
    /// the sample's tilt axis away from the scan's x, where the file says so (Oxford's Tilt
    /// Axis), which the geometry does not take (it tilts the sample about x); NaN: not said
    tilt_axis_deg: f64 = std.math.nan(f64),
    /// how the pattern centres the file stores per cell change from one column to the next
    /// and from one row to the next (in this engine's convention, as `pc`), where it stores
    /// them; NaN where it does not
    pc_per_col: [3]f64 = @splat(std.math.nan(f64)),
    pc_per_row: [3]f64 = @splat(std.math.nan(f64)),
};

/// Oxford's nominal detector orientation, (0, 90°, 0): Bunge angles of the detector's axes (x
/// along the pattern's columns, y up it, z its normal toward the sample, the axes its pattern
/// centre is measured in) in the sample's.
const oxford_nominal: rot.Vec3 = .{ 0, std.math.pi / 2.0, 0 };

/// The rotation (active, row-major) Bunge angles (φ1, Φ, φ2) describe: Rz(φ1) Rx(Φ) Rz(φ2).
fn bungeMatrix(e: rot.Vec3) rot.Mat3 {
    const c1 = @cos(e[0]);
    const s1 = @sin(e[0]);
    const c = @cos(e[1]);
    const s = @sin(e[1]);
    const c2 = @cos(e[2]);
    const s2 = @sin(e[2]);
    return .{
        c1 * c2 - s1 * c * s2, -c1 * s2 - s1 * c * c2, s1 * s,
        s1 * c2 + c1 * c * s2, -s1 * s2 + c1 * c * c2, -c1 * s,
        s * s2,                s * c2,                 c,
    };
}

/// Oxford's `Detector Orientation Euler` as geometry.rot: the detector's rotation away from the
/// nominal (0, 90°, 0), in its own axes. Oxford's detector axes are those its pattern centre is
/// measured in (x along the columns, y up the pattern); the engine's are the row direction, the
/// column direction and the normal, so (x, y, z) Oxford is (column, −row, normal) here. Null
/// when the angles lie more than 15° from the nominal: then they do not say what this reading
/// takes them to. (Checked on an AZtec acquisition: its orientations and the engine's then
/// agree to 0.12°; with the detector at the nominal attitude, 3.4°.)
pub fn oxfordDetectorRot(e: rot.Vec3) ?rot.Vec3 {
    for (e) |v| if (!std.math.isFinite(v)) return null;
    const b = rot.matMul(rot.transpose(bungeMatrix(oxford_nominal)), bungeMatrix(e));
    const v = rot.so3Log(rot.fromMat(b));
    if (rot.norm(v) > std.math.degreesToRadians(15.0)) return null;
    return .{ -v[1], v[0], v[2] };
}

/// The inverse of `oxfordDetectorRot`: geometry.rot as Oxford's Bunge angles (φ1 and φ2 in
/// [0, 2π)).
pub fn oxfordDetectorEuler(r: rot.Vec3) rot.Vec3 {
    const v: rot.Vec3 = .{ r[1], -r[0], r[2] };
    const m = rot.matMul(bungeMatrix(oxford_nominal), rot.toMat(rot.so3Exp(v)));
    const tau = 2 * std.math.pi;
    const phi = std.math.acos(std.math.clamp(m[8], -1, 1));
    var p1 = std.math.atan2(m[2], -m[5]);
    var p2 = std.math.atan2(m[6], m[7]);
    if (p1 < 0) p1 += tau;
    if (p2 < 0) p2 += tau;
    return .{ p1, phi, p2 };
}

/// Orientations a file stores, as `Scan.storedOrientations` gives them (owned).
pub const Stored = struct {
    euler: []f64,
    phase: []i32,

    pub fn deinit(self: *Stored, gpa: Allocator) void {
        gpa.free(self.euler);
        gpa.free(self.phase);
        self.* = undefined;
    }
};

pub const Scan = struct {
    gpa: Allocator,
    files: []File,
    format: Format,
    info: Info,
    /// byte offset of pattern 0 (raw streams)
    data_offset: u64 = 0,
    big_endian: bool = false,
    oxford_patterns: ?OxfordPatternSource = null,
    /// signed 16-bit pixels, stored so and returned as f32
    widen: bool = false,
    h5: ?hdf5.Hdf5 = null,
    ds: hdf5.Dataset = .{},
    /// Oxford .ebsp: file offset of each pattern's pixels (0: not stored)
    offsets: []u64 = &.{},
    /// static background (pat_h · pat_w), when the file stores one
    background: []f32 = &.{},
    /// Optional scalar map in the same acquisition Data group as the patterns.
    /// Discovery reads metadata only; values are fetched on request.
    overview_addr: ?u64 = null,
    /// The pattern of the file each map cell holds, where the file keeps its patterns (and its
    /// other values per pattern) in another order than the map's; empty where it does not.
    file_index: []u32 = &.{},
    overview_kind: OverviewKind = .none,
    /// ANG IQ in verified UP pixel order; no pattern pixels are read to display it.
    overview_values: []f32 = &.{},
    /// HDF5 formats: the scan's Data and Header groups
    h5_data: ?u64 = null,
    h5_header: ?u64 = null,
    /// a companion's stored orientations (Bunge, radians, 3 per cell) and phase labels
    /// (−1: not indexed), owned; HDF5 formats read theirs on demand (storedOrientations)
    stored_euler: []f64 = &.{},
    stored_phase: []i32 = &.{},
    why: []const u8 = "",

    pub fn count(self: *const Scan) u64 {
        return @as(u64, self.info.rows) * self.info.cols;
    }

    pub fn bytesPerPx(self: *const Scan) u32 {
        return switch (self.info.pixel) {
            .u8 => 1,
            .u16 => 2,
            .f32 => 4,
        };
    }

    pub fn patternBytes(self: *const Scan) u64 {
        return @as(u64, self.info.pat_h) * self.info.pat_w * self.bytesPerPx();
    }

    fn storedPatternBytes(self: *const Scan) u64 {
        const bpp = if (self.h5 != null) self.ds.dtype.size else self.bytesPerPx();
        return @as(u64, self.info.pat_h) * self.info.pat_w * bpp;
    }

    pub fn readStoredOverview(self: *Scan, out: []f32) !void {
        const n: usize = @intCast(self.count());
        if (out.len != n) return error.BadLength;
        if (self.overview_values.len != 0) {
            @memcpy(out, self.overview_values);
            return;
        }
        const address = self.overview_addr orelse return error.NoStoredOverview;
        const values = try self.gpa.alloc(f64, n);
        defer self.gpa.free(values);
        if ((try self.h5.?.numbers(address, values)) != n) return error.InvalidStoredOverview;
        try self.toRaster(values);
        for (values, out) |x, *v| v.* = if (std.math.isFinite(x) and @abs(x) <= std.math.floatMax(f32)) @floatCast(x) else std.math.nan(f32);
    }

    /// The orientations the file stores from its maker's own indexing, as it stores them: Bunge
    /// angles (radians; a format that writes degrees is converted) and a phase label per cell
    /// (any number; −1: not indexed). Which frames they are in is not read here
    /// (convention.identify finds it from the data). Null where the file stores none.
    pub fn storedOrientations(self: *Scan, gpa: Allocator) !?Stored {
        const n: usize = @intCast(self.count());
        if (self.stored_euler.len != 0) {
            if (self.stored_euler.len != 3 * n or self.stored_phase.len != n) return null;
            const euler = try gpa.dupe(f64, self.stored_euler);
            errdefer gpa.free(euler);
            return .{ .euler = euler, .phase = try gpa.dupe(i32, self.stored_phase) };
        }
        const data = self.h5_data orelse return null;
        const h = &self.h5.?;
        // where each format keeps them, in what unit, and whether its phase 0 means not indexed
        const Where = struct { one: []const u8 = "", three: [3][2][]const u8 = .{ .{ "", "" }, .{ "", "" }, .{ "", "" } }, degrees: bool = false, zero_unindexed: bool };
        const where: Where = switch (self.format) {
            .h5_oxford => .{ .one = "Euler", .zero_unindexed = true },
            .h5_bruker => .{ .three = .{ .{ "phi1", "" }, .{ "PHI", "" }, .{ "phi2", "" } }, .degrees = true, .zero_unindexed = true },
            .h5_edax => .{ .three = .{ .{ "phi1", "Phi1" }, .{ "Phi", "PHI" }, .{ "phi2", "Phi2" } }, .zero_unindexed = false },
            else => return null,
        };
        const euler = try gpa.alloc(f64, 3 * n);
        errdefer gpa.free(euler);
        if (where.one.len != 0) {
            const a = (try h.child(data, where.one)) orelse {
                gpa.free(euler);
                return null;
            };
            if ((h.numbers(a, euler) catch 0) != 3 * n) {
                gpa.free(euler);
                return null;
            }
        } else {
            const column = try gpa.alloc(f64, n);
            defer gpa.free(column);
            for (where.three, 0..) |names, k| {
                var got = false;
                for (names) |nm| {
                    if (nm.len == 0 or got) continue;
                    const a = (try h.child(data, nm)) orelse continue;
                    if ((h.numbers(a, column) catch 0) != n) continue;
                    try self.toRaster(column);
                    for (column, 0..) |v, i| euler[3 * i + k] = v;
                    got = true;
                }
                if (!got) {
                    gpa.free(euler);
                    return null;
                }
            }
        }
        if (where.degrees) for (euler) |*v| {
            v.* = std.math.degreesToRadians(v.*);
        };
        const phase = try gpa.alloc(i32, n);
        errdefer gpa.free(phase);
        @memset(phase, 0);
        if (try h.child(data, "Phase")) |a| {
            const vals = try gpa.alloc(f64, n);
            defer gpa.free(vals);
            if ((h.numbers(a, vals) catch 0) == n) {
                try self.toRaster(vals);
                for (vals, phase) |v, *p| {
                    p.* = if (std.math.isFinite(v) and @abs(v) < 1 << 30) @intFromFloat(v) else -1;
                }
            }
        }
        for (phase, 0..) |*p, i| {
            if (where.zero_unindexed and p.* == 0) p.* = -1;
            // (angles past 2π: the not-indexed marker some makers write, 4π)
            for (euler[3 * i ..][0..3]) |v| {
                if (!std.math.isFinite(v) or @abs(v) > 2 * std.math.pi + 0.01) p.* = -1;
            }
        }
        return .{ .euler = euler, .phase = phase };
    }

    fn discoverOverview(self: *Scan, data: u64) void {
        const Candidate = struct { name: []const u8, kind: OverviewKind };
        // Ordered preference is deterministic, with no fallback to pattern IO.
        const candidates = [_]Candidate{
            .{ .name = "Band Contrast", .kind = .band_contrast },
            .{ .name = "band_contrast", .kind = .band_contrast },
            .{ .name = "BandContrast", .kind = .band_contrast },
            .{ .name = "Image Quality", .kind = .image_quality },
            .{ .name = "IQ", .kind = .image_quality },
            .{ .name = "image_quality", .kind = .image_quality },
            .{ .name = "iq", .kind = .image_quality },
            .{ .name = "ImageQuality", .kind = .image_quality },
            .{ .name = "RadonQuality", .kind = .radon_quality },
            .{ .name = "Radon Quality", .kind = .radon_quality },
            .{ .name = "Pattern Quality", .kind = .pattern_quality },
            .{ .name = "PatternQuality", .kind = .pattern_quality },
        };
        const h = &self.h5.?;
        const original_why = h.why;
        defer h.why = original_why;
        for (candidates) |candidate| {
            const address = (h.child(data, candidate.name) catch null) orelse continue;
            var ds = h.dataset(address) catch continue;
            defer ds.deinit(self.gpa);
            const n = self.count();
            const vector = (ds.rank == 1 and ds.dims[0] == n) or
                (ds.rank == 2 and ((ds.dims[0] == n and ds.dims[1] == 1) or (ds.dims[0] == 1 and ds.dims[1] == n)));
            const raster = ds.rank == 2 and ds.dims[0] == self.info.rows and ds.dims[1] == self.info.cols;
            if (!vector and !raster) continue;
            const numeric = switch (ds.dtype.class) {
                .uint, .int => ds.dtype.size == 1 or ds.dtype.size == 2 or ds.dtype.size == 4 or ds.dtype.size == 8,
                .float => ds.dtype.size == 4 or ds.dtype.size == 8,
                else => false,
            };
            if (!numeric) continue;
            self.overview_addr = address;
            self.overview_kind = candidate.kind;
            return;
        }
    }

    pub fn formatName(self: *const Scan) []const u8 {
        return switch (self.format) {
            .h5_kikuchipy => "kikuchipy h5ebsd",
            .h5_bruker => "Bruker h5ebsd",
            .h5_edax => "EDAX h5ebsd",
            .h5_oxford => "Oxford h5oina",
            .edax_up => "EDAX up1/up2",
            .oxford_ebsp => "Oxford ebsp",
            .nordif => "NORDIF",
            .h5_emsoft => "EMsoft patterns",
        };
    }

    /// Open the scan in `paths[0]`; further paths are side files.
    pub fn open(gpa: Allocator, paths: []const []const u8, hints: Hints) !*Scan {
        if (paths.len == 0) return error.FileNotFound;
        last_why = "";
        const self = try gpa.create(Scan);
        errdefer gpa.destroy(self);
        self.* = .{ .gpa = gpa, .files = try gpa.alloc(File, paths.len), .format = .nordif, .info = .{} };
        var opened: usize = 0;
        errdefer {
            for (self.files[0..opened]) |*f| f.close();
            gpa.free(self.files);
        }
        for (paths, 0..) |p, i| {
            self.files[i] = try File.open(gpa, p);
            opened = i + 1;
        }
        errdefer {
            self.ds.deinit(gpa);
            gpa.free(self.offsets);
            gpa.free(self.background);
            gpa.free(self.overview_values);
            gpa.free(self.file_index);
            gpa.free(self.stored_euler);
            gpa.free(self.stored_phase);
        }
        const f = &self.files[0];
        var head: [8]u8 = @splat(0);
        const ext = extension(paths[0]);
        const sniff_len: usize = @intCast(@min(8, f.size));
        if (eqlIgnoreCase(ext, "up1") or eqlIgnoreCase(ext, "up2")) {
            // Raw UP metadata must not prefetch a cache block of pattern payload.
            try f.readv(&.{.{ .offset = 0, .len = sniff_len }}, head[0..sniff_len]);
        } else try f.read(0, head[0..sniff_len]);
        if (std.mem.eql(u8, &head, "\x89HDF\r\n\x1a\n")) {
            try self.openHdf5(hints);
        } else if (eqlIgnoreCase(ext, "up1") or eqlIgnoreCase(ext, "up2")) {
            try self.openUp(eqlIgnoreCase(ext, "up2"), paths, hints);
        } else if (eqlIgnoreCase(ext, "ebsp")) {
            try self.openEbsp(hints);
        } else if (eqlIgnoreCase(ext, "dat")) {
            try self.openNordif(hints);
        } else {
            // HDF5 behind a user block, else unknown
            self.openHdf5(hints) catch |err| switch (err) {
                error.OxfordPatternChoiceRequired, error.OxfordPatternSourceUnavailable => return err,
                else => return error.UnknownScanFormat,
            };
        }
        if (self.oxford_patterns == null and (hints.oxford_patterns == .processed or hints.oxford_patterns == .unprocessed))
            return error.OxfordPatternSourceUnavailable;
        if (self.info.rows == 0 or self.info.cols == 0 or self.info.pat_h == 0 or self.info.pat_w == 0) return error.ScanShapeUnknown;
        return self;
    }

    pub fn close(self: *Scan) void {
        const gpa = self.gpa;
        self.ds.deinit(gpa);
        gpa.free(self.file_index);
        gpa.free(self.offsets);
        gpa.free(self.background);
        gpa.free(self.overview_values);
        gpa.free(self.stored_euler);
        gpa.free(self.stored_phase);
        for (self.files) |*f| f.close();
        gpa.free(self.files);
        gpa.destroy(self);
    }

    /// Patterns [first, first + n) in the scan's pixel type into `dst` (n · patternBytes()).
    pub fn read(self: *Scan, first: u64, n: u64, dst: []u8) !void {
        if (first + n > self.count()) return error.OutOfRange;
        if (dst.len != n * self.patternBytes()) return error.BadLength;
        if (n == 0) return;
        try self.readStored(first, n, dst[0..@intCast(n * self.storedPatternBytes())]);
        self.decodePixels(dst);
    }

    fn readStored(self: *Scan, first: u64, n: u64, dst: []u8) !void {
        const pb = self.storedPatternBytes();
        switch (self.format) {
            .edax_up, .nordif => try self.files[0].read(self.data_offset + first * pb, dst),
            .oxford_ebsp => {
                var i: u64 = 0;
                while (i < n) : (i += 1) {
                    const out = dst[@intCast(i * pb)..][0..@intCast(pb)];
                    const off = self.offsets[@intCast(first + i)];
                    if (off == 0) @memset(out, 0) else try self.files[0].read(off, out);
                }
            },
            else => {
                const h = &self.h5.?;
                if (self.file_index.len != 0) {
                    const cells = try self.gpa.alloc(u64, @intCast(n));
                    defer self.gpa.free(cells);
                    for (cells, 0..) |*c, i| c.* = first + i;
                    return self.readReordered(cells, dst);
                }
                if (self.ds.rank == 3) return h.readRows(&self.ds, first, n, dst);
                // (rows, cols, h, w): whole map rows through a scratch row
                const cols: u64 = self.info.cols;
                const row_bytes = cols * pb;
                const r0 = first / cols;
                const r1 = (first + n - 1) / cols;
                if (first % cols == 0 and n % cols == 0) return h.readRows(&self.ds, r0, r1 - r0 + 1, dst);
                const tmp = try self.gpa.alloc(u8, @intCast(row_bytes));
                defer self.gpa.free(tmp);
                var r = r0;
                var done: u64 = 0;
                while (r <= r1) : (r += 1) {
                    try h.readRows(&self.ds, r, 1, tmp);
                    const a = if (r == r0) first % cols else 0;
                    const b = if (r == r1) (first + n - 1) % cols + 1 else cols;
                    const len: usize = @intCast((b - a) * pb);
                    @memcpy(dst[@intCast(done)..][0..len], tmp[@intCast(a * pb)..][0..len]);
                    done += len;
                }
            },
        }
    }

    fn decodePixels(self: *const Scan, dst: []u8) void {
        if (self.ds.dtype.class == .int) {
            const endian: std.builtin.Endian = if (self.big_endian) .big else .little;
            // Expand backwards in place so pixels still to be decoded are untouched.
            var i = dst.len / @sizeOf(f32);
            while (i > 0) {
                i -= 1;
                const value: f32 = @floatFromInt(std.mem.readInt(i16, dst[i * 2 ..][0..2], endian));
                std.mem.writeInt(u32, dst[i * 4 ..][0..4], @bitCast(value), .little);
            }
            return;
        }
        if (!self.big_endian or self.bytesPerPx() == 1) return;
        const bp = self.bytesPerPx();
        var i: usize = 0;
        while (i + bp <= dst.len) : (i += bp) std.mem.reverse(u8, dst[i..][0..bp]);
    }

    /// The patterns of the given cells (ascending) in the scan's pixel type, back to back.
    /// Cells scattered over the file (a preview lattice, the fit patterns, what a sweep left)
    /// are fetched together: one round trip where the format allows it.
    pub fn readCells(self: *Scan, cells: []const u64, dst: []u8) !void {
        if (dst.len != cells.len * self.patternBytes()) return error.BadLength;
        const total = self.count();
        for (cells, 0..) |c, i| {
            if (c >= total) return error.OutOfRange;
            if (i > 0 and c <= cells[i - 1]) return error.CellsNotAscending;
        }
        if (cells.len == 0) return;
        const pb: usize = @intCast(self.storedPatternBytes());
        const stored = dst[0 .. cells.len * pb];
        const gpa = self.gpa;
        switch (self.format) {
            .edax_up, .nordif => {
                var ranges: std.ArrayList(file_mod.Range) = .empty;
                defer ranges.deinit(gpa);
                var i: usize = 0;
                while (i < cells.len) {
                    var j = i + 1;
                    while (j < cells.len and cells[j] == cells[j - 1] + 1) j += 1;
                    try ranges.append(gpa, .{ .offset = self.data_offset + cells[i] * pb, .len = (j - i) * pb });
                    i = j;
                }
                try self.files[0].readSpans(ranges.items, stored);
            },
            .oxford_ebsp => {
                var ranges: std.ArrayList(file_mod.Range) = .empty;
                defer ranges.deinit(gpa);
                var missing = false;
                for (cells) |c| {
                    const off = self.offsets[@intCast(c)];
                    if (off == 0) missing = true;
                    try ranges.append(gpa, .{ .offset = off, .len = pb });
                }
                if (!missing) {
                    try self.files[0].readv(ranges.items, stored);
                } else {
                    for (cells, 0..) |c, i| try self.readStored(c, 1, stored[i * pb ..][0..pb]);
                }
            },
            else => {
                const h = &self.h5.?;
                if (self.file_index.len != 0) {
                    try self.readReordered(cells, stored);
                } else if (self.ds.rank == 3) {
                    try h.readRowList(&self.ds, cells, stored);
                } else {
                    // (rows, cols, h, w): each map row the cells touch, whole, through a scratch
                    const cols: u64 = self.info.cols;
                    const tmp = try gpa.alloc(u8, @intCast(cols * pb));
                    defer gpa.free(tmp);
                    var i: usize = 0;
                    while (i < cells.len) {
                        const r = cells[i] / cols;
                        try h.readRows(&self.ds, r, 1, tmp);
                        while (i < cells.len and cells[i] / cols == r) : (i += 1) {
                            @memcpy(stored[i * pb ..][0..pb], tmp[@intCast((cells[i] % cols) * pb)..][0..pb]);
                        }
                    }
                }
            },
        }
        self.decodePixels(dst);
    }

    // ── HDF5 ──

    /// The patterns of `cells`, as stored, from a file in another order than the map's
    /// (`file_index`): read in the file's order, neighbours together, then put in place.
    fn readReordered(self: *Scan, cells: []const u64, dst: []u8) !void {
        const gpa = self.gpa;
        const pb = dst.len / cells.len;
        const At = struct {
            row: u64,
            slot: usize,
            fn before(_: void, a: @This(), b: @This()) bool {
                return a.row < b.row;
            }
        };
        const order = try gpa.alloc(At, cells.len);
        defer gpa.free(order);
        for (order, cells, 0..) |*o, c, i| o.* = .{ .row = self.file_index[@intCast(c)], .slot = i };
        std.mem.sort(At, order, {}, At.before);
        const rows = try gpa.alloc(u64, cells.len);
        defer gpa.free(rows);
        for (rows, order) |*r, o| r.* = o.row;
        try self.h5.?.readRowList(&self.ds, rows, dst);
        // where each slot's pattern was read to: its cycles are followed with one pattern held
        const from = try gpa.alloc(usize, cells.len);
        defer gpa.free(from);
        for (order, 0..) |o, i| from[o.slot] = i;
        const held = try gpa.alloc(u8, pb);
        defer gpa.free(held);
        for (0..from.len) |start| {
            if (from[start] == start) continue;
            @memcpy(held, dst[start * pb ..][0..pb]);
            var to = start;
            while (from[to] != start) {
                const next = from[to];
                @memcpy(dst[to * pb ..][0..pb], dst[next * pb ..][0..pb]);
                from[to] = to;
                to = next;
            }
            @memcpy(dst[to * pb ..][0..pb], held);
            from[to] = to;
        }
    }

    /// Values the file keeps one per pattern, put in the map's order.
    fn toRaster(self: *const Scan, values: []f64) !void {
        if (self.file_index.len == 0) return;
        const stored = try self.gpa.dupe(f64, values);
        defer self.gpa.free(stored);
        for (values, self.file_index) |*v, i| v.* = stored[i];
    }

    /// Bruker's patterns, and every other value it keeps per pattern, lie in the order they
    /// were acquired, some places off the map's. Each one's column and row are beside them
    /// twice: in the SEM group, as kikuchipy and orix read them (`SEM IX` and `SEM IY`, or `IX`
    /// and `IY`; the group is the scan's or EBSD's), and as `X BEAM` and `Y BEAM`. They count
    /// from the SEM image's corner, so a region of interest starts anywhere and its shape is
    /// theirs, not NROWS by NCOLS. The first pair that puts one pattern in every cell of a
    /// rectangle gives the map's shape and `file_index`; false where the file has no positions
    /// (none, or one value throughout, which places nothing). Positions a step of more than one
    /// apart are taken only where that step is the header's MapStepFactor or the rectangle is
    /// the header's NROWS by NCOLS: else whole rows or columns between them may be missing.
    fn placeBruker(self: *Scan, scan: u64, ebsd: u64, data: u64, n: u64, header: Grid) !bool {
        const gpa = self.gpa;
        const h = &self.h5.?;
        if (n < 2 or n >= std.math.maxInt(u32)) return false;
        const x = try gpa.alloc(f64, @intCast(n));
        defer gpa.free(x);
        const y = try gpa.alloc(f64, @intCast(n));
        defer gpa.free(y);
        const Pair = struct { group: ?u64, x: []const u8, y: []const u8 };
        const sem = try h.child(scan, "SEM");
        const ebsd_sem = try h.child(ebsd, "SEM");
        var positions = false;
        for ([_]Pair{
            .{ .group = sem, .x = "SEM IX", .y = "SEM IY" },
            .{ .group = sem, .x = "IX", .y = "IY" },
            .{ .group = ebsd_sem, .x = "SEM IX", .y = "SEM IY" },
            .{ .group = ebsd_sem, .x = "IX", .y = "IY" },
            .{ .group = data, .x = "X BEAM", .y = "Y BEAM" },
        }) |pair| {
            const group = pair.group orelse continue;
            const ax = (try h.child(group, pair.x)) orelse continue;
            const ay = (try h.child(group, pair.y)) orelse continue;
            const counts = .{ try elementsOf(h, ax), try elementsOf(h, ay) };
            if (counts[0] <= 1 and counts[1] <= 1) continue;
            if (counts[0] == n and counts[1] == n) {
                if (try h.numbers(ax, x) != n or try h.numbers(ay, y) != n) return error.BadHdf5;
                if (std.mem.allEqual(f64, x, x[0]) and std.mem.allEqual(f64, y, y[0])) continue;
                if (try self.placeCells(x, y, header)) return true;
            }
            positions = true;
        }
        return if (positions) error.BrukerPositionsNotAFullGrid else false;
    }

    fn elementsOf(h: *hdf5.Hdf5, addr: u64) !u64 {
        var ds = try h.dataset(addr);
        defer ds.deinit(h.gpa);
        return ds.elements();
    }

    /// The map's shape and `file_index` from each pattern's column and row, counted from
    /// anywhere and by any step; false unless they fill a rectangle, each cell once.
    fn placeCells(self: *Scan, x: []const f64, y: []const f64, header: Grid) !bool {
        const ax = Axis.of(x) orelse return false;
        const ay = Axis.of(y) orelse return false;
        if (ax.cells * ay.cells != x.len) return false;
        const stepped = struct {
            fn ok(a: Axis, factor: f64) bool {
                return a.step == 1 or @as(f64, @floatFromInt(a.step)) == factor;
            }
        };
        const headers = @as(f64, @floatFromInt(ay.cells)) == header.rows and @as(f64, @floatFromInt(ax.cells)) == header.cols;
        if (!headers and !(stepped.ok(ax, header.step) and stepped.ok(ay, header.step))) return false;
        const empty = std.math.maxInt(u32);
        const index = try self.gpa.alloc(u32, x.len);
        errdefer self.gpa.free(index);
        @memset(index, empty);
        var raster = true;
        for (x, y, 0..) |vx, vy, i| {
            const cell: usize = @intCast(ay.at(vy) * ax.cells + ax.at(vx));
            if (index[cell] != empty) {
                self.gpa.free(index);
                return false;
            }
            index[cell] = @intCast(i);
            if (cell != i) raster = false;
        }
        self.info.rows = @intCast(ay.cells);
        self.info.cols = @intCast(ax.cells);
        // (in the map's order already: read straight through)
        if (raster) self.gpa.free(index) else self.file_index = index;
        return true;
    }

    /// The map as Bruker's header gives it (NaN: not given).
    const Grid = struct { rows: f64, cols: f64, step: f64 };

    /// Whole positions along one direction: the least, the step they have in common, and the
    /// cells from the least to the greatest.
    const Axis = struct {
        first: i64,
        step: i64,
        cells: u64,

        fn of(values: []const f64) ?Axis {
            var lo: f64 = std.math.inf(f64);
            var hi = -lo;
            for (values) |v| {
                if (!(@abs(v) < 1 << 30) or v != @floor(v)) return null;
                lo = @min(lo, v);
                hi = @max(hi, v);
            }
            const first: i64 = @intFromFloat(lo);
            var step: u64 = 0;
            for (values) |v| {
                const off: u64 = @intCast(@as(i64, @intFromFloat(v)) - first);
                if (off != 0) step = std.math.gcd(off, step);
                if (step == 1) break;
            }
            step = @max(step, 1);
            const span: u64 = @intCast(@as(i64, @intFromFloat(hi)) - first);
            return .{ .first = first, .step = @intCast(step), .cells = span / step + 1 };
        }

        fn at(self: Axis, v: f64) u64 {
            return @intCast(@divExact(@as(i64, @intFromFloat(v)) - self.first, self.step));
        }
    };

    fn selectOxfordPatterns(self: *Scan, data: u64, choice: OxfordPatternChoice, prefer_unprocessed: bool) !?u64 {
        const h = &self.h5.?;
        const processed = try h.child(data, OxfordPatternSource.processed.datasetName());
        const unprocessed = try h.child(data, OxfordPatternSource.unprocessed.datasetName());
        self.info.pattern_kinds = (if (processed != null) KIND_PROCESSED else 0) | (if (unprocessed != null) KIND_UNPROCESSED else 0);
        if (choice == .ask and processed != null and unprocessed != null) return error.OxfordPatternChoiceRequired;
        const use_raw = switch (choice) {
            .unprocessed => true,
            .processed => false,
            .auto, .ask => unprocessed != null and (processed == null or prefer_unprocessed),
        };
        const address = if (use_raw) unprocessed else processed;
        if (address) |addr| {
            self.oxford_patterns = if (use_raw) .unprocessed else .processed;
            self.info.unprocessed = use_raw;
            return addr;
        }
        return switch (choice) {
            .auto, .ask => null,
            .processed, .unprocessed => error.OxfordPatternSourceUnavailable,
        };
    }

    fn openHdf5(self: *Scan, hints: Hints) !void {
        const gpa = self.gpa;
        self.h5 = try hdf5.Hdf5.open(gpa, &self.files[0]);
        const h = &self.h5.?;
        errdefer last_why = h.why;
        // the scan group: the named one, else the first group with EBSD/Data and EBSD/Header
        var scan_addr: ?u64 = null;
        const names = try h.list(h.root);
        defer h.freeList(names);
        for (names) |nm| {
            if (hints.scan_name.len != 0 and !std.mem.eql(u8, nm, hints.scan_name)) continue;
            const a = (try h.child(h.root, nm)) orelse continue;
            if (!try h.isGroup(a)) continue;
            const e = (try h.child(a, "EBSD")) orelse continue;
            if ((try h.child(e, "Data")) != null and (try h.child(e, "Header")) != null) {
                scan_addr = a;
                break;
            }
        }
        const scan = scan_addr orelse {
            if (try h.find("EMData/EBSD/EBSDPatterns")) |a| return self.openEmsoft(a, hints);
            return error.NoScanInFile;
        };
        const ebsd = (try h.child(scan, "EBSD")).?;
        const data = (try h.child(ebsd, "Data")).?;
        const header = (try h.child(ebsd, "Header")).?;
        self.h5_data = data;
        self.h5_header = header;

        const V = struct {
            format: Format,
            patterns: []const []const u8,
            rows: []const u8,
            cols: []const u8,
            pat_h: []const u8,
            pat_w: []const u8,
            step_x: []const u8,
            step_y: []const u8,
            tilt: []const u8,
            det_tilt: []const u8,
            background: []const u8,
            /// the detector's own patterns, where the file may store them beside the processed
            /// ones, and their background
            unprocessed: []const u8 = "",
            unprocessed_background: []const u8 = "",
        };
        const vendors = [_]V{
            .{ .format = .h5_kikuchipy, .patterns = &.{"patterns"}, .rows = "n_rows", .cols = "n_columns", .pat_h = "pattern_height", .pat_w = "pattern_width", .step_x = "step_x", .step_y = "step_y", .tilt = "sample_tilt", .det_tilt = "elevation_angle", .background = "static_background" },
            .{ .format = .h5_bruker, .patterns = &.{"RawPatterns"}, .rows = "NROWS", .cols = "NCOLS", .pat_h = "PatternHeight", .pat_w = "PatternWidth", .step_x = "XSTEP", .step_y = "YSTEP", .tilt = "SampleTilt", .det_tilt = "CameraTilt", .background = "StaticBackground" },
            .{ .format = .h5_edax, .patterns = &.{"Pattern"}, .rows = "nRows", .cols = "nColumns", .pat_h = "Pattern Height", .pat_w = "Pattern Width", .step_x = "Step X", .step_y = "Step Y", .tilt = "Sample Tilt", .det_tilt = "Camera Elevation Angle", .background = "" },
            .{ .format = .h5_oxford, .patterns = &.{"Processed Patterns"}, .rows = "Y Cells", .cols = "X Cells", .pat_h = "Pattern Height", .pat_w = "Pattern Width", .step_x = "X Step", .step_y = "Y Step", .tilt = "Tilt Angle", .det_tilt = "", .background = "Processed Static Background", .unprocessed = "Unprocessed Patterns", .unprocessed_background = "Unprocessed Static Background" },
        };
        var vendor: ?V = null;
        var pat_addr: u64 = 0;
        const info = &self.info;
        for (vendors) |v| {
            if ((try h.child(header, v.rows)) == null) continue;
            if (v.format == .h5_oxford) {
                pat_addr = (try self.selectOxfordPatterns(data, hints.oxford_patterns, hints.unprocessed)) orelse continue;
                vendor = v;
                break;
            }
            var processed: ?u64 = null;
            for (v.patterns) |pn| if (try h.child(data, pn)) |a| {
                processed = a;
                break;
            };
            const raw = if (v.unprocessed.len != 0) try h.child(data, v.unprocessed) else null;
            if (processed == null and raw == null) continue;
            vendor = v;
            // (the kinds are named where a file may store both; the one asked for is read
            // where both are, else the one there is)
            if (v.unprocessed.len != 0) info.pattern_kinds = (if (processed != null) KIND_PROCESSED else 0) | (if (raw != null) KIND_UNPROCESSED else 0);
            info.unprocessed = raw != null and (processed == null or hints.unprocessed);
            pat_addr = if (info.unprocessed) raw.? else processed.?;
            break;
        }
        const v = vendor orelse return error.NoPatternsInFile;
        self.format = v.format;
        if (v.format == .h5_edax) if (try h.child(header, "Grid Type")) |a| {
            // OIM pads a hexagonal grid's short rows, so the count alone looks like a full map
            var buf: [32]u8 = undefined;
            const grid = h.string(a, &buf) catch "";
            if (grid.len != 0 and !eqlIgnoreCase(grid, "SqrGrid")) return error.UnsupportedEDAXHexGrid;
        };
        self.ds = try h.dataset(pat_addr);
        if (self.ds.rank != 3 and self.ds.rank != 4) return error.NoPatternsInFile;
        info.pat_h = @intCast(self.ds.dims[self.ds.rank - 2]);
        info.pat_w = @intCast(self.ds.dims[self.ds.rank - 1]);
        info.pixel = switch (self.ds.dtype.class) {
            .uint => switch (self.ds.dtype.size) {
                1 => Pixel.u8,
                2 => Pixel.u16,
                else => return error.UnsupportedPixelType,
            },
            .int => if (self.oxford_patterns == .unprocessed and self.ds.dtype.size == 2) Pixel.f32 else return error.UnsupportedPixelType,
            .float => if (self.ds.dtype.size == 4) Pixel.f32 else return error.UnsupportedPixelType,
            else => return error.UnsupportedPixelType,
        };
        self.widen = self.ds.dtype.class == .int;
        self.big_endian = self.ds.dtype.big_endian;
        const n_stored: u64 = if (self.ds.rank == 4) self.ds.dims[0] * self.ds.dims[1] else self.ds.dims[0];
        const num = struct {
            fn get(hh: *hdf5.Hdf5, group: u64, name: []const u8) f64 {
                if (name.len == 0) return std.math.nan(f64);
                const a = (hh.child(group, name) catch null) orelse return std.math.nan(f64);
                return hh.number(a) catch std.math.nan(f64);
            }
            /// how a per-pattern array changes from one column to the next and from one row to
            /// the next, on average (the last column less the first, over the columns between,
            /// and likewise down the rows)
            fn drift(hh: *hdf5.Hdf5, g: Allocator, group: u64, name: []const u8, rows: u32, cols: u32) [2]f64 {
                const none: [2]f64 = @splat(std.math.nan(f64));
                if (rows < 2 or cols < 2) return none;
                const a = (hh.child(group, name) catch null) orelse return none;
                const n = @as(usize, rows) * cols;
                if (n > 1 << 24) return none;
                const vals = g.alloc(f64, n) catch return none;
                defer g.free(vals);
                if ((hh.numbers(a, vals) catch 0) != n) return none;
                var dc: f64 = 0;
                var dr: f64 = 0;
                for (0..rows) |r| dc += vals[r * cols + cols - 1] - vals[r * cols];
                for (0..cols) |c| dr += vals[(rows - 1) * cols + c] - vals[c];
                return .{ dc / @as(f64, @floatFromInt(rows * (cols - 1))), dr / @as(f64, @floatFromInt(cols * (rows - 1))) };
            }
            /// mean of a per-pattern array
            fn mean(hh: *hdf5.Hdf5, g: Allocator, group: u64, name: []const u8) f64 {
                const a = (hh.child(group, name) catch null) orelse return std.math.nan(f64);
                var ds = hh.dataset(a) catch return std.math.nan(f64);
                defer ds.deinit(g);
                const n: usize = @intCast(@min(ds.elements(), 1 << 24));
                if (n == 0) return std.math.nan(f64);
                const vals = g.alloc(f64, n) catch return std.math.nan(f64);
                defer g.free(vals);
                const got = hh.numbers(a, vals) catch return std.math.nan(f64);
                var s: f64 = 0;
                for (vals[0..got]) |x| s += x;
                return s / @as(f64, @floatFromInt(@max(got, 1)));
            }
        };
        const rows = num.get(h, header, v.rows);
        const cols = num.get(h, header, v.cols);
        info.rows = if (rows > 0) @intFromFloat(rows) else 0;
        info.cols = if (cols > 0) @intFromFloat(cols) else 0;
        if (hints.rows != 0 and hints.cols != 0) {
            info.rows = hints.rows;
            info.cols = hints.cols;
        }
        // (positions in the file outrank its header's shape and the hints)
        const placed = v.format == .h5_bruker and self.ds.rank == 3 and try self.placeBruker(scan, ebsd, data, n_stored, .{ .rows = rows, .cols = cols, .step = num.get(h, header, "MapStepFactor") });
        if (!placed and @as(u64, info.rows) * info.cols != n_stored) {
            if (self.ds.rank == 4) {
                info.rows = @intCast(self.ds.dims[0]);
                info.cols = @intCast(self.ds.dims[1]);
            } else if (info.rows == 0 or info.cols == 0) {
                info.rows = 1;
                info.cols = @intCast(n_stored);
            } else return error.ScanIsNotAFullGrid;
        }
        self.discoverOverview(data);
        info.step_x_um = num.get(h, header, v.step_x);
        info.step_y_um = num.get(h, header, v.step_y);
        info.sample_tilt_deg = num.get(h, header, v.tilt);
        if (std.math.isNan(info.sample_tilt_deg) and v.format == .h5_bruker) info.sample_tilt_deg = num.get(h, header, "Sample Tilt");
        info.detector_tilt_deg = num.get(h, header, v.det_tilt);
        const ratio = @as(f64, @floatFromInt(info.pat_w)) / @as(f64, @floatFromInt(info.pat_h));
        switch (v.format) {
            .h5_kikuchipy => {
                info.pc = .{ num.mean(h, gpa, header, "pcx"), num.mean(h, gpa, header, "pcy"), num.mean(h, gpa, header, "pcz") };
                const px = num.get(h, header, "detector_pixel_size");
                const bin = num.get(h, header, "binning");
                // kikuchipy writes 1 when the size is unknown
                if (px > 1) info.px_um = px * (if (bin > 0) bin else 1);
                if (try h.child(scan, "SEM")) |sem| if (try h.child(sem, "Header")) |sh| {
                    info.voltage_kv = num.get(h, sh, "beam_energy");
                };
            },
            .h5_bruker => {
                info.pc = .{ num.mean(h, gpa, data, "PCX"), num.mean(h, gpa, data, "PCY"), num.mean(h, gpa, data, "DD") };
                const full = num.get(h, header, "DetectorFullHeightMicrons");
                const unclipped = num.get(h, header, "UnClippedPatternHeight");
                if (full > 0 and unclipped > 0) info.px_um = full / unclipped;
                // A clipped pattern's PCY is a fraction of the height before clipping, from the
                // top: Esprit's own per-pattern pattern centres move with the beam as its tilts
                // and step say only when PCY is read so and DD as a fraction of the stored
                // height, and the patterns put their centre there (2 px from it; 9 px from PCY
                // read on the stored height).
                const stored: f64 = @floatFromInt(info.pat_h);
                if (unclipped > stored and !std.math.isNan(info.pc[1])) {
                    info.pc[1] *= unclipped / stored;
                    info.pc_note = "Bruker's PCY read as a fraction of the pattern's height before clipping (UnClippedPatternHeight), DD of its stored height";
                }
                info.voltage_kv = num.get(h, header, "KV");
            },
            .h5_edax => {
                // the pattern spans the camera's diameter (millimetres)
                const dia = num.get(h, header, "Camera Diameter");
                if (dia > 0 and info.pat_w > 0) info.px_um = 1000.0 * dia / @as(f64, @floatFromInt(info.pat_w));
                if (try h.child(header, "Pattern Center Calibration")) |pc| {
                    const x = num.get(h, pc, "x-star");
                    const y = num.get(h, pc, "y-star");
                    const z = num.get(h, pc, "z-star");
                    // EDAX measures y from the bottom, x and y in fractions of the width and
                    // height, z of the smaller of the two (as kikuchipy has it); an all-zero
                    // entry means not calibrated
                    if (x != 0 or y != 0 or z != 0) info.pc = .{ x, 1 - y, z * @min(ratio, 1) };
                }
            },
            .h5_oxford => {
                // Oxford measures y from the bottom, and y and z in fractions of the width (the
                // H5OINA specification); its tilt is in radians
                const x = num.mean(h, gpa, data, "Pattern Center X");
                const y = num.mean(h, gpa, data, "Pattern Center Y");
                const z = num.mean(h, gpa, data, "Detector Distance");
                info.pc = .{ x, 1 - y * ratio, z * ratio };
                // (and how they move over the map: x as it is, y turned over, both scaled as above)
                const dx = num.drift(h, gpa, data, "Pattern Center X", info.rows, info.cols);
                const dy = num.drift(h, gpa, data, "Pattern Center Y", info.rows, info.cols);
                const dz = num.drift(h, gpa, data, "Detector Distance", info.rows, info.cols);
                info.pc_per_col = .{ dx[0], -dy[0] * ratio, dz[0] * ratio };
                info.pc_per_row = .{ dx[1], -dy[1] * ratio, dz[1] * ratio };
                // The scan's turn (Scanning Rotation Angle): at a half turn the beam goes as the
                // settings' signs say (checked on an AZtec acquisition: its stored pattern
                // centres move as the engine's do); unturned, the other way along both (as #13,
                // by Tijmenvermeij, found on Oxford's files); any other angle is not read.
                const turn = num.get(h, header, "Scanning Rotation Angle");
                info.scan_rotation_rad = turn;
                if (try h.child(header, "Specimen Orientation Euler")) |a| {
                    var eu: [3]f64 = undefined;
                    if ((h.numbers(a, &eu) catch 0) == 3) info.specimen_euler = eu;
                }
                if (std.math.isFinite(turn)) {
                    const w = @mod(turn, 2 * std.math.pi);
                    if (@abs(w - std.math.pi) <= 1e-4) {
                        info.turn_note = "a half turn: the beam as the scan signs say";
                    } else if (@min(w, 2 * std.math.pi - w) <= 1e-4) {
                        info.scan_turn = -1;
                        info.turn_note = "none: the beam the other way from what the scan signs say";
                    } else info.turn_note = "neither none nor a half turn, which is not read: the beam as the scan signs say";
                }
                info.sample_tilt_deg = std.math.radiansToDegrees(info.sample_tilt_deg);
                info.tilt_axis_deg = std.math.radiansToDegrees(num.get(h, header, "Tilt Axis"));
                if (try h.child(header, "Detector Orientation Euler")) |a| {
                    var eu: [3]f64 = undefined;
                    if ((h.numbers(a, &eu) catch 0) == 3) if (oxfordDetectorRot(eu)) |r| {
                        info.detector_rot = r;
                    };
                }
                info.voltage_kv = num.get(h, header, "Beam Voltage");
            },
            else => unreachable,
        }
        const background = if (self.oxford_patterns) |source| source.backgroundName() else v.background;
        if (background.len != 0) if (try h.child(header, background)) |a| {
            if (self.oxford_patterns != null) {
                // A background is optional and must cover this detector in the right order.
                var ds = h.dataset(a) catch return;
                defer ds.deinit(gpa);
                if (ds.rank != 2 or ds.dims[0] != info.pat_h or ds.dims[1] != info.pat_w) return;
            }
            const n = @as(usize, info.pat_h) * info.pat_w;
            const vals = try gpa.alloc(f64, n);
            defer gpa.free(vals);
            if ((h.numbers(a, vals) catch 0) == n) {
                self.background = try gpa.alloc(f32, n);
                for (vals, 0..) |x, i| self.background[i] = @floatCast(x);
            }
        };
    }

    /// EMsoft's EMEBSD output: patterns (n, h, w) with the simulation's detector parameters.
    fn openEmsoft(self: *Scan, pat_addr: u64, hints: Hints) !void {
        const h = &self.h5.?;
        self.format = .h5_emsoft;
        self.ds = try h.dataset(pat_addr);
        if (self.ds.rank != 3) return error.NoPatternsInFile;
        const info = &self.info;
        info.pat_h = @intCast(self.ds.dims[1]);
        info.pat_w = @intCast(self.ds.dims[2]);
        info.pixel = switch (self.ds.dtype.class) {
            .uint => if (self.ds.dtype.size == 1) Pixel.u8 else if (self.ds.dtype.size == 2) Pixel.u16 else return error.UnsupportedPixelType,
            .float => if (self.ds.dtype.size == 4) Pixel.f32 else return error.UnsupportedPixelType,
            else => return error.UnsupportedPixelType,
        };
        self.big_endian = self.ds.dtype.big_endian;
        const n = self.ds.dims[0];
        info.rows = 1;
        info.cols = @intCast(n);
        if (hints.rows != 0 and hints.cols != 0 and @as(u64, hints.rows) * hints.cols == n) {
            info.rows = hints.rows;
            info.cols = hints.cols;
        }
        // EMsoft keeps optional per-pattern scalars beside EBSDPatterns.
        self.discoverOverview((try h.find("EMData/EBSD")).?);
        const nml = (try h.find("NMLparameters/EBSDNameList")) orelse return;
        const get = struct {
            fn f(hh: *hdf5.Hdf5, group: u64, name: []const u8) f64 {
                const a = (hh.child(group, name) catch null) orelse return std.math.nan(f64);
                return hh.number(a) catch std.math.nan(f64);
            }
        }.f;
        // EMsoft: the pattern centre as pixel offsets from the detector's middle (xpc, ypc),
        // the distance L and the pixel size delta in micrometres, at the unbinned size
        const xpc = get(h, nml, "xpc");
        const ypc = get(h, nml, "ypc");
        const L = get(h, nml, "L");
        const delta = get(h, nml, "delta");
        const numsx = get(h, nml, "numsx");
        const numsy = get(h, nml, "numsy");
        if (delta > 0 and numsx > 0 and numsy > 0 and !std.math.isNan(xpc + ypc + L)) {
            info.pc = .{ 0.5 - xpc / numsx, 0.5 - ypc / numsy, L / (numsy * delta) };
            info.px_um = delta * numsy / @as(f64, @floatFromInt(info.pat_h));
        }
        info.detector_tilt_deg = get(h, nml, "thetac");
        info.voltage_kv = get(h, nml, "energymax");
        if (try h.find("NMLparameters/MCCLNameList")) |mc| info.sample_tilt_deg = get(h, mc, "sig");
    }

    // ── EDAX .up1 / .up2 ──

    fn openUp(self: *Scan, is16: bool, paths: []const []const u8, hints: Hints) !void {
        var sidecar: ?usize = null;
        for (paths[1..], 1..) |path, k| {
            if (eqlIgnoreCase(extension(path), "ang")) {
                if (sidecar != null) return error.DuplicateANGSidecar;
                sidecar = k;
            }
        }
        const f = &self.files[0];
        if (f.size < 16) return error.BadScanFile;
        var header: [42]u8 = @splat(0);
        try f.readv(&.{.{ .offset = 0, .len = 16 }}, header[0..16]);
        const version = std.mem.readInt(u32, header[0..4], .little);
        const w = std.mem.readInt(u32, header[4..8], .little);
        const hgt = std.mem.readInt(u32, header[8..12], .little);
        const off = std.mem.readInt(u32, header[12..16], .little);
        if ((version != 1 and version < 3) or w == 0 or hgt == 0 or off < 16 or off > f.size) return error.BadScanFile;
        const info = &self.info;
        self.format = .edax_up;
        info.pat_w = w;
        info.pat_h = hgt;
        info.pixel = if (is16) .u16 else .u8;
        self.data_offset = off;
        const pb = std.math.mul(u64, @as(u64, w) * hgt, self.bytesPerPx()) catch return error.BadScanFile;
        if ((f.size - off) % pb != 0) return error.UPIncompletePattern;
        const n = (f.size - off) / pb;
        if (n == 0 or n > std.math.maxInt(u32)) return error.ScanShapeMismatch;
        var nx: u32 = 0;
        var ny: u32 = 0;
        var dx: f64 = std.math.nan(f64);
        var dy = dx;
        var hex: u8 = 0;
        var extra: u8 = 0;
        if (version >= 3) {
            if (off < 42) return error.BadScanFile;
            try f.readv(&.{.{ .offset = 16, .len = 26 }}, header[16..42]);
            // UP v3+ uses an unaligned, packed header (extraPatterns is a flag).
            extra = header[16];
            nx = std.mem.readInt(u32, header[17..21], .little);
            ny = std.mem.readInt(u32, header[21..25], .little);
            hex = header[25];
            dx = @bitCast(std.mem.readInt(u64, header[26..34], .little));
            dy = @bitCast(std.mem.readInt(u64, header[34..42], .little));
        }
        if (sidecar) |k| {
            if (hex != 0) return error.UnsupportedUPHexGrid;
            if (version >= 3) {
                if (nx == 0 or ny == 0 or @as(u64, nx) * ny != n) return if (extra != 0) error.AmbiguousUPExtraPatterns else error.UPPatternCountMismatch;
                if (!validStep(dx) or !validStep(dy)) return error.InvalidUPStep;
            }
            const ang = try @import("ang.zig").load(self.gpa, &self.files[k], n, if (version >= 3) .{ dx, dy } else null, w, hgt);
            errdefer self.gpa.free(ang.iq);
            errdefer self.gpa.free(ang.euler);
            errdefer self.gpa.free(ang.phase);
            if (version >= 3 and (nx != ang.cols or ny != ang.rows)) return error.ScanShapeMismatch;
            if (version >= 3 and (!sameStep(dx, ang.step_x_um) or !sameStep(dy, ang.step_y_um))) return error.UPANGStepMismatch;
            if ((hints.rows != 0 and hints.rows != ang.rows) or (hints.cols != 0 and hints.cols != ang.cols)) return error.ScanShapeMismatch;
            info.rows = ang.rows;
            info.cols = ang.cols;
            info.step_x_um = ang.step_x_um;
            info.step_y_um = ang.step_y_um;
            if (ang.pc) |pc| info.pc = pc;
            info.pc_note = ang.pc_note;
            self.overview_values = ang.iq;
            self.overview_kind = .image_quality;
            self.stored_euler = ang.euler;
            self.stored_phase = ang.phase;
            return;
        }
        // Preserve standalone UP/manual-shape behavior. A valid rectangular v3+
        // header supplies the map; an ambiguous extra/hex stream stays a raw strip.
        if (version >= 3 and hex == 0 and nx != 0 and ny != 0 and @as(u64, nx) * ny == n) {
            if (!validStep(dx) or !validStep(dy)) return error.InvalidUPStep;
            info.cols = nx;
            info.rows = ny;
            info.step_x_um = dx;
            info.step_y_um = dy;
        } else if (version >= 3 and hex == 0 and extra == 0 and hints.rows == 0 and hints.cols == 0) return error.UPPatternCountMismatch;
        if ((hints.rows == 0) != (hints.cols == 0)) return error.ScanShapeMismatch;
        if (hints.rows != 0 and hints.cols != 0) {
            info.rows = hints.rows;
            info.cols = hints.cols;
        }
        if (info.rows == 0) {
            info.rows = 1;
            info.cols = @intCast(n);
        }
        if (@as(u64, info.rows) * info.cols > n) return error.ScanShapeMismatch;
    }

    // ── Oxford .ebsp ──

    fn openEbsp(self: *Scan, hints: Hints) !void {
        const gpa = self.gpa;
        const f = &self.files[0];
        if (f.size < 24) return error.BadScanFile;
        const first8 = try f.int(i64, 0);
        const version: i64 = if (first8 < 0) -first8 else 0;
        const hdr: u64 = if (version < 5) 16 else 24;
        const table: u64 = if (version == 0) 0 else if (version > 3) 9 else 8;
        // The table holds one offset per pattern, in scan order; the records follow it in the
        // order they were acquired, which need not be scan order. So the table ends at the
        // smallest offset in it: read on while the entries read so far leave room for more.
        var bound: u64 = std.math.maxInt(u64);
        var seen: u64 = 0;
        while (seen < bound) : (seen += 1) {
            const at = table + seen * 8;
            if (at + 8 > f.size) break;
            const o = try f.int(i64, at);
            if (o <= 0) continue;
            const uo: u64 = @intCast(o);
            if (uo <= table) return error.BadScanFile;
            bound = @min(bound, (uo - table) / 8);
        }
        if (bound == std.math.maxInt(u64) or bound == 0) return error.BadScanFile;
        const n: usize = @intCast(bound);
        const raw = try f.alloc(gpa, table, n * 8);
        defer gpa.free(raw);
        const first_record = table + n * 8;
        const ph = first_record + (if (version >= 5) @as(u64, 8) else 0);
        const compressed = try f.int(i32, ph);
        const hgt = try f.int(i32, ph + 4);
        const w = try f.int(i32, ph + 8);
        const n_bytes = try f.int(i32, ph + 12);
        if (compressed != 0) return error.CompressedEbspUnsupported;
        if (hgt <= 0 or w <= 0) return error.BadScanFile;
        const px: i64 = @as(i64, hgt) * w;
        const info = &self.info;
        self.format = .oxford_ebsp;
        info.pat_h = @intCast(hgt);
        info.pat_w = @intCast(w);
        info.pixel = if (n_bytes == px) Pixel.u8 else if (n_bytes == 2 * px) Pixel.u16 else return error.BadScanFile;
        self.offsets = try gpa.alloc(u64, n);
        for (0..n) |i| {
            const o = std.mem.readInt(i64, raw[i * 8 ..][0..8], .little);
            self.offsets[i] = if (o <= 0) 0 else @as(u64, @intCast(o)) + hdr;
        }
        // map shape from the beam positions in the footers of the first, second and last
        // pattern of the scan (version 2 on): a row-major scan ends at the far corner
        if (version >= 2 and n > 1 and self.offsets[0] != 0 and self.offsets[1] != 0 and self.offsets[n - 1] != 0) blk: {
            const nb: u64 = @intCast(n_bytes);
            // the footer: a flag and, when set, the beam x; then the same for y
            const foot0 = self.offsets[0] + nb;
            if (try f.int(u8, foot0) == 0) break :blk;
            if (try f.int(u8, foot0 + 9) == 0) break :blk;
            const xo: u64 = 1;
            const yo: u64 = 10;
            if (self.offsets[n - 1] + nb + yo + 8 > f.size) break :blk;
            const x0: f64 = @bitCast(try f.int(u64, foot0 + xo));
            const y0: f64 = @bitCast(try f.int(u64, foot0 + yo));
            const x1: f64 = @bitCast(try f.int(u64, self.offsets[1] + nb + xo));
            const xl: f64 = @bitCast(try f.int(u64, self.offsets[n - 1] + nb + xo));
            const yl: f64 = @bitCast(try f.int(u64, self.offsets[n - 1] + nb + yo));
            const step = @abs(x1 - x0);
            if (!(step > 0) or !std.math.isFinite(xl) or !std.math.isFinite(yl)) break :blk;
            const fx = @round(@abs(xl - x0) / step) + 1;
            const fy = @round(@abs(yl - y0) / step) + 1;
            if (!(fx >= 1 and fy >= 1 and fx * fy < 1e12)) break :blk;
            const nx: u64 = @intFromFloat(fx);
            const ny: u64 = @intFromFloat(fy);
            if (nx * ny == n) {
                info.cols = @intCast(nx);
                info.rows = @intCast(ny);
                info.step_x_um = step;
                info.step_y_um = step;
            }
        }
        if (hints.rows != 0 and hints.cols != 0) {
            info.rows = hints.rows;
            info.cols = hints.cols;
        }
        if (info.rows == 0) {
            info.rows = 1;
            info.cols = @intCast(n);
        }
        if (@as(u64, info.rows) * info.cols > n) return error.ScanShapeMismatch;
    }

    // ── NORDIF ──

    fn openNordif(self: *Scan, hints: Hints) !void {
        const gpa = self.gpa;
        const info = &self.info;
        self.format = .nordif;
        info.pixel = .u8;
        if (self.files.len > 1) {
            const sf = &self.files[1];
            const text = try sf.alloc(gpa, 0, @intCast(@min(sf.size, 1 << 20)));
            defer gpa.free(text);
            var section: []const u8 = "";
            var lines = std.mem.tokenizeAny(u8, text, "\r\n");
            while (lines.next()) |line| {
                if (line.len > 0 and line[0] == '[') {
                    section = std.mem.trim(u8, line, "[]\t ");
                    continue;
                }
                var cols = std.mem.splitScalar(u8, line, '\t');
                const key = cols.next() orelse continue;
                const val = std.mem.trim(u8, cols.next() orelse continue, " ");
                if (std.mem.eql(u8, section, "Acquisition settings") and std.mem.eql(u8, key, "Resolution")) {
                    // width x height
                    const pair = splitX(val) orelse continue;
                    info.pat_w = pair[0];
                    info.pat_h = pair[1];
                } else if (std.mem.eql(u8, section, "Area") and std.mem.eql(u8, key, "Number of samples")) {
                    // rows x columns
                    const pair = splitX(val) orelse continue;
                    info.rows = pair[0];
                    info.cols = pair[1];
                } else if (std.mem.eql(u8, section, "Area") and std.mem.eql(u8, key, "Step size")) {
                    info.step_x_um = std.fmt.parseFloat(f64, val) catch info.step_x_um;
                    info.step_y_um = info.step_x_um;
                } else if (std.mem.eql(u8, section, "Microscope") and std.mem.eql(u8, key, "Accelerating voltage")) {
                    info.voltage_kv = std.fmt.parseFloat(f64, val) catch info.voltage_kv;
                } else if (std.mem.eql(u8, section, "Microscope") and std.mem.eql(u8, key, "Tilt angle")) {
                    info.sample_tilt_deg = std.fmt.parseFloat(f64, val) catch info.sample_tilt_deg;
                } else if (std.mem.eql(u8, section, "Detector angles") and std.mem.eql(u8, key, "Elevation")) {
                    info.detector_tilt_deg = std.fmt.parseFloat(f64, val) catch info.detector_tilt_deg;
                }
            }
        }
        if (hints.rows != 0 and hints.cols != 0) {
            info.rows = hints.rows;
            info.cols = hints.cols;
        }
        if (hints.pat_h != 0 and hints.pat_w != 0) {
            info.pat_h = hints.pat_h;
            info.pat_w = hints.pat_w;
        }
        if (info.rows == 0 or info.pat_h == 0) return error.ScanShapeUnknown;
        if (self.count() * self.patternBytes() > self.files[0].size) return error.ScanShapeMismatch;
    }
};

fn validStep(x: f64) bool {
    return std.math.isFinite(x) and x > 0;
}

fn sameStep(a: f64, b: f64) bool {
    return @abs(a - b) <= @max(@max(a, b) * 1e-6, @min(5e-6, @min(a, b) * 0.01));
}

fn splitX(val: []const u8) ?[2]u32 {
    const x = std.mem.indexOfScalar(u8, val, 'x') orelse return null;
    const a = std.fmt.parseInt(u32, std.mem.trim(u8, val[0..x], " "), 10) catch return null;
    const b = std.fmt.parseInt(u32, std.mem.trim(u8, val[x + 1 ..], " "), 10) catch return null;
    return .{ a, b };
}

fn extension(path: []const u8) []const u8 {
    const dot = std.mem.lastIndexOfScalar(u8, path, '.') orelse return "";
    return path[dot + 1 ..];
}

fn eqlIgnoreCase(a: []const u8, b: []const u8) bool {
    return std.ascii.eqlIgnoreCase(a, b);
}

test "the nickel scan opens with its metadata" {
    const gpa = std.testing.allocator;
    const s = Scan.open(gpa, &.{"testdata/nickel/patterns_v2.h5"}, .{}) catch |e| switch (e) {
        error.FileNotFound => return error.SkipZigTest, // run from the repo root
        else => return e,
    };
    defer s.close();
    try std.testing.expectEqual(Format.h5_kikuchipy, s.format);
    try std.testing.expectEqual(@as(u32, 55), s.info.rows);
    try std.testing.expectEqual(@as(u32, 75), s.info.cols);
    try std.testing.expectEqual(@as(u32, 60), s.info.pat_h);
    try std.testing.expectEqual(Pixel.u8, s.info.pixel);
    try std.testing.expectEqual(@as(f64, 1.5), s.info.step_x_um);
    try std.testing.expectEqual(@as(f64, 70), s.info.sample_tilt_deg);
    try std.testing.expectApproxEqAbs(@as(f64, 0.42326006615963596), s.info.pc[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5020740783903902), s.info.pc[2], 1e-12);
    try std.testing.expectEqual(@as(f64, 20), s.info.voltage_kv);
    try std.testing.expectEqual(@as(usize, 3600), s.background.len);
    const buf = try gpa.alloc(u8, 3 * 3600);
    defer gpa.free(buf);
    try s.read(276, 3, buf);
    var sum: u64 = 0;
    for (buf) |v| sum += v;
    try std.testing.expectEqual(@as(u64, 1571367), sum);
    // scattered cells equal the same cells read one at a time
    const some = try gpa.alloc(u8, 3 * 3600);
    defer gpa.free(some);
    try s.readCells(&.{ 3, 277, 4000 }, some);
    try s.read(277, 1, buf[0..3600]);
    try std.testing.expectEqualSlices(u8, buf[0..3600], some[3600..7200]);
    try s.read(4000, 1, buf[0..3600]);
    try std.testing.expectEqualSlices(u8, buf[0..3600], some[7200..]);
    try std.testing.expectError(error.CellsNotAscending, s.readCells(&.{ 5, 4 }, some[0..7200]));
}

test "detector mask defaults follow the acquisition format" {
    inline for (std.meta.tags(Format)) |format| {
        try std.testing.expectEqual(format != .h5_oxford, format.defaultMask());
    }
}

test "UP ANG scalar maps clean up on success, parse errors and allocation failures" {
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var raw: [42 + 6 * 80]u8 = @splat(0);
    std.mem.writeInt(u32, raw[0..4], 3, .little);
    std.mem.writeInt(u32, raw[4..8], 10, .little);
    std.mem.writeInt(u32, raw[8..12], 8, .little);
    std.mem.writeInt(u32, raw[12..16], 42, .little);
    std.mem.writeInt(u32, raw[17..21], 3, .little);
    std.mem.writeInt(u32, raw[21..25], 2, .little);
    std.mem.writeInt(u64, raw[26..34], @bitCast(@as(f64, 0.025)), .little);
    std.mem.writeInt(u64, raw[34..42], @bitCast(@as(f64, 0.05)), .little);
    const header = "# GRID: SqrGrid\n# XSTEP: .025\n# YSTEP: .05\n# NCOLS_ODD: 3\n# NCOLS_EVEN: 3\n# NROWS: 2\n";
    const records = "0 0 0 0 0 1 0 0\n0 0 0 .025 0 2 0 0\n0 0 0 .05 0 3 0 0\n0 0 0 0 .05 4 0 0\n0 0 0 .025 .05 5 0 0\n0 0 0 .05 .05 6 0 0\n";
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "scan.up1", .data = &raw });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "scan.ang", .data = header ++ records });
    const up = try tmp.dir.realPathFileAlloc(std.testing.io, "scan.up1", gpa);
    defer gpa.free(up);
    const ang = try tmp.dir.realPathFileAlloc(std.testing.io, "scan.ang", gpa);
    defer gpa.free(ang);
    const paths: []const []const u8 = &.{ up, ang };
    {
        const s = try Scan.open(gpa, paths, .{});
        defer s.close();
        try std.testing.expectEqual(@as(u64, 50), s.files[0].bytes_read);
        var values: [6]f32 = undefined;
        try s.readStoredOverview(&values);
        try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4, 5, 6 }, &values);
        try std.testing.expectEqual(@as(u64, 50), s.files[0].bytes_read);
    }
    const allocation_case = struct {
        fn run(allocator: Allocator, names: []const []const u8) !void {
            const s = try Scan.open(allocator, names, .{});
            s.close();
        }
    };
    try std.testing.checkAllAllocationFailures(gpa, allocation_case.run, .{paths});
    // Failure after IQ allocation and registration, before ownership is transferred.
    try std.testing.expectError(error.ScanShapeMismatch, Scan.open(gpa, paths, .{ .rows = 1, .cols = 6 }));
    try std.testing.expectError(error.DuplicateANGSidecar, Scan.open(gpa, &.{ up, ang, ang }, .{}));
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "scan.ang", .data = header ++ "0 0 0 0 0 1 0 0\n0 0 0 .05 0 3 0 0\n" });
    try std.testing.expectError(error.ANGCoordinatesNotRowMajor, Scan.open(gpa, paths, .{}));
}

test "a file's processed and unprocessed patterns, each with its own pixels and background" {
    // (after #15, by Tijmenvermeij: an Oxford acquisition written by the engine's HDF5 writer,
    // with both kinds, with one, with the other)
    const W = @import("io/hdf5_write.zig");
    const testing = std.testing;
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const i16_ = W.Type{ .class = .int, .size = 2 };
    const stores = [_]u32{ KIND_PROCESSED | KIND_UNPROCESSED, KIND_PROCESSED, KIND_UNPROCESSED };
    for (stores) |kinds| {
        var f = try W.File.init(gpa);
        defer f.deinit();
        const data = try f.path("1/EBSD/Data");
        const header = try f.path("1/EBSD/Header");
        _ = try f.dataset(header, "Y Cells", .{ .dtype = W.Type.u8_, .bytes = &.{1} });
        _ = try f.dataset(header, "X Cells", .{ .dtype = W.Type.u8_, .bytes = &.{2} });
        _ = try f.dataset(header, "Processed Static Background", .{ .dtype = W.Type.u8_, .dims = &.{ 1, 2 }, .bytes = &.{ 3, 4 } });
        _ = try f.dataset(header, "Unprocessed Static Background", .{ .dtype = i16_, .dims = &.{ 1, 2 }, .bytes = &.{ 0xff, 0xff, 0, 0x80 } });
        if (kinds & KIND_PROCESSED != 0) _ = try f.dataset(data, "Processed Patterns", .{ .dtype = W.Type.u8_, .dims = &.{ 2, 1, 2 }, .bytes = &.{ 70, 71, 72, 73 } });
        if (kinds & KIND_UNPROCESSED != 0) _ = try f.dataset(data, "Unprocessed Patterns", .{ .dtype = i16_, .dims = &.{ 2, 1, 2 }, .bytes = &.{ 0, 0x80, 0xff, 0x7f, 0xc9, 0xff, 7, 0 } });
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "scan.h5oina", .data = try f.bytes(arena.allocator()) });
        const path = try tmp.dir.realPathFileAlloc(testing.io, "scan.h5oina", gpa);
        defer gpa.free(path);
        for ([_]bool{ false, true }) |ask| {
            const scan = try Scan.open(gpa, &.{path}, .{ .unprocessed = ask });
            defer scan.close();
            try testing.expectEqual(kinds, scan.info.pattern_kinds);
            // (the kind asked for where both are stored, else the one there is)
            const raw = kinds == KIND_UNPROCESSED or (kinds != KIND_PROCESSED and ask);
            try testing.expectEqual(raw, scan.info.unprocessed);
            if (raw) {
                try testing.expectEqual(Pixel.f32, scan.info.pixel);
                try testing.expectEqualSlices(f32, &.{ -1, -32768 }, scan.background);
                var all: [16]u8 = undefined;
                try scan.read(0, 2, &all);
                for ([_]f32{ -32768, 32767, -55, 7 }, 0..) |want, i|
                    try testing.expectEqual(want, @as(f32, @bitCast(std.mem.readInt(u32, all[i * 4 ..][0..4], .little))));
                var cell: [8]u8 = undefined;
                try scan.readCells(&.{1}, &cell);
                try testing.expectEqualSlices(u8, all[8..], &cell);
            } else {
                try testing.expectEqual(Pixel.u8, scan.info.pixel);
                try testing.expectEqualSlices(f32, &.{ 3, 4 }, scan.background);
                var all: [4]u8 = undefined;
                try scan.read(0, 2, &all);
                try testing.expectEqualSlices(u8, &.{ 70, 71, 72, 73 }, &all);
            }
        }
    }
}

test "Bruker's patterns go where the beam was, and an EDAX hexagonal grid is refused" {
    const W = @import("io/hdf5_write.zig");
    const testing = std.testing;
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const Case = struct { x: []const u8, y: []const u8, names: [3][]const u8 = .{ "1/EBSD/Data", "X BEAM", "Y BEAM" }, want: ?[6]u8, rows: u8 = 2, cols: u8 = 3, factor: u8 = 0 };
    const raster = [_]u8{ 10, 11, 12, 13, 14, 15 };
    const many: [20]u8 = std.simd.iota(u8, 20);
    for ([_]Case{
        // acquired out of order; the same from a region of interest, and by a step of two
        .{ .x = &.{ 0, 2, 1, 1, 0, 2 }, .y = &.{ 0, 0, 0, 1, 1, 1 }, .want = .{ 10, 12, 11, 14, 13, 15 } },
        .{ .x = &.{ 5, 7, 6, 6, 5, 7 }, .y = &.{ 9, 9, 9, 10, 10, 10 }, .names = .{ "1/EBSD/SEM", "IX", "IY" }, .want = .{ 10, 12, 11, 14, 13, 15 } },
        .{ .x = &.{ 1, 5, 3, 3, 1, 5 }, .y = &.{ 0, 0, 0, 2, 2, 2 }, .names = .{ "1/SEM", "SEM IX", "SEM IY" }, .want = .{ 10, 12, 11, 14, 13, 15 } },
        .{ .x = &.{ 0, 1, 2, 0, 1, 2 }, .y = &.{ 0, 0, 0, 1, 1, 1 }, .want = raster },
        // no positions: the file's order, as before
        .{ .x = &.{ 1, 1, 1, 1, 1, 1 }, .y = &.{ 1, 1, 1, 1, 1, 1 }, .want = raster },
        .{ .x = &.{1}, .y = &.{1}, .want = raster },
        // a cell twice (and one without a pattern), one off the map, a position short
        .{ .x = &.{ 0, 1, 1, 0, 1, 2 }, .y = &.{ 0, 0, 0, 1, 1, 1 }, .want = null },
        .{ .x = &.{ 0, 1, 9, 0, 1, 2 }, .y = &.{ 0, 0, 0, 1, 1, 1 }, .want = null },
        .{ .x = &.{ 0, 1, 2, 0, 1 }, .y = &.{ 0, 0, 0, 1, 1 }, .want = null },
        // a step of two between rows or columns: the header's map step, else rows or columns missing
        .{ .x = &.{ 4, 6, 8, 4, 6, 8 }, .y = &.{ 2, 2, 2, 4, 4, 4 }, .rows = 200, .cols = 250, .factor = 2, .want = raster },
        .{ .x = &.{ 4, 6, 8, 4, 6, 8 }, .y = &.{ 2, 2, 2, 4, 4, 4 }, .rows = 200, .cols = 250, .want = null },
        .{ .x = &(.{ 0, 1, 2, 3, 4 } ** 4), .y = &.{ 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6 }, .rows = 8, .cols = 5, .want = null },
        .{ .x = &(.{ 0, 2, 4, 6, 8 } ** 4), .y = &.{ 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3 }, .rows = 4, .cols = 10, .want = null },
        .{ .x = &(.{ 0, 1, 2, 3, 4 } ** 2), .y = &.{ 0, 0, 0, 0, 0, 9, 9, 9, 9, 9 }, .rows = 20, .cols = 5, .want = null },
    }) |case| {
        var f = try W.File.init(gpa);
        defer f.deinit();
        const data = try f.path("1/EBSD/Data");
        const header = try f.path("1/EBSD/Header");
        _ = try f.dataset(header, "NROWS", .{ .dtype = W.Type.u8_, .bytes = &.{case.rows} });
        _ = try f.dataset(header, "NCOLS", .{ .dtype = W.Type.u8_, .bytes = &.{case.cols} });
        if (case.factor != 0) _ = try f.dataset(header, "MapStepFactor", .{ .dtype = W.Type.u8_, .bytes = &.{case.factor} });
        const pats = if (case.x.len > 6) many[0..case.x.len] else &raster;
        _ = try f.dataset(data, "RawPatterns", .{ .dtype = W.Type.u8_, .dims = &.{ pats.len, 1, 1 }, .bytes = pats });
        _ = try f.dataset(data, "RadonQuality", .{ .dtype = W.Type.u8_, .dims = &.{pats.len}, .bytes = pats });
        const at = try f.path(case.names[0]);
        _ = try f.dataset(at, case.names[1], .{ .dtype = W.Type.u8_, .dims = &.{case.x.len}, .bytes = case.x });
        _ = try f.dataset(at, case.names[2], .{ .dtype = W.Type.u8_, .dims = &.{case.y.len}, .bytes = case.y });
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "scan.h5", .data = try f.bytes(arena.allocator()) });
        const path = try tmp.dir.realPathFileAlloc(testing.io, "scan.h5", gpa);
        defer gpa.free(path);
        const want = case.want orelse {
            try testing.expectError(error.BrukerPositionsNotAFullGrid, Scan.open(gpa, &.{path}, .{}));
            continue;
        };
        const scan = try Scan.open(gpa, &.{path}, .{});
        defer scan.close();
        try testing.expectEqual(@as(u32, 2), scan.info.rows);
        try testing.expectEqual(@as(u32, 3), scan.info.cols);
        // (in the map's order already: no index, and so the plain reads)
        try testing.expectEqual(!std.mem.eql(u8, &want, &raster), scan.file_index.len != 0);
        var all: [6]u8 = undefined;
        try scan.read(0, 6, &all);
        try testing.expectEqualSlices(u8, &want, &all);
        var some: [3]u8 = undefined;
        try scan.readCells(&.{ 1, 3, 4 }, &some);
        try testing.expectEqualSlices(u8, &.{ want[1], want[3], want[4] }, &some);
        var quality: [6]f32 = undefined;
        try scan.readStoredOverview(&quality);
        for (want, quality) |a, b| try testing.expectEqual(@as(f32, @floatFromInt(a)), b);
    }
    for ([_][]const u8{ "SqrGrid", "HexGrid" }) |grid| {
        var f = try W.File.init(gpa);
        defer f.deinit();
        const header = try f.path("1/EBSD/Header");
        _ = try f.dataset(header, "nRows", .{ .dtype = W.Type.u8_, .bytes = &.{2} });
        _ = try f.dataset(header, "nColumns", .{ .dtype = W.Type.u8_, .bytes = &.{3} });
        _ = try f.text(header, "Grid Type", grid);
        _ = try f.dataset(try f.path("1/EBSD/Data"), "Pattern", .{ .dtype = W.Type.u8_, .dims = &.{ 6, 1, 1 }, .bytes = &raster });
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "scan.oh5", .data = try f.bytes(arena.allocator()) });
        const path = try tmp.dir.realPathFileAlloc(testing.io, "scan.oh5", gpa);
        defer gpa.free(path);
        if (grid[0] == 'H') {
            try testing.expectError(error.UnsupportedEDAXHexGrid, Scan.open(gpa, &.{path}, .{}));
        } else (try Scan.open(gpa, &.{path}, .{})).close();
    }
}

test "Oxford's detector orientation as the geometry's rotation, and back" {
    // an AZtec acquisition's (radians): 3.40° from the nominal (0, 90°, 0)
    const eu: rot.Vec3 = .{ 6.266744, 1.6277858, 6.2817445 };
    const r = oxfordDetectorRot(eu).?;
    const want = [_]f64{ 0.0163958, 0.05700002, -0.00097189 };
    for (want, r) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-6);
    const back = oxfordDetectorEuler(r);
    for (eu, back) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-6);
    // the nominal itself is no rotation, and angles far from it are not read
    for (oxfordDetectorRot(.{ 0, std.math.pi / 2.0, 0 }).?) |v| try std.testing.expectApproxEqAbs(0, v, 1e-12);
    try std.testing.expect(oxfordDetectorRot(.{ 0, std.math.degreesToRadians(20.0), 0 }) == null);
    // a detector tilted by 4° writes angles that, read back with no tilt, put the detector
    // where it was (h5oina.zig writes rotUntilted)
    const Geometry = @import("geometry.zig").Geometry;
    const g: Geometry = .{ .detector_tilt_deg = 4, .rot = r };
    const read: Geometry = .{ .rot = oxfordDetectorRot(oxfordDetectorEuler(g.rotUntilted())).? };
    for (g.rotation(), read.rotation()) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-9);
}
