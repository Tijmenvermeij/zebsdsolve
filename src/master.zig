//! A candidate phase: its master pattern on the sphere and everything derived from it once.
//!
//! Files: ebsdsim `.npz` (the fundamental sector plus the point group's operators, expanded
//! here to full hemispheres) and EMsoft / EMsoftOO master `.h5` (both hemispheres stored,
//! energies averaged with the Monte Carlo weights).
//!
//! The master is kept as two side × side Lambert sheets (lambert.zig), normalized to zero mean
//! and unit variance over the sphere, so every score computed from it is well scaled in f32.
//! `raw` is as loaded; the engine keeps what its filters make of it (one copy per pattern
//! resolution, baked on the GPU). `Harmonics` are computed on the host in f64 from such sheets.
const std = @import("std");
const rot = @import("rot.zig");
const sym = @import("sym.zig");
const sh = @import("sh.zig");
const lambert = @import("lambert.zig");
const File = @import("io/file.zig").File;
const Npz = @import("io/npz.zig").Npz;
const hdf5 = @import("io/hdf5.zig");
const crystal = @import("sim/crystal.zig");

const Allocator = std.mem.Allocator;

/// Cartesian axes of the stored master directions, established from the file
/// format's implementation, independently of the container/producer name.
pub const CrystalFrame = enum {
    unknown,
    x_a_z_cstar,

    pub fn label(self: CrystalFrame) []const u8 {
        return switch (self) {
            .unknown => "unknown",
            .x_a_z_cstar => "X||a,Z||c*",
        };
    }
};

/// Why the last master was refused (error.MasterRefused).
pub var last_why: []const u8 = "";
var why_buf: [320]u8 = undefined;

fn refuse(comptime fmt: []const u8, args: anytype) error{MasterRefused} {
    last_why = std.fmt.bufPrint(&why_buf, fmt, args) catch "the master pattern is not usable";
    return error.MasterRefused;
}

pub const Master = struct {
    gpa: Allocator,
    name: []u8,
    /// a,b,c in Angstrom; alpha,beta,gamma in degrees.
    lattice: ?[6]f64 = null,
    /// sheet edge in pixels
    side: u32,
    /// [north | south], side · side each, as loaded (normalized)
    raw: []f32,
    source_mean: f64 = 0,
    source_sd: f64 = 1,
    /// crystallographic point group (1–32), 0 when the file does not say
    point_group: u32 = 0,
    space_group: u32 = 0,
    laue: sym.Laue = .o,
    /// the proper rotations of the point group: what makes two orientations the same (the Laue
    /// class's own only for a crystal with a centre of symmetry). The kinds of group only: the
    /// axes they are about are the master's own, in `setting`
    rotation: sym.Laue = .o,
    voltage_kv: f64 = 0,
    /// "ebsdsim" or "emsoft"
    source: []const u8 = "",
    crystal_frame: CrystalFrame = .unknown,
    source_format_version: ?u32 = null,
    /// the point-group operators the master itself obeys (row-major 3 × 3 each), measured
    /// from the raw sheets by `measureSymmetry`; before that, the ones its file gives (or that
    /// its crystal implies), which are what is measured
    ops: []rot.Mat3 = &.{},
    /// its symmetry as measured, in its own crystal frame: the rotations every orientation is
    /// reduced by, and the frame they are about (`measureSymmetry`)
    setting: sym.Setting = .{},
    /// unfolded from a sector by `ops`, which therefore hold by construction
    unfolded: bool = false,

    /// File headers retain the declared phase class independently of the symmetry
    /// measured for native indexing. This derives metadata only; no operators change.
    pub fn exportLaue(self: *const Master) sym.Laue {
        if (sym.laueOfPointGroup(self.point_group)) |laue| return laue;
        if (sym.pointGroupOfSpaceGroup(self.space_group)) |pg| {
            if (sym.laueOfPointGroup(pg)) |laue| return laue;
        }
        return self.laue;
    }

    /// The rotations that leave this master unchanged, in its crystal frame: g · q and q are
    /// the same orientation (the same pattern) for these g, and only for these.
    pub fn rotations(self: *const Master) []const rot.Quat {
        return self.setting.rotations();
    }

    pub fn deinit(self: *Master) void {
        self.gpa.free(self.name);
        self.gpa.free(self.raw);
        self.gpa.free(self.ops);
    }

    /// Intensity of the raw master in direction `v`.
    fn rawAt(self: *const Master, v: rot.Vec3) f64 {
        const uv = lambert.sphereToSquare(v);
        return lambert.sample(if (v[2] >= 0) self.north(self.raw) else self.south(self.raw), self.side, uv[0], uv[1]);
    }

    /// The raw master averaged over a round Gaussian cap of 1.5 grid steps about `v`. It commutes
    /// with every rotation, and drops the detail too fine for the grid, which no two directions share.
    fn capAt(self: *const Master, v: rot.Vec3) f64 {
        const n = 32;
        const sigma = 1.5 * @sqrt(2 * std.math.pi) / @as(f64, @floatFromInt(self.side - 1));
        const a = rot.normalize(rot.cross(v, if (@abs(v[2]) < 0.9) .{ 0, 0, 1 } else .{ 1, 0, 0 }));
        const b = rot.cross(v, a);
        var sum: f64 = 0;
        for (0..n) |j| {
            const r = sigma * @sqrt(-2 * @log(1 - (@as(f64, @floatFromInt(j)) + 0.5) / n));
            const ph = @as(f64, @floatFromInt(j)) * 2.399963229728653; // the golden angle
            var w = v;
            for (&w, a, b) |*x, ak, bk| x.* += r * (@cos(ph) * ak + @sin(ph) * bk);
            sum += self.rawAt(rot.normalize(w));
        }
        return sum / n;
    }

    /// Correlation of the master with itself turned by `g`, over `dirs`.
    fn selfCorrelation(self: *const Master, dirs: []const rot.Vec3, g: rot.Mat3, comptime at_: fn (*const Master, rot.Vec3) f64) f64 {
        var sa: f64 = 0;
        var sb: f64 = 0;
        var saa: f64 = 0;
        var sbb: f64 = 0;
        var sab: f64 = 0;
        for (dirs) |d| {
            const a = at_(self, d);
            const b = at_(self, rot.matVec(g, d));
            sa += a;
            sb += b;
            saa += a * a;
            sbb += b * b;
            sab += a * b;
        }
        const n: f64 = @floatFromInt(dirs.len);
        return (sab - sa * sb / n) / @sqrt(@max((saa - sa * sa / n) * (sbb - sb * sb / n), 1e-300));
    }

    /// Find which point-group operators leave the raw master unchanged, by correlating it with
    /// itself over random directions, and from them its symmetry in its own setting. The
    /// candidates are the operators its file gives or its crystal implies (`ops` as loaded: in
    /// the master's own frame, whatever axes its crystal's are along) and the tables' for its
    /// Laue class in the standard setting, each rotation and each with an inversion; only
    /// those the intensities obey are kept. A filter that does not commute with the crystal's
    /// symmetry is followed by an average over exactly these, and orientations are reduced by
    /// their proper rotations. A master that shows less than the symmetry it declares is refused:
    /// it is not that crystal's, or not a good one.
    pub fn measureSymmetry(self: *Master) !void {
        const gpa = self.gpa;
        var found: std.ArrayList(rot.Mat3) = .empty;
        errdefer found.deinit(gpa);
        var prng = std.Random.DefaultPrng.init(12345);
        const r = prng.random();
        const n = 1500;
        const dirs = try gpa.alloc(rot.Vec3, n);
        defer gpa.free(dirs);
        for (dirs) |*d| {
            // uniform on the sphere
            const z = 2 * r.float(f64) - 1;
            const phi = 2 * std.math.pi * r.float(f64);
            const st = @sqrt(@max(0.0, 1 - z * z));
            d.* = .{ st * @cos(phi), st * @sin(phi), z };
        }
        const n_own = self.ops.len;
        const declares = self.point_group != 0 or n_own != 0;
        const want_laue = self.laue;
        const want_rotation = self.rotation;
        var cands: std.ArrayList(rot.Mat3) = .empty;
        defer cands.deinit(gpa);
        try cands.appendSlice(gpa, self.ops);
        for (sym.operators(self.laue)) |q| {
            const R = rot.toMat(q);
            for ([_]f64{ 1, -1 }) |sgn| {
                var g = R;
                for (&g) |*e| e.* *= sgn;
                try cands.append(gpa, g);
            }
        }
        for (cands.items, 0..) |g, ci| {
            var dup = false;
            for (found.items) |f| {
                var d: f64 = 0;
                for (0..9) |i| d += @abs(f[i] - g[i]);
                dup = dup or d < 1e-6;
            }
            if (dup) continue;
            // (its own operators also without the finest detail, which a coarse grid does not repeat
            // in equivalent directions; no other, so that a polar crystal gains none)
            const own = ci < n_own;
            const holds = (own and self.unfolded) or self.selfCorrelation(dirs, g, rawAt) > 0.97 or
                (own and self.selfCorrelation(dirs, g, capAt) > 0.97);
            if (holds) try found.append(gpa, g);
        }
        gpa.free(self.ops);
        self.ops = try found.toOwnedSlice(gpa);
        // (no crystallographic group in any setting: reduce by nothing, which is never wrong)
        self.setting = sym.settingOf(self.ops) orelse .{};
        self.laue = self.setting.laue;
        self.rotation = self.setting.rotation;
        // (more than it declares is no fault: a crystal may be close to a higher symmetry)
        const order = sym.operators(self.laue).len;
        const want_order = sym.operators(want_laue).len;
        const less = order < want_order or (order == want_order and self.laue != want_laue) or self.setting.n < sym.operators(want_rotation).len;
        if (declares and less) {
            const by_laue = self.laue != want_laue;
            return refuse("master {s} ({d} px) declares {s} but shows only {s}: use a better master, or declare the symmetry it has", .{
                self.name,                                                       self.side,
                if (by_laue) want_laue.name() else want_rotation.rotationName(), if (by_laue) self.laue.name() else self.rotation.rotationName(),
            });
        }
    }

    /// Refuse sheets with values that are no numbers, or with a hemisphere that has no pattern.
    fn checkSheets(self: *const Master) !void {
        for ([_][]const f32{ self.north(self.raw), self.south(self.raw) }, [_][]const u8{ "northern", "southern" }) |sheet, which| {
            var lo = std.math.inf(f32);
            var hi = -std.math.inf(f32);
            for (sheet) |v| {
                if (!std.math.isFinite(v)) return refuse("master {s} holds values that are not numbers", .{self.name});
                lo = @min(lo, v);
                hi = @max(hi, v);
            }
            if (!(hi - lo > 1e-3)) return refuse("master {s} has no pattern in its {s} hemisphere", .{ self.name, which });
        }
    }

    pub fn north(self: *const Master, sheets: []const f32) []const f32 {
        return sheets[0 .. @as(usize, self.side) * self.side];
    }

    pub fn south(self: *const Master, sheets: []const f32) []const f32 {
        return sheets[@as(usize, self.side) * self.side ..];
    }

    /// Intensity of `sheets` (this master's raw sheets, or a filtered copy) in crystal
    /// direction `v`.
    pub fn at(self: *const Master, sheets: []const f32, v: rot.Vec3) f64 {
        const uv = lambert.sphereToSquare(v);
        return lambert.sample(if (v[2] >= 0) self.north(sheets) else self.south(sheets), self.side, uv[0], uv[1]);
    }
};

/// Zero mean, unit variance over both sheets (the Lambert map is equal-area).
fn normalize(sheets: []f32) [2]f64 {
    var s: f64 = 0;
    for (sheets) |v| s += v;
    const mean = s / @as(f64, @floatFromInt(sheets.len));
    var ss: f64 = 0;
    for (sheets) |v| ss += (v - mean) * (v - mean);
    const sd = @sqrt(ss / @as(f64, @floatFromInt(sheets.len)));
    const k: f64 = if (sd > 0) 1 / sd else 1;
    for (sheets) |*v| v.* = @floatCast((v.* - mean) * k);
    return .{ mean, sd };
}

fn baseName(gpa: Allocator, path: []const u8) ![]u8 {
    var start: usize = 0;
    // the browser adapter's token for a picked file is "@<id>:<name>"
    if (path.len > 1 and path[0] == '@') {
        if (std.mem.indexOfScalar(u8, path, ':')) |c| start = c + 1;
    }
    for (path[start..], start..) |c, i| if (c == '/' or c == '\\') {
        start = i + 1;
    };
    var end = path.len;
    if (std.mem.lastIndexOfScalar(u8, path[start..], '.')) |d| end = start + d;
    return gpa.dupe(u8, path[start..end]);
}

/// Load a master pattern, by content: a ZIP is an ebsdsim .npz, HDF5 is EMsoft.
pub fn load(gpa: Allocator, path: []const u8) !Master {
    var f = try File.open(gpa, path);
    defer f.close();
    var sig: [4]u8 = undefined;
    try f.read(0, &sig);
    var m = if (std.mem.eql(u8, sig[0..2], "PK")) try loadEbsdsim(gpa, &f) else try loadEmsoft(gpa, &f);
    errdefer m.deinit();
    gpa.free(m.name);
    m.name = &.{};
    m.name = try baseName(gpa, path);
    try m.checkSheets();
    try m.measureSymmetry();
    return m;
}

fn metaNumber(json: []const u8, key: []const u8) ?f64 {
    var pat_buf: [64]u8 = undefined;
    const pat = std.fmt.bufPrint(&pat_buf, "\"{s}\":", .{key}) catch return null;
    const at = std.mem.indexOf(u8, json, pat) orelse return null;
    var p = at + pat.len;
    while (p < json.len and json[p] == ' ') p += 1;
    var e = p;
    while (e < json.len and (std.ascii.isDigit(json[e]) or json[e] == '.' or json[e] == '-' or json[e] == 'e' or json[e] == 'E' or json[e] == '+')) e += 1;
    return std.fmt.parseFloat(f64, json[p..e]) catch null;
}

/// Older ebsdsim versions wrote Python JSON's bare Infinity/NaN diagnostic values.
/// Normalize only complete tokens outside strings; phase fields still require finite numbers.
fn compatibleJson(gpa: Allocator, source: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var quoted = false;
    var escaped = false;
    var i: usize = 0;
    while (i < source.len) {
        const c = source[i];
        if (!quoted) {
            var replaced = false;
            for ([_][]const u8{ "-Infinity", "Infinity", "NaN" }) |token| {
                if (std.mem.startsWith(u8, source[i..], token)) {
                    const end = i + token.len;
                    if ((i == 0 or std.mem.indexOfScalar(u8, " \t\r\n[:,", source[i - 1]) != null) and
                        (end == source.len or std.mem.indexOfScalar(u8, " \t\r\n,]}", source[end]) != null))
                    {
                        try out.appendSlice(gpa, "null");
                        i = end;
                        replaced = true;
                        break;
                    }
                }
            }
            if (replaced) continue;
        }
        try out.append(gpa, c);
        if (quoted) {
            if (escaped) escaped = false else if (c == '\\') escaped = true else if (c == '"') quoted = false;
        } else if (c == '"') quoted = true;
        i += 1;
    }
    return out.toOwnedSlice(gpa);
}

/// A finite, nondegenerate metric. A missing or invalid cell does not prevent indexing.
pub fn validLattice(cell: [6]f64) bool {
    for (cell, 0..) |v, i| {
        if (!std.math.isFinite(v) or v <= 0 or (i >= 3 and v >= 180)) return false;
    }
    const ca = @cos(std.math.degreesToRadians(cell[3]));
    const cb = @cos(std.math.degreesToRadians(cell[4]));
    const cg = @cos(std.math.degreesToRadians(cell[5]));
    return 1 + 2 * ca * cb * cg - ca * ca - cb * cb - cg * cg > 1e-12;
}

fn ebsdsimLattice(gpa: Allocator, meta: []const u8) !?[6]f64 {
    const compatible = try compatibleJson(gpa, meta);
    defer gpa.free(compatible);
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, compatible, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const cell = parsed.value.object.get("cell") orelse return null;
    if (cell != .object) return null;
    var lattice: [6]f64 = undefined;
    const keys = [_][]const u8{ "a_angstrom", "b_angstrom", "c_angstrom", "alpha_deg", "beta_deg", "gamma_deg" };
    for (keys, 0..) |key, i| {
        const value = cell.object.get(key) orelse return null;
        lattice[i] = switch (value) {
            .integer => @floatFromInt(value.integer),
            .float => value.float,
            else => return null,
        };
    }
    return if (validLattice(lattice)) lattice else null;
}

const FrameInfo = struct { frame: CrystalFrame = .unknown, version: ?u32 = null, source: []const u8 = "ebsdsim" };

fn ebsdsimFrameInfo(gpa: Allocator, meta: []const u8) !FrameInfo {
    const compatible = try compatibleJson(gpa, meta);
    defer gpa.free(compatible);
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, compatible, .{}) catch return .{};
    defer parsed.deinit();
    if (parsed.value != .object) return .{};
    const format = parsed.value.object.get("format") orelse return .{};
    const version = parsed.value.object.get("format_version") orelse return .{};
    if (format != .string or !std.mem.eql(u8, format.string, "ebsdsim-master-pattern")) return .{};
    if (version != .integer or version.integer < 0 or version.integer > std.math.maxInt(u32)) return .{};
    const number: u32 = @intCast(version.integer);
    // ebsdsim v3 save.py writes Cartesian khat unchanged; crystal/build.py
    // defines the triangular direct structure matrix with X||a, Z||c*.
    // A producer name or an unverified archive version is insufficient.
    // (zebsdsolve's own: "source" in 0.2.9 and before, "engine" with the version since, "source"
    // then naming the CIF)
    const producer = parsed.value.object.get("source");
    const engine_name = parsed.value.object.get("engine");
    const native = (if (producer) |v| v == .string and std.mem.eql(u8, v.string, "zebsdsolve") else false) or
        (if (engine_name) |v| v == .string and std.mem.startsWith(u8, v.string, "zebsdsolve") else false);
    return .{ .version = number, .frame = if (number == 3) .x_a_z_cstar else .unknown, .source = if (native and number == 3) "zebsdsolve" else "ebsdsim" };
}

test "ebsdsim archive metadata identifies only source-verified crystal conventions" {
    const gpa = std.testing.allocator;
    const known = try ebsdsimFrameInfo(gpa, "{\"format\":\"ebsdsim-master-pattern\",\"format_version\":3}");
    try std.testing.expectEqual(CrystalFrame.x_a_z_cstar, known.frame);
    try std.testing.expectEqual(@as(?u32, 3), known.version);
    inline for (.{
        "{}",
        "{\"format\":\"ebsdsim-master-pattern\",\"format_version\":2}",
        "{\"format\":\"ebsdsim-master-pattern\",\"format_version\":4}",
        "{\"format\":\"other-master\",\"format_version\":3}",
        "{\"format\":\"ebsdsim-master-pattern\",\"format_version\":\"3\"}",
        "not json",
    }) |meta| try std.testing.expectEqual(CrystalFrame.unknown, (try ebsdsimFrameInfo(gpa, meta)).frame);
}

fn loadEbsdsim(gpa: Allocator, f: *File) !Master {
    return loadEbsdsimBy(gpa, f, true);
}

fn loadEbsdsimBy(gpa: Allocator, f: *File, by_grid: bool) !Master {
    var z = try Npz.open(gpa, f);
    defer z.deinit();
    var fs = (try z.array("fundamental_sector")) orelse (try z.array("integrated_fundamental_sector")) orelse return error.NotAMasterPattern;
    defer fs.deinit(gpa);
    var kij_a = (try z.array("fundamental_kij")) orelse return error.NotAMasterPattern;
    defer kij_a.deinit(gpa);
    var ops_a = (try z.array("pg_operators")) orelse return error.NotAMasterPattern;
    defer ops_a.deinit(gpa);
    var nrm_a = (try z.array("fs_normals")) orelse return error.NotAMasterPattern;
    defer nrm_a.deinit(gpa);
    var meta_a = try z.array("meta_json");
    defer if (meta_a) |*a| a.deinit(gpa);
    const meta: []const u8 = if (meta_a) |a| a.data else "";
    const frame_info = try ebsdsimFrameInfo(gpa, meta);

    // values per direction: energy 0 and site 0 are the integrated slices of format 2; the
    // legacy array is (direction, site)
    const n_k = kij_a.shape[0];
    const n_ops = ops_a.shape[0];
    const n_nrm = if (nrm_a.rank == 2) nrm_a.shape[0] else 0;
    // (the arrays' shapes against each other: a file whose arrays disagree is refused rather
    // than read past their ends)
    if (kij_a.count() != 3 * n_k or ops_a.count() != 9 * n_ops or nrm_a.rank == 2 and nrm_a.count() != 3 * n_nrm) return error.NotAMasterPattern;
    const vals = try gpa.alloc(f64, n_k);
    defer gpa.free(vals);
    if (fs.rank == 3) {
        if (fs.shape[2] != n_k) return error.NotAMasterPattern;
        for (0..n_k) |i| vals[i] = fs.at(i);
    } else {
        const n_sites = if (fs.rank == 2) fs.shape[1] else 1;
        if (fs.count() != n_k * n_sites) return error.NotAMasterPattern;
        for (0..n_k) |i| {
            var s: f64 = 0;
            for (0..n_sites) |j| s += fs.at(i * n_sites + j);
            vals[i] = s / @as(f64, @floatFromInt(n_sites));
        }
    }
    const kij = try gpa.alloc([3]i32, n_k);
    defer gpa.free(kij);
    var hw: usize = 0;
    for (0..n_k) |i| {
        for (0..3) |c| kij[i][c] = @intFromFloat(kij_a.at(i * 3 + c));
        hw = @max(hw, @as(usize, @intCast(@max(@abs(kij[i][0]), @abs(kij[i][1])))));
    }
    if (metaNumber(meta, "halfw")) |h| hw = @intFromFloat(h);
    const ops = try gpa.alloc(rot.Mat3, n_ops);
    defer gpa.free(ops);
    for (0..n_ops) |g| for (0..9) |e| {
        ops[g][e] = ops_a.at(g * 9 + e);
    };
    const normals = try gpa.alloc(rot.Vec3, n_nrm);
    defer gpa.free(normals);
    for (0..n_nrm) |i| normals[i] = .{ nrm_a.at(i * 3), nrm_a.at(i * 3 + 1), nrm_a.at(i * 3 + 2) };
    return fromSectorBy(gpa, vals, kij, hw, ops, normals, .{
        .point_group = if (metaNumber(meta, "pg_num")) |v| @intFromFloat(v) else 0,
        .space_group = if (metaNumber(meta, "space_group")) |v| @intFromFloat(v) else 0,
        .voltage_kv = metaNumber(meta, "voltage_kv") orelse 0,
        .lattice = try ebsdsimLattice(gpa, meta),
        .source = frame_info.source,
        .crystal_frame = frame_info.frame,
        .source_format_version = frame_info.version,
    }, by_grid);
}

/// (`lattice`: a, b, c in Å and α, β, γ in degrees, when known)
pub const SectorInfo = struct {
    point_group: u32 = 0,
    space_group: u32 = 0,
    voltage_kv: f64 = 0,
    lattice: ?[6]f64 = null,
    source: []const u8 = "ebsdsim",
    crystal_frame: CrystalFrame = .unknown,
    source_format_version: ?u32 = null,
};

/// A master from intensities on a point group's fundamental sector (ebsdsim's layout): `vals`
/// per direction, `kij` the Lambert pixel each is at (column, row from −hw, and the
/// hemisphere's sign), expanded to both hemispheres with the point group's operators: each
/// pixel takes the value of its symmetry-equivalent direction deepest inside the sector.
/// (The name is empty and the symmetry not yet measured: see `load`.)
pub fn fromSector(gpa: Allocator, vals: []const f64, kij: []const [3]i32, hw: usize, ops: []const rot.Mat3, normals: []const rot.Vec3, info: SectorInfo) !Master {
    return fromSectorBy(gpa, vals, kij, hw, ops, normals, info, true);
}

/// One of the square grid's own symmetries, which the equal-area map commutes with: x ↔ y,
/// then x ↦ −x, y ↦ −y, and z ↦ −z (the other sheet). As a matrix on directions:
/// diag(sx, sy, sz) times the swap or the identity.
const GridOp = struct {
    swap: bool,
    neg_x: bool,
    neg_y: bool,
    neg_z: bool,

    fn of(code: usize) GridOp {
        return .{ .swap = code & 1 != 0, .neg_x = code & 2 != 0, .neg_y = code & 4 != 0, .neg_z = code & 8 != 0 };
    }

    fn matrix(g: GridOp) rot.Mat3 {
        const sx: f64 = if (g.neg_x) -1 else 1;
        const sy: f64 = if (g.neg_y) -1 else 1;
        const sz: f64 = if (g.neg_z) -1 else 1;
        return if (g.swap) .{ 0, sx, 0, sy, 0, 0, 0, 0, sz } else .{ sx, 0, 0, 0, sy, 0, 0, 0, sz };
    }

    /// The pixel (sheet, row, column) whose direction is this operator's image of the given one's.
    fn pixel(g: GridOp, hemi: usize, row: usize, col: usize, last: usize) usize {
        var r = row;
        var c = col;
        if (g.swap) {
            r = col;
            c = row;
        }
        if (g.neg_x) c = last - c;
        if (g.neg_y) r = last - r;
        const h = if (g.neg_z) 1 - hemi else hemi;
        return (h * (last + 1) + r) * (last + 1) + c;
    }
};

fn fromSectorBy(gpa: Allocator, vals: []const f64, kij: []const [3]i32, hw: usize, ops: []const rot.Mat3, normals: []const rot.Vec3, info: SectorInfo, by_grid: bool) !Master {
    const side = 2 * hw + 1;
    const plane = side * side;

    // the stored sector on each hemisphere's grid, with which pixels are stored
    const sec = try gpa.alloc(f32, 2 * plane);
    defer gpa.free(sec);
    const has = try gpa.alloc(bool, 2 * plane);
    defer gpa.free(has);
    @memset(sec, 0);
    @memset(has, false);
    var needs_south = false;
    for (kij, vals) |k, v| {
        const ix: i64 = @as(i64, k[0]) + @as(i64, @intCast(hw));
        const iy: i64 = @as(i64, k[1]) + @as(i64, @intCast(hw));
        if (ix < 0 or iy < 0 or ix >= side or iy >= side) continue;
        const south = k[2] <= 0;
        needs_south = needs_south or south;
        const at = (if (south) plane else 0) + @as(usize, @intCast(iy)) * side + @as(usize, @intCast(ix));
        sec[at] = @floatCast(v);
        has[at] = true;
    }

    const sheets = try gpa.alloc(f32, 2 * plane);
    errdefer gpa.free(sheets);
    const eps = 1.0 / @as(f64, @floatFromInt(@max(hw, 1)));
    const last: f64 = @floatFromInt(side - 1);
    // the grid's symmetries that are the crystal's too (m-3m has all sixteen): a pixel such an
    // operator takes to an earlier one has that one's value, the representative of the same
    // orbit, and is copied from it rather than looked up again
    var grid: [16]GridOp = undefined;
    var n_grid: usize = 0;
    if (by_grid) for (1..16) |code| {
        const M = GridOp.of(code).matrix();
        for (ops) |g| {
            var d: f64 = 0;
            for (0..9) |e| d += @abs(g[e] - M[e]);
            if (d < 1e-6) {
                grid[n_grid] = GridOp.of(code);
                n_grid += 1;
                break;
            }
        }
    };
    for (0..2) |hemi| for (0..side) |row| for (0..side) |col| {
        const here = (hemi * side + row) * side + col;
        const first = for (grid[0..n_grid]) |g| {
            if (g.pixel(hemi, row, col, side - 1) < here) break false;
        } else true;
        if (!first) continue;
        const x = 2 * @as(f64, @floatFromInt(col)) / last - 1;
        const y = 2 * @as(f64, @floatFromInt(row)) / last - 1;
        const d = lambert.squareToSphere(x, y, hemi == 1);
        // the symmetry-equivalent direction deepest inside the stored sector
        var rep = d;
        var best: f64 = -std.math.inf(f64);
        var best_in = false;
        for (ops) |g| {
            const t = rot.matVec(g, d);
            var margin: f64 = std.math.inf(f64);
            for (normals) |n| margin = @min(margin, rot.dot(t, n));
            const inside = margin >= -eps;
            if ((inside and !best_in) or (inside == best_in and margin > best)) {
                best = margin;
                best_in = inside;
                rep = t;
            }
            if (normals.len == 0) break;
        }
        const south = rep[2] < 0 and needs_south;
        const uv = lambert.sphereToSquare(rep);
        sheets[hemi * plane + row * side + col] = sampleStored(sec[(if (south) plane else 0)..][0..plane], has[(if (south) plane else 0)..][0..plane], side, uv[0], uv[1]) orelse
            return refuse("the master's stored directions and operators leave part of the sphere empty", .{});
    };
    // the rest from the first pixel of their orbit under those operators (looked up above)
    if (n_grid > 0) for (0..2) |hemi| for (0..side) |row| for (0..side) |col| {
        const here = (hemi * side + row) * side + col;
        var at = here;
        for (grid[0..n_grid]) |g| at = @min(at, g.pixel(hemi, row, col, side - 1));
        if (at != here) sheets[here] = sheets[at];
    };
    const source_moments = normalize(sheets);

    var m: Master = .{
        .gpa = gpa,
        .name = try gpa.dupe(u8, ""),
        .side = @intCast(side),
        .raw = sheets,
        .source_mean = source_moments[0],
        .source_sd = source_moments[1],
        .source = info.source,
        .crystal_frame = info.crystal_frame,
        .source_format_version = info.source_format_version,
        .point_group = info.point_group,
        .space_group = info.space_group,
        .voltage_kv = info.voltage_kv,
    };
    errdefer gpa.free(m.name);
    m.lattice = info.lattice;
    if (m.point_group == 0 and m.space_group != 0) m.point_group = sym.pointGroupOfSpaceGroup(m.space_group) orelse 0;
    m.laue = sym.laueOfPointGroup(m.point_group) orelse laueFromOperators(ops);
    m.rotation = sym.rotationsOfPointGroup(m.point_group) orelse m.laue;
    // the operators the sector was unfolded with: the master's own, in its own frame (what
    // measureSymmetry tests)
    m.ops = try gpa.dupe(rot.Mat3, ops);
    m.unfolded = normals.len != 0;
    return m;
}

/// Bilinear over the stored pixels only (weights renormalized), so the sector's edge does not
/// blend with pixels outside it; the nearest stored pixel when none of the four is stored;
/// null when there is none near.
fn sampleStored(sheet: []const f32, has: []const bool, side: usize, x: f64, y: f64) ?f32 {
    const last: f64 = @floatFromInt(side - 1);
    const fj = @min(@max((x + 1) * 0.5 * last, 0.0), last);
    const fi = @min(@max((y + 1) * 0.5 * last, 0.0), last);
    const c0: usize = @intFromFloat(@floor(fj));
    const r0: usize = @intFromFloat(@floor(fi));
    const c1 = @min(c0 + 1, side - 1);
    const r1 = @min(r0 + 1, side - 1);
    const tj = fj - @as(f64, @floatFromInt(c0));
    const ti = fi - @as(f64, @floatFromInt(r0));
    const idx = [4]usize{ r0 * side + c0, r0 * side + c1, r1 * side + c0, r1 * side + c1 };
    const wts = [4]f64{ (1 - ti) * (1 - tj), (1 - ti) * tj, ti * (1 - tj), ti * tj };
    var acc: f64 = 0;
    var wsum: f64 = 0;
    for (idx, wts) |i, w| if (has[i]) {
        acc += w * sheet[i];
        wsum += w;
    };
    if (wsum > 1e-9) return @floatCast(acc / wsum);
    // search outward for a stored pixel
    const ci: i64 = @intFromFloat(@round(fi));
    const cj: i64 = @intFromFloat(@round(fj));
    var r: i64 = 1;
    while (r < 8) : (r += 1) {
        var di: i64 = -r;
        while (di <= r) : (di += 1) {
            var dj: i64 = -r;
            while (dj <= r) : (dj += 1) {
                const ii = ci + di;
                const jj = cj + dj;
                if (ii < 0 or jj < 0 or ii >= side or jj >= side) continue;
                const k = @as(usize, @intCast(ii)) * side + @as(usize, @intCast(jj));
                if (has[k]) return sheet[k];
            }
        }
    }
    return null;
}

/// The Laue class from a point group's matrices, when its number is not given: by the order of
/// its rotation group and whether it has a four-fold or a three-fold axis along z or a body
/// diagonal.
fn laueFromOperators(ops: []const rot.Mat3) sym.Laue {
    var n_rot: usize = 0;
    var has4 = false;
    var has3z = false;
    var has3d = false;
    var seen: [64]rot.Mat3 = undefined;
    for (ops) |g0| {
        var g = g0;
        if (rot.det(g) < 0) for (&g) |*e| {
            e.* = -e.*;
        };
        var dup = false;
        for (seen[0..n_rot]) |s| {
            var d: f64 = 0;
            for (0..9) |i| d += @abs(s[i] - g[i]);
            if (d < 1e-6) dup = true;
        }
        if (dup or n_rot == seen.len) continue;
        seen[n_rot] = g;
        n_rot += 1;
        const tr = g[0] + g[4] + g[8];
        if (@abs(tr - 1) < 1e-6) has4 = true; // 90° rotation
        if (@abs(tr) < 1e-6) { // 120° rotation
            if (@abs(g[8] - 1) < 1e-6) has3z = true else has3d = true;
        }
    }
    return switch (n_rot) {
        1 => .c1,
        2 => .c2,
        3 => .c3,
        4 => if (has4) .c4 else .d2,
        6 => if (has3z and !has4) (if (hasSixfold(seen[0..n_rot])) sym.Laue.c6 else .d3) else .d3,
        8 => .d4,
        12 => if (has3d) .t else .d6,
        24 => .o,
        else => .c1,
    };
}

fn hasSixfold(rots: []const rot.Mat3) bool {
    for (rots) |g| if (@abs(g[0] + g[4] + g[8] - 2) < 1e-6) return true; // 60° rotation
    return false;
}

fn loadEmsoft(gpa: Allocator, f: *File) !Master {
    var h = hdf5.Hdf5.open(gpa, f) catch return error.NotAMasterPattern;
    const nh_addr = (try h.find("EMData/EBSDmaster/mLPNH")) orelse (try h.find("EMData/TKDmaster/mLPNH")) orelse (try h.find("EMData/ECPmaster/mLPNH")) orelse return error.NotAMasterPattern;
    const dir: []const u8 = if ((try h.find("EMData/EBSDmaster/mLPNH")) != null) "EMData/EBSDmaster" else if ((try h.find("EMData/TKDmaster/mLPNH")) != null) "EMData/TKDmaster" else "EMData/ECPmaster";
    var path_buf: [64]u8 = undefined;
    const sh_addr = (try h.find(try std.fmt.bufPrint(&path_buf, "{s}/mLPSH", .{dir}))) orelse nh_addr;

    var nh = try h.dataset(nh_addr);
    defer nh.deinit(gpa);
    if (nh.rank < 2) return error.NotAMasterPattern;
    const side: usize = @intCast(nh.dims[nh.rank - 1]);
    if (nh.dims[nh.rank - 2] != side) return error.NotAMasterPattern;
    const plane = side * side;
    // leading axes: (atom sets, energies) or (energies)
    const n_e: usize = if (nh.rank >= 3) @intCast(nh.dims[nh.rank - 3]) else 1;
    const n_set: usize = if (nh.rank >= 4) @intCast(nh.dims[nh.rank - 4]) else 1;

    // energy weights: Monte Carlo counts per energy bin, when they match the master's bins
    const wts = try gpa.alloc(f64, n_e);
    defer gpa.free(wts);
    @memset(wts, 1);
    if (try h.find("EMData/MCOpenCL/accum_e")) |acc_addr| {
        var acc = try h.dataset(acc_addr);
        defer acc.deinit(gpa);
        if (acc.rank == 3 and acc.dims[2] == n_e and acc.dtype.size != 0) {
            const es: usize = acc.dtype.size;
            const raw = try gpa.alloc(u8, @intCast(acc.elements() * es));
            defer gpa.free(raw);
            try h.readAll(&acc, raw);
            @memset(wts, 0);
            const n: usize = @intCast(acc.elements());
            for (0..n) |i| wts[i % n_e] += try hdf5.toF64(acc.dtype, raw[i * es ..][0..es]);
            var total: f64 = 0;
            for (wts) |w| total += w;
            if (total <= 0) @memset(wts, 1);
        }
    }

    const sheets = try gpa.alloc(f32, 2 * plane);
    errdefer gpa.free(sheets);
    const acc = try gpa.alloc(f64, plane);
    defer gpa.free(acc);
    for ([_]u64{ nh_addr, sh_addr }, 0..) |addr, hemi| {
        var ds = try h.dataset(addr);
        defer ds.deinit(gpa);
        if (ds.elements() != nh.elements()) return refuse("the master's two hemispheres differ in size", .{});
        const es: usize = ds.dtype.size;
        const raw = try gpa.alloc(u8, @intCast(ds.elements() * es));
        defer gpa.free(raw);
        try h.readAll(&ds, raw);
        @memset(acc, 0);
        for (0..n_set) |s| for (0..n_e) |e| {
            const base = (s * n_e + e) * plane;
            for (0..plane) |i| acc[i] += wts[e] * try hdf5.toF64(ds.dtype, raw[(base + i) * es ..][0..es]);
        };
        for (0..plane) |i| sheets[hemi * plane + i] = @floatCast(acc[i]);
    }
    const source_moments = normalize(sheets);

    var m: Master = .{
        .gpa = gpa,
        .name = try gpa.dupe(u8, ""),
        .side = @intCast(side),
        .raw = sheets,
        .source_mean = source_moments[0],
        .source_sd = source_moments[1],
        .source = "emsoft",
        .crystal_frame = .x_a_z_cstar,
    };
    errdefer gpa.free(m.name);
    if (try h.find("CrystalData/LatticeParameters")) |a| {
        var values: [7]f64 = undefined;
        if ((h.numbers(a, &values) catch 0) == 6) {
            var cell = values[0..6].*;
            for (cell[0..3]) |*v| v.* *= 10; // EMsoft lengths are nm; ANG/CTF use Angstrom.
            if (validLattice(cell)) m.lattice = cell;
        }
    }
    if (try h.find("CrystalData/SpaceGroupNumber")) |a| m.space_group = @intFromFloat(h.number(a) catch 0);
    if (try h.find("NMLparameters/MCCLNameList/EkeV")) |a| m.voltage_kv = h.number(a) catch 0;
    m.point_group = sym.pointGroupOfSpaceGroup(m.space_group) orelse 0;
    m.laue = sym.laueOfPointGroup(m.point_group) orelse .c1;
    m.rotation = sym.rotationsOfPointGroup(m.point_group) orelse m.laue;
    // the point group's operators as the crystal's own axes have them (EMsoft's frame: a along x,
    // c* along z), for measureSymmetry to test; the standard tables' alone when the cell is not known
    if (m.lattice) |cell| if (m.space_group != 0) {
        // (a monoclinic or orthorhombic group given to another crystal's cell keeps its own axes)
        const axes = if (m.space_group >= 3 and m.space_group <= 74) crystal.constrained(m.space_group, cell) else cell;
        if (m.space_group >= 143 and m.space_group <= 167 and cell[3] == cell[5] and cell[5] != 90)
            return refuse("the master's trigonal crystal is on rhombohedral axes: simulate it on hexagonal axes", .{});
        m.ops = crystal.pointGroupOps(gpa, m.space_group, axes) catch &.{};
        errdefer gpa.free(m.ops);
        try checkAtoms(gpa, &h, m.space_group, cell);
    };
    return m;
}

/// Refuse an EMsoft master simulated with atoms on top of each other: coordinates of the other
/// origin choice or of another space group, which give a pattern of a crystal that is not there.
fn checkAtoms(gpa: Allocator, h: *hdf5.Hdf5, space_group: u32, cell: [6]f64) !void {
    const max_sites = 64;
    const z_addr = (try h.find("CrystalData/Atomtypes")) orelse return;
    const xyz_addr = (try h.find("CrystalData/AtomData")) orelse return;
    var z: [max_sites]f64 = undefined;
    const n = h.numbers(z_addr, &z) catch return;
    // x, y, z, occupancy and B, a row each
    var data: [5 * max_sites]f64 = undefined;
    var ds = h.dataset(xyz_addr) catch return;
    defer ds.deinit(gpa);
    if (n == 0 or ds.rank != 2 or ds.dims[0] != 5 or ds.dims[1] != n) return;
    if ((h.numbers(xyz_addr, &data) catch return) != 5 * n) return;
    var sites: [max_sites]crystal.Site = undefined;
    for (sites[0..n], 0..) |*s, i| s.* = .{
        .z = if (z[i] >= 1 and z[i] < 120) @intFromFloat(z[i]) else return,
        .xyz = .{ data[i], data[n + i], data[2 * n + i] },
        .occupancy = data[3 * n + i],
    };
    const second = if (try h.find("CrystalData/SpaceGroupSetting")) |a| (h.number(a) catch 1) == 2 else false;
    const near = (crystal.closestPair(gpa, space_group, second, cell, sites[0..n]) catch return) orelse return;
    if (near.distance < crystal.closest_atoms) return refuse("the master's crystal is wrong: atoms {d:.2} Å apart (space group {d}, setting {d})", .{ near.distance, space_group, @as(u32, if (second) 2 else 1) });
}

// ── harmonics ──

/// The master's spherical-harmonic side, for one correlation bandwidth L.
pub const Harmonics = struct {
    L: u32,
    rules: sh.Rules,
    /// coefficients of the band-limited, zero-mean master and of its square (pairCount(L) each)
    f: []sh.Complex,
    f2: []sh.Complex,

    pub fn deinit(self: *Harmonics, gpa: Allocator) void {
        gpa.free(self.f);
        gpa.free(self.f2);
    }

    /// Analyze `sheets` (the master, filtered) on a Gauss–Legendre grid fine enough that
    /// nothing in the image aliases below L, then square the band-limited master on a grid that
    /// holds its square exactly.
    pub fn init(gpa: Allocator, m: *const Master, sheets: []const f32, L: u32) !Harmonics {
        const nt: u32 = @max(4 * L, 512);
        var grid = try sh.Grid.init(gpa, L, nt, 2 * nt);
        defer grid.deinit(gpa);
        const samples = try gpa.alloc(f64, grid.points());
        defer gpa.free(samples);
        for (0..grid.n_theta) |y| for (0..grid.n_phi) |j| {
            samples[y * grid.n_phi + j] = m.at(sheets, grid.direction(y, j));
        };
        const np = sh.pairCount(L);
        const f = try gpa.alloc(sh.Complex, np);
        errdefer gpa.free(f);
        try grid.analyze(gpa, samples, f);
        f[0] = .{ 0, 0 };
        const rules = sh.Rules.detect(L, f, 1e-5);
        // what the symmetry forbids is noise from interpolation: drop it
        for (0..L) |mm| for (mm..L) |l| {
            if (!rules.allows(@intCast(l), @intCast(mm))) f[sh.pair(L, @intCast(mm), @intCast(l))] = .{ 0, 0 };
        };

        var g2 = try sh.Grid.init(gpa, L, 2 * L, 4 * L);
        defer g2.deinit(gpa);
        const s2 = try gpa.alloc(f64, g2.points());
        defer gpa.free(s2);
        try g2.synthesize(gpa, f, s2);
        for (s2) |*v| v.* *= v.*;
        const f2 = try gpa.alloc(sh.Complex, np);
        errdefer gpa.free(f2);
        try g2.analyze(gpa, s2, f2);
        return .{ .L = L, .rules = rules, .f = f, .f2 = f2 };
    }
};

/// The largest power of two dividing the master's rotational order about z: the factor by
/// which the correlation's c axis shrinks (FFT lengths stay powers of two).
pub fn foldOf(rules: sh.Rules) u32 {
    return switch (rules.n_fold) {
        4 => 4,
        2, 6 => 2,
        else => 1,
    };
}

/// The master weights the spectrum kernel reads: W[((μ + μmax) · L + l) · L + k] =
/// i^{−m} f̃_{l,m} d^l_{k,m}(π/2), m = fold · μ, for k in [0, L) (interleaved re, im as f32; zero
/// where l < max(k, |m|)). k runs innermost because the kernel's neighbouring invocations hold
/// neighbouring k: they then read neighbouring words.
pub fn weights(gpa: Allocator, L: u32, coef: []const sh.Complex, tab: []const f64, fold: u32) ![]f32 {
    const mu_max = (L - 1) / fold;
    const mc = 2 * mu_max + 1;
    const out = try gpa.alloc(f32, @as(usize, L) * mc * L * 2);
    @memset(out, 0);
    for (0..L) |k| for (0..mc) |mi| {
        const mu: i64 = @as(i64, @intCast(mi)) - @as(i64, mu_max);
        const m: i64 = mu * @as(i64, fold);
        const am: u32 = @intCast(@abs(m));
        // i^{−m}
        const ph: sh.Complex = switch (@mod(-m, 4)) {
            0 => .{ 1, 0 },
            1 => .{ 0, 1 },
            2 => .{ -1, 0 },
            else => .{ 0, -1 },
        };
        var l: u32 = @max(@as(u32, @intCast(k)), am);
        while (l < L) : (l += 1) {
            const c = sh.signedCoef(L, coef, l, m);
            const d = sh.dHalfPi(tab, L, l, @intCast(k), m);
            const at = ((mi * L + l) * L + k) * 2;
            out[at] = @floatCast((c[0] * ph[0] - c[1] * ph[1]) * d);
            out[at + 1] = @floatCast((c[0] * ph[1] + c[1] * ph[0]) * d);
        }
    };
    return out;
}

test "a master's grid symmetries copy what the lookup gives" {
    // nickel (m-3m: all sixteen of the grid's symmetries) and GaN (6mm: those of them it has),
    // expanded by the operators alone and with the grid's copies: the same sheets
    const gpa = std.testing.allocator;
    for ([_][]const u8{ "testdata/nickel/Ni_master_20kV.npz", "testdata/gan/GaN_master_20kV.npz" }) |path| {
        var f = File.open(gpa, path) catch |e| switch (e) {
            error.FileNotFound => return error.SkipZigTest, // run from the repo root
            else => return e,
        };
        defer f.close();
        var a = try loadEbsdsimBy(gpa, &f, true);
        defer a.deinit();
        var b = try loadEbsdsimBy(gpa, &f, false);
        defer b.deinit();
        var worst: f32 = 0;
        for (a.raw, b.raw) |x, y| worst = @max(worst, @abs(x - y));
        try std.testing.expect(worst < 1e-5);
    }
}

test "a master whose arrays disagree in shape is refused" {
    // two directions, but their indices two to a row, or the sector's values one short
    const testing = std.testing;
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const eye: [9]f32 = .{ 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    const vals: [2]f32 = .{ 1, 2 };
    const kij: [6]i32 = .{ 0, 0, 1, 1, 0, 1 };
    for ([_][2]usize{ .{ 2, 2 }, .{ 1, 3 } }) |bad| {
        var w = @import("io/npz_write.zig").Writer.init(gpa);
        defer w.deinit();
        try w.addSlice("fundamental_sector", f32, &.{bad[0]}, vals[0..bad[0]]);
        try w.addSlice("fundamental_kij", i32, &.{ 2, bad[1] }, kij[0 .. 2 * bad[1]]);
        try w.addSlice("pg_operators", f32, &.{ 1, 3, 3 }, &eye);
        try w.addSlice("fs_normals", f32, &.{ 0, 3 }, &.{});
        const bytes = try w.finish();
        defer gpa.free(bytes);
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "bad.npz", .data = bytes });
        const path = try tmp.dir.realPathFileAlloc(testing.io, "bad.npz", gpa);
        defer gpa.free(path);
        var f = try File.open(gpa, path);
        defer f.close();
        try testing.expectError(error.NotAMasterPattern, loadEbsdsimBy(gpa, &f, true));
    }
}

test "a master that shows less than it declares, or has no usable values, is refused" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const side = 65;
    var m: Master = .{ .gpa = gpa, .name = try gpa.dupe(u8, "m"), .side = side, .raw = try gpa.alloc(f32, 2 * side * side), .point_group = 32, .space_group = 225, .laue = .o, .rotation = .o };
    defer m.deinit();
    // x⁴ + y⁴ + c·z⁴: m-3m for c = 1, 4/mmm for any other
    const fill = struct {
        fn f(sheets: []f32, c: f64) void {
            for (0..2) |h| for (0..side) |i| for (0..side) |j| {
                const l: f64 = side - 1;
                const v = lambert.squareToSphere(2 * @as(f64, @floatFromInt(j)) / l - 1, 2 * @as(f64, @floatFromInt(i)) / l - 1, h == 1);
                sheets[(h * side + i) * side + j] = @floatCast(v[0] * v[0] * v[0] * v[0] + v[1] * v[1] * v[1] * v[1] + c * v[2] * v[2] * v[2] * v[2]);
            };
            _ = normalize(sheets);
        }
    }.f;
    fill(m.raw, 1);
    try m.checkSheets();
    try m.measureSymmetry();
    try testing.expectEqual(sym.Laue.o, m.laue);
    fill(m.raw, 3);
    try testing.expectError(error.MasterRefused, m.measureSymmetry());
    try testing.expect(std.mem.indexOf(u8, last_why, "declares m-3m but shows only 4/mmm") != null);
    // the same sheets, declared as what they are
    gpa.free(m.ops);
    m.ops = &.{};
    m.point_group = 15;
    m.space_group = 123;
    m.laue = .d4;
    m.rotation = .d4;
    try m.measureSymmetry();
    try testing.expectEqual(sym.Laue.d4, m.laue);
    m.raw[7] = std.math.nan(f32);
    try testing.expectError(error.MasterRefused, m.checkSheets());
    @memset(m.raw[side * side ..], 0);
    m.raw[7] = 0;
    try testing.expectError(error.MasterRefused, m.checkSheets());
    try testing.expect(std.mem.indexOf(u8, last_why, "southern") != null);
}

test "a sector that leaves part of the sphere empty is refused" {
    const eye: rot.Mat3 = .{ 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    const vals = [_]f64{ 1, 2 };
    const kij = [_][3]i32{ .{ 0, 0, 1 }, .{ 1, 0, 1 } };
    try std.testing.expectError(error.MasterRefused, fromSector(std.testing.allocator, &vals, &kij, 32, &.{eye}, &.{}, .{}));
}

test "GaN's master is reduced by its own six rotations about c" {
    const gpa = std.testing.allocator;
    var m = load(gpa, "testdata/gan/GaN_master_20kV.npz") catch |e| switch (e) {
        error.FileNotFound => return error.SkipZigTest, // run from the repo root
        else => return e,
    };
    defer m.deinit();
    // 6mm: its rotations 6, its Laue class 6/mmm; the mirrors hold, the inversion does not
    // (a dynamical master breaks Friedel's law)
    try std.testing.expectEqual(sym.Laue.c6, m.setting.rotation);
    try std.testing.expectEqual(sym.Laue.d6, m.setting.laue);
    try std.testing.expectEqual(@as(usize, 6), m.rotations().len);
    try std.testing.expectEqual(@as(usize, 12), m.ops.len);
    try std.testing.expectApproxEqAbs(@as(f64, 1), @abs(rot.qapply(m.setting.frame, .{ 0, 0, 1 })[2]), 1e-9);
    // every rotation it reduces by leaves it unchanged (correlated over the sphere)
    var prng = std.Random.DefaultPrng.init(7);
    const r = prng.random();
    for (m.rotations()) |g| {
        var sxy: f64 = 0;
        var sxx: f64 = 0;
        var syy: f64 = 0;
        for (0..2000) |_| {
            const z = 2 * r.float(f64) - 1;
            const phi = 2 * std.math.pi * r.float(f64);
            const st = @sqrt(@max(0.0, 1 - z * z));
            const v: rot.Vec3 = .{ st * @cos(phi), st * @sin(phi), z };
            const a = m.at(m.raw, v);
            const b = m.at(m.raw, rot.qapply(g, v));
            sxy += a * b;
            sxx += a * a;
            syy += b * b;
        }
        try std.testing.expect(sxy / @sqrt(sxx * syy) > 0.97);
    }
}

test "the nickel master expands to a symmetric, normalized sphere" {
    const gpa = std.testing.allocator;
    var m = load(gpa, "testdata/nickel/Ni_master_20kV.npz") catch |e| switch (e) {
        error.FileNotFound => return error.SkipZigTest, // run from the repo root
        else => return e,
    };
    defer m.deinit();
    try std.testing.expectEqual(@as(u32, 501), m.side);
    try std.testing.expectEqual(@as(u32, 32), m.point_group);
    try std.testing.expectEqual(sym.Laue.o, m.laue);
    try std.testing.expectEqualStrings("Ni_master_20kV", m.name);
    try std.testing.expectEqual(@as(usize, 48), m.ops.len);
    // its orientations reduced by 432 about the tables' own axes
    try std.testing.expectEqual(sym.Laue.o, m.setting.rotation);
    try std.testing.expectEqual(@as(usize, 24), m.rotations().len);
    try std.testing.expectApproxEqAbs(@as(f64, 1), @abs(rot.qapply(m.setting.frame, .{ 0, 0, 1 })[2]), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 20), m.voltage_kv, 1e-9);
    var s: f64 = 0;
    var ss: f64 = 0;
    for (m.raw) |v| {
        s += v;
        ss += @as(f64, v) * v;
    }
    const n: f64 = @floatFromInt(m.raw.len);
    try std.testing.expectApproxEqAbs(@as(f64, 0), s / n, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f64, 1), ss / n, 1e-3);
    // m-3m: the same intensity in every equivalent direction (to the image's interpolation)
    const v = rot.normalize(.{ 0.31, 0.52, 0.80 });
    const ref = m.at(m.raw, v);
    for (sym.operators(.o)) |g| {
        try std.testing.expectApproxEqAbs(ref, m.at(m.raw, rot.qapply(g, v)), 0.05);
        try std.testing.expectApproxEqAbs(ref, m.at(m.raw, rot.scale(rot.qapply(g, v), -1)), 0.05);
    }
    // and the harmonics see that symmetry
    var hm = try Harmonics.init(gpa, &m, m.raw, 24);
    defer hm.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 4), hm.rules.n_fold);
    try std.testing.expect(hm.rules.mirror and hm.rules.inversion);
    try std.testing.expect(sh.power(24, hm.f) > 0.05);
}

test "export class uses declarations without changing native measured symmetry" {
    var m: Master = .{ .gpa = std.testing.allocator, .name = &.{}, .raw = &.{}, .side = 0, .point_group = 3, .space_group = 225, .laue = .c1 };
    try std.testing.expectEqual(sym.Laue.c2, m.exportLaue());
    try std.testing.expectEqual(sym.Laue.c1, m.laue);
    m.point_group = 0;
    m.space_group = 3;
    try std.testing.expectEqual(sym.Laue.c2, m.exportLaue());
    m.space_group = 0;
    try std.testing.expectEqual(sym.Laue.c1, m.exportLaue());
}
