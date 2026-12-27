//! The detector's pixel mask: which stored pixels of every pattern carry no signal, found on
//! the host from the patterns alone. A stored static background is not asked: it is often taken
//! elsewhere (on another specimen, without the shadow), and its dim corners are no shadow. The
//! map, or a region of it (settings mask_region_*), is cut into up to 4 × 4 tiles, fewer when it
//! is small, and up to 64 patterns of each, spread over it, are averaged (tileCells, Averages).
//! Two kinds (settings mask_dead, mask_shadow):
//!
//!   dead      pixels at or below 0 in the sum of the tiles' averages, of all their patterns: a
//!             direct detector's gaps between its chips (Bruker's eWarp: rows and columns 50–52
//!             of 103, 0 in every pattern), dead pixels
//!   shadow    a shadow cast on the detector from its border, told from the light's own fall
//!             toward the corners by its steep edge. In each tile (the shadow moves with the
//!             beam) the average, less its hot pixels (a 3 × 3 median) and smoothed (a Gaussian
//!             of 1.5 pixels; the dead pixels left out of both), is `sm`, and its logarithm L.
//!             The envelope V(p) = max over q of L(q) − λ · |p − q| is the light a pixel would
//!             have if the light never fell faster than λ. The shadow's rim is where sm lies
//!             below `level` × its 95th percentile in the circular mask and below `drop` × that
//!             envelope; the shadow is the rim and what the bright pixels do not reach without
//!             crossing it, in regions that reach the pattern's edge (dead pixels pass on the
//!             edge): not a dark patch inside. Regions of zeros wider than a gap (blackRegions)
//!             are rim too. The mask is the union of the tiles' shadows.
//!
//!             Only bright patterns are averaged for it. Beside the specimen most are dark, and
//!             the few that are not come from walls and edges under shadows of their own, which
//!             the union would take over. A pattern's brightness is the 95th percentile of its
//!             pixels (every second row and column). A pattern under `BRIGHT` of the lit ones'
//!             median is left out, the lit ones being those above `LIT` of the 95th percentile
//!             over the patterns read (the median, so that a strip or a phase much brighter than
//!             the rest does not leave the rest out), and a tile with fewer than an eighth of its
//!             patterns left is passed over. Where no tile
//!             has as many, or a brightness is below 0, all the patterns are averaged
//!             (Averages.gate).
//!
//! Known limits: light that falls very steeply of itself near a rim, much faster there than over
//! the rest of the pattern, can be taken for a shadow, and so can dark bands at the pattern's
//! edge where they are as strong (contrast-stretched patterns of a single crystal).
//!
//! The dead pixels are grown by `dead_grow` stored pixels (0: as they are) and the shadow by
//! `grow` (its edge is soft), each by a disc of that radius. A tile whose shadow would leave
//! less than half of the circle is passed over. Where the union would, the shadow is dropped and
//! the dead pixels alone are masked (a level set too high); where they alone would, nothing is
//! masked. A reduced level takes a pixel as valid only when every stored pixel it covers is.
//!
//! The mask is the same for every pattern of a scan: 1 the pixel counts, 0 it does not.
const std = @import("std");
const reduce = @import("reduce.zig");

pub const Options = struct {
    dead: bool = false,
    shadow: bool = false,
    /// the shadow lies below this fraction of a tile's smoothed average's 95th percentile
    level: f64 = 0.5,
    /// stored pixels the shadow is grown by
    grow: u32 = 1,
    /// stored pixels the dead pixels are grown by
    dead_grow: u32 = 0,
    /// the circular mask: centre (row, col) and squared radius in stored pixels (≤ 0: none)
    circle: [3]f32 = .{ 0, 0, 0 },
    /// the smoothing's deviation, pixels
    sigma: f64 = 1.5,
    /// the least share of the circle left valid for the mask (or a tile's shadow) to be applied
    least: f64 = 0.5,
    /// λ, how fast the light may fall of itself: at least this much of its logarithm over the
    /// pattern's smaller side (a pattern evenly lit has a median slope near 0, which allows none)
    slope: f64 = 3,
    /// and at least this many times the average's median slope: a hump of light is as steep as
    /// that nowhere on the detector (a Gaussian's slope grows with the distance from its middle,
    /// and half the pixels lie further out than 0.4 of the side), a shadow's edge is
    slope_ratio: f64 = 2,
    /// the rim's light against the envelope's: the edge of a shadow half as bright as what is
    /// beside it passes, the bands of an average (some 10 % of the light) do not
    drop: f64 = 0.8,
    /// the light is held to this fraction of the 95th percentile, for its logarithm
    floor: f64 = 1e-3,
};

/// The map's tiles along each side, the cells averaged in a tile, and the fewest a tile holds:
/// with a handful of patterns the noise in a dim corner is as steep as a shadow's edge.
const TILES = 4;
const TILE_CELLS = 64;
const TILE_LEAST = 32;
/// The least brightness of a pattern in the shadow's averages, against the median of the scan's lit
/// ones, those above `LIT` of its 95th percentile; and the share of a tile's patterns that have to
/// pass, one in so many (a few patterns' shadows and bands do not average out).
const BRIGHT = 0.5;
const LIT = 0.2;
const TILE_SHARE = 8;
/// About the most pixels of a pattern its brightness is taken from.
const BRIGHT_PIXELS = 8192;

/// The cells the tiles' averages are taken over, ascending, and each one's tile (row-major).
pub const TileCells = struct {
    cells: [MOST]u64 = undefined,
    tile: [MOST]u8 = undefined,
    n: usize = 0,
    tiles: u32 = 0,

    pub const MOST = TILES * TILES * TILE_CELLS;
};

/// The tiles down and across a map: from one, a tile's longer side is split for as long as every
/// tile keeps 32 cells, up to 4 × 4; the shorter once the longer is in 4, where 8 cells are left
/// along it (a narrow strip says no more in parts).
fn tileGrid(rows: u64, cols: u64) [2]u64 {
    var tr: u64 = 1;
    var tc: u64 = 1;
    while (tr < TILES or tc < TILES) {
        const longer = rows * tc > cols * tr;
        const down = tr < TILES and (longer or tc == TILES);
        const nr = tr + @intFromBool(down);
        const nc = tc + @intFromBool(!down);
        if ((rows / nr) * (cols / nc) < TILE_LEAST) break;
        if (down != longer and (if (down) rows / nr else cols / nc) < 8) break;
        tr = nr;
        tc = nc;
    }
    return .{ tr, tc };
}

/// The tiles (tileGrid) of a region of a map `map_cols` wide (x, y, width and height in cells,
/// within the map), and in each a lattice of up to 64 cells (8 × 8, or longer where the tile is
/// narrow), each at the centre of its share; all of a tile that has no more.
pub fn tileCells(map_cols: u32, region: [4]u32) TileCells {
    var out: TileCells = .{};
    if (region[2] == 0 or region[3] == 0) return out;
    const cols: u64 = region[2];
    const rows: u64 = region[3];
    const tr, const tc = tileGrid(rows, cols);
    out.tiles = @intCast(tr * tc);
    const widest = (cols + tc - 1) / tc;
    for (0..@intCast(tr)) |a| {
        const r0 = (a * rows + tr - 1) / tr;
        const nr = ((a + 1) * rows + tr - 1) / tr - r0;
        // (the rows are the same in every tile across, so the cells come out ascending)
        const gr: u64 = if (nr <= 8) nr else @min(nr, @as(u64, TILE_CELLS) / @min(8, widest));
        for (0..@intCast(gr)) |i| {
            const r = r0 + (2 * i + 1) * nr / (2 * gr);
            for (0..@intCast(tc)) |b| {
                const c0 = (b * cols + tc - 1) / tc;
                const nc = ((b + 1) * cols + tc - 1) / tc - c0;
                const gc: u64 = @min(nc, @as(u64, TILE_CELLS) / gr);
                for (0..@intCast(gc)) |j| {
                    out.cells[out.n] = (region[1] + r) * map_cols + region[0] + c0 + (2 * j + 1) * nc / (2 * gc);
                    out.tile[out.n] = @intCast(a * tc + b);
                    out.n += 1;
                }
            }
        }
    }
    return out;
}

/// The averages the mask is found from, taken in one pass over the tiles' cells, or two: the
/// first is over all of them (add), which gives the dead pixels and each pattern's brightness;
/// `gate` leaves in `cells` those that have to be read again, the bright ones of the tiles that
/// have others too, for a second (add); then `finish`. No pattern is held.
pub const Averages = struct {
    /// the cells of the pass at hand
    cells: TileCells,
    h: u32,
    w: u32,
    /// the tiles' averages back to back (h × w each); after `finish`, of the tiles used alone
    refs: []f32,
    /// after `gate`: the sum of the tiles' averages over all their patterns
    all: []f64,
    /// patterns read in the first pass, and those in the averages in `refs`
    read: usize,
    kept: usize = 0,
    /// tiles in `refs`
    used: usize = 0,
    /// false: no tile had enough bright patterns, and all are averaged
    gated: bool = true,
    /// the patterns' brightness, in the first pass's order
    bright: [TileCells.MOST]f32 = @splat(0),
    count: [TILES * TILES]u32 = @splat(0),
    use: [TILES * TILES]bool = @splat(true),
    first: bool = true,

    pub fn init(gpa: std.mem.Allocator, cells: TileCells, h: u32, w: u32) !Averages {
        const px = @as(usize, h) * w;
        const refs = try gpa.alloc(f32, px * cells.tiles);
        errdefer gpa.free(refs);
        @memset(refs, 0);
        return .{ .cells = cells, .h = h, .w = w, .refs = refs, .all = try gpa.alloc(f64, px), .read = cells.n };
    }

    pub fn deinit(self: *Averages, gpa: std.mem.Allocator) void {
        gpa.free(self.refs);
        gpa.free(self.all);
    }

    /// The pattern of the k-th of `cells`. (Summed as f32: 64 patterns of 16 bits a tile add up
    /// exactly.)
    pub fn add(self: *Averages, k: usize, pattern: []const f64) void {
        const at = self.cells.tile[k];
        for (self.tileOf(at), pattern) |*a, v| a.* += @floatCast(v);
        self.count[at] += 1;
        if (self.first) self.bright[k] = brightness(pattern, self.h, self.w);
    }

    fn tileOf(self: *Averages, t: usize) []f32 {
        const px = self.all.len;
        return self.refs[t * px ..][0..px];
    }

    fn divide(self: *Averages, t: usize) void {
        for (self.tileOf(t)) |*a| a.* /= @floatFromInt(self.count[t]);
    }

    /// After the first pass: the sums over all the patterns, and `cells` cut to those a second
    /// one has to add (none: finish as it is).
    pub fn gate(self: *Averages) void {
        const tiles = self.cells.tiles;
        const n = self.cells.n;
        for (0..tiles) |t| self.divide(t);
        for (self.all, 0..) |*a, p| {
            a.* = 0;
            for (0..tiles) |t| a.* += self.refs[t * self.all.len + p];
        }
        self.first = false;
        self.cells.n = 0;
        self.kept = n;
        // (a brightness below 0 says that the stored 0 is not where there is no light: a ratio
        // of two means nothing then)
        var sorted = self.bright;
        std.mem.sort(f32, sorted[0..n], {}, std.sort.asc(f32));
        if (n == 0 or sorted[0] < 0) return;
        const top = sorted[95 * (n - 1) / 100];
        var dark: usize = 0;
        while (sorted[dark] < LIT * top) dark += 1;
        const least = BRIGHT * sorted[dark + (n - 1 - dark) / 2];
        var pass: [TILES * TILES]u32 = @splat(0);
        for (self.bright[0..n], self.cells.tile[0..n]) |b, t| pass[t] += @intFromBool(b >= least);
        var any = false;
        for (self.use[0..tiles], pass[0..tiles], self.count[0..tiles]) |*u, k, of| {
            u.* = k * TILE_SHARE >= of;
            any = any or u.*;
        }
        if (!any) {
            self.gated = false;
            self.use = @splat(true);
            return;
        }
        self.kept = 0;
        for (0..tiles) |t| if (self.use[t]) {
            self.kept += pass[t];
        };
        for (0..n) |k| {
            const t = self.cells.tile[k];
            if (!self.use[t] or pass[t] == self.count[t] or !(self.bright[k] >= least)) continue;
            self.cells.cells[self.cells.n] = self.cells.cells[k];
            self.cells.tile[self.cells.n] = t;
            self.cells.n += 1;
        }
        for (0..tiles) |t| if (self.use[t] and pass[t] != self.count[t]) {
            @memset(self.tileOf(t), 0);
            self.count[t] = 0;
        };
    }

    /// After the last pass: `refs` cut to the averages of the tiles used, in their order.
    pub fn finish(self: *Averages, gpa: std.mem.Allocator) !void {
        var again: [TILES * TILES]bool = @splat(false);
        for (self.cells.tile[0..self.cells.n]) |t| again[t] = true;
        for (0..self.cells.tiles) |t| {
            if (again[t]) self.divide(t);
            if (!self.use[t]) continue;
            if (t != self.used) @memcpy(self.tileOf(self.used), self.tileOf(t));
            self.used += 1;
        }
        self.refs = try gpa.realloc(self.refs, self.used * self.all.len);
    }
};

/// A pattern's brightness: the 95th percentile over every second row and column (fewer of a large
/// pattern), what is no number left out; 0 where nothing is.
fn brightness(pattern: []const f64, h: u32, w: u32) f32 {
    var step: usize = 2;
    while ((h / step + 1) * (w / step + 1) > BRIGHT_PIXELS) step += 1;
    var some: [BRIGHT_PIXELS]f32 = undefined;
    var n: usize = 0;
    var r: usize = 0;
    while (r < h) : (r += step) {
        var c: usize = 0;
        while (c < w) : (c += step) {
            const v = pattern[r * w + c];
            if (!std.math.isFinite(v)) continue;
            some[n] = @floatCast(v);
            n += 1;
        }
    }
    return if (n == 0) 0 else nth(some[0..n], 95 * (n - 1) / 100);
}

/// The k-th smallest (from 0), by Hoare's selection; the values change places.
fn nth(v: []f32, k: usize) f32 {
    var lo: usize = 0;
    var hi: usize = v.len - 1;
    while (lo < hi) {
        const pivot = v[lo + (hi - lo) / 2];
        var i = lo;
        var j = hi;
        while (true) {
            while (v[i] < pivot) i += 1;
            while (v[j] > pivot) j -= 1;
            if (i >= j) break;
            std.mem.swap(f32, &v[i], &v[j]);
            i += 1;
            j -= 1;
        }
        // (up to j nothing is above the pivot, past it nothing below)
        if (k <= j) hi = j else lo = j + 1;
    }
    return v[k];
}

pub const Found = struct {
    /// h × w: 1 the pixel counts, 0 masked (all 1 when not applied); the caller frees
    valid: []u8,
    /// pixels found dead, in the shadow (black ones among them, dead or not), and masked in all
    /// after growing
    dead: usize = 0,
    shadow: usize = 0,
    masked: usize = 0,
    /// the share of the circle's pixels left valid (or that would be, when not applied)
    left: f64 = 1,
    /// false: less than `least` of the circle would be left, and nothing is masked
    applied: bool = true,
    /// true: with the shadow, less than `least` of the circle would be left (`left_shadow`), and
    /// the shadow was dropped (`shadow` still counts what was found)
    shadow_dropped: bool = false,
    left_shadow: f64 = 1,
    /// the tiles the shadow was sought in, and those that gave it (the others: no light, or a
    /// shadow that would leave less than `least` of the circle)
    tiles: usize = 0,
    tiles_used: usize = 0,
};

fn inCircle(c: [3]f32, r: usize, col: usize) bool {
    if (c[2] <= 0) return true;
    const dr = @as(f64, @floatFromInt(r)) - c[0];
    const dc = @as(f64, @floatFromInt(col)) - c[1];
    return dr * dr + dc * dc <= c[2];
}

/// The mask from the averages of the map's tiles, back to back in `refs`, each h × w
/// (row-major). `all`: the sum of all the tiles' averages, for the dead pixels (null: of `refs`).
pub fn detect(gpa: std.mem.Allocator, all: ?[]const f64, refs: []const f32, h: u32, w: u32, o: Options) !Found {
    const n = @as(usize, h) * w;
    std.debug.assert(n > 0 and refs.len > 0 and refs.len % n == 0);
    const valid = try gpa.alloc(u8, n);
    errdefer gpa.free(valid);
    @memset(valid, 1);
    var out: Found = .{ .valid = valid, .tiles = refs.len / n };
    if (!o.dead and !o.shadow) return out;
    // dead: at or below 0 over all the tiles (or not a finite number)
    const dead = try gpa.alloc(bool, n);
    defer gpa.free(dead);
    const sums = try gpa.alloc(f64, n);
    defer gpa.free(sums);
    for (dead, sums, 0..) |*d, *s, p| {
        var sum: f64 = 0;
        if (all) |a| {
            sum = a[p];
        } else for (0..out.tiles) |t| sum += refs[t * n + p];
        d.* = !(sum > 0 and std.math.isFinite(sum));
        s.* = sum;
    }
    const masked = try gpa.alloc(bool, n);
    defer gpa.free(masked);
    @memset(masked, false);
    if (o.dead) {
        for (dead) |d| out.dead += @intFromBool(d);
        growInto(valid, dead, h, w, o.dead_grow);
    }
    if (o.shadow) {
        const one = try gpa.alloc(bool, n);
        defer gpa.free(one);
        const black = try blackRegions(gpa, sums, dead, h, w, o.floor);
        defer gpa.free(black);
        for (0..out.tiles) |t| {
            if (!try tileShadow(gpa, refs[t * n ..][0..n], dead, black, h, w, o, one)) continue;
            out.tiles_used += 1;
            for (masked, one) |*m, s| m.* = m.* or s;
        }
        for (masked) |m| out.shadow += @intFromBool(m);
    }
    growInto(valid, masked, h, w, o.grow);
    tally(&out, o.circle, h, w);
    if (out.left < o.least and out.shadow > 0) {
        // without the shadow: the dead pixels alone
        out.shadow_dropped = true;
        out.left_shadow = out.left;
        @memset(valid, 1);
        if (o.dead) growInto(valid, dead, h, w, o.dead_grow);
        tally(&out, o.circle, h, w);
    }
    if (out.left < o.least) {
        out.applied = false;
        @memset(valid, 1);
    }
    return out;
}

/// The dead pixels that lie in a black region rather than in a gap or alone: a shadow stored as 0,
/// a black frame, the corners about a round screen. Those are what a box of no light covers, of a
/// side of 9 % of the pattern's smaller one (at least 9 pixels; the eWarp's gaps are 3 % wide),
/// where the outside of the image is taken as black (but the box holds as many of its pixels as
/// its side is long: a dead pixel in the corner is alone). A pixel under `floor` × the mean light
/// is black for this, so that a stray count in a black region does not break it up. The caller
/// frees.
fn blackRegions(gpa: std.mem.Allocator, sums: []const f64, dead: []const bool, h: u32, w: u32, floor: f64) ![]bool {
    const half: usize = @max(4, @as(usize, @min(h, w)) * 45 / 1000);
    const side = 2 * half + 1;
    var light: f64 = 0;
    var live: f64 = 0;
    for (sums, dead) |s, d| if (!d) {
        light += s;
        live += 1;
    };
    const least = floor * light / @max(live, 1);
    const out = try gpa.alloc(bool, sums.len);
    errdefer gpa.free(out);
    for (out, sums, dead) |*b, s, d| b.* = !d and s > least;
    // the boxes without a lit pixel, by their centres, which lie up to `half` outside the image
    const lit = try Counts.init(gpa, out, h, w);
    defer lit.deinit(gpa);
    const ch = h + 2 * half;
    const cw = w + 2 * half;
    const clear = try gpa.alloc(bool, ch * cw);
    defer gpa.free(clear);
    for (0..ch) |r| for (0..cw) |c| {
        const r0 = r -| 2 * half;
        const c0 = c -| 2 * half;
        const r1 = @min(r + 1, h);
        const c1 = @min(c + 1, w);
        clear[r * cw + c] = (r1 - r0) * (c1 - c0) >= side and lit.in(r0, c0, r1, c1) == 0;
    };
    const boxes = try Counts.init(gpa, clear, ch, cw);
    defer boxes.deinit(gpa);
    for (0..h) |r| for (0..w) |c| {
        out[r * w + c] = dead[r * w + c] and boxes.in(r, c, r + side, c + side) != 0;
    };
    return out;
}

/// How many are set in any box of an image, from its summed-area table.
const Counts = struct {
    sum: []u32,
    w: usize,

    fn init(gpa: std.mem.Allocator, set: []const bool, h: usize, w: usize) !Counts {
        const sum = try gpa.alloc(u32, (h + 1) * (w + 1));
        @memset(sum[0 .. w + 1], 0);
        for (0..h) |r| {
            var row: u32 = 0;
            sum[(r + 1) * (w + 1)] = 0;
            for (0..w) |c| {
                row += @intFromBool(set[r * w + c]);
                sum[(r + 1) * (w + 1) + c + 1] = sum[r * (w + 1) + c + 1] + row;
            }
        }
        return .{ .sum = sum, .w = w + 1 };
    }

    fn deinit(self: Counts, gpa: std.mem.Allocator) void {
        gpa.free(self.sum);
    }

    /// Over rows r0 to r1 and columns c0 to c1, the ends not included.
    fn in(self: Counts, r0: usize, c0: usize, r1: usize, c1: usize) u32 {
        return self.sum[r1 * self.w + c1] + self.sum[r0 * self.w + c0] - self.sum[r0 * self.w + c1] - self.sum[r1 * self.w + c0];
    }
};

/// The shadow in one tile's average (`out`: h × w); false when the tile says nothing: no light
/// in it, or a shadow that would leave less than `least` of the circle. The dead pixels are left
/// out of the filters and the percentile, black regions (blackRegions) with them, so that they
/// darken no pixel beside them; but those are part of the shadow where they reach the edge, stop
/// the light and carry a shadow behind them.
fn tileShadow(gpa: std.mem.Allocator, ref: []const f32, dead: []const bool, black: []const bool, h: u32, w: u32, o: Options, out: []bool) !bool {
    const n = ref.len;
    const sm = blk: {
        const med = try gpa.alloc(f32, n);
        defer gpa.free(med);
        median3(ref, dead, h, w, med);
        break :blk try smooth(gpa, med, dead, h, w, o.sigma);
    };
    defer gpa.free(sm);
    var vals: std.ArrayList(f32) = .empty;
    defer vals.deinit(gpa);
    try vals.ensureTotalCapacityPrecise(gpa, n);
    // the 95th percentile over the circle's live pixels
    for (0..h) |r| for (0..w) |c| {
        const p = r * w + c;
        if (!dead[p] and inCircle(o.circle, r, c) and !std.math.isNan(sm[p])) vals.appendAssumeCapacity(sm[p]);
    };
    if (vals.items.len == 0) return false;
    std.mem.sort(f32, vals.items, {}, std.sort.asc(f32));
    const p95: f64 = vals.items[@intFromFloat(@floor(0.95 * @as(f64, @floatFromInt(vals.items.len - 1))))];
    if (!(p95 > 0)) return false;
    // the light's logarithm, and its slope's median over the live pixels
    const L = try gpa.alloc(f64, n);
    defer gpa.free(L);
    for (L, sm) |*l, v| l.* = if (std.math.isNan(v)) std.math.nan(f64) else @log(@max(v, o.floor * p95));
    vals.clearRetainingCapacity();
    for (0..h) |r| for (0..w) |c| {
        const p = r * w + c;
        if (dead[p]) continue;
        const g = std.math.hypot(slopeAt(L, p, r, h, w), slopeAt(L, p, c, w, 1));
        if (!std.math.isNan(g)) vals.appendAssumeCapacity(@floatCast(g));
    };
    var median: f64 = 0;
    if (vals.items.len != 0) {
        std.mem.sort(f32, vals.items, {}, std.sort.asc(f32));
        const k = vals.items.len;
        median = 0.5 * (@as(f64, vals.items[(k - 1) / 2]) + vals.items[k / 2]);
    }
    const side: f64 = @floatFromInt(@min(h, w));
    const V = try gpa.dupe(f64, L);
    defer gpa.free(V);
    envelope(V, h, w, @max(o.slope / side, o.slope_ratio * median));
    // the rim (black regions with it; of the other pixels none that no live one lies near, NaN),
    // and the bright pixels
    const rim = try gpa.alloc(bool, n);
    defer gpa.free(rim);
    const lit = try gpa.alloc(bool, n);
    defer gpa.free(lit);
    @memset(lit, false);
    var stack: std.ArrayList(u32) = .empty;
    defer stack.deinit(gpa);
    const below = -@log(o.drop);
    for (rim, lit, sm, L, V, dead, black, 0..) |*m, *b, v, l, e, d, k, p| {
        const dark = v < o.level * p95;
        m.* = k or (dark and e - l > below);
        if (!dark and !d and !std.math.isNan(v)) {
            b.* = true;
            try stack.append(gpa, @intCast(p));
        }
    }
    // what they reach without crossing the rim is lit (gaps and lone dead pixels pass)
    while (stack.pop()) |p| for (neighbours(p, h, w)) |q_| if (q_) |q| {
        if (lit[q] or rim[q]) continue;
        lit[q] = true;
        try stack.append(gpa, q);
    };
    for (out, lit, dead, black) |*s, l, d, k| s.* = !l and (!d or k);
    try keepFromEdge(gpa, out, dead, h, w, &stack);
    var total: usize = 0;
    var taken: usize = 0;
    for (0..h) |r| for (0..w) |c| {
        if (!inCircle(o.circle, r, c)) continue;
        total += 1;
        taken += @intFromBool(out[r * w + c] and !dead[r * w + c]);
    };
    return @as(f64, @floatFromInt(total - taken)) >= o.least * @as(f64, @floatFromInt(total));
}

/// The 4 neighbours of a pixel (null: outside the image).
fn neighbours(p: u32, h: u32, w: u32) [4]?u32 {
    const r = p / w;
    const c = p % w;
    return .{
        if (r > 0) p - w else null,
        if (r + 1 < h) p + w else null,
        if (c > 0) p - 1 else null,
        if (c + 1 < w) p + 1 else null,
    };
}

/// Keep of `set` what reaches the pattern's edge through itself (dead pixels pass on the edge
/// only: gaps that cross the detector must not carry a shadow inwards).
fn keepFromEdge(gpa: std.mem.Allocator, set: []bool, dead: []const bool, h: u32, w: u32, stack: *std.ArrayList(u32)) !void {
    const seen = try gpa.alloc(bool, set.len);
    defer gpa.free(seen);
    @memset(seen, false);
    stack.clearRetainingCapacity();
    for (0..h) |r| for (0..w) |c| {
        if (r != 0 and r + 1 != h and c != 0 and c + 1 != w) continue;
        const p = r * w + c;
        if (set[p] or dead[p]) {
            seen[p] = true;
            try stack.append(gpa, @intCast(p));
        }
    };
    while (stack.pop()) |p| for (neighbours(p, h, w)) |q_| if (q_) |q| {
        // (the edge's own pixels are all seen already)
        if (seen[q] or !set[q]) continue;
        seen[q] = true;
        try stack.append(gpa, q);
    };
    for (set, seen) |*s, k| s.* = s.* and k;
}

/// The derivative of `a` along one axis at pixel `p`, `at` of `len` along it, `stride` apart:
/// central, one-sided at the image's edges.
fn slopeAt(a: []const f64, p: usize, at: usize, len: usize, stride: usize) f64 {
    if (len < 2) return 0;
    const lo = if (at > 0) p - stride else p;
    const hi = if (at + 1 < len) p + stride else p;
    return (a[hi] - a[lo]) / @as(f64, if (at > 0 and at + 1 < len) 2 else 1);
}

/// In place, V(p) = max over q of V(q) − `fall` · |p − q|, distances by steps of 1 and √2
/// (a chamfer distance transform, which one sweep each way makes whole); NaN gives nothing.
fn envelope(V: []f64, h: u32, w: u32, fall: f64) void {
    const inf = std.math.inf(f64);
    for (V) |*v| {
        if (std.math.isNan(v.*)) v.* = -inf;
    }
    const a = fall;
    const b = fall * @sqrt(2.0);
    for (0..h) |r| for (0..w) |c| {
        const p = r * w + c;
        var m = V[p];
        if (c > 0) m = @max(m, V[p - 1] - a);
        if (r > 0) {
            m = @max(m, V[p - w] - a);
            if (c > 0) m = @max(m, V[p - w - 1] - b);
            if (c + 1 < w) m = @max(m, V[p - w + 1] - b);
        }
        V[p] = m;
    };
    var p = V.len;
    while (p > 0) {
        p -= 1;
        const r = p / w;
        const c = p % w;
        var m = V[p];
        if (c + 1 < w) m = @max(m, V[p + 1] - a);
        if (r + 1 < h) {
            m = @max(m, V[p + w] - a);
            if (c > 0) m = @max(m, V[p + w - 1] - b);
            if (c + 1 < w) m = @max(m, V[p + w + 1] - b);
        }
        V[p] = m;
    }
}

/// Each live pixel's median over the live pixels of its 3 × 3 (a hot pixel gone); 0 where dead.
fn median3(ref: []const f32, dead: []const bool, h: u32, w: u32, out: []f32) void {
    for (0..h) |r| for (0..w) |c| {
        const p = r * w + c;
        out[p] = 0;
        if (dead[p]) continue;
        var v: [9]f32 = undefined;
        var k: usize = 0;
        for (r -| 1..@min(r + 2, h)) |y| for (c -| 1..@min(c + 2, w)) |x| {
            const q = y * w + x;
            if (dead[q]) continue;
            var i = k;
            while (i > 0 and v[i - 1] > ref[q]) : (i -= 1) v[i] = v[i - 1];
            v[i] = ref[q];
            k += 1;
        };
        out[p] = 0.5 * v[(k - 1) / 2] + 0.5 * v[k / 2];
    };
}

/// The pixels masked in all and the share of the circle left valid.
fn tally(out: *Found, circle: [3]f32, h: u32, w: u32) void {
    var total: usize = 0;
    var left: usize = 0;
    out.masked = 0;
    for (0..h) |r| for (0..w) |c| {
        const p = r * w + c;
        if (out.valid[p] == 0) out.masked += 1;
        if (!inCircle(circle, r, c)) continue;
        total += 1;
        left += out.valid[p];
    };
    out.left = if (total > 0) @as(f64, @floatFromInt(left)) / @as(f64, @floatFromInt(total)) else 1;
}

/// Mark invalid every pixel within a disc of `g` pixels of one set in `set`.
fn growInto(valid: []u8, set: []const bool, h: u32, w: u32, g_: u32) void {
    const g: i64 = g_;
    for (0..h) |r| for (0..w) |c| {
        if (!set[r * w + c]) continue;
        var dr: i64 = -g;
        while (dr <= g) : (dr += 1) {
            var dc: i64 = -g;
            while (dc <= g) : (dc += 1) {
                if (dr * dr + dc * dc > g * g) continue;
                const rr = @as(i64, @intCast(r)) + dr;
                const cc = @as(i64, @intCast(c)) + dc;
                if (rr < 0 or cc < 0 or rr >= h or cc >= w) continue;
                valid[@intCast(rr * w + cc)] = 0;
            }
        }
    };
}

/// An image smoothed by a Gaussian of `sigma` pixels with the dead pixels left out
/// (blur(R · m) / blur(m)); NaN where no live pixel lies within its reach.
fn smooth(gpa: std.mem.Allocator, ref: []const f32, dead: []const bool, h: u32, w: u32, sigma: f64) ![]f32 {
    const n = @as(usize, h) * w;
    const rad: usize = @intFromFloat(@max(1, @ceil(3 * sigma)));
    const k = try gpa.alloc(f64, 2 * rad + 1);
    defer gpa.free(k);
    for (k, 0..) |*v, i| {
        const d = @as(f64, @floatFromInt(i)) - @as(f64, @floatFromInt(rad));
        v.* = @exp(-d * d / (2 * sigma * sigma));
    }
    const num = try gpa.alloc(f64, n);
    defer gpa.free(num);
    const den = try gpa.alloc(f64, n);
    defer gpa.free(den);
    // along the rows
    for (0..h) |r| for (0..w) |c| {
        var a: f64 = 0;
        var b: f64 = 0;
        const lo = c -| rad;
        const hi = @min(c + rad, w - 1);
        for (lo..hi + 1) |x| {
            const p = r * w + x;
            if (dead[p]) continue;
            const g = k[x + rad - c];
            a += g * ref[p];
            b += g;
        }
        num[r * w + c] = a;
        den[r * w + c] = b;
    };
    const out = try gpa.alloc(f32, n);
    errdefer gpa.free(out);
    // and the columns
    for (0..h) |r| for (0..w) |c| {
        var a: f64 = 0;
        var b: f64 = 0;
        const lo = r -| rad;
        const hi = @min(r + rad, h - 1);
        for (lo..hi + 1) |y| {
            const g = k[y + rad - r];
            a += g * num[y * w + c];
            b += g * den[y * w + c];
        }
        out[r * w + c] = if (b > 1e-12) @floatCast(a / b) else std.math.nan(f32);
    };
    return out;
}

/// A stored mask reduced by `factor` (reduce.zig's shape): a reduced pixel is valid (1) only when
/// every stored pixel it covers, even in part, is.
pub fn reduceTo(gpa: std.mem.Allocator, valid: []const u8, h: u32, w: u32, factor: f64, out: []f32) !void {
    const inv = try gpa.alloc(f32, valid.len);
    defer gpa.free(inv);
    for (inv, valid) |*o, v| o.* = if (v != 0) 0 else 1;
    try reduce.patterns(gpa, std.mem.sliceAsBytes(inv), 1, h, w, 4, factor, out);
    for (out) |*v| v.* = if (v.* > 1e-6) 0 else 1;
}

// ── tests ──

const testing = std.testing;

/// A 64 × 64 reference: a hump of light, a cross of zeros (rows and columns 31–32), a shadow
/// over the top-left corner falling to `floor` of the light, soft over a few pixels, and a dark
/// island in the middle of the bottom-right quadrant.
fn synthetic(gpa: std.mem.Allocator, island: bool) ![]f32 {
    const h = 64;
    const w = 64;
    const ref = try gpa.alloc(f32, h * w);
    for (0..h) |r| for (0..w) |c| {
        const y = (@as(f64, @floatFromInt(r)) - 31.5) / 60;
        const x = (@as(f64, @floatFromInt(c)) - 31.5) / 60;
        var v = 1000 * @exp(-(x * x + y * y));
        // the shadow: its edge the line r + c = 30, soft over ~4 pixels; 0.2 of the light inside
        const s = (@as(f64, @floatFromInt(r + c)) - 30) / 2;
        const lit = 0.2 + 0.8 / (1 + @exp(-s));
        v *= lit;
        if (island) {
            const dr = @as(f64, @floatFromInt(r)) - 48;
            const dc = @as(f64, @floatFromInt(c)) - 48;
            if (dr * dr + dc * dc <= 9) v *= 0.1;
        }
        if (r == 31 or r == 32 or c == 31 or c == 32) v = 0;
        ref[r * w + c] = @floatCast(v);
    };
    return ref;
}

test "dead pixels: the cross of zeros, exactly" {
    const gpa = testing.allocator;
    const ref = try synthetic(gpa, false);
    defer gpa.free(ref);
    const f = try detect(gpa, null, ref, 64, 64, .{ .dead = true, .grow = 0 });
    defer gpa.free(f.valid);
    try testing.expectEqual(@as(usize, 4 * 64 - 4), f.dead);
    for (0..64) |r| for (0..64) |c| {
        const cross = r == 31 or r == 32 or c == 31 or c == 32;
        try testing.expectEqual(@as(u8, if (cross) 0 else 1), f.valid[r * 64 + c]);
    };
    // the shadow's growing leaves the dead pixels as they are
    const g = try detect(gpa, null, ref, 64, 64, .{ .dead = true, .grow = 3 });
    defer gpa.free(g.valid);
    try testing.expectEqualSlices(u8, f.valid, g.valid);
    // their own growing by one: the rows and columns beside the cross go too, and nothing else
    const d = try detect(gpa, null, ref, 64, 64, .{ .dead = true, .dead_grow = 1 });
    defer gpa.free(d.valid);
    for (0..64) |r| for (0..64) |c| {
        const near = (r >= 30 and r <= 33) or (c >= 30 and c <= 33);
        try testing.expectEqual(@as(u8, if (near) 0 else 1), d.valid[r * 64 + c]);
    };
}

test "shadow: the 0.5 contour from the border, not a dark island inside" {
    const gpa = testing.allocator;
    const ref = try synthetic(gpa, true);
    defer gpa.free(ref);
    const f = try detect(gpa, null, ref, 64, 64, .{ .dead = true, .shadow = true, .level = 0.5, .grow = 0 });
    defer gpa.free(f.valid);
    try testing.expect(f.applied);
    try testing.expect(f.shadow > 0);
    // along the diagonal r = c the shadow's edge lies where the smoothed reference crosses half
    // of its 95th percentile; on the reference itself (no cross there) that is within 2 pixels
    const sorted = try gpa.dupe(f32, ref);
    defer gpa.free(sorted);
    std.mem.sort(f32, sorted, {}, std.sort.asc(f32));
    const zeros = 4 * 64 - 4;
    const threshold = 0.5 * sorted[zeros + (sorted.len - zeros) * 95 / 100];
    var edge_ref: ?usize = null;
    for (0..31) |i| {
        if (ref[i * 64 + i] >= threshold) {
            edge_ref = i;
            break;
        }
    }
    var edge_mask: ?usize = null;
    for (0..31) |i| {
        if (f.valid[i * 64 + i] == 1) {
            edge_mask = i;
            break;
        }
    }
    try testing.expect(edge_ref != null and edge_mask != null);
    const d = @as(i64, @intCast(edge_ref.?)) - @as(i64, @intCast(edge_mask.?));
    try testing.expect(@abs(d) <= 2);
    // the island (radius 3 about (48, 48)) stays
    for (45..52) |r| for (45..52) |c| try testing.expectEqual(@as(u8, 1), f.valid[r * 64 + c]);
    // the far corner is lit
    try testing.expectEqual(@as(u8, 1), f.valid[60 * 64 + 60]);
    try testing.expectEqual(@as(u8, 0), f.valid[0]);
}

test "grow widens the shadow alone" {
    const gpa = testing.allocator;
    const ref = try synthetic(gpa, false);
    defer gpa.free(ref);
    const a = try detect(gpa, null, ref, 64, 64, .{ .dead = true, .shadow = true, .grow = 0 });
    defer gpa.free(a.valid);
    const b = try detect(gpa, null, ref, 64, 64, .{ .dead = true, .shadow = true, .grow = 2 });
    defer gpa.free(b.valid);
    try testing.expect(b.masked > a.masked);
    // beside the cross, far from the shadow, nothing changes
    for (40..64) |r| for (40..64) |c| try testing.expectEqual(a.valid[r * 64 + c], b.valid[r * 64 + c]);
    // the shadow's edge moves out along the diagonal
    var ea: usize = 0;
    var eb: usize = 0;
    while (a.valid[ea * 64 + ea] == 0) ea += 1;
    while (b.valid[eb * 64 + eb] == 0) eb += 1;
    try testing.expect(eb > ea);
}

test "shadow: a dark patch on a gap is not reached along the gap" {
    const gpa = testing.allocator;
    const ref = try synthetic(gpa, false);
    defer gpa.free(ref);
    // a patch at 0.2 of the light, radius 6 about (40, 37): it touches column 32
    for (0..64) |r| for (0..64) |c| {
        const dr = @as(f64, @floatFromInt(r)) - 40;
        const dc = @as(f64, @floatFromInt(c)) - 37;
        if (dr * dr + dc * dc <= 36 and ref[r * 64 + c] > 0) ref[r * 64 + c] *= 0.2;
    };
    const f = try detect(gpa, null, ref, 64, 64, .{ .dead = true, .shadow = true, .level = 0.5, .grow = 0 });
    defer gpa.free(f.valid);
    try testing.expectEqual(@as(u8, 1), f.valid[40 * 64 + 37]);
    try testing.expectEqual(@as(u8, 0), f.valid[0]);
}

test "a shadow that leaves less than half the circle is dropped, the dead pixels kept" {
    const gpa = testing.allocator;
    const ref = try synthetic(gpa, false);
    defer gpa.free(ref);
    const circle: [3]f32 = .{ 31.5, 31.5, 32 * 32 };
    const dead = try detect(gpa, null, ref, 64, 64, .{ .dead = true, .dead_grow = 1, .circle = circle });
    defer gpa.free(dead.valid);
    // the shadow grown by 20 takes most of the circle
    const f = try detect(gpa, null, ref, 64, 64, .{ .dead = true, .dead_grow = 1, .shadow = true, .level = 0.9, .grow = 20, .circle = circle });
    defer gpa.free(f.valid);
    try testing.expect(f.applied);
    try testing.expect(f.shadow_dropped);
    try testing.expect(f.shadow > 0);
    try testing.expect(f.left_shadow < 0.5);
    try testing.expect(f.left >= 0.5);
    try testing.expectEqual(dead.masked, f.masked);
    try testing.expectEqual(dead.left, f.left);
    try testing.expectEqualSlices(u8, dead.valid, f.valid);
    // a shadow that leaves enough is kept
    const k = try detect(gpa, null, ref, 64, 64, .{ .dead = true, .shadow = true, .level = 0.5, .grow = 1, .circle = circle });
    defer gpa.free(k.valid);
    try testing.expect(k.applied and !k.shadow_dropped);
    try testing.expectEqual(@as(f64, 1), k.left_shadow);
}

test "dead pixels alone that leave less than half the circle: nothing is masked" {
    const gpa = testing.allocator;
    const ref = try synthetic(gpa, false);
    defer gpa.free(ref);
    const circle: [3]f32 = .{ 31.5, 31.5, 32 * 32 };
    // the cross grown by 12 takes most of the circle, with the shadow or without it
    for ([_]bool{ false, true }) |shadow| {
        const f = try detect(gpa, null, ref, 64, 64, .{ .dead = true, .dead_grow = 12, .shadow = shadow, .level = 0.9, .grow = 20, .circle = circle });
        defer gpa.free(f.valid);
        try testing.expect(!f.applied);
        try testing.expectEqual(shadow, f.shadow_dropped);
        try testing.expect(f.left < 0.5);
        for (f.valid) |v| try testing.expectEqual(@as(u8, 1), v);
    }
}

test "binning: a reduced pixel is valid only when all it covers is" {
    const gpa = testing.allocator;
    const ref = try synthetic(gpa, false);
    defer gpa.free(ref);
    const f = try detect(gpa, null, ref, 64, 64, .{ .dead = true, .grow = 0 });
    defer gpa.free(f.valid);
    var out: [32 * 32]f32 = undefined;
    try reduceTo(gpa, f.valid, 64, 64, 2, &out);
    // stored rows 31, 32 fall in reduced rows 15 and 16
    for (0..32) |r| for (0..32) |c| {
        const hit = r == 15 or r == 16 or c == 15 or c == 16;
        try testing.expectEqual(@as(f32, if (hit) 0 else 1), out[r * 32 + c]);
    };
    // a factor that is not whole: a reduced pixel that covers part of a masked one is masked
    const hw = reduce.shape(64, 64, 2.5);
    const o2 = try gpa.alloc(f32, @as(usize, hw[0]) * hw[1]);
    defer gpa.free(o2);
    try reduceTo(gpa, f.valid, 64, 64, 2.5, o2);
    for (0..hw[0]) |r| for (0..hw[1]) |c| {
        const y0 = @as(f64, @floatFromInt(r)) * 2.5;
        const covers = (y0 < 33 and y0 + 2.5 > 31) or (@as(f64, @floatFromInt(c)) * 2.5 < 33 and @as(f64, @floatFromInt(c)) * 2.5 + 2.5 > 31);
        try testing.expectEqual(@as(f32, if (covers) 0 else 1), o2[r * hw[1] + c]);
    };
}

/// A Gaussian hump of light, 1000 at its middle (cy, cx off the image's, in smaller sides) and
/// `corner` of that at the distance of the image's corner.
fn hump(ref: []f32, h: usize, w: usize, corner: f64, cy: f64, cx: f64) void {
    const s: f64 = @floatFromInt(@min(h, w));
    const y0 = @as(f64, @floatFromInt(h - 1)) / 2;
    const x0 = @as(f64, @floatFromInt(w - 1)) / 2;
    for (0..h) |r| for (0..w) |c| {
        const y = (@as(f64, @floatFromInt(r)) - y0) / s - cy;
        const x = (@as(f64, @floatFromInt(c)) - x0) / s - cx;
        ref[r * w + c] = @floatCast(1000 * @exp(@log(corner) * (y * y + x * x) * s * s / (y0 * y0 + x0 * x0)));
    };
}

/// A shadow over the bottom-left corner: `floor` of the light where (h − 1 − r) + c < `reach`,
/// its edge soft over a pixel or two.
fn shade(ref: []f32, h: usize, w: usize, reach: f64, floor: f64) void {
    for (0..h) |r| for (0..w) |c| {
        const d = (@as(f64, @floatFromInt(h - 1 - r + c)) - reach) / @sqrt(2.0);
        ref[r * w + c] *= @floatCast(floor + (1 - floor) / (1 + @exp(-d)));
    };
}

test "the light's own fall toward the corners is no shadow" {
    const gpa = testing.allocator;
    for ([_][2]u32{ .{ 60, 60 }, .{ 120, 160 } }) |hw| {
        const ref = try gpa.alloc(f32, @as(usize, hw[0]) * hw[1]);
        defer gpa.free(ref);
        for ([_][3]f64{ .{ 0.2, 0, 0 }, .{ 0.05, 0, 0 }, .{ 0.2, 0.2, 0.25 }, .{ 0.05, 0.2, 0.25 } }) |k| for ([_]f64{ 0.5, 0.9 }) |level| {
            hump(ref, hw[0], hw[1], k[0], k[1], k[2]);
            const f = try detect(gpa, null, ref, hw[0], hw[1], .{ .dead = true, .shadow = true, .level = level });
            defer gpa.free(f.valid);
            try testing.expectEqual(@as(usize, 0), f.shadow);
            try testing.expectEqual(@as(usize, 0), f.masked);
            try testing.expectEqual(@as(usize, 1), f.tiles_used);
        };
    }
}

test "a black corner on dim corners: that one alone" {
    const gpa = testing.allocator;
    const h = 120;
    const w = 160;
    const ref = try gpa.alloc(f32, h * w);
    defer gpa.free(ref);
    hump(ref, h, w, 0.2, 0, 0);
    shade(ref, h, w, 60, 0.01);
    const f = try detect(gpa, null, ref, h, w, .{ .dead = true, .shadow = true, .grow = 1 });
    defer gpa.free(f.valid);
    try testing.expect(f.applied and !f.shadow_dropped);
    for (0..h) |r| for (0..w) |c| {
        const d = h - 1 - r + c;
        // inside it, and past its edge (soft over some 4 pixels, smoothed, and grown)
        if (d < 57) try testing.expectEqual(@as(u8, 0), f.valid[r * w + c]);
        if (d > 72) try testing.expectEqual(@as(u8, 1), f.valid[r * w + c]);
    };
}

test "a shadow of 0.4 of the light" {
    const gpa = testing.allocator;
    const n = 120;
    const ref = try gpa.alloc(f32, n * n);
    defer gpa.free(ref);
    hump(ref, n, n, 0.5, 0, 0);
    shade(ref, n, n, 60, 0.4);
    const f = try detect(gpa, null, ref, n, n, .{ .dead = true, .shadow = true, .grow = 1 });
    defer gpa.free(f.valid);
    for (0..n) |r| for (0..n) |c| {
        const d = n - 1 - r + c;
        if (d < 57) try testing.expectEqual(@as(u8, 0), f.valid[r * n + c]);
        if (d > 72) try testing.expectEqual(@as(u8, 1), f.valid[r * n + c]);
    };
}

test "a hot pixel in a dim corner makes no shadow" {
    const gpa = testing.allocator;
    const n = 60;
    const ref = try gpa.alloc(f32, n * n);
    defer gpa.free(ref);
    hump(ref, n, n, 0.2, 0, 0);
    ref[7 * n + 7] *= 50;
    ref[52 * n + 54] *= 50;
    const f = try detect(gpa, null, ref, n, n, .{ .dead = true, .shadow = true });
    defer gpa.free(f.valid);
    try testing.expectEqual(@as(usize, 0), f.masked);
}

test "tiles: the union of a shadow that moves, less a tile it covers" {
    const gpa = testing.allocator;
    const n = 80;
    const px = n * n;
    const refs = try gpa.alloc(f32, 4 * px);
    defer gpa.free(refs);
    const circle: [3]f32 = .{ 39.5, 39.5, 40 * 40 };
    const o: Options = .{ .shadow = true, .grow = 0, .circle = circle };
    var each: [3]Found = undefined;
    for (0..3) |t| {
        hump(refs[t * px ..][0..px], n, n, 0.3, 0, 0);
        shade(refs[t * px ..][0..px], n, n, 30 + 10 * @as(f64, @floatFromInt(t)), 0.05);
        each[t] = try detect(gpa, null, refs[t * px ..][0..px], n, n, o);
    }
    defer for (each) |f| gpa.free(f.valid);
    try testing.expect(each[0].shadow < each[1].shadow and each[1].shadow < each[2].shadow);
    // the fourth: a shadow over most of the circle, which would be dropped alone
    hump(refs[3 * px ..], n, n, 0.3, 0, 0);
    shade(refs[3 * px ..], n, n, 95, 0.05);
    const f = try detect(gpa, null, refs, n, n, o);
    defer gpa.free(f.valid);
    try testing.expectEqual(@as(usize, 4), f.tiles);
    try testing.expectEqual(@as(usize, 3), f.tiles_used);
    try testing.expect(f.applied and !f.shadow_dropped);
    for (0..px) |p| try testing.expectEqual(each[0].valid[p] & each[1].valid[p] & each[2].valid[p], f.valid[p]);
    // a tile without light says nothing either
    @memset(refs[3 * px ..], 0);
    const g = try detect(gpa, null, refs, n, n, o);
    defer gpa.free(g.valid);
    try testing.expectEqual(@as(usize, 3), g.tiles_used);
    try testing.expectEqualSlices(u8, f.valid, g.valid);
}

test "dead pixels: from all the tiles together" {
    const gpa = testing.allocator;
    var refs: [2 * 64]f32 = @splat(10);
    refs[9] = 0; // lit in the other tile
    refs[20] = 0;
    refs[64 + 20] = 0;
    refs[30] = -5;
    refs[64 + 30] = 4;
    refs[64 + 40] = std.math.nan(f32);
    refs[50] = std.math.inf(f32);
    const f = try detect(gpa, null, &refs, 8, 8, .{ .dead = true });
    defer gpa.free(f.valid);
    try testing.expectEqual(@as(usize, 4), f.dead);
    for (f.valid, 0..) |v, p| try testing.expectEqual(@as(u8, @intFromBool(p != 20 and p != 30 and p != 40 and p != 50)), v);
}

test "odd patterns: signed, dark, not a number, tiny" {
    const gpa = testing.allocator;
    var prng = std.Random.DefaultPrng.init(5);
    const rnd = prng.random();
    for ([_][2]u32{ .{ 1, 1 }, .{ 1, 7 }, .{ 7, 1 }, .{ 2, 2 }, .{ 4, 5 }, .{ 40, 30 } }) |hw| {
        const n = @as(usize, hw[0]) * hw[1];
        const refs = try gpa.alloc(f32, 3 * n);
        defer gpa.free(refs);
        for (0..7) |kind| {
            for (refs, 0..) |*v, k| v.* = switch (kind) {
                0 => rnd.floatNorm(f32),
                1 => 0,
                2 => std.math.nan(f32),
                3 => -100 + rnd.floatNorm(f32),
                4 => 100 + rnd.floatNorm(f32),
                // (a live pixel in one corner of a dead image: nothing within the smoothing's reach)
                5 => if (k % n == 0) 1 else 0,
                else => if (rnd.boolean()) std.math.nan(f32) else 1e30 * rnd.float(f32),
            };
            for ([_]f32{ 0, 4 }) |r2| {
                const f = try detect(gpa, null, refs, hw[0], hw[1], .{ .dead = true, .shadow = true, .circle = .{ 0.5, 0.5, r2 } });
                gpa.free(f.valid);
            }
        }
    }
}

test "the tiles' cells: ascending, each in its tile, 32 or more of each, a small map whole" {
    // rows, cols, tiles down and across
    for ([_][4]u32{
        .{ 1, 1, 1, 1 },    .{ 1, 60, 1, 1 },   .{ 1, 100, 1, 3 },   .{ 100, 1, 3, 1 },       .{ 1, 100000, 1, 4 },
        .{ 3, 5, 1, 1 },    .{ 4, 4, 1, 1 },    .{ 6, 6, 1, 1 },     .{ 8, 8, 1, 2 },         .{ 9, 7, 1, 1 },
        .{ 16, 16, 2, 3 },  .{ 20, 20, 3, 3 },  .{ 5, 200, 1, 4 },   .{ 200, 5, 4, 1 },       .{ 12, 200, 1, 4 },
        .{ 32, 32, 4, 4 },  .{ 33, 47, 4, 4 },  .{ 55, 75, 4, 4 },   .{ 427, 215, 4, 4 },     .{ 600, 800, 4, 4 },
        .{ 100, 13, 4, 1 }, .{ 100, 16, 4, 2 }, .{ 1000, 40, 4, 4 }, .{ 65535, 65535, 4, 4 },
    }) |m| {
        const t = tileCells(m[1], .{ 0, 0, m[1], m[0] });
        try testing.expectEqual([2]u64{ m[2], m[3] }, tileGrid(m[0], m[1]));
        const all = @as(u64, m[0]) * m[1];
        try testing.expectEqual(m[2] * m[3], t.tiles);
        try testing.expect(t.n <= 1024);
        var count: [16]usize = @splat(0);
        for (t.cells[0..t.n], t.tile[0..t.n], 0..) |c, at, k| {
            if (k > 0) try testing.expect(c > t.cells[k - 1]);
            try testing.expect(c < all);
            const r = c / m[1];
            try testing.expectEqual((r * m[2] / m[0]) * m[3] + (c % m[1]) * m[3] / m[1], at);
            count[at] += 1;
        }
        for (count[0..t.tiles]) |c| try testing.expect(c >= @min(32, all) and c <= 64);
        if (all <= 64) try testing.expectEqual(@as(usize, @intCast(all)), t.n);
        if (m[0] >= 32 and m[1] >= 32) try testing.expectEqual(@as(usize, 1024), t.n);
    }
    try testing.expectEqual(@as(usize, 0), tileCells(5, .{ 0, 0, 5, 0 }).n);
    // every map of up to 70 × 70: the same bounds
    for (1..71) |r| for (1..71) |c| {
        const t = tileCells(@intCast(c), .{ 0, 0, @intCast(c), @intCast(r) });
        var count: [16]usize = @splat(0);
        for (t.cells[0..t.n], t.tile[0..t.n], 0..) |cell, at, k| {
            if (k > 0) try testing.expect(cell > t.cells[k - 1]);
            count[at] += 1;
        }
        for (count[0..t.tiles]) |k| try testing.expect(k >= @min(32, r * c) and k <= 64);
    };
}

/// `shade`d light with zeros where `zero` says, and the mask at grow 0.
const Zeros = struct {
    const n = 100;
    /// how far a pixel lies outside the shadow's edge, pixels (`shade`'s, reach 50)
    fn out(r: usize, c: usize) f64 {
        return (@as(f64, @floatFromInt(n - 1 - r + c)) - 50) / @sqrt(2.0);
    }
    fn frame(k: usize, r: usize, c: usize) bool {
        return r < k or c < k or r + k >= n or c + k >= n;
    }
    fn cross(r: usize, c: usize) bool {
        return (r >= 48 and r <= 50) or (c >= 48 and c <= 50);
    }
    fn round(r: usize, c: usize) bool {
        const y = @as(f64, @floatFromInt(r)) - 49.5;
        const x = @as(f64, @floatFromInt(c)) - 49.5;
        return y * y + x * x > 53 * 53;
    }
    fn mask(gpa: std.mem.Allocator, ref: []const f32, dead: bool) !Found {
        return detect(gpa, null, ref, n, n, .{ .dead = dead, .shadow = true, .grow = 0 });
    }
};

test "a shadow stored as 0: masked with the dead pixels asked for or not" {
    const gpa = testing.allocator;
    const n = Zeros.n;
    const ref = try gpa.alloc(f32, n * n);
    defer gpa.free(ref);
    // the edge hard, or soft over some pixels and cut at 0, or with stray counts in the black
    for (0..4) |kind| for ([_]bool{ false, true }) |gaps| for ([_]bool{ false, true }) |dead| {
        hump(ref, n, n, 0.2, 0, 0);
        for (0..n) |r| for (0..n) |c| {
            const p = r * n + c;
            const d = Zeros.out(r, c);
            const soft: f64 = if (kind == 1) 1 else 2.5;
            switch (kind) {
                0 => if (d < 0) {
                    ref[p] = 0;
                },
                3 => if (d < 0) {
                    ref[p] = if ((7 * r + 3 * c) % 5 == 0) 0.02 else 0;
                },
                else => ref[p] *= @floatCast(@max(0, 1.05 / (1 + @exp(-d / soft)) - 0.05)),
            }
            if (gaps and Zeros.cross(r, c)) ref[p] = 0;
        };
        const f = try Zeros.mask(gpa, ref, dead);
        defer gpa.free(f.valid);
        try testing.expect(f.applied and !f.shadow_dropped);
        const far: f64 = switch (kind) {
            0, 3 => 1,
            1 => 5,
            else => 10,
        };
        for (0..n) |r| for (0..n) |c| {
            const d = Zeros.out(r, c);
            const v = f.valid[r * n + c];
            if (gaps and Zeros.cross(r, c)) {
                // a gap in the light is dead alone, there as where the gaps cross and at the border
                if (d > far + 2) try testing.expectEqual(@as(u8, @intFromBool(!dead)), v);
                continue;
            }
            // (a stray count beside the light is lit by the smoothing: the growing's)
            if (d < @as(f64, if (kind == 3) -1.5 else 0)) try testing.expectEqual(@as(u8, 0), v);
            if (d > far) try testing.expectEqual(@as(u8, 1), v);
        };
    };
}

test "a shadow behind a black frame, or behind the corners about a round screen" {
    const gpa = testing.allocator;
    const n = Zeros.n;
    const ref = try gpa.alloc(f32, n * n);
    defer gpa.free(ref);
    // frames of 0, 1, 2 and 4 pixels; the round screen
    for ([_]usize{ 0, 1, 2, 4, 99 }) |k| for ([_]bool{ false, true }) |shadow| for ([_]bool{ false, true }) |dead| {
        hump(ref, n, n, 0.2, 0, 0);
        if (shadow) shade(ref, n, n, 50, 0.02);
        for (0..n) |r| for (0..n) |c| {
            if (if (k == 99) Zeros.round(r, c) else Zeros.frame(k, r, c)) ref[r * n + c] = 0;
        };
        const f = try Zeros.mask(gpa, ref, dead);
        defer gpa.free(f.valid);
        for (0..n) |r| for (0..n) |c| {
            const v = f.valid[r * n + c];
            const d = Zeros.out(r, c);
            const black = ref[r * n + c] == 0;
            if (black or (shadow and d < -1)) try testing.expectEqual(@as(u8, 0), v);
            // (nothing beside the black is lost to it)
            if (!black and (!shadow or d > 6)) try testing.expectEqual(@as(u8, 1), v);
        };
    };
}

test "black regions: gaps, their crossing and lone pixels are none, at any scale" {
    const gpa = testing.allocator;
    for ([_][2]usize{ .{ 103, 3 }, .{ 64, 2 }, .{ 412, 12 } }) |k| {
        const n = k[0];
        const sums = try gpa.alloc(f64, n * n);
        defer gpa.free(sums);
        const dead = try gpa.alloc(bool, n * n);
        defer gpa.free(dead);
        for (0..n) |r| for (0..n) |c| {
            const lo = (n - k[1]) / 2;
            const gap = (r >= lo and r < lo + k[1]) or (c >= lo and c < lo + k[1]);
            // lone pixels: in the image's corner, on its edge, inside
            const lone = (r == 0 and c == 0) or (r == 0 and c == 17) or (r == 20 and c == 9);
            dead[r * n + c] = gap or lone;
            sums[r * n + c] = if (gap or lone) 0 else 100;
        };
        const b = try blackRegions(gpa, sums, dead, @intCast(n), @intCast(n), 1e-3);
        defer gpa.free(b);
        for (b) |v| try testing.expect(!v);
    }
}

/// A map of patterns made as they are asked for, and the averages of a region of it.
const Map = struct {
    rows: u32 = 32,
    cols: u32 = 32,
    /// off the specimen from this column on: dark patterns, but `walls` of every 64 (up to 8), lit
    /// under a shadow of their own
    edge: u32 = 32,
    walls: u32 = 3,
    /// the shadow over the specimen's patterns
    reach: f64 = 0,
    /// how much further it reaches at the map's last row
    moves: f64 = 0,
    /// the first rows of the map, 2.5 times as bright
    strip: u32 = 0,
    /// added to every pixel
    offset: f64 = 0,
    /// a pixel at 0 in every pattern
    zero: usize = 7 * side + 9,

    const side = 48;
    const px = side * side;

    fn pattern(self: Map, cell: u64, out: []f64) void {
        const r = cell / self.cols;
        const c = cell % self.cols;
        var one: [px]f32 = undefined;
        hump(&one, side, side, 0.3, 0, 0);
        const off = c >= self.edge;
        const wall = off and r % 8 == 5 and c % 8 >= 8 - self.walls;
        if (wall) shade(&one, side, side, 40, 0.02) else if (!off and self.reach > 0) {
            const down = @as(f64, @floatFromInt(r)) / @as(f64, @floatFromInt(self.rows - 1));
            shade(&one, side, side, self.reach + self.moves * down, 0.05);
        }
        const k: f64 = if (off and !wall) 0.02 else if (r < self.strip) 2.5 else 1;
        for (out, one) |*o, v| o.* = k * v + self.offset;
        out[self.zero] = 0;
    }

    /// As Engine.ensureTiles reads them; `again`: the cells of the second pass. `gate` false: as
    /// the averages would be without it.
    fn averages(self: Map, region: [4]u32, gate: bool, again: *usize) !Averages {
        const gpa = testing.allocator;
        var t = try Averages.init(gpa, tileCells(self.cols, region), side, side);
        errdefer t.deinit(gpa);
        var one: [px]f64 = undefined;
        for (0..2) |pass| {
            for (0..t.cells.n) |k| {
                self.pattern(t.cells.cells[k], &one);
                t.add(k, &one);
            }
            if (pass == 1) break;
            if (gate) t.gate() else {
                for (0..t.cells.tiles) |i| t.divide(i);
                t.cells.n = 0;
            }
            again.* = t.cells.n;
        }
        try t.finish(gpa);
        return t;
    }

    fn whole(self: Map) [4]u32 {
        return .{ 0, 0, self.cols, self.rows };
    }
};

test "dark patterns and a few off walls: no shadow, and the specimen's own found" {
    const gpa = testing.allocator;
    const o: Options = .{ .dead = true, .shadow = true };
    for ([_]f64{ 0, 26 }) |reach| for ([_]u32{ 16, 27 }) |edge| {
        const map: Map = .{ .edge = edge, .reach = reach };
        var again: usize = 0;
        var t = try map.averages(map.whole(), true, &again);
        defer t.deinit(gpa);
        // tiles of 64 cells, all read: two across are off the specimen, or one has 24 cells on
        // it and 3 walls, and those 27 are read again
        try testing.expectEqual(@as(usize, 1024), t.read);
        try testing.expect(t.gated);
        try testing.expectEqual(@as(usize, if (edge == 16) 8 else 16), t.used);
        try testing.expectEqual(@as(usize, if (edge == 16) 0 else 4 * 27), again);
        try testing.expectEqual(@as(usize, if (edge == 16) 512 else 4 * (3 * 64 + 27)), t.kept);
        const f = try detect(gpa, t.all, t.refs, Map.side, Map.side, o);
        defer gpa.free(f.valid);
        try testing.expectEqual(@as(usize, 1), f.dead);
        // without the gate the walls' shadow is taken for the detector's
        var all = try map.averages(map.whole(), false, &again);
        defer all.deinit(gpa);
        const g = try detect(gpa, null, all.refs, Map.side, Map.side, o);
        defer gpa.free(g.valid);
        try testing.expectEqual(@as(usize, 1), g.dead);
        try testing.expectEqual(reach > 0, f.shadow > 0);
        if (edge == 16) {
            try testing.expect(g.shadow > 500);
            // a map that is all specimen gives the same mask
            const clean: Map = .{ .reach = reach };
            var c = try clean.averages(clean.whole(), true, &again);
            defer c.deinit(gpa);
            try testing.expectEqual(@as(usize, 0), again);
            const h = try detect(gpa, c.all, c.refs, Map.side, Map.side, o);
            defer gpa.free(h.valid);
            try testing.expectEqualSlices(u8, h.valid, f.valid);
        }
    };
}

test "a strip much brighter than the rest does not leave the rest out" {
    const gpa = testing.allocator;
    const o: Options = .{ .shadow = true };
    var again: usize = 0;
    // the shadow reaches furthest at the far end from the strip
    const even: Map = .{ .reach = 16, .moves = 12 };
    var a = try even.averages(even.whole(), true, &again);
    defer a.deinit(gpa);
    const want = try detect(gpa, a.all, a.refs, Map.side, Map.side, o);
    defer gpa.free(want.valid);
    try testing.expect(want.shadow > 0);
    for ([_]u32{ 2, 4, 8 }) |strip| {
        var map = even;
        map.strip = strip;
        var t = try map.averages(map.whole(), true, &again);
        defer t.deinit(gpa);
        try testing.expect(t.gated);
        try testing.expectEqual(@as(usize, 1024), t.kept);
        const f = try detect(gpa, t.all, t.refs, Map.side, Map.side, o);
        defer gpa.free(f.valid);
        try testing.expectEqualSlices(u8, want.valid, f.valid);
    }
}

test "the averages: of the bright patterns alone, the dead pixels' sum of all" {
    const gpa = testing.allocator;
    const map: Map = .{ .edge = 27 };
    var again: usize = 0;
    var t = try map.averages(map.whole(), true, &again);
    defer t.deinit(gpa);
    var one: [Map.px]f64 = undefined;
    var want: [Map.px]f64 = @splat(0);
    var all: [Map.px]f64 = @splat(0);
    // the first tile across that holds both: rows 0 to 7, columns 24 to 31
    for (0..8) |r| for (24..32) |c| {
        map.pattern(r * 32 + c, &one);
        const lit = c < 27 or (r == 5 and c >= 29);
        for (&want, &all, one) |*w, *a, v| {
            if (lit) w.* += v;
            a.* += v;
        }
    };
    for (want, t.refs[3 * Map.px ..][0..Map.px]) |w, v| try testing.expectApproxEqAbs(w / 27, v, 1e-3);
    // the sum over the 16 tiles: 12 all specimen, 4 as this one
    map.pattern(0, &one);
    for (t.all, one, all) |v, s, a| try testing.expectApproxEqAbs(12 * s + 4 * a / 64, v, 1e-1);
}

test "no tile with enough bright patterns, and data below 0: all of them averaged" {
    const gpa = testing.allocator;
    var again: usize = 1;
    // 5 bright of 64 in every tile
    for ([_]Map{ .{ .edge = 0, .walls = 5 }, .{ .edge = 16, .offset = -5000, .zero = 0 } }, [_]bool{ false, true }) |map, gated| {
        var t = try map.averages(map.whole(), true, &again);
        defer t.deinit(gpa);
        try testing.expectEqual(gated, t.gated);
        try testing.expectEqual(@as(usize, 0), again);
        try testing.expectEqual(@as(usize, 1024), t.kept);
        try testing.expectEqual(@as(usize, 16), t.used);
        var all = try map.averages(map.whole(), false, &again);
        defer all.deinit(gpa);
        try testing.expectEqualSlices(f32, all.refs, t.refs);
    }
    // 8 of 64 are enough
    const map: Map = .{ .edge = 0, .walls = 8 };
    var t = try map.averages(map.whole(), true, &again);
    defer t.deinit(gpa);
    try testing.expect(t.gated and again == 128 and t.kept == 128);
}

test "a region: its own shadow alone, and its tiles' cells within it" {
    const gpa = testing.allocator;
    const o: Options = .{ .dead = true, .shadow = true };
    const map: Map = .{ .edge = 16 };
    var again: usize = 0;
    // on three walls, a shadow; on the specimen, none
    for ([_][4]u32{ .{ 21, 5, 3, 1 }, .{ 5, 5, 3, 1 } }, [_]bool{ true, false }) |region, shadowed| {
        var t = try map.averages(region, true, &again);
        defer t.deinit(gpa);
        const f = try detect(gpa, t.all, t.refs, Map.side, Map.side, o);
        defer gpa.free(f.valid);
        try testing.expectEqual(@as(usize, 3), t.kept);
        try testing.expectEqual(shadowed, f.shadow > 0);
    }
    // x, y, width, height on a map 215 wide
    for ([_][4]u32{ .{ 10, 20, 40, 120 }, .{ 214, 0, 1, 427 }, .{ 0, 426, 215, 1 }, .{ 7, 9, 1, 1 }, .{ 100, 300, 5, 3 }, .{ 0, 0, 215, 427 } }) |g| {
        const t = tileCells(215, g);
        const alone = tileCells(g[2], .{ 0, 0, g[2], g[3] });
        try testing.expectEqual(alone.n, t.n);
        try testing.expectEqual(alone.tiles, t.tiles);
        try testing.expect(t.n >= @min(32, g[2] * g[3]));
        for (t.cells[0..t.n], t.tile[0..t.n], alone.cells[0..t.n], alone.tile[0..t.n], 0..) |c, at, a, b, k| {
            if (k > 0) try testing.expect(c > t.cells[k - 1]);
            try testing.expectEqual((g[1] + a / g[2]) * 215 + g[0] + a % g[2], c);
            try testing.expectEqual(b, at);
        }
    }
}

test "a pattern's brightness: the 95th percentile, by selection" {
    var prng = std.Random.DefaultPrng.init(3);
    const random = prng.random();
    var v: [301]f32 = undefined;
    for (0..200) |round| {
        const n = 1 + random.uintLessThan(usize, v.len);
        // (few values, so that many are equal, or as many as there are)
        const values: u32 = if (round % 2 == 0) 4 else 1 << 20;
        for (v[0..n]) |*x| x.* = @floatFromInt(random.uintLessThan(u32, values));
        var sorted = v;
        std.mem.sort(f32, sorted[0..n], {}, std.sort.asc(f32));
        const k = random.uintLessThan(usize, n);
        try testing.expectEqual(sorted[k], nth(v[0..n], k));
    }
    const gpa = testing.allocator;
    const big = try gpa.alloc(f64, 700 * 900);
    defer gpa.free(big);
    for (big, 0..) |*b, p| b.* = @floatFromInt(p % 900);
    try testing.expectApproxEqAbs(@as(f32, 855), brightness(big, 700, 900), 10);
    @memset(big, std.math.nan(f64));
    try testing.expectEqual(@as(f32, 0), brightness(big, 700, 900));
    big[0] = -3;
    try testing.expectEqual(@as(f32, -3), brightness(big, 1, 1));
}

test "nothing asked, nothing masked" {
    const gpa = testing.allocator;
    const ref = try synthetic(gpa, false);
    defer gpa.free(ref);
    const f = try detect(gpa, null, ref, 64, 64, .{});
    defer gpa.free(f.valid);
    for (f.valid) |v| try testing.expectEqual(@as(u8, 1), v);
}

/// Whether an image has a whole row or column at 0 or below (a detector's gap between chips):
/// what turns mask_dead on when a scan opens.
pub fn hasDeadLine(ref: []const f32, h: u32, w: u32) bool {
    if (ref.len != @as(usize, h) * w or h == 0 or w == 0) return false;
    for (0..h) |r| {
        var all = true;
        for (ref[r * w ..][0..w]) |v| {
            if (v > 0) {
                all = false;
                break;
            }
        }
        if (all) return true;
    }
    for (0..w) |c| {
        var all = true;
        for (0..h) |r| {
            if (ref[r * w + c] > 0) {
                all = false;
                break;
            }
        }
        if (all) return true;
    }
    return false;
}

test "a dead line turns the dead-pixel mask on" {
    const gpa = testing.allocator;
    const ref = try synthetic(gpa, false);
    defer gpa.free(ref);
    try testing.expect(hasDeadLine(ref, 64, 64));
    var lit = [_]f32{ 1, 0, 1, 1, 1, 0, 1, 1, 1 };
    try testing.expect(!hasDeadLine(&lit, 3, 3));
    lit[3] = 0;
    lit[4] = 0;
    try testing.expect(hasDeadLine(&lit, 3, 3));
    lit = .{ 1, 0, 1, 1, 0, 1, 1, 0, 1 };
    try testing.expect(hasDeadLine(&lit, 3, 3));
}
