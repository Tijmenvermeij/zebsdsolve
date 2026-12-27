//! The detector's pixel mask: which stored pixels of every pattern carry no signal, found on
//! the host from the patterns alone. A stored static background is not asked: it is often taken
//! elsewhere (on another specimen, without the shadow), and its dim corners are no shadow. The
//! map is cut into up to 4 × 4 tiles, fewer when it is small, and up to 64 patterns of each,
//! spread over it, are averaged (tileCells). Two kinds (settings mask_dead, mask_shadow):
//!
//!   dead      pixels at or below 0 in the sum of the tiles' averages: a direct detector's gaps
//!             between its chips (Bruker's eWarp: rows and columns 50–52 of 103, 0 in every
//!             pattern), dead pixels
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

/// The tiles of a map (tileGrid), and in each a lattice of up to 64 cells (8 × 8, or longer where
/// the tile is narrow), each at the centre of its share; all of a tile that has no more.
pub fn tileCells(rows_: u32, cols_: u32) TileCells {
    var out: TileCells = .{};
    if (rows_ == 0 or cols_ == 0) return out;
    const rows: u64 = rows_;
    const cols: u64 = cols_;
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
                    out.cells[out.n] = r * cols + c0 + (2 * j + 1) * nc / (2 * gc);
                    out.tile[out.n] = @intCast(a * tc + b);
                    out.n += 1;
                }
            }
        }
    }
    return out;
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
/// (row-major).
pub fn detect(gpa: std.mem.Allocator, refs: []const f32, h: u32, w: u32, o: Options) !Found {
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
        for (0..out.tiles) |t| sum += refs[t * n + p];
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
    const f = try detect(gpa, ref, 64, 64, .{ .dead = true, .grow = 0 });
    defer gpa.free(f.valid);
    try testing.expectEqual(@as(usize, 4 * 64 - 4), f.dead);
    for (0..64) |r| for (0..64) |c| {
        const cross = r == 31 or r == 32 or c == 31 or c == 32;
        try testing.expectEqual(@as(u8, if (cross) 0 else 1), f.valid[r * 64 + c]);
    };
    // the shadow's growing leaves the dead pixels as they are
    const g = try detect(gpa, ref, 64, 64, .{ .dead = true, .grow = 3 });
    defer gpa.free(g.valid);
    try testing.expectEqualSlices(u8, f.valid, g.valid);
    // their own growing by one: the rows and columns beside the cross go too, and nothing else
    const d = try detect(gpa, ref, 64, 64, .{ .dead = true, .dead_grow = 1 });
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
    const f = try detect(gpa, ref, 64, 64, .{ .dead = true, .shadow = true, .level = 0.5, .grow = 0 });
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
    const a = try detect(gpa, ref, 64, 64, .{ .dead = true, .shadow = true, .grow = 0 });
    defer gpa.free(a.valid);
    const b = try detect(gpa, ref, 64, 64, .{ .dead = true, .shadow = true, .grow = 2 });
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
    const f = try detect(gpa, ref, 64, 64, .{ .dead = true, .shadow = true, .level = 0.5, .grow = 0 });
    defer gpa.free(f.valid);
    try testing.expectEqual(@as(u8, 1), f.valid[40 * 64 + 37]);
    try testing.expectEqual(@as(u8, 0), f.valid[0]);
}

test "a shadow that leaves less than half the circle is dropped, the dead pixels kept" {
    const gpa = testing.allocator;
    const ref = try synthetic(gpa, false);
    defer gpa.free(ref);
    const circle: [3]f32 = .{ 31.5, 31.5, 32 * 32 };
    const dead = try detect(gpa, ref, 64, 64, .{ .dead = true, .dead_grow = 1, .circle = circle });
    defer gpa.free(dead.valid);
    // the shadow grown by 20 takes most of the circle
    const f = try detect(gpa, ref, 64, 64, .{ .dead = true, .dead_grow = 1, .shadow = true, .level = 0.9, .grow = 20, .circle = circle });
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
    const k = try detect(gpa, ref, 64, 64, .{ .dead = true, .shadow = true, .level = 0.5, .grow = 1, .circle = circle });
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
        const f = try detect(gpa, ref, 64, 64, .{ .dead = true, .dead_grow = 12, .shadow = shadow, .level = 0.9, .grow = 20, .circle = circle });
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
    const f = try detect(gpa, ref, 64, 64, .{ .dead = true, .grow = 0 });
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
            const f = try detect(gpa, ref, hw[0], hw[1], .{ .dead = true, .shadow = true, .level = level });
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
    const f = try detect(gpa, ref, h, w, .{ .dead = true, .shadow = true, .grow = 1 });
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
    const f = try detect(gpa, ref, n, n, .{ .dead = true, .shadow = true, .grow = 1 });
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
    const f = try detect(gpa, ref, n, n, .{ .dead = true, .shadow = true });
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
        each[t] = try detect(gpa, refs[t * px ..][0..px], n, n, o);
    }
    defer for (each) |f| gpa.free(f.valid);
    try testing.expect(each[0].shadow < each[1].shadow and each[1].shadow < each[2].shadow);
    // the fourth: a shadow over most of the circle, which would be dropped alone
    hump(refs[3 * px ..], n, n, 0.3, 0, 0);
    shade(refs[3 * px ..], n, n, 95, 0.05);
    const f = try detect(gpa, refs, n, n, o);
    defer gpa.free(f.valid);
    try testing.expectEqual(@as(usize, 4), f.tiles);
    try testing.expectEqual(@as(usize, 3), f.tiles_used);
    try testing.expect(f.applied and !f.shadow_dropped);
    for (0..px) |p| try testing.expectEqual(each[0].valid[p] & each[1].valid[p] & each[2].valid[p], f.valid[p]);
    // a tile without light says nothing either
    @memset(refs[3 * px ..], 0);
    const g = try detect(gpa, refs, n, n, o);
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
    const f = try detect(gpa, &refs, 8, 8, .{ .dead = true });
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
                const f = try detect(gpa, refs, hw[0], hw[1], .{ .dead = true, .shadow = true, .circle = .{ 0.5, 0.5, r2 } });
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
        const t = tileCells(m[0], m[1]);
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
    try testing.expectEqual(@as(usize, 0), tileCells(0, 5).n);
    // every map of up to 70 × 70: the same bounds
    for (1..71) |r| for (1..71) |c| {
        const t = tileCells(@intCast(r), @intCast(c));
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
        return detect(gpa, ref, n, n, .{ .dead = dead, .shadow = true, .grow = 0 });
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

test "nothing asked, nothing masked" {
    const gpa = testing.allocator;
    const ref = try synthetic(gpa, false);
    defer gpa.free(ref);
    const f = try detect(gpa, ref, 64, 64, .{});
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
