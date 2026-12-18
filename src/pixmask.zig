//! The detector's pixel mask: which stored pixels of every pattern carry no signal, found on
//! the host from one reference image (the scan's stored static background, else the patterns'
//! average). Two kinds (settings mask_dead, mask_shadow):
//!
//!   dead      pixels at or below 0 in the reference: a direct detector's gaps between its
//!             chips (Bruker's eWarp: rows and columns 50–52 of 103, 0 in every pattern),
//!             dead pixels
//!   shadow    the reference smoothed (a Gaussian of 1.5 pixels, the dead pixels left out of it:
//!             blur(R · m) / blur(m)) below `level` × its 95th percentile in the circular mask,
//!             in regions that reach the pattern's edge (dead pixels pass): a shadow cast on the
//!             detector from its border, not a dark patch inside
//!
//! The dead pixels are grown by `dead_grow` stored pixels (0: as they are) and the shadow by
//! `grow` (its edge is soft), each by a disc of that radius. Where the shadow would leave less
//! than half of the circle, it is dropped and the dead pixels alone are masked (a reference that
//! is not a detector's light, such as a background already divided out, or a level set too
//! high); where they alone would, nothing is masked. A reduced level takes a pixel as valid only
//! when every stored pixel it covers is.
//!
//! The mask is the same for every pattern of a scan: 1 the pixel counts, 0 it does not.
const std = @import("std");
const reduce = @import("reduce.zig");

pub const Options = struct {
    dead: bool = false,
    shadow: bool = false,
    /// the shadow's threshold, a fraction of the smoothed reference's 95th percentile
    level: f64 = 0.5,
    /// stored pixels the shadow is grown by
    grow: u32 = 1,
    /// stored pixels the dead pixels are grown by
    dead_grow: u32 = 0,
    /// the circular mask: centre (row, col) and squared radius in stored pixels (≤ 0: none)
    circle: [3]f32 = .{ 0, 0, 0 },
    /// the smoothing's deviation, pixels
    sigma: f64 = 1.5,
    /// the least share of the circle left valid for the mask to be applied
    least: f64 = 0.5,
};

pub const Found = struct {
    /// h × w: 1 the pixel counts, 0 masked (all 1 when not applied); the caller frees
    valid: []u8,
    /// pixels found dead, in the shadow (not dead), and masked in all after growing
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
    /// the shadow's threshold in the reference's levels (0 without a shadow search)
    threshold: f64 = 0,
};

fn inCircle(c: [3]f32, r: usize, col: usize) bool {
    if (c[2] <= 0) return true;
    const dr = @as(f64, @floatFromInt(r)) - c[0];
    const dc = @as(f64, @floatFromInt(col)) - c[1];
    return dr * dr + dc * dc <= c[2];
}

/// The mask of a reference image `ref` of h × w (row-major).
pub fn detect(gpa: std.mem.Allocator, ref: []const f32, h: u32, w: u32, o: Options) !Found {
    const n = @as(usize, h) * w;
    std.debug.assert(ref.len == n);
    const valid = try gpa.alloc(u8, n);
    errdefer gpa.free(valid);
    @memset(valid, 1);
    var out: Found = .{ .valid = valid };
    if (!o.dead and !o.shadow) return out;
    // dead: at or below 0 (or not a number)
    const dead = try gpa.alloc(bool, n);
    defer gpa.free(dead);
    for (ref, dead) |v, *d| d.* = !(v > 0);
    const masked = try gpa.alloc(bool, n);
    defer gpa.free(masked);
    @memset(masked, false);
    if (o.dead) {
        for (dead) |d| out.dead += @intFromBool(d);
        growInto(valid, dead, h, w, o.dead_grow);
    }
    if (o.shadow) {
        const sm = try smooth(gpa, ref, dead, h, w, o.sigma);
        defer gpa.free(sm);
        // the 95th percentile over the circle's live pixels
        var vals: std.ArrayList(f32) = .empty;
        defer vals.deinit(gpa);
        for (0..h) |r| for (0..w) |c| {
            const p = r * w + c;
            if (!dead[p] and inCircle(o.circle, r, c) and !std.math.isNan(sm[p])) try vals.append(gpa, sm[p]);
        };
        if (vals.items.len != 0) {
            std.mem.sort(f32, vals.items, {}, std.sort.asc(f32));
            const p95 = vals.items[@intFromFloat(@floor(0.95 * @as(f64, @floatFromInt(vals.items.len - 1))))];
            const t = o.level * p95;
            out.threshold = t;
            // candidates, and what reaches the pattern's edge through them (dead pixels pass on the edge only:
            // gaps that cross the detector must not carry the shadow inwards)
            const cand = try gpa.alloc(bool, n);
            defer gpa.free(cand);
            for (sm, dead, cand) |v, d, *k| k.* = !d and v < t;
            const seen = try gpa.alloc(bool, n);
            defer gpa.free(seen);
            @memset(seen, false);
            var stack: std.ArrayList(u32) = .empty;
            defer stack.deinit(gpa);
            for (0..h) |r| for (0..w) |c| {
                if (r != 0 and r + 1 != h and c != 0 and c + 1 != w) continue;
                const p = r * w + c;
                if ((cand[p] or dead[p]) and !seen[p]) {
                    seen[p] = true;
                    try stack.append(gpa, @intCast(p));
                }
            };
            while (stack.pop()) |p| {
                const r = p / w;
                const c = p % w;
                const nb = [4]?u32{
                    if (r > 0) p - w else null,
                    if (r + 1 < h) p + w else null,
                    if (c > 0) p - 1 else null,
                    if (c + 1 < w) p + 1 else null,
                };
                for (nb) |q_| if (q_) |q| {
                    const qr = q / w;
                    const qc = q % w;
                    const edge = qr == 0 or qr + 1 == h or qc == 0 or qc + 1 == w;
                    if (!seen[q] and (cand[q] or (dead[q] and edge))) {
                        seen[q] = true;
                        try stack.append(gpa, q);
                    }
                };
            }
            for (cand, seen, masked) |k, s, *m| {
                if (k and s) {
                    m.* = true;
                    out.shadow += 1;
                }
            }
        }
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

/// The reference smoothed by a Gaussian of `sigma` pixels with the dead pixels left out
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
    // along the diagonal r = c the shadow's edge lies where the smoothed reference crosses the
    // threshold; on the reference itself (no cross there) that is within 2 pixels
    var edge_ref: ?usize = null;
    for (0..31) |i| {
        if (ref[i * 64 + i] >= f.threshold) {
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
