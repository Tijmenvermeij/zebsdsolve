// Pattern preprocessing on a batch of images [n][h][w] of f32 (after common.wgsl). The same
// kernel filters experimental patterns and, as two images, a master pattern's hemispheres.
//
//   load       stored pixels (8 or 16 bit integers or f32, packed in words) → f32, through
//              the generalized Anscombe transform when it is asked for (noise.zig)
//   prep_all   a workgroup an image, the whole chain in order: load (as above) and the static
//              background; the dynamic background (a Gaussian blur, subtracted or divided out);
//              CLAHE; the band pass (the difference of two blurs); the noise's weights; zero
//              mean and unit norm under the circular mask. With a pixel mask (F_MASK: the
//              pixels above 0 in `wts`) the blurs are first-order normalized convolutions over
//              the pixels that count (at each pixel the plane that fits them under the blur's
//              weights, see nc1), CLAHE sees the others at the mean of those that count, and
//              the others end at exactly 0: what they held never reaches a pixel that counts.
//              Each stage goes over the image in
//              turn, and the image and its scratch stay in cache from one stage to the next,
//              where a kernel a stage streamed the whole batch through memory each time.

// One Gaussian blur. Direct (bin 0): taps out to `radius` pixels each side, weights
// exp(−d² k.x). Wide: from sums over boxes of `bin` pixels (see blur), the coarse grid with a
// margin of `cpad` cells, its blur reaching `radius` pixels at exp(−d² k.x), the spread back
// over the pixels at exp(−d² k.y).
struct Blur {
    radius: u32,
    bin: u32,
    cpad: u32,
    pad0: u32,
    k: vec4<f32>,
};

struct PrepP {
    n: u32,
    h: u32,
    w: u32,
    grid_x: u32,
    // pixel type to load (0: u8, 1: u16, 2: f32; 3: the images hold their values already)
    pixel: u32,
    // the stages (F_ below)
    flags: u32,
    // CLAHE: tiles per side and histogram levels
    tiles: u32,
    bins: u32,
    // CLAHE: rows and columns of reflected padding that make the image a whole number of
    // tiles, and a tile's size
    pad_h: u32,
    pad_w: u32,
    tile_h: u32,
    tile_w: u32,
    // scratch: floats an image, and where among them the band pass's fine image, a blur's
    // two grids (a, b) and CLAHE's tables (at a) start
    stride: u32,
    at_fine: u32,
    at_a: u32,
    at_b: u32,
    // the dispatch's first image in the batch (scratch and histograms are the dispatch's own)
    first: u32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
    // load: x 1 for the generalized Anscombe transform, y its a, z its b
    ans: vec4<f32>,
    // CLAHE: x the clip limit (multiples of the mean count per level)
    clip: vec4<f32>,
    // mask centre (row, col), squared radius in pixels (≤ 0: none)
    mask: vec4<f32>,
    // the dynamic background's blur, the band pass's fine and coarse ones
    blur: array<Blur, 3>,
};

const F_STATIC: u32 = 1u;
const F_DYNAMIC: u32 = 2u;
const F_DIVIDE: u32 = 4u;
const F_CLAHE: u32 = 8u;
const F_BANDPASS: u32 = 16u;
const F_FINE: u32 = 32u;
const F_WEIGHTS: u32 = 64u;
const F_NORMALIZE: u32 = 128u;
const F_MASK: u32 = 256u;

@group(0) @binding(0) var<uniform> pp: PrepP;
@group(0) @binding(1) var<storage, read> raw: array<u32>;
@group(0) @binding(2) var<storage, read_write> img: array<f32>;
// the static background, an image
@group(0) @binding(3) var<storage, read> other: array<f32>;
// the noise's weights, an image; with F_MASK, above 0 where a pixel counts (the pixel mask, or
// the weights times it)
@group(0) @binding(4) var<storage, read> wts: array<f32>;
@group(0) @binding(5) var<storage, read_write> hist: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> scr: array<f32>;

// Stored pixel i of the batch as f32, through the transform when it is asked for.
fn unpack(i: u32) -> f32 {
    var v = 0.0;
    if (pp.pixel == 0u) {
        v = f32((raw[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu);
    } else if (pp.pixel == 1u) {
        v = f32((raw[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu);
    } else {
        v = bitcast<f32>(raw[i]);
    }
    if (pp.ans.x > 0.5 && pp.ans.y > 0.0) {
        let a = pp.ans.y;
        v = 2.0 / a * sqrt(max(a * v + 0.375 * a * a + pp.ans.z, 0.0));
    }
    return v;
}

@compute @workgroup_size(256)
fn load(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let tid = flat_id(wid, lid, pp.grid_x, 256u);
    if (tid >= pp.n * pp.h * pp.w) { return; }
    img[tid] = unpack(tid);
}

var<workgroup> red: array<vec2<f32>, 256>;

// The workgroup's sum of v, its extremes (min of x, max of y).
fn reduce_sum(lid: u32, v: vec2<f32>) -> vec2<f32> {
    red[lid] = v;
    workgroupBarrier();
    for (var off = 128u; off > 0u; off = off >> 1u) {
        if (lid < off) { red[lid] = red[lid] + red[lid + off]; }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

fn reduce_ext(lid: u32, v: vec2<f32>) -> vec2<f32> {
    red[lid] = v;
    workgroupBarrier();
    for (var off = 128u; off > 0u; off = off >> 1u) {
        if (lid < off) { red[lid] = vec2<f32>(min(red[lid].x, red[lid + off].x), max(red[lid].y, red[lid + off].y)); }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

fn sget2(o: u32) -> vec2<f32> {
    return vec2<f32>(scr[o], scr[o + 1u]);
}

fn sput2(o: u32, v: vec2<f32>) {
    scr[o] = v.x;
    scr[o + 1u] = v.y;
}

// The direct blur's weights exp(−d² / 2σ²) at btab[d + BLUR_MID], zero beyond the radius; the
// direct path is under 12 pixels of deviation (prep.zig), so its radius under 37, and an
// invocation's taps reach 3 further.
const BLUR_MID: i32 = 48;
var<workgroup> btab: array<f32, 97>;
// The wide blur's weights where the cells are whole: the coarse blur's by the cells' distance
// (ctab[Δ + CT_MID]), the spread's by a pixel's place in its cell and the cell (stab)
const CT_MID: i32 = 63;
const ST_MAX: u32 = 128u;
var<workgroup> ctab: array<f32, 127>;
var<workgroup> stab: array<f32, ST_MAX>;

fn blur_weights(j: u32, lid: u32) {
    workgroupBarrier();
    let r = i32(pp.blur[j].radius);
    for (var i = i32(lid); i < 2 * BLUR_MID + 1; i = i + 256) {
        let d = i - BLUR_MID;
        btab[i] = select(0.0, exp(-f32(d * d) * pp.blur[j].k.x), abs(d) <= r);
    }
    workgroupBarrier();
}

// Centre (in pixels) and width of coarse cell `jr` along an axis of n pixels, cells of s;
// cells outside the image are whole.
fn cell(jr: i32, n: u32, s: u32) -> vec2<f32> {
    let lo = jr * i32(s);
    var hi = lo + i32(s);
    if (jr >= 0 && lo < i32(n)) { hi = min(hi, i32(n)); }
    return vec2<f32>(0.5 * f32(lo + hi - 1), f32(hi - lo));
}

// What a blur does with pixel i's blurred value v: the dynamic background subtracted or
// divided out (kind 0), kept as the band pass's fine image (1), or the band pass's coarse one
// taken from the fine one (2).
fn deliver(kind: u32, ib: u32, sb: u32, i: u32, v: f32) {
    switch kind {
        case 0u: {
            if ((pp.flags & F_DIVIDE) != 0u) {
                img[ib + i] = img[ib + i] / max(v, 1e-6);
            } else {
                img[ib + i] = img[ib + i] - v;
            }
        }
        case 1u: {
            scr[sb + pp.at_fine + i] = v;
        }
        default: {
            var f = img[ib + i];
            if ((pp.flags & F_FINE) != 0u) { f = scr[sb + pp.at_fine + i]; }
            img[ib + i] = f - v;
        }
    }
}

// Whether pixel i of an image counts (F_MASK; every pixel without it).
fn pvalid(i: u32) -> bool {
    return (pp.flags & F_MASK) == 0u || wts[i] > 0.0;
}

// Under the pixel mask (F_MASK) every blur is a first-order normalized convolution: at each
// output pixel p, the plane a + b·dx + c·dy (dx, dy: a pixel's offset from p) that fits the
// pixels that count in the least-squares sense, each weighted by the blur's weight g, and the
// value a it takes at p. A plain average of the pixels that count (zeroth order, blur(I · m) /
// blur(m)) is one-sided where they end, and on a sloping background (a shadow's edge) biased
// there; the fit reproduces a plane exactly, up to the edge. Where the window is whole and
// symmetric its first moments vanish and the fit is the average. It takes nine windowed sums,
// moments about p:
//   a = Σ g m (1, dx, dy),  b = Σ g m (dx², dy², dx·dy),  f = Σ g m I (1, dx, dy).
struct M9 {
    a: vec3<f32>,
    b: vec3<f32>,
    f: vec3<f32>,
};

fn m9_zero() -> M9 {
    return M9(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
}

// acc + g · m, m's moments (about a point d to the right of the new one along x, or below it
// along y) taken about the new point: dx → dx + d (the parallel-axis shifts). Every stage
// carries moments about points near it, never about a far origin, so f32 loses nothing to
// cancellation.
fn m9_add_x(acc: M9, g: f32, d: f32, m: M9) -> M9 {
    let gd = g * d;
    return M9(acc.a + g * m.a + vec3<f32>(0.0, gd * m.a.x, 0.0),
              acc.b + g * m.b + vec3<f32>(gd * (2.0 * m.a.y + d * m.a.x), 0.0, gd * m.a.z),
              acc.f + g * m.f + vec3<f32>(0.0, gd * m.f.x, 0.0));
}

fn m9_add_y(acc: M9, g: f32, d: f32, m: M9) -> M9 {
    let gd = g * d;
    return M9(acc.a + g * m.a + vec3<f32>(0.0, 0.0, gd * m.a.x),
              acc.b + g * m.b + vec3<f32>(0.0, gd * (2.0 * m.a.z + d * m.a.x), gd * m.a.y),
              acc.f + g * m.f + vec3<f32>(0.0, 0.0, gd * m.f.x));
}

fn sget9(o: u32) -> M9 {
    return M9(vec3<f32>(scr[o], scr[o + 1u], scr[o + 2u]), vec3<f32>(scr[o + 3u], scr[o + 4u], scr[o + 5u]),
              vec3<f32>(scr[o + 6u], scr[o + 7u], scr[o + 8u]));
}

fn sput9(o: u32, m: M9) {
    scr[o] = m.a.x;
    scr[o + 1u] = m.a.y;
    scr[o + 2u] = m.a.z;
    scr[o + 3u] = m.b.x;
    scr[o + 4u] = m.b.y;
    scr[o + 5u] = m.b.z;
    scr[o + 6u] = m.f.x;
    scr[o + 7u] = m.f.y;
    scr[o + 8u] = m.f.z;
}

// The fit's conditioning, both independent of the weights' scale and of the coordinates'. With
// x̄ the pixels' mean offset and C their 2 × 2 covariance (as weighted): the fit falls back to
// the average where C's smaller eigenvalue is under κ = 0.01 of its larger (det C ≤ NC1_RATIO ·
// (tr C)², NC1_RATIO = κ / (1 + κ)²: the pixels that count lie near a line, a strip one or two
// pixels wide under a wide blur, or a pixel alone), or where p lies far out from them
// (x̄ᵀ C⁻¹ x̄ > NC1_LEVER; at a straight edge it is 1.75, in a right-angled corner 3.5).
const NC1_RATIO: f32 = 0.0098030;
const NC1_LEVER: f32 = 16.0;

// The value at p of the fitted plane (0 where nothing counted). `pos`: a background to divide
// by, whose fit is kept only above 0.
fn nc1(m: M9, pos: bool) -> f32 {
    let m0 = m.a.x;
    if (!(m0 > 0.0)) { return 0.0; }
    let inv = 1.0 / m0;
    let c = m.a.yz * inv;
    let f0 = m.f.x * inv;
    let cxx = m.b.x * inv - c.x * c.x;
    let cyy = m.b.y * inv - c.y * c.y;
    let cxy = m.b.z * inv - c.x * c.y;
    // covariances of the offsets with I
    let rx = m.f.y * inv - c.x * f0;
    let ry = m.f.z * inv - c.y * f0;
    let t = cxx + cyy;
    let det = cxx * cyy - cxy * cxy;
    let lever = cyy * c.x * c.x - 2.0 * cxy * c.x * c.y + cxx * c.y * c.y;
    if (!(det > NC1_RATIO * t * t) || lever > NC1_LEVER * det) { return f0; }
    let bx = (cyy * rx - cxy * ry) / det;
    let by = (cxx * ry - cxy * rx) / det;
    let a = f0 - (bx * c.x + by * c.y);
    if (pos && !(a > 0.0)) { return f0; }
    return a;
}

// A row's sums about a pixel: Σ g m (1, dx, dx²) and Σ g m I (1, dx).
struct R5 {
    a: vec3<f32>,
    f: vec2<f32>,
};

fn r5_add(acc: R5, g: f32, d: f32, v: f32) -> R5 {
    let gd = g * d;
    return R5(acc.a + vec3<f32>(g, gd, gd * d), acc.f + vec2<f32>(g, gd) * v);
}

// The direct blur under the pixel mask: the rows' sums about each pixel (five floats a pixel,
// grid a), then the columns' about each pixel (all nine, the y shifts added), the fit delivered.
// Pixels outside the image do not count. Each invocation takes four neighbouring pixels along
// the axis, as the plain blur.
fn blur_direct_masked(j: u32, kind: u32, lid: u32, ib: u32, sb: u32) {
    let h = pp.h;
    let w = pp.w;
    let ga = sb + pp.at_a;
    let pos = kind == 0u && (pp.flags & F_DIVIDE) != 0u;
    blur_weights(j, lid);
    let r = i32(pp.blur[j].radius);
    let wq = (w + 3u) / 4u;
    for (var q = lid; q < h * wq; q = q + 256u) {
        let line = (q / wq) * w;
        let c0 = i32((q % wq) * 4u);
        var s0 = R5(vec3<f32>(0.0), vec2<f32>(0.0));
        var s1 = s0;
        var s2 = s0;
        var s3 = s0;
        let x0 = max(c0 - r, 0);
        for (var x = x0; x <= min(c0 + 3 + r, i32(w) - 1); x = x + 1) {
            if (!pvalid(line + u32(x))) { continue; }
            let v = img[ib + line + u32(x)];
            let d = x - c0;
            s0 = r5_add(s0, btab[d + BLUR_MID], f32(d), v);
            s1 = r5_add(s1, btab[d - 1 + BLUR_MID], f32(d - 1), v);
            s2 = r5_add(s2, btab[d - 2 + BLUR_MID], f32(d - 2), v);
            s3 = r5_add(s3, btab[d - 3 + BLUR_MID], f32(d - 3), v);
        }
        let at = ga + 5u * (line + u32(c0));
        sput5(at, s0);
        if (c0 + 1 < i32(w)) { sput5(at + 5u, s1); }
        if (c0 + 2 < i32(w)) { sput5(at + 10u, s2); }
        if (c0 + 3 < i32(w)) { sput5(at + 15u, s3); }
    }
    storageBarrier();
    let hq = (h + 3u) / 4u;
    for (var q = lid; q < hq * w; q = q + 256u) {
        let col = q % w;
        let r0 = i32((q / w) * 4u);
        var s0 = m9_zero();
        var s1 = s0;
        var s2 = s0;
        var s3 = s0;
        let y0 = max(r0 - r, 0);
        for (var y = y0; y <= min(r0 + 3 + r, i32(h) - 1); y = y + 1) {
            let o = ga + 5u * (u32(y) * w + col);
            let m = M9(vec3<f32>(scr[o], scr[o + 1u], 0.0), vec3<f32>(scr[o + 2u], 0.0, 0.0), vec3<f32>(scr[o + 3u], scr[o + 4u], 0.0));
            let d = y - r0;
            s0 = m9_add_y(s0, btab[d + BLUR_MID], f32(d), m);
            s1 = m9_add_y(s1, btab[d - 1 + BLUR_MID], f32(d - 1), m);
            s2 = m9_add_y(s2, btab[d - 2 + BLUR_MID], f32(d - 2), m);
            s3 = m9_add_y(s3, btab[d - 3 + BLUR_MID], f32(d - 3), m);
        }
        let at = u32(r0) * w + col;
        deliver(kind, ib, sb, at, nc1(s0, pos));
        if (r0 + 1 < i32(h)) { deliver(kind, ib, sb, at + w, nc1(s1, pos)); }
        if (r0 + 2 < i32(h)) { deliver(kind, ib, sb, at + 2u * w, nc1(s2, pos)); }
        if (r0 + 3 < i32(h)) { deliver(kind, ib, sb, at + 3u * w, nc1(s3, pos)); }
    }
    storageBarrier();
}

fn sput5(o: u32, s: R5) {
    scr[o] = s.a.x;
    scr[o + 1u] = s.a.y;
    scr[o + 2u] = s.a.z;
    scr[o + 3u] = s.f.x;
    scr[o + 4u] = s.f.y;
}

// The coarse blur's weight between cells jc and jr (the latter's centre at c) and the offset of
// jc's centre from c, as the wide blur takes them.
fn coarse_tap(jc: i32, jr: i32, c: f32, n: u32, s: u32, cut: bool, last: i32, kc: f32) -> vec2<f32> {
    let d = cell(jc, n, s).x - c;
    if (cut && (jc == last || jr == last)) { return vec2<f32>(exp(-d * d * kc), d); }
    return vec2<f32>(ctab[jc - jr + CT_MID], d);
}

// The spread's weight from cell jr to pixel x (at m of its own cell's table) and the offset of
// the cell's centre from x.
fn spread_tap(jr: i32, x: u32, m: u32, n: u32, s: u32, st_ok: bool, cut: bool, last: i32, ks: f32) -> vec2<f32> {
    let cw = cell(jr, n, s);
    let d = cw.x - f32(x);
    if (st_ok && !(cut && jr == last)) { return vec2<f32>(stab[m], d); }
    return vec2<f32>(cw.y * exp(-d * d * ks), d);
}

// The wide blur under the pixel mask: as blur's wide path (the same boxes, coarse blur and
// spread, the same weights), each stage carrying the nine sums about its own points: the boxes'
// about their centres, the coarse cells' about theirs, the pixels' about themselves; the fit
// delivered.
fn blur_wide_masked(j: u32, kind: u32, lid: u32, ib: u32, sb: u32) {
    let h = pp.h;
    let w = pp.w;
    let s = pp.blur[j].bin;
    let ga = sb + pp.at_a;
    let gb = sb + pp.at_b;
    let pos = kind == 0u && (pp.flags & F_DIVIDE) != 0u;
    let cpad = pp.blur[j].cpad;
    let ws = (w + s - 1u) / s;
    let hs = (h + s - 1u) / s;
    let wp = ws + 2u * cpad;
    let hp = hs + 2u * cpad;
    let reach = f32(pp.blur[j].radius);
    let kc = pp.blur[j].k.x;
    let ks = pp.blur[j].k.y;
    let cut_x = (w % s) != 0u;
    let cut_y = (h % s) != 0u;
    let last_x = i32(ws) - 1;
    let last_y = i32(hs) - 1;
    let nu = 2u * cpad + 1u;
    let st_ok = s * nu <= ST_MAX;
    workgroupBarrier();
    for (var i = i32(lid); i < 2 * CT_MID + 1; i = i + 256) {
        let d = f32((i - CT_MID) * i32(s));
        ctab[i] = exp(-d * d * kc);
    }
    if (st_ok) {
        for (var i = lid; i < s * nu; i = i + 256u) {
            let d = f32(i / nu) - (f32((i32(i % nu) - i32(cpad)) * i32(s)) + 0.5 * f32(s - 1u));
            stab[i] = f32(s) * exp(-d * d * ks);
        }
    }
    workgroupBarrier();
    // box sums [hs][ws] into a, about each box's centre
    for (var t = lid; t < hs * ws; t = t + 256u) {
        let jj = t % ws;
        let i = t / ws;
        let r1 = min((i + 1u) * s, h);
        let c1 = min((jj + 1u) * s, w);
        let cx = cell(i32(jj), w, s).x;
        let cy = cell(i32(i), h, s).x;
        var m = m9_zero();
        for (var y = i * s; y < r1; y = y + 1u) {
            let v = f32(y) - cy;
            for (var x = jj * s; x < c1; x = x + 1u) {
                if (!pvalid(y * w + x)) { continue; }
                let u = f32(x) - cx;
                let o = vec3<f32>(1.0, u, v);
                m = M9(m.a + o, m.b + vec3<f32>(u * u, v * v, u * v), m.f + img[ib + y * w + x] * o);
            }
        }
        sput9(ga + 9u * t, m);
    }
    storageBarrier();
    // along the rows, onto the grid with its margin: [hs][wp] into b
    for (var t = lid; t < hs * wp; t = t + 256u) {
        let line = t / wp;
        let jr = i32(t % wp) - i32(cpad);
        let c = cell(jr, w, s).x;
        let j0 = max(i32(floor((c - reach) / f32(s))), 0);
        let j1 = min(i32(floor((c + reach) / f32(s))), i32(ws) - 1);
        let row = ga + 9u * line * ws;
        var acc = m9_zero();
        for (var jc = j0; jc <= j1; jc = jc + 1) {
            let gd = coarse_tap(jc, jr, c, w, s, cut_x, last_x, kc);
            acc = m9_add_x(acc, gd.x, gd.y, sget9(row + 9u * u32(jc)));
        }
        sput9(gb + 9u * t, acc);
    }
    storageBarrier();
    // along the columns: [hp][wp] into a
    for (var t = lid; t < hp * wp; t = t + 256u) {
        let col = t % wp;
        let ir = i32(t / wp) - i32(cpad);
        let c = cell(ir, h, s).x;
        let i0 = max(i32(floor((c - reach) / f32(s))), 0);
        let i1 = min(i32(floor((c + reach) / f32(s))), i32(hs) - 1);
        var acc = m9_zero();
        for (var ic = i0; ic <= i1; ic = ic + 1) {
            let gd = coarse_tap(ic, ir, c, h, s, cut_y, last_y, kc);
            acc = m9_add_y(acc, gd.x, gd.y, sget9(gb + 9u * (u32(ic) * wp + col)));
        }
        sput9(ga + 9u * t, acc);
    }
    storageBarrier();
    // spread along the rows: [hp][w] into b
    for (var t = lid; t < hp * w; t = t + 256u) {
        let x = t % w;
        let base = (t / w) * wp;
        let own = x / s;
        let m = (x % s) * nu;
        var acc = m9_zero();
        for (var u = 0u; u < nu; u = u + 1u) {
            let gd = spread_tap(i32(own + u) - i32(cpad), x, m + u, w, s, st_ok, cut_x, last_x, ks);
            acc = m9_add_x(acc, gd.x, gd.y, sget9(ga + 9u * (base + own + u)));
        }
        sput9(gb + 9u * t, acc);
    }
    storageBarrier();
    // and along the columns, delivered
    for (var t = lid; t < h * w; t = t + 256u) {
        let x = t % w;
        let y = t / w;
        let own = y / s;
        let m = (y % s) * nu;
        var acc = m9_zero();
        for (var u = 0u; u < nu; u = u + 1u) {
            let gd = spread_tap(i32(own + u) - i32(cpad), y, m + u, h, s, st_ok, cut_y, last_y, ks);
            acc = m9_add_y(acc, gd.x, gd.y, sget9(gb + 9u * ((own + u) * w + x)));
        }
        deliver(kind, ib, sb, t, nc1(acc, pos));
    }
    storageBarrier();
}

// Blur j of the image (at ib; its scratch at sb), each pixel's value to deliver(kind).
//
// Direct: separable, an invocation blurring four neighbouring pixels along the axis (each pixel
// it reads serves the four sums, each still adding its taps in the order of d), renormalized
// at the edges.
//
// Wide: a Gaussian costs its width in taps at every pixel, twice, and a dynamic background's
// is a sixth of the pattern wide. But a Gaussian of deviation σ is so smooth that sums over
// boxes of s = σ / 6 pixels hold all it needs: the pixels are summed over boxes, the box sums
// blurred on their own coarse grid (rows, then columns) and spread back over the pixels by a
// narrow Gaussian of deviation s (rows, then columns); the variances of the box, the coarse
// blur and the spread add up to σ². Sums of pixels and counts of pixels travel side by side
// and are divided at the end, which is the renormalization at the edges; the coarse grid
// carries a margin of cells outside the image so that the spread is never cut off there. On
// real patterns the result lies within 0.2 % (rms) of the Gaussian carried to 6 σ, closer
// than the direct blur, which stops at 3 σ, comes to it (0.5 %).
fn blur(j: u32, kind: u32, lid: u32, ib: u32, sb: u32) {
    let h = pp.h;
    let w = pp.w;
    let s = pp.blur[j].bin;
    let ga = sb + pp.at_a;
    let gb = sb + pp.at_b;
    if ((pp.flags & F_MASK) != 0u) {
        if (s == 0u) { blur_direct_masked(j, kind, lid, ib, sb); } else { blur_wide_masked(j, kind, lid, ib, sb); }
        return;
    }
    if (s == 0u) {
        blur_weights(j, lid);
        let r = i32(pp.blur[j].radius);
        // rows into grid a
        let wq = (w + 3u) / 4u;
        for (var q = lid; q < h * wq; q = q + 256u) {
            let line = (q / wq) * w;
            let c0 = i32((q % wq) * 4u);
            var s0 = vec2<f32>(0.0, 0.0);
            var s1 = vec2<f32>(0.0, 0.0);
            var s2 = vec2<f32>(0.0, 0.0);
            var s3 = vec2<f32>(0.0, 0.0);
            let x0 = max(c0 - r, 0);
            // the four outputs' weights at x: g(x − c0), g(x − c0 − 1), … (each step reads one)
            var g1 = btab[x0 - c0 - 1 + BLUR_MID];
            var g2 = btab[x0 - c0 - 2 + BLUR_MID];
            var g3 = btab[x0 - c0 - 3 + BLUR_MID];
            for (var x = x0; x <= min(c0 + 3 + r, i32(w) - 1); x = x + 1) {
                let v = img[ib + line + u32(x)];
                let g0 = btab[x - c0 + BLUR_MID];
                s0 = s0 + vec2<f32>(g0 * v, g0);
                s1 = s1 + vec2<f32>(g1 * v, g1);
                s2 = s2 + vec2<f32>(g2 * v, g2);
                s3 = s3 + vec2<f32>(g3 * v, g3);
                g3 = g2;
                g2 = g1;
                g1 = g0;
            }
            let at = ga + line + u32(c0);
            scr[at] = s0.x / s0.y;
            if (c0 + 1 < i32(w)) { scr[at + 1u] = s1.x / s1.y; }
            if (c0 + 2 < i32(w)) { scr[at + 2u] = s2.x / s2.y; }
            if (c0 + 3 < i32(w)) { scr[at + 3u] = s3.x / s3.y; }
        }
        storageBarrier();
        // columns, delivered
        let hq = (h + 3u) / 4u;
        for (var q = lid; q < hq * w; q = q + 256u) {
            let col = q % w;
            let r0 = i32((q / w) * 4u);
            var s0 = vec2<f32>(0.0, 0.0);
            var s1 = vec2<f32>(0.0, 0.0);
            var s2 = vec2<f32>(0.0, 0.0);
            var s3 = vec2<f32>(0.0, 0.0);
            let y0 = max(r0 - r, 0);
            var g1 = btab[y0 - r0 - 1 + BLUR_MID];
            var g2 = btab[y0 - r0 - 2 + BLUR_MID];
            var g3 = btab[y0 - r0 - 3 + BLUR_MID];
            for (var y = y0; y <= min(r0 + 3 + r, i32(h) - 1); y = y + 1) {
                let v = scr[ga + u32(y) * w + col];
                let g0 = btab[y - r0 + BLUR_MID];
                s0 = s0 + vec2<f32>(g0 * v, g0);
                s1 = s1 + vec2<f32>(g1 * v, g1);
                s2 = s2 + vec2<f32>(g2 * v, g2);
                s3 = s3 + vec2<f32>(g3 * v, g3);
                g3 = g2;
                g2 = g1;
                g1 = g0;
            }
            let at = u32(r0) * w + col;
            deliver(kind, ib, sb, at, s0.x / s0.y);
            if (r0 + 1 < i32(h)) { deliver(kind, ib, sb, at + w, s1.x / s1.y); }
            if (r0 + 2 < i32(h)) { deliver(kind, ib, sb, at + 2u * w, s2.x / s2.y); }
            if (r0 + 3 < i32(h)) { deliver(kind, ib, sb, at + 3u * w, s3.x / s3.y); }
        }
        storageBarrier();
        return;
    }
    let cpad = pp.blur[j].cpad;
    let ws = (w + s - 1u) / s;
    let hs = (h + s - 1u) / s;
    let wp = ws + 2u * cpad;
    let hp = hs + 2u * cpad;
    let reach = f32(pp.blur[j].radius);
    let kc = pp.blur[j].k.x;
    let ks = pp.blur[j].k.y;
    // the last cell along an axis is cut short where the image is not a whole number of
    // cells; the weights that involve it are computed where they are needed, the others read
    let cut_x = (w % s) != 0u;
    let cut_y = (h % s) != 0u;
    let last_x = i32(ws) - 1;
    let last_y = i32(hs) - 1;
    let nu = 2u * cpad + 1u;
    let st_ok = s * nu <= ST_MAX;
    workgroupBarrier();
    for (var i = i32(lid); i < 2 * CT_MID + 1; i = i + 256) {
        let d = f32((i - CT_MID) * i32(s));
        ctab[i] = exp(-d * d * kc);
    }
    if (st_ok) {
        for (var i = lid; i < s * nu; i = i + 256u) {
            // pixel m of its cell, cell u of the 2 cpad + 1 about it
            let d = f32(i / nu) - (f32((i32(i % nu) - i32(cpad)) * i32(s)) + 0.5 * f32(s - 1u));
            stab[i] = f32(s) * exp(-d * d * ks);
        }
    }
    workgroupBarrier();
    // box sums [hs][ws] into a
    for (var t = lid; t < hs * ws; t = t + 256u) {
        let jj = t % ws;
        let i = t / ws;
        let r1 = min((i + 1u) * s, h);
        let c1 = min((jj + 1u) * s, w);
        var acc = 0.0;
        for (var y = i * s; y < r1; y = y + 1u) {
            for (var x = jj * s; x < c1; x = x + 1u) { acc = acc + img[ib + y * w + x]; }
        }
        sput2(ga + 2u * t, vec2<f32>(acc, f32((r1 - i * s) * (c1 - jj * s))));
    }
    storageBarrier();
    // along the rows, onto the grid with its margin: [hs][wp] into b
    for (var t = lid; t < hs * wp; t = t + 256u) {
        let line = t / wp;
        let jr = i32(t % wp) - i32(cpad);
        let c = cell(jr, w, s).x;
        let j0 = max(i32(floor((c - reach) / f32(s))), 0);
        let j1 = min(i32(floor((c + reach) / f32(s))), i32(ws) - 1);
        let row = ga + 2u * line * ws;
        var acc = vec2<f32>(0.0, 0.0);
        if (cut_x && jr == last_x) {
            for (var jc = j0; jc <= j1; jc = jc + 1) {
                let d = cell(jc, w, s).x - c;
                acc = acc + exp(-d * d * kc) * sget2(row + 2u * u32(jc));
            }
        } else {
            let jw = select(j1, min(j1, last_x - 1), cut_x);
            for (var jc = j0; jc <= jw; jc = jc + 1) {
                acc = acc + ctab[jc - jr + CT_MID] * sget2(row + 2u * u32(jc));
            }
            if (cut_x && j1 == last_x) {
                let d = cell(last_x, w, s).x - c;
                acc = acc + exp(-d * d * kc) * sget2(row + 2u * u32(last_x));
            }
        }
        sput2(gb + 2u * t, acc);
    }
    storageBarrier();
    // along the columns: [hp][wp] into a
    for (var t = lid; t < hp * wp; t = t + 256u) {
        let col = t % wp;
        let ir = i32(t / wp) - i32(cpad);
        let c = cell(ir, h, s).x;
        let i0 = max(i32(floor((c - reach) / f32(s))), 0);
        let i1 = min(i32(floor((c + reach) / f32(s))), i32(hs) - 1);
        var acc = vec2<f32>(0.0, 0.0);
        if (cut_y && ir == last_y) {
            for (var ic = i0; ic <= i1; ic = ic + 1) {
                let d = cell(ic, h, s).x - c;
                acc = acc + exp(-d * d * kc) * sget2(gb + 2u * (u32(ic) * wp + col));
            }
        } else {
            let iw = select(i1, min(i1, last_y - 1), cut_y);
            for (var ic = i0; ic <= iw; ic = ic + 1) {
                acc = acc + ctab[ic - ir + CT_MID] * sget2(gb + 2u * (u32(ic) * wp + col));
            }
            if (cut_y && i1 == last_y) {
                let d = cell(last_y, h, s).x - c;
                acc = acc + exp(-d * d * kc) * sget2(gb + 2u * (u32(last_y) * wp + col));
            }
        }
        sput2(ga + 2u * t, acc);
    }
    storageBarrier();
    // spread along the rows, each pixel column from the cpad cells either side of its own:
    // [hp][w] into b
    for (var t = lid; t < hp * w; t = t + 256u) {
        let x = t % w;
        let base = (t / w) * wp;
        let own = x / s;
        let m = (x % s) * nu;
        var acc = vec2<f32>(0.0, 0.0);
        for (var u = 0u; u < nu; u = u + 1u) {
            let jr = i32(own + u) - i32(cpad);
            var g = 0.0;
            if (st_ok && !(cut_x && jr == last_x)) {
                g = stab[m + u];
            } else {
                let cw = cell(jr, w, s);
                let d = f32(x) - cw.x;
                g = cw.y * exp(-d * d * ks);
            }
            acc = acc + g * sget2(ga + 2u * (base + own + u));
        }
        sput2(gb + 2u * t, acc);
    }
    storageBarrier();
    // and along the columns, delivered
    for (var t = lid; t < h * w; t = t + 256u) {
        let x = t % w;
        let y = t / w;
        let own = y / s;
        let m = (y % s) * nu;
        var acc = vec2<f32>(0.0, 0.0);
        for (var u = 0u; u < nu; u = u + 1u) {
            let ir = i32(own + u) - i32(cpad);
            var g = 0.0;
            if (st_ok && !(cut_y && ir == last_y)) {
                g = stab[m + u];
            } else {
                let cw = cell(ir, h, s);
                let d = f32(y) - cw.x;
                g = cw.y * exp(-d * d * ks);
            }
            acc = acc + g * sget2(gb + 2u * ((own + u) * w + x));
        }
        deliver(kind, ib, sb, t, acc.x / acc.y);
    }
    storageBarrier();
}

// CLAHE. The image is stretched to [0, 1] between its extremes and padded by reflection at
// its top and left to a whole number of tiles; each tile's histogram is clipped and what was
// cut is spread over its levels; a pixel takes the equalized value from the tables of the four
// tiles whose centres are nearest (bilinearly between those centres, the outer tables held
// beyond them, as OpenCV and scikit-image place them), each read between its two nearest levels.
fn clahe_reflect(i: u32, n: u32, pad: u32) -> u32 {
    if (n <= 1u) { return 0u; }
    var x = i32(i) - i32(pad);
    if (x < 0) { x = -x; }
    if (x >= i32(n)) { x = 2 * i32(n) - 2 - x; }
    return u32(clamp(x, 0, i32(n) - 1));
}

fn level(local: bool, hb: u32, i: u32) -> u32 {
    if (local) { return atomicLoad(&hsh[i]); }
    return atomicLoad(&hist[hb + i]);
}

// the histograms in workgroup memory when the tiles' levels fit (CLAHE's defaults: 1024; more
// workgroup memory costs every stage occupancy)
const HIST_MAX: u32 = 1024u;
var<workgroup> hsh: array<atomic<u32>, HIST_MAX>;

fn clahe(lid: u32, ib: u32, sb: u32, l: u32) {
    let h = pp.h;
    let w = pp.w;
    let hw = h * w;
    var ext = vec2<f32>(3.4e38, -3.4e38);
    for (var i = lid; i < hw; i = i + 256u) {
        let v = img[ib + i];
        ext = vec2<f32>(min(ext.x, v), max(ext.y, v));
    }
    let e = reduce_ext(lid, ext);
    let lo = e.x;
    let k = 1.0 / max(e.y - lo, 1e-20);
    // this image's histograms, from nothing
    let nt = pp.tiles * pp.tiles;
    let local = nt * pp.bins <= HIST_MAX;
    let hb = l * nt * pp.bins;
    for (var t = lid; t < nt * pp.bins; t = t + 256u) {
        if (local) { atomicStore(&hsh[t], 0u); } else { atomicStore(&hist[hb + t], 0u); }
    }
    workgroupBarrier();
    storageBarrier();
    let hp = h + pp.pad_h;
    let wp = w + pp.pad_w;
    for (var t = lid; t < hp * wp; t = t + 256u) {
        let py = t / wp;
        let px = t % wp;
        let oy = clahe_reflect(py, h, pp.pad_h);
        let ox = clahe_reflect(px, w, pp.pad_w);
        let v = clamp((img[ib + oy * w + ox] - lo) * k, 0.0, 1.0);
        let bin = u32(clamp(v * f32(pp.bins - 1u), 0.0, f32(pp.bins - 1u)));
        let tile = (py / pp.tile_h) * pp.tiles + px / pp.tile_w;
        if (local) { atomicAdd(&hsh[tile * pp.bins + bin], 1u); } else { atomicAdd(&hist[hb + tile * pp.bins + bin], 1u); }
    }
    workgroupBarrier();
    storageBarrier();
    // each tile's table, into the scratch
    let cb = sb + pp.at_a;
    let voxels = f32(max(pp.tile_h * pp.tile_w, 1u));
    let nb = f32(pp.bins);
    let limit = max(pp.clip.x * voxels / nb, 1.0);
    for (var t = lid; t < nt; t = t + 256u) {
        let base = t * pp.bins;
        var sumc = 0.0;
        for (var i = 0u; i < pp.bins; i = i + 1u) { sumc = sumc + min(f32(level(local, hb, base + i)), limit); }
        // what the clip cut, spread evenly; the remainder one count each to the first levels
        let clipped = voxels - sumc;
        let residual = i32(clipped - nb * floor(clipped / nb));
        let redist = (clipped - f32(residual)) / nb;
        var acc = 0.0;
        for (var i = 0u; i < pp.bins; i = i + 1u) {
            var c = min(f32(level(local, hb, base + i)), limit) + redist;
            if (i32(i) < residual) { c = c + 1.0; }
            acc = acc + c;
            scr[cb + base + i] = clamp(acc / voxels, 0.0, 1.0);
        }
    }
    storageBarrier();
    for (var i = lid; i < hw; i = i + 256u) {
        let row = i / w;
        let col = i % w;
        let v = clamp((img[ib + i] - lo) * k, 0.0, 1.0);
        let last = f32(pp.tiles - 1u);
        let gy = clamp((f32(row + pp.pad_h) + 0.5) / f32(pp.tile_h) - 0.5, 0.0, last);
        let gx = clamp((f32(col + pp.pad_w) + 0.5) / f32(pp.tile_w) - 0.5, 0.0, last);
        let y0 = u32(floor(gy));
        let x0 = u32(floor(gx));
        let y1 = min(y0 + 1u, pp.tiles - 1u);
        let x1 = min(x0 + 1u, pp.tiles - 1u);
        let fy = gy - f32(y0);
        let fx = gx - f32(x0);
        let bf = v * f32(pp.bins - 1u);
        let b0 = u32(clamp(floor(bf), 0.0, f32(pp.bins - 2u)));
        let fb = bf - f32(b0);
        let b1 = b0 + 1u;
        let i00 = cb + (y0 * pp.tiles + x0) * pp.bins;
        let i10 = cb + (y0 * pp.tiles + x1) * pp.bins;
        let i01 = cb + (y1 * pp.tiles + x0) * pp.bins;
        let i11 = cb + (y1 * pp.tiles + x1) * pp.bins;
        let c00 = mix(scr[i00 + b0], scr[i00 + b1], fb);
        let c10 = mix(scr[i10 + b0], scr[i10 + b1], fb);
        let c01 = mix(scr[i01 + b0], scr[i01 + b1], fb);
        let c11 = mix(scr[i11 + b0], scr[i11 + b1], fb);
        img[ib + i] = mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
    }
    storageBarrier();
}

fn masked(i: u32) -> bool {
    let dr = f32(i / pp.w) - pp.mask.x;
    let dc = f32(i % pp.w) - pp.mask.y;
    return pp.mask.z <= 0.0 || dr * dr + dc * dc <= pp.mask.z;
}

// Inside the circle and counting (pvalid).
fn counts(i: u32) -> bool {
    return masked(i) && pvalid(i);
}

// Before CLAHE under the pixel mask: the pixels that do not count at the mean of those that do
// (over the whole image, as CLAHE takes it), so that neither its extremes nor its histograms
// depend on what they held.
fn fill_masked(lid: u32, ib: u32) {
    let hw = pp.h * pp.w;
    var acc = vec2<f32>(0.0, 0.0);
    for (var i = lid; i < hw; i = i + 256u) {
        if (pvalid(i)) { acc = acc + vec2<f32>(img[ib + i], 1.0); }
    }
    let t = reduce_sum(lid, acc);
    let mean = t.x / max(t.y, 1.0);
    for (var i = lid; i < hw; i = i + 256u) {
        if (!pvalid(i)) { img[ib + i] = mean; }
    }
    storageBarrier();
}

// Each pixel's departure from the image's weighted mean under the mask, times its weight (the
// noise's matched filter, Engine.noiseWeights: the weighted correlation's centring). A plain
// product would print the weights' own shape on an image whose level is not zero, as CLAHE's is.
fn weigh(lid: u32, ib: u32) {
    let hw = pp.h * pp.w;
    let pm = (pp.flags & F_MASK) != 0u;
    var acc = vec2<f32>(0.0, 0.0);
    for (var i = lid; i < hw; i = i + 256u) {
        if (counts(i)) { acc = acc + wts[i] * vec2<f32>(img[ib + i], 1.0); }
    }
    let t = reduce_sum(lid, acc);
    let mean = t.x / max(t.y, 1e-30);
    for (var i = lid; i < hw; i = i + 256u) {
        // (a pixel that does not count may hold anything: 0, not 0 times it)
        if (pm) {
            img[ib + i] = select(0.0, wts[i] * (img[ib + i] - mean), pvalid(i));
        } else {
            img[ib + i] = wts[i] * (img[ib + i] - mean);
        }
    }
}

// Zero mean and unit norm under the mask (and the pixel mask), zero outside it.
fn normalize(lid: u32, ib: u32) {
    let hw = pp.h * pp.w;
    var acc = vec2<f32>(0.0, 0.0);
    for (var i = lid; i < hw; i = i + 256u) {
        if (counts(i)) { acc = acc + vec2<f32>(img[ib + i], 1.0); }
    }
    let t = reduce_sum(lid, acc);
    let mean = t.x / max(t.y, 1.0);
    var ss = 0.0;
    for (var i = lid; i < hw; i = i + 256u) {
        var v = 0.0;
        if (counts(i)) { v = img[ib + i] - mean; }
        img[ib + i] = v;
        ss = ss + v * v;
    }
    let inv = inverseSqrt(max(reduce_sum(lid, vec2<f32>(ss, 0.0)).x, 1e-30));
    for (var i = lid; i < hw; i = i + 256u) { img[ib + i] = img[ib + i] * inv; }
}

@compute @workgroup_size(256)
fn prep_all(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let l = wid.y * pp.grid_x + wid.x;
    if (l >= pp.n) { return; }
    let hw = pp.h * pp.w;
    let ib = (pp.first + l) * hw;
    let sb = l * pp.stride;
    if (pp.pixel < 3u || (pp.flags & F_STATIC) != 0u) {
        for (var i = lid; i < hw; i = i + 256u) {
            var v = 0.0;
            if (pp.pixel < 3u) { v = unpack(ib + i); } else { v = img[ib + i]; }
            if ((pp.flags & F_STATIC) != 0u) { v = v - other[i]; }
            img[ib + i] = v;
        }
        storageBarrier();
    }
    if ((pp.flags & F_DYNAMIC) != 0u) { blur(0u, 0u, lid, ib, sb); }
    if ((pp.flags & F_CLAHE) != 0u) {
        if ((pp.flags & F_MASK) != 0u) { fill_masked(lid, ib); }
        clahe(lid, ib, sb, l);
    }
    if ((pp.flags & F_BANDPASS) != 0u) {
        if ((pp.flags & F_FINE) != 0u) { blur(1u, 1u, lid, ib, sb); }
        blur(2u, 2u, lid, ib, sb);
    }
    if ((pp.flags & F_WEIGHTS) != 0u) {
        weigh(lid, ib);
        storageBarrier();
    }
    if ((pp.flags & F_NORMALIZE) != 0u) { normalize(lid, ib); }
}
