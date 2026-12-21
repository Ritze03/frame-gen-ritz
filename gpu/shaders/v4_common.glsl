// MotionVersion::V4 (design: gpu/V4.md): V4's own buffer (binding 16) and the small maths every V4 pass shares. Included after common.glsl and
// v3_common.glsl (the push block V3PC and bindings 13-15: V4 keeps V3's three buffers in V3's exact layout, so a V3 pass that V4 reuses runs on them
// unchanged). Never included by a V1 .. V3.5 build.
//
// Units: every motion is a displacement in flow px (level-0 px) from this direction's own frame to the other one: dir 0 = F01 on prev's grid, dir 1 =
// F10 on curr's grid. Positions are flow-px index coordinates (px k has its centre at k). A symmetric 2x2 matrix is a vec3 (xx, xy, yy): L =
// information (1 / px^2), S = covariance (px^2).
layout(set = 0, binding = 16, std430) buffer V4Buf { uint vb[]; };

// pc.mode bits of V4's estimate passes (framegen.cpp V4M_*). pc.n = T (the coarsest level), pc.lvl = the pass's level.
const int V4M_MEM = 2;     // v4_check: the memory may be used (Interpolator::setDebugV4 bit 3 is clear)
const int V4M_TOP = 4;     // the coarsest level: v4_tree has no coarser tree
const int V4M_FINAL = 8;   // v4_tree: level 1: V3's level-0 block records are written as well
const int V4M_UP = 16;     // v4_tree: sum the evidence into the tree
const int V4M_STILL = 32;  // v4_tree, level 1: every tile of v4_edge gets the still label (Settings::v2StaticMask is off: there is no mask to ask)

// ---- tuning constants (all are starting values, none is measured yet; each can be overridden with -D for a study)
#ifndef V4_NEFF
#define V4_NEFF 10.0       // information of one block window: how many independent samples its cost counts as
#endif
#ifndef V4_C0
#define V4_C0 0.03         // cost floor (share of differing bits): the noise of a perfect match
#endif
#ifndef V4_CF
#define V4_CF 0.10         // the part of the noise level that a cost curvature must exceed to count as information
#endif
#ifndef V4_QSIZE
#define V4_QSIZE 0.01      // how much motion may vary per flow px beyond an area's affine motion: small areas are preferred at equal trust
#endif
#ifndef V4_ALPHA
#define V4_ALPHA 0.02      // sd of an area's linear part around the coarser level's (per flow px)
#endif
const uint V4_INV = 0xFFFFFFFFu;   // the code of a texel outside the level (no real code has all bits set)

// ---- the state words at the start of the buffer (persistent between estimates; the whole buffer is zeroed when it is created, never afterwards)
const int K_OK = 0;        // this estimate may use the memory: v4_check
const int K_HAVE = 1;      // v4_keep has run at least once
const int K_SLOT = 2;      // the memory slot this estimate reads. v4_keep writes the other one and sets K_NEW, the next v4_check flips K_SLOT (so a record
const int K_NEW = 3;       // that is never executed changes nothing: the host keeps no state of its own)
const int K_DIFF = 4;      // the mean difference v4_check measured (float bits, levels)
const int K_CUR = 8;       // + 8 dir: this estimate's camera so far (v4_cam; zeroed by v4_check): valid, 6 floats, variance (flow px^2)
const int K_CAM = 24;      // + 8 slot: the camera of the pair that wrote the memory slot, as prev -> curr on that pair's curr grid (v4_keep): valid, 6 floats
const int K_DCAM = 40;     // 6 floats: this estimate's camera (dir 0) minus the memory slot's: v4_cam; 0 while either is missing (v4_check)
const int V4_KWORDS = 64;
// a camera = 6 floats in V3's G_AFF form: d = (a0 + a1 X + a2 Y, b0 + b1 X + b2 Y), X = (x - cx) / cx, Y = (y - cy) / cy

// ---- geometry
int v4Half(int w) { const int k = w >> 1; return (w & 1) != 0 ? k + (k & 1) : k; }   // V3's level rule (v3_est.glsl v3Half)
struct V4Lv { int w, h, gw, gh, off, blk; };   // size, grid of 4x4 blocks, texels / blocks of the levels 1 .. l - 1 (one frame / one direction)
V4Lv v4Lv(int l) {   // l >= 1
    V4Lv r;
    r.w = v4Half(pc.fw); r.h = v4Half(pc.fh); r.off = 0; r.blk = 0;
    for (int i = 1;; i++) {
        r.gw = (r.w + 3) >> 2; r.gh = (r.h + 3) >> 2;
        if (i >= l) break;
        r.off += r.w * r.h;
        r.blk += r.gw * r.gh;
        r.w = v4Half(r.w); r.h = v4Half(r.h);
    }
    return r;
}
// the grid of the tree's areas of 2^k x 2^k blocks over a level's block grid, k = 1 .. 3, and the index of a class's first area
ivec2 v4NodeGrid(V4Lv L, int k) { return ivec2((L.gw + (1 << k) - 1) >> k, (L.gh + (1 << k) - 1) >> k); }
int v4NodeOff(V4Lv L, int k) { int o = 0; for (int j = 1; j < k; j++) { const ivec2 g = v4NodeGrid(L, j); o += g.x * g.y; } return o; }

// word offsets of the regions (framegen.cpp v4Layout must match)
// first the two regions that do not depend on T (a pass whose pc.n is not T may use them):
int v4ElI(int dir, int pix) { return V4_KWORDS + dir * pc.fw * pc.fh + pix; }                    // 2 N: the error ellipse of FD[dir] per flow px (v4El)
int v4Mm(int slot, int pix) { return V4_KWORDS + 2 * ((1 + slot) * pc.fw * pc.fh + pix); }       // 4 N: the memory, 2 slots of 2 words per flow px
struct V4O { int rw, cd, bk, pb, nd, kt, tc, Qn; };
V4O v4Offsets() {
    const int N = pc.fw * pc.fh;
    const V4Lv A = v4Lv(1), Z = v4Lv(pc.n);
    const int Qt = Z.off + Z.w * Z.h, Qb = Z.blk + Z.gw * Z.gh;
    V4O o;
    o.Qn = v4NodeOff(A, 4);
    o.rw = V4_KWORDS + 6 * N;      // 2 Qt: raw texels of the levels 1 .. T, both frames (v4PackRaw)
    o.cd = o.rw + 2 * Qt;          // 2 Qt: texture codes, same index
    o.bk = o.cd + 2 * Qt;          // 32 Qb: block records, 16 words (v4Bk)
    o.pb = o.bk + 32 * Qb;         // 8 Qb: block results, 4 words (v4Pb)
    o.nd = o.pb + 8 * Qb;          // 48 Qn: tree areas, 2 slots x 2 directions x 12 words (v4Nd)
    o.kt = o.nd + 48 * o.Qn;       // w_T h_T: the luma of curr's coarsest level, kept for the next estimate's v4_check
    o.tc = o.kt + Z.w * Z.h;       // 20 per block of level 1: the tree of level 2 at the block's centre (v4Tc, v4PutFit), for v4_edge
    return o;
}
int v4Tex(V4Lv L, int f, ivec2 p) { return 2 * L.off + f * L.w * L.h + p.y * L.w + p.x; }                        // + o.rw or o.cd
int v4BlkI(V4Lv L, int dir, ivec2 b) { return 2 * L.blk + dir * L.gw * L.gh + b.y * L.gw + b.x; }
int v4Bk(V4O o, V4Lv L, int dir, ivec2 b) { return o.bk + 16 * v4BlkI(L, dir, b); }
int v4Pb(V4O o, V4Lv L, int dir, ivec2 b) { return o.pb + 4 * v4BlkI(L, dir, b); }
int v4Nd(V4O o, int slot, int dir, int i) { return o.nd + 12 * ((2 * slot + dir) * o.Qn + i); }                   // i = v4NodeOff(L, k) + y gridW + x
int v4Tc(V4O o, V4Lv L1, int dir, ivec2 b) { return o.tc + 10 * v4BlkI(L1, dir, b); }                              // L1 = v4Lv(1)
// flow px position of the centre of block b of level l; of area i of class k (k = 0: a block)
vec2 v4BlkC(int l, vec2 b) { return (b + 0.5) * float(4 << l) - 0.5; }
vec2 v4NodeC(int l, int k, vec2 i) { return (i + 0.5) * float((4 << l) << k) - 0.5; }

// ---- packing
uint v4PackRaw(vec3 c) {   // Y (half float), Cb + 128, Cr + 128 (8 bits each), levels
    const uvec2 q = uvec2(clamp(c.yz + 128.0, vec2(0.0), vec2(255.0)) + 0.5);
    return (packHalf2x16(vec2(c.x, 0.0)) & 0xFFFFu) | (q.x << 16) | (q.y << 24);
}
vec3 v4Raw(uint w) { return vec3(unpackHalf2x16(w).x, float((w >> 16) & 255u) - 128.0, float(w >> 24) - 128.0); }

struct V4Mo { vec2 v; vec3 L; float c; };   // one motion: vector, information, cost (block records) or trust (block results)
// Stored as v.x, v.y, (a, c), (b, cost): L as its Cholesky factor, L = (a^2, a b, b^2 + c^2). Halves of L itself would make a straight edge's matrix indefinite.
void v4PutMo(int i, V4Mo m) {
    const float a = sqrt(max(m.L.x, 0.0)), z = max(m.L.z, 0.0), b = a > 1e-6 ? clamp(m.L.y / a, -sqrt(z), sqrt(z)) : 0.0;
    vb[i] = floatBitsToUint(m.v.x);
    vb[i + 1] = floatBitsToUint(m.v.y);
    vb[i + 2] = packHalf2x16(vec2(a, sqrt(max(z - b * b, 0.0))));
    vb[i + 3] = packHalf2x16(vec2(b, m.c));
}
V4Mo v4GetMo(int i) {
    V4Mo m;
    m.v = vec2(uintBitsToFloat(vb[i]), uintBitsToFloat(vb[i + 1]));
    const vec2 a = unpackHalf2x16(vb[i + 2]), b = unpackHalf2x16(vb[i + 3]);
    m.L = vec3(a.x * a.x, a.x * b.x, b.x * b.x + a.y * a.y);
    m.c = b.y;
    return m;
}
// Block record, 16 words: [0..11] up to 3 motions, best cost first (an unused one has c >= 1); [12] the block's mean colour (v4PackRaw, v4_code); [13] the
// weights of the 3 motions after the neighbour step (packUnorm4x8, .w = the screen-fixed share; v4_tree); [14], [15] free.
// Block result, 4 words: the chosen motion merged with its neighbours and the tree, its information, .c = trust 0..1 (v4_tree).

// ---- symmetric 2x2
vec3 v4Inv(vec3 m) { return vec3(m.z, -m.y, m.x) / max(m.x * m.z - m.y * m.y, 1e-12); }
vec2 v4Mul(vec3 m, vec2 v) { return vec2(m.x * v.x + m.y * v.y, m.y * v.x + m.z * v.y); }
float v4Quad(vec3 m, vec2 v) { return dot(v, v4Mul(m, v)); }
vec3 v4Out(vec2 v) { return vec3(v.x * v.x, v.x * v.y, v.y * v.y); }
vec3 v4Iso(float a) { return vec3(a, 0.0, a); }
// eigenvalues (x >= y >= 0) and the unit eigenvector of x
void v4Eig(vec3 m, out vec2 ev, out vec2 ax) {
    const float h = 0.5 * (m.x + m.z), d = 0.5 * (m.x - m.z), r = sqrt(d * d + m.y * m.y);
    ev = vec2(max(h + r, 0.0), max(h - r, 0.0));
    const vec2 a = d >= 0.0 ? vec2(d + r, m.y) : vec2(m.y, r - d);
    const float n = length(a);
    ax = n > 1e-9 ? a / n : vec2(1.0, 0.0);
}
// covariance of an information matrix, at most (64 flow px)^2. The determinant term by term: that of a single edge (L.x L.z - L.y^2) is all rounding error
vec3 v4CovOf(vec3 L) {
    const float e = 1.0 / 4096.0;
    return vec3(L.z + e, -L.y, L.x + e) / (max(L.x * L.z - L.y * L.y, 0.0) + e * (L.x + L.z) + e * e);
}

// ---- the error ellipse of a dense vector, one word: direction of its long axis, both standard deviations (2^-6 .. 2^6 flow px), and the visible error
// (levels / 32): the brightness error the position error is expected to cause here
uint v4PackEl(vec3 S, float vis) {
    vec2 ev, ax;
    v4Eig(S, ev, ax);
    const vec2 sd = clamp((0.5 * log2(max(ev, vec2(1e-6))) + 6.0) * (1.0 / 12.0), 0.0, 1.0);
    return packUnorm4x8(vec4(fract(atan(ax.y, ax.x) * (1.0 / 3.14159265) + 1.0), sd, clamp(vis * (1.0 / 32.0), 0.0, 1.0)));
}
struct V4El { vec2 ax; float sd1, sd0, vis; };   // long axis (unit), sd along / across it (flow px), visible error (levels)
V4El v4El(uint w) {
    const vec4 q = unpackUnorm4x8(w);
    V4El e;
    const float a = q.x * 3.14159265;
    e.ax = vec2(cos(a), sin(a));
    e.sd1 = exp2(q.y * 12.0 - 6.0);
    e.sd0 = exp2(q.z * 12.0 - 6.0);
    e.vis = q.w * 32.0;
    return e;
}
vec3 v4ElCov(V4El e, float cap) {   // covariance with both sd limited to cap
    const float a = min(e.sd1, cap), b = min(e.sd0, cap);
    return a * a * v4Out(e.ax) + b * b * v4Out(vec2(-e.ax.y, e.ax.x));
}

// ---- cameras and the memory
vec2 v4Cam(int k, vec2 x) {   // the 6 floats at state word k as a motion at flow px x
    const vec2 X = (x - vec2(pc.cx, pc.cy)) / vec2(pc.cx, pc.cy);
    return vec2(uintBitsToFloat(vb[k]) + uintBitsToFloat(vb[k + 1]) * X.x + uintBitsToFloat(vb[k + 2]) * X.y,
                uintBitsToFloat(vb[k + 3]) + uintBitsToFloat(vb[k + 4]) * X.x + uintBitsToFloat(vb[k + 5]) * X.y);
}
bool v4CurOk(int dir) { return vb[K_CUR + 8 * dir] != 0u; }
// Memory, 2 words per flow px of the new prev's grid (v4_keep): packHalf2x16(motion prev -> curr of the last pair), trust 8 bits | screen-fixed evidence << 8
float v4MemFixedAt(bool ok, int slot, ivec2 p) {   // screen-fixed evidence -8 .. 8 at flow px p; ok = K_OK, slot = K_SLOT (0 when the memory may not be used)
    p = clamp(p, ivec2(0), ivec2(pc.fw - 1, pc.fh - 1));
    const uint w = vb[v4Mm(slot, p.y * pc.fw + p.x) + 1];
    return ok ? float((w >> 8) & 255u) * (16.0 / 255.0) - 8.0 : 0.0;
}
float v4MemFixed(ivec2 p) { return v4MemFixedAt(vb[K_OK] != 0u, int(vb[K_SLOT]), p); }
vec2 v4MemAt(vec2 x, out float trust) {   // the motion prev -> curr expected at prev position x: this camera + (last motion - last camera)
    const ivec2 p = clamp(ivec2(floor(x + 0.5)), ivec2(0), ivec2(pc.fw - 1, pc.fh - 1));
    const int i = v4Mm(int(vb[K_SLOT]), p.y * pc.fw + p.x);
    trust = float(vb[i + 1] & 255u) * (1.0 / 255.0);
    return unpackHalf2x16(vb[i]) + v4Cam(K_DCAM, vec2(p));
}
vec2 v4MemPred(int dir, vec2 x, out float trust) {   // ... as a motion of direction dir at x of that direction's grid; trust 0 without a memory
    trust = 0.0;
    if (vb[K_OK] == 0u) return vec2(0.0);
    const vec2 v = v4MemAt(x, trust);
    if (dir == 0) return v;
    return -v4MemAt(x - v, trust);   // the content at curr x was at x - v in prev
}

// ---- the evidence tree
struct V4Fit { vec2 v; vec4 A; vec3 S; float n; };   // motion at a position, its linear part (dvx/dx, dvx/dy, dvy/dx, dvy/dy), covariance, evidence (blocks)
void v4PutFit(int i, V4Fit f) {
    vb[i] = floatBitsToUint(f.v.x); vb[i + 1] = floatBitsToUint(f.v.y);
    for (int k = 0; k < 4; k++) vb[i + 2 + k] = floatBitsToUint(f.A[k]);
    for (int k = 0; k < 3; k++) vb[i + 6 + k] = floatBitsToUint(f.S[k]);
    vb[i + 9] = floatBitsToUint(f.n);
}
V4Fit v4GetFit(int i) {
    V4Fit f;
    f.v = vec2(uintBitsToFloat(vb[i]), uintBitsToFloat(vb[i + 1]));
    f.A = vec4(uintBitsToFloat(vb[i + 2]), uintBitsToFloat(vb[i + 3]), uintBitsToFloat(vb[i + 4]), uintBitsToFloat(vb[i + 5]));
    f.S = vec3(uintBitsToFloat(vb[i + 6]), uintBitsToFloat(vb[i + 7]), uintBitsToFloat(vb[i + 8]));
    f.n = uintBitsToFloat(vb[i + 9]);
    return f;
}
vec2 v4Lin(vec4 A, vec2 d) { return vec2(A.x * d.x + A.y * d.y, A.z * d.x + A.w * d.y); }
V4Fit v4CurFit(int dir, vec2 x) {   // this estimate's camera of direction dir at flow px x (only when v4CurOk(dir)); n = 0
    const int k = K_CUR + 8 * dir;
    V4Fit f;
    f.v = v4Cam(k + 1, x);
    f.A = vec4(uintBitsToFloat(vb[k + 2]) / pc.cx, uintBitsToFloat(vb[k + 3]) / pc.cy, uintBitsToFloat(vb[k + 5]) / pc.cx, uintBitsToFloat(vb[k + 6]) / pc.cy);
    f.S = v4Iso(uintBitsToFloat(vb[k + 7]));
    f.n = 0.0;
    return f;
}
// a soft choice of the smallest sure area: every candidate counts 1 / (its variance + what its size may hide)^2. The covariance of the result holds the
// candidates' own and their disagreement. Start with v4MixInit, add candidates (already moved to the queried position), close with v4MixEnd.
struct V4Mix { float W, n; vec2 r, d; vec4 A; vec3 S; };
V4Mix v4MixInit(vec2 ref) { return V4Mix(0.0, 0.0, ref, vec2(0.0), vec4(0.0), vec3(0.0)); }
void v4MixAdd(inout V4Mix m, V4Fit f, float size, float b) {
    const float q = V4_QSIZE * size, e = f.S.x + f.S.z + q * q + 1e-3, w = b / (e * e);
    const vec2 d = f.v - m.r;
    m.W += w; m.n += w * f.n; m.d += w * d; m.A += w * f.A; m.S += w * (f.S + v4Out(d));
}
V4Fit v4MixEnd(V4Mix m) {
    const float k = 1.0 / max(m.W, 1e-30);
    const vec2 d = m.d * k;
    return V4Fit(m.r + d, m.A * k, max(m.S * k - v4Out(d), vec3(1e-4, -1e9, 1e-4)), m.n * k);
}
// the tree built at level l (slot l & 1), asked at flow px x of direction dir: the classes 1 .. 3, the 4 nearest areas of each (the records of class 3
// already hold the coarser level's tree and the camera: v4_tree)
V4Fit v4Tree(V4O o, int l, int dir, vec2 x) {
    const V4Lv L = v4Lv(l);
    V4Mix m = v4MixInit(vec2(0.0));
    int off = 0;
    for (int k = 1; k <= 3; k++) {
        const ivec2 g = v4NodeGrid(L, k);
        const float sz = float((4 << l) << k);
        const vec2 u = (x + 0.5) / sz - 0.5, i0 = floor(u), f = u - i0;
        for (int j = 0; j < 4; j++) {
            const ivec2 q = clamp(ivec2(i0) + ivec2(j & 1, j >> 1), ivec2(0), g - 1);
            V4Fit t = v4GetFit(v4Nd(o, l & 1, dir, off + q.y * g.x + q.x));
            t.v += v4Lin(t.A, x - v4NodeC(l, k, vec2(q)));
            if (k == 1 && j == 0) m.r = t.v;
            v4MixAdd(m, t, sz, ((j & 1) == 0 ? 1.0 - f.x : f.x) * (j < 2 ? 1.0 - f.y : f.y) + 1e-4);
        }
        off += g.x * g.y;
    }
    return v4MixEnd(m);
}
