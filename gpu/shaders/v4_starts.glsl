// MotionVersion::V4 (gpu/V4.md section 3): up to 4 start motions of a search tile, for v4_coarse (tile = 2x2 blocks) and v4_search (4x4 blocks). Reads the
// parent level's block results, motions and weights, the coarser tree, the camera and the memory; writes only the shared st* below. Every thread of the
// group calls v4PickStarts (it has barriers). Each candidate lives in the registers of its own thread (at most 71), so no scratch words are needed.
// Included after v4_common.glsl; needs 256 threads.
#ifndef V4_ST_RING
#define V4_ST_RING 0.6      // weight factor of a parent block that is not under the tile
#endif
#ifndef V4_ST_MOTION
#define V4_ST_MOTION 0.5    // a parent's single motion, times its stored weight
#endif
#ifndef V4_ST_TREE
#define V4_ST_TREE 0.7
#endif
#ifndef V4_ST_CAM
#define V4_ST_CAM 0.5
#endif
#ifndef V4_ST_MEM
#define V4_ST_MEM 0.8       // times the memory's trust
#endif
#ifndef V4_ST_STILL
#define V4_ST_STILL 0.3
#endif
#ifndef V4_ST_MIN
#define V4_ST_MIN 0.05      // no start below this weight
#endif

shared uint stMax[4];
shared vec2 stTv, stV[4];   // the tree's motion; each start's motion at the tile's centre X (flow px)
shared vec4 stTA, stA[4];   // ... and linear parts

int v4PickStarts(V4O o, int dir, ivec2 tile, int nb, float reach) {   // the number of starts; nb: blocks along the tile's side (2 or 4); reach: texels
    const int li = int(gl_LocalInvocationIndex), l = pc.lvl;
    const float tx = float(1 << l), S = float(nb * (4 << l));          // flow px per texel, per tile
    const vec2 X = (vec2(tile) + 0.5) * S - 0.5;
    const int side = nb / 2 + 2, nP = 4 * side * side;   // the parent blocks under the tile and one ring; 4 candidates each
    const V4Lv P = v4Lv(l + 1);
    const ivec2 r = ivec2((li >> 2) % side, (li >> 2) / side), p = tile * (nb / 2) - 1 + r;
    vec2 v = vec2(0.0);
    vec4 A = vec4(0.0);
    float w = 0.0;
    // every candidate's reads at once, and those of one more thread for the tree (120)
    if (li < 4) stMax[li] = 0u;
    if (li < nP) {
        const ivec2 q = clamp(p, ivec2(0), ivec2(P.gw, P.gh) - 1);
        const int k = li & 3, bk = v4Bk(o, P, dir, q);
        const V4Mo m = v4GetMo(k < 3 ? bk + 4 * k : v4Pb(o, P, dir, q));
        const float wk = unpackUnorm4x8(vb[bk + 13])[k];
        v = m.v;
        if (p == q) w = (k < 3 ? V4_ST_MOTION * wk : m.c) * (any(equal(r, ivec2(0))) || any(equal(r, ivec2(side - 1))) ? V4_ST_RING : 1.0);
    } else if (li == nP + 1) {
        const V4Fit f = v4CurFit(dir, X);
        if (v4CurOk(dir)) { v = f.v; A = f.A; w = V4_ST_CAM; }
    } else if (li >= nP + 2 && li < nP + 6) {
        const int q = li - nP - 2;
        float trust;
        v = v4MemPred(dir, X + (vec2(q & 1, q >> 1) - 0.5) * (0.5 * S), trust);
        w = V4_ST_MEM * trust;
    } else if (li == nP + 6) {
        w = V4_ST_STILL;
    } else if (li == 255) {
        const V4Fit t = v4Tree(o, l + 1, dir, X);
        stTv = t.v; stTA = t.A;
    }
    barrier();

    const vec2 tv = stTv;
    const vec4 tA = stTA;
    if (li < nP) {
        const vec2 lin = v4Lin(tA, v4BlkC(l + 1, vec2(p)) - X);   // the tree's motion at the parent against X
        if (all(lessThan(abs(v - tv - lin), vec2(2.0 * tx)))) v -= lin;
    }
    if (li == nP) { v = tv; w = V4_ST_TREE; }
    if (li != nP + 1 && li != nP + 6 && all(lessThan(abs(v - tv), vec2(2.0 * tx)))) A = tA;
    A *= min(1.0, 3.0 * tx / max(0.5 * S * max(abs(A.x) + abs(A.y), abs(A.z) + abs(A.w)), 1e-6));   // at most 3 texels against X inside the tile

    int n = 0;
    for (; n < 4; n++) {   // the largest weight becomes a start, what its search reaches is dropped
        if (w >= V4_ST_MIN) atomicMax(stMax[n], (uint(min(w, 1.0) * 65535.0) << 8) | uint(li));
        barrier();
        const uint best = stMax[n];
        if (best == 0u) break;   // (the same for the whole group)
        if ((best & 255u) == uint(li)) { stV[n] = v; stA[n] = A; }
        barrier();
        if (all(lessThan(abs(v - stV[n]), vec2(reach * tx)))) w = 0.0;
    }
    return n;
}
