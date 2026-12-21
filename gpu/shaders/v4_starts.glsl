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

shared uint stN, stMax;
shared vec2 stTv, stV[4];   // the tree's motion; each start's motion at the tile's centre X (flow px)
shared vec4 stTA, stA[4];   // ... and linear parts

void v4PickStarts(V4O o, int dir, ivec2 tile, int nb, float reach) {   // nb: blocks along the tile's side (2 or 4); reach: texels
    const int li = int(gl_LocalInvocationIndex), l = pc.lvl;
    const float tx = float(1 << l), S = float(nb * (4 << l));          // flow px per texel, per tile
    const vec2 X = (vec2(tile) + 0.5) * S - 0.5;
    if (li == 0) {   // one thread: the query is 120 reads
        const V4Fit t = v4Tree(o, l + 1, dir, X);
        stTv = t.v; stTA = t.A;
        stN = 0u;
        for (int k = 0; k < 4; k++) { stV[k] = vec2(0.0); stA[k] = vec4(0.0); }
    }
    barrier();

    vec2 v = vec2(0.0);
    vec4 A = vec4(0.0);
    float w = 0.0;
    bool treeLin = true;   // the start may take the tree's linear part
    const int side = nb / 2 + 2, nP = 4 * side * side;   // the parent blocks under the tile and one ring; 4 candidates each
    if (li < nP) {
        const V4Lv P = v4Lv(l + 1);
        const ivec2 r = ivec2((li >> 2) % side, (li >> 2) / side);
        const ivec2 p = tile * (nb / 2) - 1 + r;
        if (all(greaterThanEqual(p, ivec2(0))) && all(lessThan(p, ivec2(P.gw, P.gh)))) {
            const int k = li & 3;
            if (k < 3) {
                const int bk = v4Bk(o, P, dir, p);
                v = v4GetMo(bk + 4 * k).v;
                w = V4_ST_MOTION * unpackUnorm4x8(vb[bk + 13])[k];
            } else {
                const V4Mo m = v4GetMo(v4Pb(o, P, dir, p));
                v = m.v;
                w = m.c;
            }
            if (any(equal(r, ivec2(0))) || any(equal(r, ivec2(side - 1)))) w *= V4_ST_RING;
            const vec2 lin = v4Lin(stTA, v4BlkC(l + 1, vec2(p)) - X);   // the tree's motion at the parent against X
            if (all(lessThan(abs(v - stTv - lin), vec2(2.0 * tx)))) v -= lin;
        }
    } else if (li == nP) {
        v = stTv;
        w = V4_ST_TREE;
    } else if (li == nP + 1) {
        treeLin = false;
        if (v4CurOk(dir)) {
            const V4Fit f = v4CurFit(dir, X);
            v = f.v; A = f.A;
            w = V4_ST_CAM;
        }
    } else if (li < nP + 6) {
        const int q = li - nP - 2;
        float trust;
        v = v4MemPred(dir, X + (vec2(q & 1, q >> 1) - 0.5) * (0.5 * S), trust);
        w = V4_ST_MEM * trust;
    } else if (li == nP + 6) {
        treeLin = false;
        w = V4_ST_STILL;
    }
    if (treeLin && all(lessThan(abs(v - stTv), vec2(2.0 * tx)))) A = stTA;
    A *= min(1.0, 3.0 * tx / max(0.5 * S * max(abs(A.x) + abs(A.y), abs(A.z) + abs(A.w)), 1e-6));   // at most 3 texels against X inside the tile

    for (int r = 0; r < 4; r++) {   // the largest weight becomes a start, what its search reaches is dropped
        if (li == 0) stMax = 0u;
        barrier();
        if (w >= V4_ST_MIN) atomicMax(stMax, (uint(min(w, 1.0) * 65535.0) << 8) | uint(li));
        barrier();
        if (w >= V4_ST_MIN && (stMax & 255u) == uint(li)) {
            stV[r] = v; stA[r] = A;
            stN = uint(r + 1);
        }
        barrier();
        if (int(stN) > r && all(lessThan(abs(v - stV[r]), vec2(reach * tx)))) w = 0.0;
    }
}
