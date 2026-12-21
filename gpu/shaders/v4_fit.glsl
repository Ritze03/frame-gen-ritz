// MotionVersion::V4 (gpu/V4.md section 3): the pure maths of the block search, for v4_coarse and v4_search: the cost words of two texture codes and the
// sub-pixel fit of a 3x3 cost patch. No buffers, no shared memory: gpu/v4check.cpp compiles it as C++. Included after v4_common.glsl.

// Per texel: differing bits | 1 << 16 (counted), 0 where either texel is outside its level. A block window (weights 1-2-1 x 1-2-1) stays below 8193 bits
// and 257 counted texels, so bits and count add up in one word.
uvec4 v4Ham(uvec4 s, uvec4 t) {
    const uvec4 c = uvec4(bitCount(s ^ t)) + 0x10000u;
    return mix(mix(c, uvec4(0u), equal(s, uvec4(V4_INV))), uvec4(0u), equal(t, uvec4(V4_INV)));
}
// the texels (weighted) of block b's window that lie inside the level: 256, less at the border; half of them must be seen in both frames, at least 32
uint v4Need(V4Lv L, ivec2 b) {
    ivec2 n = ivec2(0);
    for (int i = 0; i < 3; i++) {
        const ivec2 c = 4 * (b + i - 1);   // the cell's first texel
        n += (2 - abs(i - 1)) * (clamp(ivec2(L.w, L.h) - c, ivec2(0), ivec2(4)) - clamp(-c, ivec2(0), ivec2(4)));
    }
    return uint(max(n.x * n.y / 2, 32));
}
// share of differing bits of a window's summed word; 1 (= none) with fewer than `need` texels
float v4Cost(uint w, uint need) {
    const uint n = w >> 16;
    return n < need ? 1.0 : float(w & 0xFFFFu) / float(32u * n);
}

// c: the costs of the 3x3 offsets around the whole-texel motion `centre`, row by row (>= 1: missing); cb: the best sampled cost; lim: how far the fit may
// move from the centre (texels); scale = 2^level. A least-squares quadratic over the 9 samples gives the motion (flow px), its information (1 / flow px^2)
// and its cost. Curvature below the noise level is no information, so a flat or a one-directional patch says nothing (along that direction).
V4Mo v4FitPatch(in float c[9], float cb, vec2 centre, float lim, float scale) {
    float hi = -1.0;
    for (int i = 0; i < 9; i++)
        if (c[i] < 1.0) hi = max(hi, c[i]);
    if (hi < 0.0) hi = 1.0;
    float p[9];
    for (int i = 0; i < 9; i++) p[i] = c[i] < 1.0 ? c[i] : hi;
    const float left = p[0] + p[3] + p[6], midx = p[1] + p[4] + p[7], right = p[2] + p[5] + p[8];
    const float top = p[0] + p[1] + p[2], midy = p[3] + p[4] + p[5], bot = p[6] + p[7] + p[8];
    const vec2 g = vec2(right - left, bot - top) * (1.0 / 6.0);
    const vec3 H = vec3((right + left - 2.0 * midx) * (1.0 / 3.0), (p[8] + p[0] - p[2] - p[6]) * 0.25, (bot + top - 2.0 * midy) * (1.0 / 3.0));
    vec2 ev, a;
    v4Eig(H, ev, a);
    const vec2 b = vec2(-a.y, a.x);
    const float least = 0.01 + 0.1 * (cb + V4_C0);   // (a flat or bent the wrong way patch must not throw the step far)
    const vec2 d = clamp(-(a * (dot(a, g) / max(ev.x, least)) + b * (dot(b, g) / max(ev.y, least))), vec2(-lim), vec2(lim));
    const float cost = clamp(min(cb, p[4] + 0.5 * dot(g, d)), 0.0, 1.0);
    const float cbar = cost + V4_C0;
    vec3 L = (max(ev.x - V4_CF * cbar, 0.0) * v4Out(a) + max(ev.y - V4_CF * cbar, 0.0) * v4Out(b)) * (V4_NEFF / (cbar * scale * scale));
    L *= 65000.0 / max(max(L.x, L.z), 65000.0);   // packHalf2x16 ends at 65504; the whole matrix is scaled so that it stays one
    return V4Mo((centre + d) * scale, L, cost);
}
