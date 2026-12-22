// MotionVersion::V4, the mouse turn (Settings::mouseTurn): the maths without buffers, shared by v4_hold, v4_turnfit, v4_turn and (compiled as C++) v4check, and
// the word offsets of the turn's region of V4's state buffer (framegen.cpp v4Layout: `turn`; pushed as an offset, v4_common.glsl does not know it).
const float TN_EDGE = 0.06, TN_DISC = 0.06;   // shares of the width: longest shift at the side edges; around the centre: standing cells that touch nothing outside go along
const float TN_STAND = 0.8, TN_ALONG = 0.4;   // hold from which a cell stands; up to which its content goes along fully
// words from the region: 0..3 the fit (valid, shift x, y in full-res px, share that agrees), 4 how much turning v4_hold has seen (widths), then per cell of a grid of
// at most TN_GRID x TN_GRID: the hold, the row (v4_hold's scratch) and the field, then the "sure UI" bytes (TN_SURE_ROW words per row, 512 rows: the middle of the
// mask rectangle, tnSureAt)
const int TN_GRID = 192, TN_SEEN = 4, TN_HOLD = 16, TN_ROW = 36880, TN_FIELD = 73744, TN_SURE = 110608, TN_SURE_ROW = 128;

vec2 tnCap(vec2 d, float W, float f) {   // the longest turn, approached softly from 60 % of it on
    const float g = 0.5 * W / f, m = TN_EDGE * W / (1.0 + g * g), a = 0.6 * m, n = length(d);
    return n <= a ? d : d * ((a + (m - a) * (1.0 - exp(-(n - a) / (m - a)))) / n);
}
vec2 tnSource(vec2 X, vec2 d, float f) {   // X: px from the centre. Where the content shown at X was before the camera turned (exact rotation by |d| / f)
    const float n = length(d);
    if (n < 1e-4) return X;
    const vec2 u = d / n;
    const float c = cos(n / f), s = sin(n / f), a = dot(u, X), z = f * c + a * s;
    return (f / max(z, 1e-3 * f)) * (X + (a * c - f * s - a) * u);
}
float tnSoft(float p, float D, float n) {   // p - D kept inside the picture: within 3 |D| of the border it comes from, stretched (3 x at the border, 1 x at 3 |D|)
    const float a = abs(D);
    if (a < 1e-4) return p - D;
    const float z = D > 0.0 ? p + 0.5 : n - 0.5 - p, q = z < 3.0 * a ? z * (1.0 / 3.0 + z / (9.0 * a)) : z - a;
    return D > 0.0 ? q - 0.5 : n - 0.5 - q;
}
// the stored part of the mask rectangle, its middle: first word, first row
ivec2 tnSureAt(int stride, int h) { return max(ivec2(stride - TN_SURE_ROW, h - 512), ivec2(0)) / 2; }
vec2 tnOwn(vec2 x, vec2 v) {   // x = X / f: the turn (at the centre) that moves the content at x by v
    const float a = 1.0 + x.x * x.x, b = x.x * x.y, e = 1.0 + x.y * x.y;
    return vec2(e * v.x - b * v.y, a * v.y - b * v.x) / (a * e - b * b);
}
#ifdef TN_MARCH   // v4_turn, v4check
// the includer's, at pixel p: px to the centre of the nearest standing cell; the gain (0 .. 1: how much of the turn the content there gets)
vec2 tnField(vec2 p);
// the shift at z px (<= 3 A) from an edge content comes out from under, where A is the full one: as tnSoft
float tnOut(float z, float A) { return z * (2.0 / 3.0 - z / (9.0 * A)); }
// how much of the turn's shift D the picture gets at pixel p: 0 where the screen stands, the gain elsewhere; less within 3 |D| of a standing part it comes out
// from under (the way to its source is walked: nothing is ever taken from under a standing part). cell: px
float tnShare(vec2 p, vec2 D, float cell) {
    const vec2 at = tnField(p);
    const float edge = 0.86 * cell, m = smoothstep(edge, 1.36 * cell, at.x), L = length(D), A = L * at.y;   // (the corner of a standing cell is at 0.854: all of it stands)
    if (m <= 0.0 || A < 0.01) return m * at.y;
    const vec2 u = D * (-1.0 / L);
    float mv = A, s0 = 0.0, q0 = at.x, s = max(at.x - edge, 0.5 * cell);
    for (int i = 0; i < 16 && s < 3.0 * A; i++) {
        const float q = tnField(p + s * u).x;
        if (q <= edge) {
            mv = min(mv, tnOut(mix(s0, s, (q0 - edge) / (q0 - q)), A));
            break;
        }
        mv = min(mv, mix(tnOut(s, A), A, smoothstep(0.0, 0.35 * s, q - edge)));   // passing a corner: softer the farther behind it
        s0 = s;
        q0 = q;
        s += max(q - edge, 0.5 * cell);
    }
    return min(m * at.y, mv / L);
}
// the turned picture at pixel p of a size.x x size.y frame: .xy = where to sample, .z = the share. d: the capped turn
vec3 tnMap(vec2 p, vec2 size, vec2 d, float f, float cell) {
    const vec2 X = p - 0.5 * (size - 1.0), D = X - tnSource(X, d, f);
    const float w = tnShare(p, D, cell);
    return vec3(tnSoft(p.x, w * D.x, size.x), tnSoft(p.y, w * D.y, size.y), w);
}
#endif
