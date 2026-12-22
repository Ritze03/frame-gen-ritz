// MotionVersion::V4, the mouse turn (Settings::mouseTurn): the maths without buffers, shared by v4_hold, v4_turnfit, v4_turn and (compiled as C++) v4check, and
// the word offsets of the turn's region of V4's state buffer (framegen.cpp v4Layout: `turn`; pushed as an offset, v4_common.glsl does not know it).
const float TN_EDGE = 0.06, TN_RAMP = 0.10, TN_DISC = 0.04;   // shares of the width: longest shift at the side edges, ramp of the weight, disc at the centre
const float TN_E = 5.0;   // screen-fixed evidence (of 8) from which a flow px counts as held, if it is also one ...
#define TN_STILL 0.25   // ... whose own motion is shorter than this share of the camera's (a macro: an unused constant would change v4_sure's SPIR-V)
// words from the region: 0..3 the fit (valid, shift x, y in full-res px, share that agrees), 4 the centre amplitude, then per cell the hold, the closed
// hold and the weight, then the "sure UI" bytes (TN_SURE_ROW words per row, 512 rows: the middle of the mask rectangle, tnSureAt)
const int TN_AMP = 4, TN_HOLD = 16, TN_CLOSED = 6416, TN_W = 12816, TN_SURE = 19216, TN_SURE_ROW = 128;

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
float tnDisc(vec2 X, float W) { return clamp(1.0 - (length(X) - TN_DISC * W) / (TN_RAMP * W), 0.0, 1.0); }
float tnCell(float hold, float dist, float R) { return 1.0 - hold + max(dist - 1.0, 0.0) / R; }   // dist, R (the ramp) in cells
float tnHeld(float closed, vec2 X, float W, float amp) { return closed * (1.0 - amp * tnDisc(X, W)); }   // what the weight counts of a held cell whose centre is X: nothing inside the disc
ivec2 tnSureAt(int stride, int h) { return max(ivec2(stride - TN_SURE_ROW, h - 512), ivec2(0)) / 2; }   // the stored part of the mask rectangle, its middle: first word, first row
vec2 tnOwn(vec2 x, vec2 v) {   // x = X / f: the turn (at the centre) that moves the content at x by v
    const float a = 1.0 + x.x * x.x, b = x.x * x.y, e = 1.0 + x.y * x.y;
    return vec2(e * v.x - b * v.y, a * v.y - b * v.x) / (a * e - b * b);
}
// the turned picture at pixel p of a size.x x size.y frame: .xy = where to sample, .z = the weight of the turn there. d: the capped turn
vec3 tnMap(vec2 p, vec2 size, vec2 d, float f, float cellW, float amp) {
    const vec2 X = p - 0.5 * (size - 1.0), D = X - tnSource(X, d, f);
    const float w = max(cellW, amp * tnDisc(X, size.x));
    return vec3(tnSoft(p.x, w * D.x, size.x), tnSoft(p.y, w * D.y, size.y), w);
}
