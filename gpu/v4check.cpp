// CPU-only check of the maths every MotionVersion::V4 pass shares (shaders/v4_common.glsl, v4_solve.glsl, v4_fit.glsl; design: V4.md): the level geometry against
// the host's rule, the buffer regions, the error-ellipse packing, the affine solver (its error bars must not claim more than it knows), the tree query
// the block search's cost words and sub-pixel fit, the storage of a motion's information, and the geometry of the mouse turn (v4_turn.glsl).
// No GPU, no frames, about a second. The headers are compiled as C++ over glm, after v4check_conv.py turned GLSL's parameter qualifiers, literals and
// swizzles into C++.
#include <glm/glm.hpp>
#include <glm/gtc/packing.hpp>
#include <vector>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <random>
using namespace glm;
struct { int fw, fh, n, lvl, mode; float cx, cy; } pc;
static std::vector<uint> vb;
#define TN_MARCH   // v4_turn.glsl's map too, over the field below
#include "v4check_gen.inc"   // shaders/v4_common.glsl + v4_solve.glsl + v4_fit.glsl + v4_turn.glsl as C++ (v4check_conv.py)
// the turn's field as v4_turn.glsl reads it: bilinear between the cells' centres
static std::vector<vec2> tnF;
static int tnGw, tnGh, tnSide;   // cells; a cell's side, px
vec2 tnField(vec2 p) {
    const vec2 u = (p + 0.5f) / float(tnSide) - 0.5f, i = floor(u), f = u - i;
    auto at = [&](int x, int y) { return tnF[clamp(y, 0, tnGh - 1) * tnGw + clamp(x, 0, tnGw - 1)]; };
    const int x = int(i.x), y = int(i.y);
    return mix(mix(at(x, y), at(x + 1, y), f.x), mix(at(x, y + 1), at(x + 1, y + 1), f.x), f.y);
}
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s: ", #c); printf(__VA_ARGS__); printf("\n"); } } while (0)
static int rhe(double v) { return (int)std::nearbyint(v); }
int main() {
    std::mt19937 g(1); std::normal_distribution<float> nd(0.f, 1.f);
    // 1. level geometry against the host's rule, regions inside the buffer and in order
    const int sz[][2] = {{960,540},{480,270},{1920,1080},{3840,2160},{4,4},{5,7},{17,9},{90,160},{1720,720},{683,384},{7680,4320}};
    for (auto& q : sz) {
        pc.fw = q[0]; pc.fh = q[1]; pc.cx = q[0] * .5f; pc.cy = q[1] * .5f;
        int w = q[0], h = q[1], off = 0, blk = 0, T = 0;
        for (int l = 1; l < 16; l++) {
            w = rhe(w * .5); h = rhe(h * .5);
            V4Lv L = v4Lv(l);
            CHECK(L.w == w && L.h == h && L.off == off && L.blk == blk, "%dx%d level %d", q[0], q[1], l);
            off += w * h; blk += ((w + 3) / 4) * ((h + 3) / 4);
            if (min(w, h) <= 64) { T = l; break; }
        }
        pc.n = T;
        V4O o = v4Offsets();
        V4Lv Z = v4Lv(T);
        CHECK(o.rw < o.cd && o.cd < o.bk && o.bk < o.pb && o.pb < o.nd && o.nd < o.kt, "order");
        CHECK(v4Tex(Z, 1, ivec2(Z.w - 1, Z.h - 1)) == o.cd - o.rw - 1, "texel end");
        CHECK(v4Bk(o, Z, 1, ivec2(Z.gw - 1, Z.gh - 1)) + 16 == o.pb, "bk end");
        CHECK(v4Pb(o, Z, 1, ivec2(Z.gw - 1, Z.gh - 1)) + 4 == o.nd, "pb end");
        CHECK(v4Nd(o, 1, 1, o.Qn - 1) + 12 == o.kt, "nd end");
        CHECK(v4Mm(1, q[0] * q[1] - 1) + 2 == o.rw, "memory end");
        CHECK(v4ElI(1, q[0] * q[1] - 1) + 1 == v4Mm(0, 0), "ellipse end");
        const V4Lv L1 = v4Lv(1);
        CHECK(o.tc == o.kt + Z.w * Z.h, "kt end");
        printf("%5dx%-5d T=%d words=%d\n", q[0], q[1], T, v4Tc(o, L1, 1, ivec2(L1.gw - 1, L1.gh - 1)) + 10);
        for (int l = 1; l <= T; l++) {   // v4Need: half of the window weight inside the level, texel by texel
            const V4Lv L = v4Lv(l);
            for (int by : {0, 1, L.gh / 2, L.gh - 2, L.gh - 1}) for (int bx : {0, 1, L.gw / 2, L.gw - 2, L.gw - 1}) {
                if (bx < 0 || by < 0) continue;
                int n = 0;
                for (int y = -4; y < 8; y++) for (int x = -4; x < 8; x++) {
                    const int px = 4 * bx + x, py = 4 * by + y, cx = (x + 4) / 4, cy = (y + 4) / 4;
                    if (px >= 0 && py >= 0 && px < L.w && py < L.h) n += (2 - abs(cx - 1)) * (2 - abs(cy - 1));
                }
                CHECK((int)v4Need(L, ivec2(bx, by)) == max(n / 2, 32), "need %dx%d block %d %d: %d", L.w, L.h, bx, by, n);
                CHECK(n >= 32 || min(L.w, L.h) < 8, "a block that can never be measured: %dx%d block %d %d: %d", L.w, L.h, bx, by, n);
            }
        }
    }
    // 2. ellipse: pack / unpack
    double worst = 0;
    for (int i = 0; i < 20000; i++) {
        const float s1 = exp2(nd(g) * 1.5f), s0 = s1 * exp2(-std::abs(nd(g))), a = 3.14159265f * (i % 997) / 997.f;
        const vec2 ax(cos(a), sin(a)), bx(-ax.y, ax.x);
        const vec3 S = s1 * s1 * v4Out(ax) + s0 * s0 * v4Out(bx);
        V4El e = v4El(v4PackEl(S, 3.f));
        const vec3 B = v4ElCov(e, 1e9f);
        if (s1 < 60 && s0 > 0.02f) worst = max(worst, (double)(length(B - S) / length(S)));
        CHECK(std::abs(e.vis - 3.f) < 0.07f, "vis %f", e.vis);
    }
    printf("ellipse: worst relative error %.3f\n", worst);
    CHECK(worst < 0.08, "ellipse");
    // 3. solver: an affine motion from noisy points
    auto run = [&](int mode, int n, float sd, float out) {   // mode 0: corners, 1: only vertical lines (x known), 2: + a second motion on a share `out` of the points
        const vec2 v0(37.f, -12.f); const vec4 A(0.03f, 0.002f, -0.004f, 0.025f);
        const vec2 vp = v0 + vec2(4.f, 3.f);
        const vec2 sc(64.f);
        double err = 0, sig = 0; int N = 400;
        for (int k = 0; k < N; k++) {
            float e[V4_EV] = {}, th[6];
            for (int i = 0; i < n; i++) {
                const vec2 X(((i % 8) + .5f) / 4 - 1, ((i / 8) + .5f) / 4 - 1);
                vec2 v = v0 + v4Lin(A, X * sc) + sd * vec2(nd(g), nd(g));
                if (mode == 2 && i < out * n) v += vec2(25.f, 0.f);
                vec3 L = v4Iso(1.f / (sd * sd));
                if (mode == 1) L = vec3(1.f / (sd * sd), 0, 0);
                v4EvPoint(e, X, v, L, 1.f);
            }
            V4Fit f = v4SolveArea(e, vec2(0), sc, vp, vec4(0), V4_ALPHA, th);
            const vec2 d = f.v - v0;
            err += mode == 1 ? d.x * d.x : dot(d, d) / 2;
            sig += mode == 1 ? f.S.x : (f.S.x + f.S.z) / 2;
            if (k == 0 && mode == 1) { printf("  lines only: along %.2f (prior %.2f) sd along %.2f\n", f.v.y, vp.y, sqrt(f.S.z)); CHECK(std::abs(f.v.y - vp.y) < 0.5f && f.S.z > 1.f, "aperture"); }
        }
        printf("  mode %d n %2d sd %.2f: rms error %.4f, claimed sd %.4f\n", mode, n, sd, sqrt(err / N), sqrt(sig / N));
        return vec2(sqrt(err / N), sqrt(sig / N));
    };
    vec2 r = run(0, 64, 0.5f, 0); CHECK(r.x < 0.12f && r.y > 0.5f * r.x && r.y < 2.5f * r.x, "corners");
    r = run(1, 64, 0.5f, 0); CHECK(r.x < 0.12f, "lines");
    r = run(2, 64, 0.5f, 0.4f); CHECK(r.y > 0.7f * r.x, "two motions must not look sure");
    r = run(0, 4, 0.5f, 0); CHECK(r.y > 0.5f * r.x, "few points");
    { float e[V4_EV] = {}, th[6]; V4Fit f = v4SolveArea(e, vec2(0.3f), vec2(64.f), vec2(5, 6), vec4(.01f, 0, 0, .01f), V4_ALPHA, th);
      printf("  no evidence: v %.3f %.3f sd %.1f\n", f.v.x, f.v.y, sqrt(f.S.x)); CHECK(std::abs(f.v.x - 5.192f) < 0.05f && f.S.x > 1e3f, "empty area = the expected motion, unsure"); }
    // 4. the tree query: every area says the same affine motion -> exactly it, anywhere
    pc.fw = 960; pc.fh = 540; pc.cx = 480; pc.cy = 270; pc.n = 4;
    V4O o = v4Offsets(); V4Lv Z = v4Lv(4); vb.assign(o.kt + Z.w * Z.h, 0u);
    const vec4 A(0.03f, 0.002f, -0.004f, 0.025f);
    auto mot = [&](vec2 x) { return vec2(3.f, 4.f) + v4Lin(A, x - vec2(480, 270)); };
    { V4Lv L = v4Lv(2); int off = 0;
      for (int k = 1; k <= 3; k++) { ivec2 q = v4NodeGrid(L, k);
        for (int y = 0; y < q.y; y++) for (int x = 0; x < q.x; x++) { V4Fit f; f.v = mot(v4NodeC(2, k, vec2(x, y))); f.A = A; f.S = v4Iso(k == 1 ? 9.f : 0.04f); f.n = 4; v4PutFit(v4Nd(o, 0, 1, off + y * q.x + x), f); }
        CHECK(off == v4NodeOff(L, k), "node offset"); off += q.x * q.y; } }
    float w = 0;
    for (int i = 0; i < 500; i++) { vec2 x(std::rand() % 960, std::rand() % 540); V4Fit f = v4Tree(o, 2, 1, x); w = max(w, length(f.v - mot(x))); CHECK(f.S.x < 0.2f && f.S.x > 0.03f, "tree sd %f", f.S.x); }
    printf("tree: worst error %.5f\n", w); CHECK(w < 1e-2f, "tree");
    // 5. a camera record
    vb[K_CUR] = 1; const float cam[6] = {3, .03f * 480, .002f * 270, 4, -.004f * 480, .025f * 270}; for (int i = 0; i < 6; i++) vb[K_CUR + 1 + i] = floatBitsToUint(cam[i]);
    { V4Fit f = v4CurFit(0, vec2(100, 50)); CHECK(length(f.v - mot(vec2(100, 50))) < 1e-3f && length(f.A - A) < 1e-5f, "camera"); }
    // 6. the block search's cost words and sub-pixel fit
    { const uvec4 h = v4Ham(uvec4(0u, 5u, V4_INV, 7u), uvec4(15u, 5u, 1u, V4_INV));
      CHECK(h.x == 0x10004u && h.y == 0x10000u && h.z == 0u && h.w == 0u, "cost words");
      CHECK(v4Cost((127u << 16) | 1u, 128u) == 1.f && v4Cost((96u << 16) | 96u, 48u) < 0.04f && std::abs(v4Cost((256u << 16) | 4096u, 128u) - 0.5f) < 1e-6f && v4Cost((256u << 16) | 8192u, 128u) == 1.f, "cost"); }
    { auto fit = [](auto f, float lim, float scale, vec2 centre) { float c[9]; float cb = 2; for (int i = 0; i < 9; i++) { c[i] = f(float(i % 3 - 1), float(i / 3 - 1)); cb = min(cb, c[i]); } return v4FitPatch(c, cb, centre, lim, scale); };
      auto para = [](float k) { return [k](float x, float y) { return 0.1f + k * ((x - .3f) * (x - .3f) + (y + .2f) * (y + .2f)); }; };
      const V4Mo a = fit(para(0.1f), 0.75f, 2.f, vec2(5, -3)), b = fit(para(0.2f), 0.75f, 2.f, vec2(5, -3));
      CHECK(length(a.v - vec2(10.6f, -6.4f)) < 1e-4f && std::abs(a.c - 0.1f) < 1e-5f, "paraboloid %f %f %f", a.v.x, a.v.y, a.c);
      const float want = V4_NEFF / (0.1f + V4_C0) * (0.2f - V4_CF * (0.1f + V4_C0)) / 4.f;
      CHECK(std::abs(a.L.x - want) < 1e-3f && std::abs(a.L.z - want) < 1e-3f && std::abs(a.L.y) < 1e-4f && b.L.x > 2 * a.L.x, "information %f want %f", a.L.x, want);
      const V4Mo flat = fit([](float, float) { return 0.2f; }, 0.75f, 2.f, vec2(1, 2));
      CHECK(flat.v == vec2(2, 4) && flat.L == vec3(0) && flat.c == 0.2f, "flat");
      const V4Mo lines = fit([](float x, float) { return 0.1f + 0.2f * (x - .25f) * (x - .25f); }, 0.75f, 4.f, vec2(0, 7));
      CHECK(lines.L.x > 0 && lines.L.z == 0 && lines.L.y == 0 && std::abs(lines.v.x - 1.f) < 1e-4f && lines.v.y == 28.f, "lines %f %f %f", lines.v.x, lines.v.y, lines.L.x);
      for (float sg : {1.f, -1.f}) {   // lines along (1, -sg): the cost changes with x + sg y only
          const V4Mo d = fit([sg](float x, float y) { return 0.1f + 0.1f * (x + sg * y) * (x + sg * y); }, 0.75f, 1.f, vec2(0));
          CHECK(d.L.y * sg > 0 && d.L.x > 0 && d.L.z > 0 && length(d.v) < 1e-4f && std::abs(d.L.x * d.L.z - d.L.y * d.L.y) < 1e-3f * d.L.x * d.L.z, "diagonal %f: %f %f %f", sg, d.L.x, d.L.y, d.L.z); }
      const V4Mo far = fit([](float x, float y) { return 0.5f - 0.1f * x + 0.1f * y; }, 1.5f, 2.f, vec2(0));
      CHECK(far.v == vec2(3, -3) && far.c >= 0 && far.c <= 1 && far.L == vec3(0), "limit %f %f", far.v.x, far.v.y);
      const V4Mo miss = fit([](float x, float y) { return x != 0 && y != 0 ? 1.f : 0.1f + 0.1f * (x * x + y * y); }, 0.75f, 2.f, vec2(0));
      CHECK(std::isfinite(miss.v.x + miss.v.y + miss.L.x + miss.L.y + miss.L.z + miss.c) && length(miss.v) < 1e-4f && miss.c < 1, "missing corners");
      const V4Mo none = fit([](float, float) { return 1.f; }, 0.75f, 2.f, vec2(0));
      CHECK(none.c == 1.f && none.L == vec3(0), "nothing valid");
      const V4Mo sharp = fit([](float x, float y) { return x == 0 && y == 0 ? 0.f : 0.9f; }, 0.75f, 0.001f, vec2(0));
      CHECK(sharp.L.x <= 65001.f && sharp.L.z <= 65001.f, "information limit %f", sharp.L.x); }
    // 7. a motion through its stored words (v4PutMo, v4GetMo) and the covariance of what comes back
    { vb.assign(4, 0u);
      auto store = [](V4Mo m) { v4PutMo(0, m); return v4GetMo(0); };
      float lo = 1e9f, hi = 0, across = 0, across1k = 0, entry = 0;
      for (int i = 0; i < 64; i++)
          for (float s : {0.1f, 1.f, 10.f, 100.f, 1000.f}) {   // one straight edge: rank 1
              const float a = 3.14159265f * i / 64;
              const vec2 n(cos(a), sin(a)), t(-n.y, n.x);
              const vec3 S = v4CovOf(store(V4Mo(vec2(1, 2), s * v4Out(n), 0.5f)).L);
              CHECK(std::isfinite(S.x + S.y + S.z), "edge %d s %g", i, s);
              const float sa = sqrt(v4Quad(S, t)), sx = sqrt(v4Quad(S, n)), want = 1.f / sqrt(s + 1.f / 4096);
              lo = min(lo, sa); hi = max(hi, sa); float& worstX = s < 500 ? across : across1k; worstX = max(worstX, std::abs(sx / want - 1));
              // (at s = 1000 the determinant of three float32 entries is only good to about 10 %, stored or not: 2 % cannot hold there, 15 % does)
              CHECK(sa >= 45.f && sa <= 64.1f && std::abs(sx / want - 1) <= (s < 500 ? 0.02f : 0.15f), "edge %d s %g: sd along %g, across %g want %g", i, s, sa, sx, want);
          }
      for (int i = 0; i < 16; i++)
          for (float e1 : {0.01f, 0.1f, 1.f, 10.f, 100.f, 1000.f})
              for (float e0 : {0.01f, 0.1f, 1.f, 10.f, 100.f, 1000.f}) {   // full rank
                  const float a = 3.14159265f * (i + 0.3f) / 16;
                  const vec2 n(cos(a), sin(a)), t(-n.y, n.x);
                  const vec3 L = e1 * v4Out(n) + e0 * v4Out(t), B = store(V4Mo(vec2(1, 2), L, 0.5f)).L, d = abs(B - L) / (L.x + L.z);
                  entry = max(entry, max(d.x, max(d.y, d.z)));
              }
      CHECK(entry <= 0.003f, "full rank: entry error %g of the trace", entry);
      const V4Mo z = store(V4Mo(vec2(-7.25f, 3.5f), vec3(0), 0.25f));
      const vec3 S = v4CovOf(z.L);
      CHECK(z.v == vec2(-7.25f, 3.5f) && z.c == 0.25f && z.L == vec3(0) && S.x == 4096.f && S.y == 0.f && S.z == 4096.f, "zero: %g %g %g", S.x, S.y, S.z);
      printf("storage: edge sd along %.2f .. %.2f, across off by %.3f %% (s <= 100) and %.3f %% (s = 1000); full rank entries off by %.4f %% of the trace\n", lo, hi, 100 * across, 100 * across1k, 100 * entry); }
    // 8. the mouse turn (v4_turn.glsl). Per aspect and size, with f = 2/3 H (Settings::mouseFocal's default)
    { std::uniform_real_distribution<float> un(0.f, 1.f);
      for (auto& q : {ivec2(1280, 960), ivec2(1920, 1080), ivec2(2560, 1080), ivec2(3840, 2160)}) {
          const float W = float(q.x), H = float(q.y), f = 2.f / 3.f * H, g0 = 0.5f * W / f, m = TN_EDGE * W / (1.f + g0 * g0);
          double worstSrc = 0, worstMid = 0;
          for (int i = 0; i < 2000; i++) {   // tnSource against the rotation matrix (Rodrigues, double) by |d| / f
              const vec2 d = vec2(nd(g), nd(g)) * (0.5f * m), X((un(g) - .5f) * W, (un(g) - .5f) * H);
              const double n = std::hypot(double(d.x), double(d.y)), a = n / double(f);
              const dvec3 k(d.y / n, -d.x / n, 0), r(X.x, X.y, f);
              const dvec3 b = r * std::cos(a) + cross(k, r) * std::sin(a) + k * dot(k, r) * (1 - std::cos(a));
              const dvec2 want = dvec2(b.x, b.y) * (double(f) / b.z);
              worstSrc = max(worstSrc, length(dvec2(tnSource(X, d, f)) - want));
              const vec2 c = tnCap(d * 3.f, W, f);
              CHECK(length(c) <= m * 1.0001f, "cap %f of %f", length(c), m);
              worstMid = max(worstMid, double(length(-tnSource(vec2(0), c, f) - c)));
          }
          CHECK(worstSrc < 0.01, "%dx%d tnSource: %f px", q.x, q.y, worstSrc);
          CHECK(worstMid < 0.1, "%dx%d: the centre does not move by tnCap(d): %f px", q.x, q.y, worstMid);
          // the whole map (tnMap) over random layouts of standing cells, the field as v4_hold iters 3 and 4 form it (mirrored here) with a gain of 1
          const int fs = 2, fw = q.x / fs, fh = q.y / fs, c = (max(fw, fh) + 191) / 192, cell = c * fs;
          const int gw = (fw + c - 1) / c, gh = (fh + c - 1) / c, reach = 24;
          tnGw = gw; tnGh = gh; tnSide = cell;
          long n = 0, moved = 0, under = 0, open = 0, slow = 0, outside = 0, still = 0, fold = 0;
          for (int it = 0; it < 24; it++) {
              std::vector<char> st(gw * gh, 0);
              const int parts = it ? 1 + int(un(g) * 6) : 0;   // it = 0: nothing stands
              for (int k = 0; k < parts; k++) {
                  const int w = 2 + int(un(g) * un(g) * 40), h = 2 + int(un(g) * un(g) * 30), x0 = int(un(g) * (gw - w)), y0 = int(un(g) * (gh - h));
                  for (int y = y0; y < y0 + h; y++) for (int x = x0; x < x0 + w; x++) st[y * gw + x] = 1;
              }
              std::vector<int> row(gw * gh);   // cells to the nearest standing one of the row
              for (int y = 0; y < gh; y++) for (int x = 0; x < gw; x++) {
                  int r = 0;
                  while (r <= reach && !(x >= r && st[y * gw + x - r]) && !(x + r < gw && st[y * gw + x + r])) r++;
                  row[y * gw + x] = r;
              }
              tnF.assign(gw * gh, vec2(0));
              for (int y = 0; y < gh; y++) for (int x = 0; x < gw; x++) {
                  int d2 = (reach + 1) * (reach + 1);
                  for (int k = 0; k * k < d2; k++) {
                      if (y >= k) d2 = min(d2, row[(y - k) * gw + x] * row[(y - k) * gw + x] + k * k);
                      if (y + k < gh) d2 = min(d2, row[(y + k) * gw + x] * row[(y + k) * gw + x] + k * k);
                  }
                  tnF[y * gw + x] = vec2(std::sqrt(float(d2)) * float(cell), 1.f);
              }
              auto stands = [&](vec2 p) {
                  const int x = int((p.x + .5f) / cell), y = int((p.y + .5f) / cell);
                  return x >= 0 && y >= 0 && x < gw && y < gh && st[y * gw + x];
              };
              const float ang = 6.2831853f * un(g);
              const vec2 d = tnCap((it < 3 ? 1000.f : 2.f * m * un(g) * un(g)) * vec2(cos(ang), sin(ang)), W, f);
              for (int k = 0; k < 20000; k++) {
                  const vec2 p(std::floor(un(g) * W), std::floor(un(g) * H)), X = p - 0.5f * (vec2(W, H) - 1.f), D = X - tnSource(X, d, f);
                  const vec3 s = tnMap(p, vec2(W, H), d, f, float(cell));
                  const float L = length(D);
                  n++;
                  if (vec2(tnMap(p, vec2(W, H), vec2(0), f, float(cell))) != p) still++;
                  if (s.x < -0.5001f || s.y < -0.5001f || s.x > W - 0.4999f || s.y > H - 0.4999f) outside++;
                  if (stands(p)) { if (vec2(s) != p) moved++; continue; }
                  if (p.x < 3 * L + 2 || p.y < 3 * L + 2 || p.x > W - 3 * L - 3 || p.y > H - 3 * L - 3) continue;   // (the border stretches: tnSoft)
                  if (stands(vec2(s))) under++;
                  const vec2 u = L > 0 ? D * (-1.f / L) : vec2(0);   // towards the source: a standing part within the cone there?
                  float near = 1e9f;
                  for (float t = 0; t < 3 * L; t += 2) near = min(near, tnField(p + t * u).x - t * .35f);
                  if (near > cell * 1.4f) { open++; if (s.z < 0.999f) slow++; }
                  const vec3 s2 = tnMap(p + u, vec2(W, H), d, f, float(cell));
                  if (dot(vec2(s2) - vec2(s), u) < -0.05f) fold++;   // a step back along the walk
              }
          }
          CHECK(!moved, "%dx%d: %ld standing px move", q.x, q.y, moved);
          CHECK(!under, "%dx%d: %ld sources under a standing part", q.x, q.y, under);
          CHECK(open > n / 10 && !slow, "%dx%d: %ld of %ld free px are slowed", q.x, q.y, slow, open);
          CHECK(!outside, "%dx%d: %ld sources outside the picture", q.x, q.y, outside);
          CHECK(!still, "%dx%d: no turn moves %ld px", q.x, q.y, still);
          CHECK(fold <= n / 10000, "%dx%d: the map folds at %ld of %ld", q.x, q.y, fold, n);
          printf("turn %dx%d: longest %.1f px, tnSource off %.5f px, centre off %.4f px, %ld samples: %ld free, %ld folds\n", q.x, q.y, m, worstSrc, worstMid, n, open, fold);
      }
      for (auto& b : {ivec2(64, 64), ivec2(511, 300), ivec2(512, 512)})   // the stored "sure" bytes: a mask rectangle of w px has (w + 3) / 4 words per row
          CHECK(tnSureAt((b.x + 3) / 4, b.y) == ivec2(0), "tnSureAt %dx%d", b.x, b.y);
      CHECK(tnSureAt(1280 / 4, 960) == ivec2(96, 224), "tnSureAt 1280x960: %d %d", tnSureAt(320, 960).x, tnSureAt(320, 960).y);
      double worst = 0;
      for (int i = 0; i < 10000; i++) {   // tnOwn inverts the linear form
          const vec2 x(nd(g), nd(g)), d(30.f * nd(g), 30.f * nd(g));
          const vec2 v((1.f + x.x * x.x) * d.x + x.x * x.y * d.y, x.x * x.y * d.x + (1.f + x.y * x.y) * d.y);
          worst = max(worst, double(length(tnOwn(x, v) - d) / (1.f + length(d))));
      }
      CHECK(worst < 1e-3, "tnOwn: %f", worst); }
    printf(fails ? "%d FAILED\n" : "all checks passed\n", fails);
    return fails != 0;
}
