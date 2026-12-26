#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
using namespace std;

// Separable O(N) box filter on float buffer using sliding window sum.
static void boxFilter(const float* src, float* tmp, float* dst, int W, int H, int r) {
 const float inv = 1.f / float(2 * r + 1);
 // Horizontal pass
 for (int y = 0; y < H; y++) {
  const float* row = src + y * W;
  float* out = tmp + y * W;
  float sum = row[0] * float(r + 1);
  for (int x = 1; x <= r; x++) sum += row[min(x, W - 1)];
  for (int x = 0; x < W; x++) {
   out[x] = sum * inv;
   int add = min(x + r + 1, W - 1);
   int sub = max(x - r, 0);
   sum += row[add] - row[sub];
  }
 }
 // Vertical pass
 for (int x = 0; x < W; x++) {
  float sum = tmp[x] * float(r + 1);
  for (int y = 1; y <= r; y++) sum += tmp[min(y, H - 1) * W + x];
  for (int y = 0; y < H; y++) {
   dst[y * W + x] = sum * inv;
   int add = min(y + r + 1, H - 1);
   int sub = max(y - r, 0);
   sum += tmp[add * W + x] - tmp[sub * W + x];
  }
 }
}

// Fast Color Guided Filter (He & Sun 2015).
// Computes linear model coefficients (a_r, a_g, a_b, b) at 1/2 resolution
// and applies them against the FULL-resolution RGB image so hair strands
// and crisp garment contours are preserved without binarization or halos.
static void fastGuidedFilterRGB(
 const unsigned char* bgra, int w, int h, int stride,
 const vector<float>& pFull, vector<float>& qFull,
 int rSub, float eps
) {
 const int s = 2;
 const int W = max(2, (w + 1) / s);
 const int H = max(2, (h + 1) / s);
 const int N = W * H;

 vector<float> Ir(N), Ig(N), Ib(N), p(N);
 for (int y = 0; y < H; y++) {
  int sy0 = min(y * s, h - 1), sy1 = min(sy0 + 1, h - 1);
  for (int x = 0; x < W; x++) {
   int sx0 = min(x * s, w - 1), sx1 = min(sx0 + 1, w - 1);
   float sr = 0, sg = 0, sb = 0, sp = 0;
   for (int dy : {sy0, sy1}) {
    const unsigned char* row = bgra + dy * stride;
    for (int dx : {sx0, sx1}) {
     const unsigned char* px = row + dx * 4;
     sb += px[0]; sg += px[1]; sr += px[2];
     sp += pFull[dy * w + dx];
    }
   }
   int i = y * W + x;
   const float k = 1.f / (4.f * 255.f);
   Ir[i] = sr * k;
   Ig[i] = sg * k;
   Ib[i] = sb * k;
   p[i] = sp * 0.25f;
  }
 }

 vector<float> tmp(N);
 vector<float> meanR(N), meanG(N), meanB(N), meanP(N);
 boxFilter(Ir.data(), tmp.data(), meanR.data(), W, H, rSub);
 boxFilter(Ig.data(), tmp.data(), meanG.data(), W, H, rSub);
 boxFilter(Ib.data(), tmp.data(), meanB.data(), W, H, rSub);
 boxFilter(p.data(), tmp.data(), meanP.data(), W, H, rSub);

 vector<float> work(N);
 vector<float> covRP(N), covGP(N), covBP(N);
 for (int i = 0; i < N; i++) work[i] = Ir[i] * p[i];
 boxFilter(work.data(), tmp.data(), covRP.data(), W, H, rSub);
 for (int i = 0; i < N; i++) work[i] = Ig[i] * p[i];
 boxFilter(work.data(), tmp.data(), covGP.data(), W, H, rSub);
 for (int i = 0; i < N; i++) work[i] = Ib[i] * p[i];
 boxFilter(work.data(), tmp.data(), covBP.data(), W, H, rSub);
 for (int i = 0; i < N; i++) {
  covRP[i] -= meanR[i] * meanP[i];
  covGP[i] -= meanG[i] * meanP[i];
  covBP[i] -= meanB[i] * meanP[i];
 }

 vector<float> rr(N), rg(N), rb(N), gg(N), gb(N), bb(N);
 for (int i = 0; i < N; i++) work[i] = Ir[i] * Ir[i];
 boxFilter(work.data(), tmp.data(), rr.data(), W, H, rSub);
 for (int i = 0; i < N; i++) work[i] = Ir[i] * Ig[i];
 boxFilter(work.data(), tmp.data(), rg.data(), W, H, rSub);
 for (int i = 0; i < N; i++) work[i] = Ir[i] * Ib[i];
 boxFilter(work.data(), tmp.data(), rb.data(), W, H, rSub);
 for (int i = 0; i < N; i++) work[i] = Ig[i] * Ig[i];
 boxFilter(work.data(), tmp.data(), gg.data(), W, H, rSub);
 for (int i = 0; i < N; i++) work[i] = Ig[i] * Ib[i];
 boxFilter(work.data(), tmp.data(), gb.data(), W, H, rSub);
 for (int i = 0; i < N; i++) work[i] = Ib[i] * Ib[i];
 boxFilter(work.data(), tmp.data(), bb.data(), W, H, rSub);

 vector<float> aR(N), aG(N), aB(N), b(N);
 for (int i = 0; i < N; i++) {
  float srr = rr[i] - meanR[i] * meanR[i] + eps;
  float srg = rg[i] - meanR[i] * meanG[i];
  float srb = rb[i] - meanR[i] * meanB[i];
  float sgg = gg[i] - meanG[i] * meanG[i] + eps;
  float sgb = gb[i] - meanG[i] * meanB[i];
  float sbb = bb[i] - meanB[i] * meanB[i] + eps;

  // Cofactors of symmetric 3x3 covariance matrix Sigma + eps*I
  float c00 = sgg * sbb - sgb * sgb;
  float c01 = srb * sgb - srg * sbb;
  float c02 = srg * sgb - srb * sgg;
  float c11 = srr * sbb - srb * srb;
  float c12 = srg * srb - srr * sgb;
  float c22 = srr * sgg - srg * srg;

  float det = srr * c00 + srg * c01 + srb * c02;
  if (det > 1e-12f) {
   float invDet = 1.f / det;
   float cr = covRP[i], cg = covGP[i], cb = covBP[i];
   aR[i] = (c00 * cr + c01 * cg + c02 * cb) * invDet;
   aG[i] = (c01 * cr + c11 * cg + c12 * cb) * invDet;
   aB[i] = (c02 * cr + c12 * cg + c22 * cb) * invDet;
  } else {
   aR[i] = aG[i] = aB[i] = 0.f;
  }
  b[i] = meanP[i] - (aR[i] * meanR[i] + aG[i] * meanG[i] + aB[i] * meanB[i]);
 }

 vector<float> maR(N), maG(N), maB(N), mb(N);
 boxFilter(aR.data(), tmp.data(), maR.data(), W, H, rSub);
 boxFilter(aG.data(), tmp.data(), maG.data(), W, H, rSub);
 boxFilter(aB.data(), tmp.data(), maB.data(), W, H, rSub);
 boxFilter(b.data(), tmp.data(), mb.data(), W, H, rSub);

 qFull.resize(w * h);
 const float inv255 = 1.f / 255.f;
 for (int y = 0; y < h; y++) {
  float fy = clamp((y + 0.5f) / float(s) - 0.5f, 0.f, float(H - 1));
  int y0 = min(int(fy), H - 2);
  float uy = fy - y0;
  const unsigned char* row = bgra + y * stride;
  for (int x = 0; x < w; x++) {
   float fx = clamp((x + 0.5f) / float(s) - 0.5f, 0.f, float(W - 1));
   int x0 = min(int(fx), W - 2);
   float ux = fx - x0;
   float w00 = (1.f - ux) * (1.f - uy);
   float w10 = ux * (1.f - uy);
   float w01 = (1.f - ux) * uy;
   float w11 = ux * uy;
   int k00 = y0 * W + x0, k10 = k00 + 1, k01 = k00 + W, k11 = k01 + 1;
   float ar = maR[k00] * w00 + maR[k10] * w10 + maR[k01] * w01 + maR[k11] * w11;
   float ag = maG[k00] * w00 + maG[k10] * w10 + maG[k01] * w01 + maG[k11] * w11;
   float ab = maB[k00] * w00 + maB[k10] * w10 + maB[k01] * w01 + maB[k11] * w11;
   float bv = mb[k00] * w00 + mb[k10] * w10 + mb[k01] * w01 + mb[k11] * w11;
   const unsigned char* px = row + x * 4;
   float val = ar * (px[2] * inv255) + ag * (px[1] * inv255) + ab * (px[0] * inv255) + bv;
   qFull[y * w + x] = clamp(val, 0.f, 1.f);
  }
 }
}

struct Cleaner {
 int w = 0, h = 0;
 vector<float> prevAlpha;
 vector<unsigned char> prevRGB;
};

extern "C" void* cleanMake() { return new Cleaner(); }
extern "C" void cleanFree(void* p) { delete static_cast<Cleaner*>(p); }

extern "C" void cleanRun(void* obj, const unsigned char* src, int w, int h, int stride, unsigned char* alpha) {
 auto& state = *static_cast<Cleaner*>(obj);
 const int N = w * h;
 if (N <= 0) return;

 // 1. Convert input alpha to float [0, 1].
 vector<float> rawAlpha(N);
 for (int i = 0; i < N; i++) rawAlpha[i] = alpha[i] / 255.f;

 // 2. Remove tiny isolated dust specks & fill strictly enclosed interior pinholes
 //    at 1/2 resolution WITHOUT shrinking edges or erasing fine hair/fingers.
 const int s = 2;
 const int cW = max(2, (w + 1) / s), cH = max(2, (h + 1) / s), cN = cW * cH;
 vector<unsigned char> bin(cN, 0);
 for (int y = 0; y < cH; y++) {
  int sy = min(y * s + 1, h - 1);
  for (int x = 0; x < cW; x++) {
   int sx = min(x * s + 1, w - 1);
   bin[y * cW + x] = rawAlpha[sy * w + sx] > 0.14f ? 1 : 0;
  }
 }
 vector<int> q;
 vector<int> bestComp;
 vector<unsigned char> keepMask(cN, 0);
 for (int i = 0; i < cN; i++) if (bin[i] == 1) {
  q.clear();
  q.push_back(i);
  bin[i] = 2;
  for (size_t j = 0; j < q.size(); j++) {
   int k = q[j];
   int kx = k % cW;
   if (kx > 0 && bin[k - 1] == 1) { bin[k - 1] = 2; q.push_back(k - 1); }
   if (kx + 1 < cW && bin[k + 1] == 1) { bin[k + 1] = 2; q.push_back(k + 1); }
   if (k >= cW && bin[k - cW] == 1) { bin[k - cW] = 2; q.push_back(k - cW); }
   if (k + cW < cN && bin[k + cW] == 1) { bin[k + cW] = 2; q.push_back(k + cW); }
  }
  if (q.size() > bestComp.size()) bestComp = q;
  // Keep secondary components (separated hands, ribbons, accessories) if appreciable area.
  if (int(q.size()) >= max(24, cN / 1200)) {
   for (int k : q) keepMask[k] = 1;
  }
 }
 if (bestComp.size() >= size_t(cN / 120)) {
  for (int k : bestComp) keepMask[k] = 1;
  // Suppress tiny detached background noise blobs cleanly (with soft 1px margin).
  for (int y = 0; y < h; y++) {
   int cy = min(y / s, cH - 1);
   for (int x = 0; x < w; x++) {
    int cx = min(x / s, cW - 1);
    if (!keepMask[cy * cW + cx]) {
     // Check 3x3 neighborhood in coarse grid so soft outer hair isn't clipped.
     bool nearKeep = false;
     for (int dy = -1; dy <= 1 && !nearKeep; dy++) {
      int ny = clamp(cy + dy, 0, cH - 1);
      for (int dx = -1; dx <= 1; dx++) {
       int nx = clamp(cx + dx, 0, cW - 1);
       if (keepMask[ny * cW + nx]) { nearKeep = true; break; }
      }
     }
     if (!nearKeep) rawAlpha[y * w + x] = 0.f;
    }
   }
  }
  // Fill only tiny strictly enclosed pinholes inside the subject silhouette.
  vector<unsigned char> holeVis(cN, 0);
  for (int i = 0; i < cN; i++) if (!keepMask[i] && !holeVis[i]) {
   bool exterior = false;
   q.clear();
   q.push_back(i);
   holeVis[i] = 1;
   for (size_t j = 0; j < q.size(); j++) {
    int k = q[j];
    int kx = k % cW, ky = k / cW;
    if (kx == 0 || kx == cW - 1 || ky == 0 || ky == cH - 1) exterior = true;
    auto tryPush = [&](int np) {
     if (!keepMask[np] && !holeVis[np]) { holeVis[np] = 1; q.push_back(np); }
    };
    if (kx > 0) tryPush(k - 1);
    if (kx + 1 < cW) tryPush(k + 1);
    if (ky > 0) tryPush(k - cW);
    if (ky + 1 < cH) tryPush(k + cW);
   }
   if (!exterior && int(q.size()) < cN / 600) {
    for (int k : q) {
     int kx = k % cW, ky = k / cW;
     for (int dy = 0; dy < s && ky * s + dy < h; dy++) {
      for (int dx = 0; dx < s && kx * s + dx < w; dx++) {
       int idx = (ky * s + dy) * w + (kx * s + dx);
       rawAlpha[idx] = max(rawAlpha[idx], 0.96f);
      }
     }
    }
   }
  }
 }

 // 3. Light Fast RGB Guided Filter: snaps micro-edges to full-res RGB (hair strands,
 //    ruffled lace, antlers) without blurring crisp foreground masks or adding halos.
 vector<float> guided;
 fastGuidedFilterRGB(src, w, h, stride, rawAlpha, guided, 3, 0.0015f);

 // 4. Combine guided result with input soft alpha smoothly:
 //    - Solid interior & clean background stay razor sharp.
 //    - Narrow transition band gets full-res RGB edge alignment.
 vector<float> out(N);
 for (int i = 0; i < N; i++) {
  float a0 = rawAlpha[i];
  float g = guided[i];
  float v = 0.35f * g + 0.65f * a0;
  // Never invent haze outside raw support or erode solid core.
  if (a0 < 0.015f) v = 0.f;
  if (a0 > 0.99f && v > 0.92f) v = 1.f;
  v = clamp((v - 0.03f) / 0.94f, 0.f, 1.f);
  out[i] = v;
 }

 // 5. Single lightweight motion-aware temporal EMA to suppress static edge shimmer
 //    without causing ghosting/trailing during fast dancing.
 const bool warm = (state.w == w && state.h == h && int(state.prevAlpha.size()) == N);
 vector<unsigned char> curRGB(N * 3);
 for (int y = 0; y < h; y++) {
  const unsigned char* row = src + y * stride;
  for (int x = 0; x < w; x++) {
   int i = y * w + x;
   const unsigned char* px = row + x * 4;
   curRGB[i * 3 + 0] = px[0];
   curRGB[i * 3 + 1] = px[1];
   curRGB[i * 3 + 2] = px[2];
   if (warm) {
    int d = max({
     abs(int(px[0]) - int(state.prevRGB[i * 3 + 0])),
     abs(int(px[1]) - int(state.prevRGB[i * 3 + 1])),
     abs(int(px[2]) - int(state.prevRGB[i * 3 + 2]))
    });
    // Strong damping for unchanged pixels, release immediately on motion.
    float still = clamp(1.f - float(d) / 42.f, 0.f, 1.f);
    float previous = .80f * still * still * (3.f - 2.f * still);
    out[i] += previous * (state.prevAlpha[i] - out[i]);
    if (out[i] < .018f) out[i] = 0.f;
   }
  }
 }

 state.w = w;
 state.h = h;
 state.prevAlpha = out;
 state.prevRGB.swap(curRGB);

 for (int y = 0; y < h; y++) {
  for (int x = 0; x < w; x++) {
   int i = y * w + x;
   alpha[i] = (x == 0 || y == 0 || x == w - 1 || y == h - 1) ? 0 : uint8_t(clamp(out[i] * 255.f + 0.5f, 0.f, 255.f));
  }
 }
}
