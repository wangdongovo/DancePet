#include <onnxruntime_cxx_api.h>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <string>
#include <stdexcept>
using namespace std;

using F = vector<float>;
struct Pt { float x, y, label; };

struct Letterbox {
 int dstW, dstH;
 float scale, padX, padY;
 Letterbox(int srcW, int srcH, int dW, int dH) : dstW(dW), dstH(dH) {
  scale = min(float(dW) / max(1, srcW), float(dH) / max(1, srcH));
  padX = (dW - srcW * scale) * 0.5f;
  padY = (dH - srcH * scale) * 0.5f;
 }
 inline float toDstX(float sx) const { return sx * scale + padX; }
 inline float toDstY(float sy) const { return sy * scale + padY; }
 inline float toNormX(float normX, int srcW) const { return toDstX(normX * srcW) / dstW; }
 inline float toNormY(float normY, int srcH) const { return toDstY(normY * srcH) / dstH; }
};

static inline float sampleBilinear(const F& buf, int W, int H, float x, float y) {
 float fx = clamp(x, 0.f, float(W - 1));
 float fy = clamp(y, 0.f, float(H - 1));
 int x0 = min(int(fx), W - 2);
 int y0 = min(int(fy), H - 2);
 float ux = fx - x0;
 float uy = fy - y0;
 const float* p = buf.data() + y0 * W + x0;
 float v0 = p[0] * (1.f - ux) + p[1] * ux;
 float v1 = p[W] * (1.f - ux) + p[W + 1] * ux;
 return v0 * (1.f - uy) + v1 * uy;
}

struct Engine {
 Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "DancePet"};
 Ort::SessionOptions settings;
 Ort::Session enc{nullptr}, dec{nullptr}, mat{nullptr};
 Ort::MemoryInfo cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
 int frame = 0;
 vector<Pt> pts;
 F sam, prevSam, seq, guide;
 vector<unsigned char> last;
 int samW = 256, samH = 256;

 Engine(string path, const float* points, int n) {
  settings.SetIntraOpNumThreads(4);
  settings.SetInterOpNumThreads(1);
  auto load = [&](const char* f) { return Ort::Session(env, (path + "/" + f).c_str(), settings); };
  enc = load("vision_encoder.onnx");
  dec = load("prompt_encoder_mask_decoder.onnx");
  mat = load("maggie.onnx");
  for (int i = 0; i < n; i++) pts.push_back({points[3 * i], points[3 * i + 1], points[3 * i + 2]});
 }

 template<class T> Ort::Value tensor(vector<T>& x, initializer_list<int64_t> dims) {
  return Ort::Value::CreateTensor<T>(cpu, x.data(), x.size(), dims.begin(), dims.size());
 }

 void fillLetterboxRGB(const unsigned char* raw, int w, int h, int stride, float* dst, const Letterbox& lb) {
  const float means[3] = {0.485f, 0.456f, 0.406f};
  const float stds[3] = {0.229f, 0.224f, 0.225f};
  const int W = lb.dstW, H = lb.dstH;
  const int plane = W * H;
  // Padding defaults to 0.0 (ImageNet mean after normalization).
  fill_n(dst, 3 * plane, 0.f);
  int yStart = max(0, int(floorf(lb.padY)));
  int yEnd = min(H, int(ceilf(H - lb.padY)));
  int xStart = max(0, int(floorf(lb.padX)));
  int xEnd = min(W, int(ceilf(W - lb.padX)));
  for (int y = yStart; y < yEnd; y++) {
   float sy = clamp((y + 0.5f - lb.padY) / lb.scale - 0.5f, 0.f, float(h - 1));
   int iy = int(sy + 0.5f);
   const unsigned char* row = raw + iy * stride;
   for (int x = xStart; x < xEnd; x++) {
    float sx = clamp((x + 0.5f - lb.padX) / lb.scale - 0.5f, 0.f, float(w - 1));
    int ix = int(sx + 0.5f);
    const unsigned char* p = row + ix * 4;
    int off = y * W + x;
    dst[off] = (p[2] / 255.f - means[0]) / stds[0];
    dst[plane + off] = (p[1] / 255.f - means[1]) / stds[1];
    dst[2 * plane + off] = (p[0] / 255.f - means[2]) / stds[2];
   }
  }
 }

 void run(unsigned char* raw, int w, int h, int stride, unsigned char* a) {
  auto pixel = [&](int x, int y) { return raw + stride * y + 4 * x; };

  // Track user-supplied prompt points via local patch matching.
  if (!pts.empty()) {
   if (frame && !last.empty() && int(last.size()) == w * h * 3) {
    for (auto& p : pts) {
     int xx = int(p.x * w), yy = int(p.y * h), bx = 0, by = 0;
     int step = max(1, w / 260), best = 10000000;
     for (int dy = -6; dy <= 6; dy++) for (int dx = -6; dx <= 6; dx++) {
      int cost = (dx * dx + dy * dy) * 8;
      for (int i = -3; i <= 3; i++) for (int j = -3; j <= 3; j++) {
       int x = clamp(xx + j * step, 0, w - 1), y = clamp(yy + i * step, 0, h - 1);
       auto q = pixel(clamp(x + dx * step, 0, w - 1), clamp(y + dy * step, 0, h - 1));
       for (int c = 0; c < 3; c++) cost += abs(int(q[c]) - last[(y * w + x) * 3 + c]);
      }
      if (cost < best) { best = cost; bx = dx; by = dy; }
     }
     if (best < 4900) {
      p.x = clamp(p.x + float(bx * step) / w, 0.01f, 0.99f);
      p.y = clamp(p.y + float(by * step) / h, 0.01f, 0.99f);
     }
    }
   }
   last.resize(w * h * 3);
   for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) memcpy(&last[3 * (y * w + x)], pixel(x, y), 3);
  }

  const Letterbox samLB(w, h, 1024, 1024);
  const bool refreshSam = (frame % 10 == 0) || sam.empty();
  if (refreshSam) {
   F rgb(3 * 1024 * 1024);
   fillLetterboxRGB(raw, w, h, stride, rgb.data(), samLB);
   auto image = tensor(rgb, {1, 3, 1024, 1024});
   const char* name = "pixel_values";
   const char* inputs[] = {
    "input_points", "input_labels", "input_boxes",
    "image_embeddings.0", "image_embeddings.1", "image_embeddings.2"
   };
   auto features = enc.Run(Ort::RunOptions{nullptr}, &name, &image, 1, inputs + 3, 3);

   int l = w, r = 0, t = h, b = 0;
   double sx = 0, sy = 0, count = 0;
   for (int y = 0; y < h; y += 4) for (int x = 0; x < w; x += 4) {
    if (a[y * w + x] > 165) {
     l = min(l, x); r = max(r, x); t = min(t, y); b = max(b, y);
     sx += x; sy += y; count++;
    }
   }
   if (count < 25) { l = 0; r = w; t = 0; b = h; sx = w / 2.0; sy = h / 2.0; count = 1; }

   F xy = {samLB.toDstX(float(sx / count)), samLB.toDstY(float(sy / count))};
   vector<int64_t> labels = {1};
   for (auto p : pts) {
    xy.push_back(samLB.toDstX(p.x * w));
    xy.push_back(samLB.toDstY(p.y * h));
    labels.push_back(p.label > 0);
   }
   F box = {
    max(0.f, samLB.toDstX(float(l)) - 80.f),
    max(0.f, samLB.toDstY(float(t)) - 72.f),
    min(1023.f, samLB.toDstX(float(r)) + 80.f),
    min(1023.f, samLB.toDstY(float(b)) + 96.f)
   };
   int64_t nPts = labels.size();
   Ort::Value args[] = {
    tensor(xy, {1, 1, nPts, 2}),
    tensor(labels, {1, 1, nPts}),
    tensor(box, {1, 1, 4}),
    std::move(features[0]), std::move(features[1]), std::move(features[2])
   };
   const char* names[] = {"iou_scores", "pred_masks"};
   auto pred = dec.Run(Ort::RunOptions{nullptr}, inputs, args, 6, names, 2);
   auto score = pred[0].GetTensorData<float>();
   auto m = pred[1].GetTensorData<float>();
   if (pred[1].GetTensorTypeAndShapeInfo().GetElementCount() != 3 * 65536) {
    throw runtime_error("SAM dimensions");
   }
   float best = -100.f;
   int chosen = 0;
   for (int k = 0; k < 3; k++) {
    int both = 0, either = 0;
    for (int y = 0; y < h; y += 8) for (int x = 0; x < w; x += 8) {
     float u = (samLB.toDstX(x + 0.5f) * 256.f / 1024.f) - 0.5f;
     float v = (samLB.toDstY(y + 0.5f) * 256.f / 1024.f) - 0.5f;
     int mx = clamp(int(u + 0.5f), 0, 255);
     int my = clamp(int(v + 0.5f), 0, 255);
     bool p = m[k * 65536 + my * 256 + mx] > 0.f;
     bool q = a[y * w + x] > 128;
     both += p && q;
     either += p || q;
    }
    float value = score[k] + float(both) / max(1, either);
    for (auto p : pts) {
     int mx = clamp(int(samLB.toDstX(p.x * w) * 256.f / 1024.f), 0, 255);
     int my = clamp(int(samLB.toDstY(p.y * h) * 256.f / 1024.f), 0, 255);
     if ((m[k * 65536 + my * 256 + mx] > 0.f) != (p.label > 0)) value -= 0.8f;
    }
    if (value > best) { best = value; chosen = k; }
   }
   prevSam = sam;
   sam.assign(m + chosen * 65536, m + (chosen + 1) * 65536);
   if (prevSam.empty()) prevSam = sam;
  }

  // Smoothly blend SAM logits across refresh cycles to prevent 10-frame contour jumps.
  const float samFade = min(1.f, float(frame % 10 + 1) / 3.f);

  // MaGGIe dense branch (28x48) runs with aspect-preserving letterboxing.
  constexpr int W = 224, H = 384, N = W * H;
  const Letterbox magLB(w, h, W, H);
  if (frame % 4 == 0 || seq.empty()) {
   if (seq.empty()) seq.resize(12 * N, 0.f);
   memmove(seq.data(), seq.data() + 4 * N, 8 * N * sizeof(float));
   fillLetterboxRGB(raw, w, h, stride, seq.data() + 8 * N, magLB);
   for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
    float sx = (x + 0.5f - magLB.padX) / magLB.scale - 0.5f;
    float sy = (y + 0.5f - magLB.padY) / magLB.scale - 0.5f;
    if (sx < 0.f || sy < 0.f || sx > float(w - 1) || sy > float(h - 1)) {
     seq[11 * N + y * W + x] = 0.f;
     continue;
    }
    int ix = int(sx + 0.5f), iy = int(sy + 0.5f);
    float su = (samLB.toDstX(sx + 0.5f) * 256.f / 1024.f) - 0.5f;
    float sv = (samLB.toDstY(sy + 0.5f) * 256.f / 1024.f) - 0.5f;
    float s = sampleBilinear(sam, samW, samH, su, sv);
    seq[11 * N + y * W + x] = (s > 0.f || a[iy * w + ix] > 165) ? 1.f : 0.f;
   }
   if (!frame) {
    for (int i = 0; i < 2; i++) copy_n(seq.data() + 8 * N, 4 * N, seq.data() + i * 4 * N);
   }
   auto frames = tensor(seq, {3, 4, H, W});
   const char* in = "frames";
   const char* out = "alpha";
   auto result = mat.Run(Ort::RunOptions{nullptr}, &in, &frames, 1, &out, 1);
   auto p = result[0].GetTensorData<float>() + 2 * 48 * 28;
   guide.assign(p, p + 48 * 28);
  }

  // Fuse SAM 2.1 (semantic subject/background boundary) and MaGGIe (gentle coarse prior)
  // directly into RVM's continuous soft alpha WITHOUT hard binarization or cyclic snapping.
  const float samScaleX = 256.f / 1024.f * samLB.scale;
  const float samOffX = (samLB.padX) * 256.f / 1024.f - 0.5f;
  const float samOffY = (samLB.padY) * 256.f / 1024.f - 0.5f;

  const float magScaleX = 28.f / float(W) * magLB.scale;
  const float magScaleY = 48.f / float(H) * magLB.scale;
  const float magOffX = magLB.padX * 28.f / float(W) - 0.5f;
  const float magOffY = magLB.padY * 48.f / float(H) - 0.5f;

  const bool hasPoints = !pts.empty();
  for (int y = 0; y < h; y++) {
   float sv = (y + 0.5f) * samScaleX + samOffY;
   float gv = (y + 0.5f) * magScaleY + magOffY;
   for (int x = 0; x < w; x++) {
    int i = y * w + x;
    float v = a[i]; // RVM continuous soft alpha [0..255]
    float su = (x + 0.5f) * samScaleX + samOffX;
    float gu = (x + 0.5f) * magScaleX + magOffX;

    float sNew = sampleBilinear(sam, samW, samH, su, sv);
    float sOld = sampleBilinear(prevSam, samW, samH, su, sv);
    float s = sOld * (1.f - samFade) + sNew * samFade;

    float g = sampleBilinear(guide, 28, 48, gu, gv);
    if (!isfinite(g)) g = 0.5f;

    // SAM probability in [0, 1] using gentle logit temperature.
    float samProb = 1.f / (1.f + expf(-clamp(s * 0.75f, -10.f, 10.f)));

    // 1. In clear background according to SAM (logit < -1.8), suppress leaking background
    //    even if RVM assigned high alpha (e.g. light curtain/sofa/bedsheet near dress).
    if (s < -1.8f && g < 0.35f) {
     float suppress = clamp((-s - 1.8f) / 3.5f, 0.f, 1.f);
     v *= (1.f - 0.85f * suppress);
    } else if (s < -1.0f && v < 220.f) {
     float suppress = clamp((-s - 1.0f) / 3.0f, 0.f, 1.f);
     v *= (1.f - 0.55f * suppress);
    }

    // 2. Preserve fine RVM hair strands and semi-transparent edges where SAM is near boundary;
    //    apply only a gentle nudge from SAM + coarse MaGGIe prior in uncertain regions.
    if (v > 6.f && v < 249.f) {
     float edgeFactor = sinf(clamp(v / 255.f, 0.f, 1.f) * 3.14159265f);
     float delta = (samProb - 0.5f) * 36.f + (g - 0.5f) * 18.f;
     v += delta * (0.45f + 0.55f * edgeFactor);
    }

    // 3. Rescue strongly confident SAM foreground pixels (e.g. white antlers/ears/dress lace)
    //    that RVM occasionally drops too low, keeping a soft transition.
    if (s > 2.2f && g > 0.55f && v < 235.f) {
     float rescue = clamp((s - 2.2f) / 2.5f, 0.f, 1.f);
     v = max(v, 235.f * rescue + v * (1.f - rescue));
    }

    // 4. Respect user-placed positive/negative correction strokes.
    if (hasPoints) {
     float minDim = float(min(w, h));
     for (auto p : pts) {
      float dx = (x - p.x * w) / minDim;
      float dy = (y - p.y * h) / minDim;
      float blend = clamp((0.045f - sqrtf(dx * dx + dy * dy)) / 0.016f, 0.f, 1.f);
      v = v * (1.f - blend) + (p.label > 0.f ? 255.f : 0.f) * blend;
     }
    }

    a[i] = uint8_t(clamp(v + 0.5f, 0.f, 255.f));
   }
  }
  frame++;
 }
};

extern "C" void* dpCreate(const char* path, const float* pts, int n, char* msg) {
 try { return new Engine(path, pts, n); }
 catch (const exception& e) { snprintf(msg, 512, "%s", e.what()); return nullptr; }
}

extern "C" int dpRun(void* e, unsigned char* p, int w, int h, int stride, unsigned char* a, char* msg) {
 try { static_cast<Engine*>(e)->run(p, w, h, stride, a); return 1; }
 catch (const exception& err) { snprintf(msg, 512, "%s", err.what()); return 0; }
}

extern "C" void dpFree(void* e) { delete static_cast<Engine*>(e); }

extern "C" void touchUp(void* engine, int w, int h, unsigned char* a) {
 for (auto p : static_cast<Engine*>(engine)->pts) {
  float radius = 0.026f * min(w, h);
  int cx = int(p.x * w), cy = int(p.y * h);
  for (int y = max(2, int(cy - radius)); y < min(h - 2, int(cy + radius + 1)); y++)
   for (int x = max(2, int(cx - radius)); x < min(w - 2, int(cx + radius + 1)); x++) {
    auto& v = a[y * w + x];
    float weight = clamp((radius - hypotf(float(x - cx), float(y - cy))) / max(1.f, radius * 0.35f), 0.f, 1.f);
    v = uint8_t(v * (1.f - weight) + (p.label > 0.f ? 255.f : 0.f) * weight);
   }
 }
}
