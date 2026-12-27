// engine/src/nemochonk/nc_mmproj.hpp - Native Pixtral vision encoder (mmproj tensors in a GGUF file) for NemoChonk.
#pragma once

#include "nc_gguf.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(NC_MMPROJ_STB_IMPL) && !defined(STB_IMAGE_IMPLEMENTATION)
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#endif
#include "third_party/stb/stb_image.h"

namespace strata::nemochonk {

#ifdef __CUDACC__
__global__ void k_mmproj_softmax_rows(float* __restrict__ scores, int N, float scale) {
    const int row = blockIdx.x;
    float* r = scores + (int64_t)row * N;
    float mx = -1e30f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float v = r[j] * scale;
        r[j] = v;
        if (v > mx) mx = v;
    }
    __shared__ float s_red[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0) s_red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        s_red[0] = v;
    }
    __syncthreads();
    const float row_max = s_red[0];
    __syncthreads();  // all threads must read row_max before s_red is reused for the sum

    float sum_e = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float e = __expf(r[j] - row_max);
        r[j] = e;
        sum_e += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, off);
    if (lane == 0) s_red[wid] = sum_e;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        s_red[0] = v;
    }
    __syncthreads();
    const float inv_sum = 1.0f / fmaxf(s_red[0], 1e-12f);
    for (int j = threadIdx.x; j < N; j += blockDim.x) r[j] *= inv_sum;
}
#endif

struct NcMmprojConfig {
    std::string projector_type = "pixtral";
    int projection_dim = 3072;
    int image_size = 1540;
    int patch_size = 14;
    int hidden_size = 2048;
    int ffn_size = 6144;
    int block_count = 30;
    int head_count = 16;
    int spatial_merge_size = 2;
    float norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    bool use_silu = true;
    float image_mean[3] = {0.48145467f, 0.45782751f, 0.40821072f};
    float image_std[3]  = {0.26862955f, 0.26130259f, 0.27577710f};
};

inline bool parse_mmproj_config(const NcGgufDir& gguf, NcMmprojConfig& cfg, std::string& err) {
    auto get_i = [&](const char* k, int def) -> int {
        const auto* v = gguf.get_meta(k);
        return v ? (int)v->as_i64(def) : def;
    };
    auto get_f = [&](const char* k, float def) -> float {
        const auto* v = gguf.get_meta(k);
        return v ? (float)v->as_f64(def) : def;
    };
    const auto* arch = gguf.get_meta("general.architecture");
    if (!arch || arch->str != "clip") {
        err = "mmproj GGUF missing general.architecture='clip'";
        return false;
    }
    if (const auto* pt = gguf.get_meta("clip.projector_type")) {
        if (!pt->str.empty()) cfg.projector_type = pt->str;
    }
    cfg.projection_dim     = get_i("clip.vision.projection_dim", 3072);
    cfg.image_size         = get_i("clip.vision.preproc_image_size", get_i("clip.vision.image_size", 1540));
    cfg.patch_size         = get_i("clip.vision.patch_size", 14);
    cfg.hidden_size        = get_i("clip.vision.embedding_length", 2048);
    cfg.ffn_size           = get_i("clip.vision.feed_forward_length", 6144);
    cfg.block_count        = get_i("clip.vision.block_count", 30);
    cfg.head_count         = get_i("clip.vision.attention.head_count", 16);
    cfg.spatial_merge_size = get_i("clip.vision.spatial_merge_size", 2);
    cfg.norm_eps           = get_f("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    cfg.rope_freq_base     = get_f("clip.rope.freq_base", 10000.0f);
    cfg.use_silu           = get_i("clip.use_silu", 1) != 0;

    if (const auto* m = gguf.get_meta("clip.vision.image_mean")) {
        if (m->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_mean[c] = (float)m->arr_f64[(size_t)c];
        }
    }
    if (const auto* s = gguf.get_meta("clip.vision.image_std")) {
        if (s->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_std[c] = (float)s->arr_f64[(size_t)c];
        }
    }
    if (cfg.hidden_size <= 0 || cfg.head_count <= 0 || cfg.hidden_size % cfg.head_count != 0 ||
        (cfg.hidden_size / cfg.head_count) % 4 != 0) {
        err = "invalid mmproj hidden_size/head_count";
        return false;
    }
    if (cfg.patch_size <= 0 || cfg.spatial_merge_size <= 0 || cfg.image_size <= 0 ||
        cfg.ffn_size <= 0 || cfg.block_count <= 0 || cfg.projection_dim <= 0) {
        err = "invalid mmproj non-positive vision geometry parameter";
        return false;
    }
    if (cfg.hidden_size > 32768 || cfg.ffn_size > 131072 || cfg.projection_dim > 32768 ||
        cfg.image_size > 16384 || cfg.block_count > 256) {
        err = "invalid mmproj vision geometry parameter exceeds safety limits";
        return false;
    }
    if ((int64_t)cfg.patch_size * (int64_t)cfg.spatial_merge_size <= 0 ||
        (int64_t)cfg.patch_size * (int64_t)cfg.spatial_merge_size > cfg.image_size) {
        err = "invalid mmproj patch_size * spatial_merge_size vs image_size";
        return false;
    }
    for (int c = 0; c < 3; ++c) {
        if (!(cfg.image_std[c] > 0.0f) || !std::isfinite(cfg.image_std[c]) || !std::isfinite(cfg.image_mean[c])) {
            err = "invalid mmproj image_mean/image_std";
            return false;
        }
    }
    if (!gguf.has("v.patch_embd.weight") || !gguf.has("mm.patch_merger.weight")) {
        err = "mmproj GGUF missing Pixtral vision/merger tensors";
        return false;
    }
    return true;
}

// Exception-safe parallel for: a throw inside fn() (bad_alloc, etc.) or from emplace_back() is captured
// and rethrown on the calling thread after every worker is joined, so no joinable std::thread is ever
// destroyed during unwinding (which would call std::terminate).  Free function so unit tests can drive it.
template <typename Fn>
inline void nc_parallel_for(int count, int n_thr, Fn&& fn) {
    if (count <= 0) return;
    const int nt = std::min(count, std::max(1, n_thr));
    if (nt <= 1) {
        for (int i = 0; i < count; ++i) fn(i);
        return;
    }
    std::atomic<int> next_idx{0};
    std::atomic<bool> failed{false};
    std::exception_ptr perr;
    std::vector<std::thread> threads;
    threads.reserve((size_t)nt - 1u);
    auto worker = [&]() {
        try {
            for (;;) {
                const int i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) break;
                fn(i);
            }
        } catch (...) {
            if (!failed.exchange(true)) perr = std::current_exception();   // first failure wins; the exchange orders the write
        }
    };
    try {
        for (int t = 1; t < nt; ++t) threads.emplace_back(worker);
    } catch (...) {
        // Some threads may already be joinable: join them all before propagating.
        for (auto& th : threads) if (th.joinable()) th.join();
        throw;
    }
    worker();
    for (auto& th : threads) th.join();
    if (perr) std::rethrow_exception(perr);
}

class NcMmprojEncoder {
public:
    ~NcMmprojEncoder() { unload(); }

    bool is_loaded() const { return loaded_; }
    bool is_cpu_mode() const { return use_cpu_; }
    const NcMmprojConfig& config() const { return cfg_; }

    bool load(const std::string& path, int cuda_dev, std::string& err,
              bool use_cpu = false, int cpu_threads = 0, bool cpu_explicit = false) {
        unload();
        cuda_dev_ = cuda_dev;
        // An explicit CLI choice (--mmproj-cpu / --vision-mode) outranks the environment; the env is read
        // only when the command line did not say, so --vision-mode gpu with STRATA_MMPROJ_CPU=1 stays on GPU.
        const char* env_cpu = cpu_explicit ? nullptr : std::getenv("STRATA_MMPROJ_CPU");
        if ((!env_cpu || !*env_cpu) && !cpu_explicit) env_cpu = std::getenv("NC_MMPROJ_CPU");
        use_cpu_ = use_cpu || (env_cpu && *env_cpu && std::atoi(env_cpu) != 0);
        cpu_threads_ = (cpu_threads > 0) ? cpu_threads
                       : std::max(1, (int)std::thread::hardware_concurrency());
        if (!gguf_.open(path, err)) return false;
        if (!parse_mmproj_config(gguf_, cfg_, err)) { gguf_.close(); return false; }

        // Preload small F32 vectors (norms, patch_embd, img_break); stream quantized block weights on demand
        auto check_size = [&](const std::string& name, size_t got, size_t want) -> bool {
            if (got != want) {
                err = "mmproj tensor " + name + " has " + std::to_string(got) +
                      " elements, expected " + std::to_string(want);
                unload();
                return false;
            }
            return true;
        };
        const size_t H = (size_t)cfg_.hidden_size;
        const size_t ps = (size_t)cfg_.patch_size;
        const size_t sm = (size_t)cfg_.spatial_merge_size;
        if (!gguf_.read_tensor_f32("v.patch_embd.weight", patch_embd_, err)) { unload(); return false; }
        if (!check_size("v.patch_embd.weight", patch_embd_.size(), H * 3u * ps * ps)) return false;
        if (!gguf_.read_tensor_f32("v.pre_ln.weight", pre_ln_, err)) { unload(); return false; }
        if (!check_size("v.pre_ln.weight", pre_ln_.size(), H)) return false;
        if (!gguf_.read_tensor_f32("mm.input_norm.weight", mm_input_norm_, err)) { unload(); return false; }
        if (!check_size("mm.input_norm.weight", mm_input_norm_.size(), H)) return false;
        if (!gguf_.read_tensor_f32("mm.patch_merger.weight", mm_patch_merger_, err)) { unload(); return false; }
        if (!check_size("mm.patch_merger.weight", mm_patch_merger_.size(), H * H * sm * sm)) return false;
        if (gguf_.has("v.token_embd.img_break")) {
            if (!gguf_.read_tensor_f32("v.token_embd.img_break", img_break_, err)) { unload(); return false; }
            if (!check_size("v.token_embd.img_break", img_break_.size(), (size_t)cfg_.projection_dim)) return false;
        }
        ln1_.resize((size_t)cfg_.block_count);
        ln2_.resize((size_t)cfg_.block_count);
        for (int i = 0; i < cfg_.block_count; ++i) {
            std::string p = "v.blk." + std::to_string(i);
            if (!gguf_.read_tensor_f32(p + ".ln1.weight", ln1_[(size_t)i], err)) { unload(); return false; }
            if (!check_size(p + ".ln1.weight", ln1_[(size_t)i].size(), H)) return false;
            if (!gguf_.read_tensor_f32(p + ".ln2.weight", ln2_[(size_t)i], err)) { unload(); return false; }
            if (!check_size(p + ".ln2.weight", ln2_[(size_t)i].size(), H)) return false;
        }
        loaded_ = true;
        return true;
    }

    void unload() {
        loaded_ = false;
        gguf_.close();
        patch_embd_.clear();
        pre_ln_.clear();
        mm_input_norm_.clear();
        mm_patch_merger_.clear();
        img_break_.clear();
        ln1_.clear();
        ln2_.clear();
    }

    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err) const {
        int w = 0, h = 0, ch = 0;
        uint8_t* rgb = stbi_load(path.c_str(), &w, &h, &ch, 3);
        if (!rgb) {
            err = "failed to decode image file: " + path;
            return false;
        }
        bool ok = encode_rgb_guarded(rgb, w, h, out_bf16, out_tokens, err);
        stbi_image_free(rgb);
        return ok;
    }

    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err) const {
        if (url.rfind("data:image/", 0) == 0) {
            size_t comma = url.find(',');
            if (comma == std::string::npos) { err = "invalid data URI image"; return false; }
            std::vector<uint8_t> raw = decode_base64(url.data() + comma + 1, url.size() - comma - 1);
            int w = 0, h = 0, ch = 0;
            uint8_t* rgb = stbi_load_from_memory(raw.data(), (int)raw.size(), &w, &h, &ch, 3);
            if (!rgb) { err = "failed to decode base64 image"; return false; }
            bool ok = encode_rgb_guarded(rgb, w, h, out_bf16, out_tokens, err);
            stbi_image_free(rgb);
            return ok;
        }
        err = "image_url over HTTP must use a data:image/...;base64,... URI";
        return false;
    }

    bool encode_rgb(const uint8_t* rgb, int src_w, int src_h,
                    std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err) const {
        if (!loaded_) { err = "mmproj encoder not loaded"; return false; }
        if (!rgb || src_w <= 0 || src_h <= 0) { err = "invalid RGB image"; return false; }

        const int unit = cfg_.patch_size * cfg_.spatial_merge_size;
        // Image preparation as the Pixtral preprocessor config describes it (bicubic): cap the longest edge at image_size,
        // round to nearest, align UP to patch*merge, cubic convolution kernel with a=-0.75 and half-pixel centres, no clipping.
        const double ratio = std::max(1.0, (double)std::max(src_w, src_h) / (double)cfg_.image_size);
        auto align_up = [&](int n) {
            int v = std::max(1, (int)std::nearbyint((double)n / ratio));
            return (v + unit - 1) / unit * unit;
        };
        const int dst_w = align_up(src_w), dst_h = align_up(src_h);
        struct Tap { int p[4]; float w[4]; };
        auto taps = [](int n, int m) {
            std::vector<Tap> t((size_t)m);
            constexpr float A = -0.75f;
            for (int i = 0; i < m; ++i) {
                const double z = (i + 0.5) * ((double)n / m) - 0.5;
                const int b0 = (int)std::floor(z);
                const float x = (float)(z - b0), y = 1.0f - x;
                for (int j = 0; j < 4; ++j) t[(size_t)i].p[j] = std::clamp(b0 + j - 1, 0, n - 1);
                float* w = t[(size_t)i].w;
                w[0] = A * x * y * y;
                w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
                w[2] = ((A + 2) * y - (A + 3)) * y * y + 1;
                w[3] = 1 - w[0] - w[1] - w[2];
            }
            return t;
        };
        const auto TX = taps(src_w, dst_w), TY = taps(src_h, dst_h);

        std::vector<float> img((size_t)3 * dst_h * dst_w);
        for (int y = 0; y < dst_h; ++y) {
            const Tap& ty = TY[(size_t)y];
            for (int x = 0; x < dst_w; ++x) {
                const Tap& tx = TX[(size_t)x];
                for (int c = 0; c < 3; ++c) {
                    float v = 0.0f;
                    for (int j = 0; j < 4; ++j)
                        for (int i = 0; i < 4; ++i)
                            v += (float)rgb[((size_t)ty.p[j] * src_w + tx.p[i]) * 3 + c] * (tx.w[i] * ty.w[j]);
                    img[(size_t)c * dst_h * dst_w + (size_t)y * dst_w + x] =
                        (v / 255.0f - cfg_.image_mean[c]) / cfg_.image_std[c];
                }
            }
        }

        const int ps = cfg_.patch_size;
        const int nh = dst_h / ps;
        const int nw = dst_w / ps;
        const int64_t N64 = (int64_t)nh * (int64_t)nw;
        if (nh <= 0 || nw <= 0 || N64 <= 0 || N64 > 16384) {
            err = "mmproj patch count out of range";
            return false;
        }
        const int N = (int)N64;
        const int H = cfg_.hidden_size;
        const int F = cfg_.ffn_size;
        const int n_heads = cfg_.head_count;
        const int hd = H / n_heads;

        const int n_thr = std::max(1, cpu_threads_);
        auto parallel_for = [&](int count, auto&& fn) {
            nc_parallel_for(count, n_thr, fn);
        };

        // Patch embedding conv2d: [N, H] (multi-threaded CPU)
        std::vector<float> x((size_t)N * H, 0.0f);
        const int patch_elems = 3 * ps * ps;
        parallel_for(N, [&](int pidx) {
            const int py = pidx / nw;
            const int px = pidx % nw;
            float* dst = x.data() + (size_t)pidx * H;
            for (int oc = 0; oc < H; ++oc) {
                const float* w_oc = patch_embd_.data() + (size_t)oc * patch_elems;
                double acc = 0.0;
                for (int c = 0; c < 3; ++c) {
                    for (int ky = 0; ky < ps; ++ky) {
                        const float* im_row = img.data() + ((size_t)c * dst_h + py * ps + ky) * dst_w + px * ps;
                        const float* wk_row = w_oc + ((size_t)c * ps + ky) * ps;
                        for (int kx = 0; kx < ps; ++kx) acc += (double)im_row[kx] * wk_row[kx];
                    }
                }
                dst[oc] = (float)acc;
            }
        });
        rmsnorm_inplace(x.data(), pre_ln_.data(), N, H, cfg_.norm_eps);

        // Precompute 2D RoPE cos/sin [N, hd]
        std::vector<float> rope_cos((size_t)N * hd), rope_sin((size_t)N * hd);
        build_2d_rope(nh, nw, hd, cfg_.rope_freq_base, rope_cos.data(), rope_sin.data());

        // Select execution backend: explicit CPU mode (--mmproj-cpu / --vision-mode cpu / STRATA_MMPROJ_CPU=1)
        // uses 0 bytes of VRAM; GPU mode automatically falls back to CPU if temporary VRAM allocation fails.
        bool run_cpu = use_cpu_;
        bool use_bf16_tc = false;
        cublasHandle_t cublas = nullptr;
        void* d_w = nullptr;
        void* d_a = nullptr;
        void* d_b = nullptr;
        float* d_qh = nullptr;
        float* d_kh = nullptr;
        float* d_vh = nullptr;
        float* d_oh = nullptr;
        float* d_scores = nullptr;
        auto free_gpu = [&]() {
            if (d_w) { cudaFree(d_w); d_w = nullptr; }
            if (d_a) { cudaFree(d_a); d_a = nullptr; }
            if (d_b) { cudaFree(d_b); d_b = nullptr; }
            if (d_qh) { cudaFree(d_qh); d_qh = nullptr; }
            if (d_kh) { cudaFree(d_kh); d_kh = nullptr; }
            if (d_vh) { cudaFree(d_vh); d_vh = nullptr; }
            if (d_oh) { cudaFree(d_oh); d_oh = nullptr; }
            if (d_scores) { cudaFree(d_scores); d_scores = nullptr; }
            if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        };
        struct GpuGuard {
            decltype(free_gpu)& fn;
            ~GpuGuard() { fn(); }
        } gpu_guard{free_gpu};
        if (!run_cpu) {
            int cc_major = 8;
            const uint64_t max_dim = (uint64_t)std::max(H, std::max(F, cfg_.projection_dim));
            const uint64_t max_w_elems64 = (uint64_t)std::max(H, F) * max_dim;
            const uint64_t max_act_elems64 = (uint64_t)N * (uint64_t)std::max(H, F);
            const uint64_t scores_bytes64 = (uint64_t)N * (uint64_t)N * sizeof(float);
            bool gpu_ready = (cudaSetDevice(cuda_dev_) == cudaSuccess &&
                              cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, cuda_dev_) == cudaSuccess);
            use_bf16_tc = (cc_major >= 8);
            const size_t elem_sz = use_bf16_tc ? 2u : 4u;
            const bool sizes_ok = (max_w_elems64 <= (SIZE_MAX / elem_sz)) &&
                                  (max_act_elems64 <= (SIZE_MAX / elem_sz)) &&
                                  (scores_bytes64 <= (4ULL << 30));
            const size_t max_w_elems = (size_t)max_w_elems64;
            const size_t max_act_elems = (size_t)max_act_elems64;
            if (!gpu_ready || !sizes_ok ||
                cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS ||
                cudaMalloc(&d_w, max_w_elems * elem_sz) != cudaSuccess ||
                cudaMalloc(&d_a, max_act_elems * elem_sz) != cudaSuccess ||
                cudaMalloc(&d_b, max_act_elems * elem_sz) != cudaSuccess ||
                cudaMalloc(&d_qh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_kh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_vh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_oh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_scores, (size_t)scores_bytes64) != cudaSuccess) {
                free_gpu();
                (void)cudaGetLastError();
                std::fprintf(stderr, "[mmproj] GPU temporary alloc failed, falling back to CPU vision encoder (%d threads)\n", n_thr);
                run_cpu = true;
            }
        }

        auto cpu_linear = [&](const std::string& tname, const std::vector<float>& in, int rows, int in_d, int out_d,
                              std::vector<float>& out) -> bool {
            std::vector<float> wf;
            if (!gguf_.read_tensor_f32(tname, wf, err)) return false;
            if (wf.size() != (size_t)out_d * (size_t)in_d) {
                err = "mmproj linear dim mismatch for " + tname;
                return false;
            }
            out.resize((size_t)rows * out_d);
            parallel_for(rows, [&](int r) {
                const float* xr = in.data() + (size_t)r * in_d;
                float* yr = out.data() + (size_t)r * out_d;
                int o = 0;
                for (; o + 4 <= out_d; o += 4) {
                    const float* w0 = wf.data() + (size_t)(o + 0) * in_d;
                    const float* w1 = wf.data() + (size_t)(o + 1) * in_d;
                    const float* w2 = wf.data() + (size_t)(o + 2) * in_d;
                    const float* w3 = wf.data() + (size_t)(o + 3) * in_d;
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    for (int k_i = 0; k_i < in_d; ++k_i) {
                        const float xv = xr[k_i];
                        a0 += xv * w0[k_i];
                        a1 += xv * w1[k_i];
                        a2 += xv * w2[k_i];
                        a3 += xv * w3[k_i];
                    }
                    yr[o + 0] = a0; yr[o + 1] = a1; yr[o + 2] = a2; yr[o + 3] = a3;
                }
                for (; o < out_d; ++o) {
                    const float* w0 = wf.data() + (size_t)o * in_d;
                    float a0 = 0.0f;
                    for (int k_i = 0; k_i < in_d; ++k_i) a0 += xr[k_i] * w0[k_i];
                    yr[o] = a0;
                }
            });
            return true;
        };

        auto run_linear = [&](const std::string& tname, const std::vector<float>& in, int rows, int in_d, int out_d,
                              std::vector<float>& out) -> bool {
            if (run_cpu) return cpu_linear(tname, in, rows, in_d, out_d, out);
            std::vector<float> wf;
            if (!gguf_.read_tensor_f32(tname, wf, err)) return false;
            if (wf.size() != (size_t)out_d * (size_t)in_d) {
                err = "mmproj linear dim mismatch for " + tname;
                return false;
            }
            float alpha = 1.0f, beta = 0.0f;
            if (use_bf16_tc) {
                std::vector<uint16_t> wb(wf.size()), ab((size_t)rows * in_d), bb((size_t)rows * out_d);
                for (size_t i = 0; i < wf.size(); ++i) wb[i] = nc_dq::f32_to_bf16_rn(wf[i]);
                for (size_t i = 0; i < ab.size(); ++i) ab[i] = nc_dq::f32_to_bf16_rn(in[i]);
                if (cudaMemcpy(d_w, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy(d_a, ab.data(), ab.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
                    (void)cudaGetLastError();
                    err = "mmproj cudaMemcpy(H2D, BF16) failed";
                    return false;
                }
                cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                 out_d, rows, in_d, &alpha,
                                                 d_w, CUDA_R_16BF, in_d,
                                                 d_a, CUDA_R_16BF, in_d, &beta,
                                                 d_b, CUDA_R_16BF, out_d,
                                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st != CUBLAS_STATUS_SUCCESS) { (void)cudaGetLastError(); err = "mmproj cublasGemmEx failed"; return false; }
                if (cudaMemcpy(bb.data(), d_b, bb.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    (void)cudaGetLastError();
                    err = "mmproj cudaMemcpy(D2H, BF16) failed";
                    return false;
                }
                out.resize(bb.size());
                for (size_t i = 0; i < bb.size(); ++i) {
                    uint32_t u = (uint32_t)bb[i] << 16;
                    std::memcpy(&out[i], &u, 4);
                }
            } else {
                if (cudaMemcpy(d_w, wf.data(), wf.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy(d_a, in.data(), (size_t)rows * in_d * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                    (void)cudaGetLastError();
                    err = "mmproj cudaMemcpy(H2D, F32) failed";
                    return false;
                }
                cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                 out_d, rows, in_d, &alpha,
                                                 d_w, CUDA_R_32F, in_d,
                                                 d_a, CUDA_R_32F, in_d, &beta,
                                                 d_b, CUDA_R_32F, out_d,
                                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS) { (void)cudaGetLastError(); err = "mmproj cublasGemmEx(F32) failed"; return false; }
                out.resize((size_t)rows * out_d);
                if (cudaMemcpy(out.data(), d_b, out.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    (void)cudaGetLastError();
                    err = "mmproj cudaMemcpy(D2H, F32) failed";
                    return false;
                }
            }
            return true;
        };

        std::vector<float> hnorm((size_t)N * H), q, k, v, attn_out((size_t)N * H), proj, gate, up, ff_in((size_t)N * F), ff_out;
        bool ok = true;
        for (int bi = 0; bi < cfg_.block_count && ok; ++bi) {
            const std::string bp = "v.blk." + std::to_string(bi);
            std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
            rmsnorm_inplace(hnorm.data(), ln1_[(size_t)bi].data(), N, H, cfg_.norm_eps);

            ok = run_linear(bp + ".attn_q.weight", hnorm, N, H, H, q) &&
                 run_linear(bp + ".attn_k.weight", hnorm, N, H, H, k) &&
                 run_linear(bp + ".attn_v.weight", hnorm, N, H, H, v);
            if (!ok) break;

            apply_2d_rope(q.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());
            apply_2d_rope(k.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());

            // Bidirectional multi-head attention (multi-threaded CPU or GPU cuBLAS + softmax)
            const float inv_sqrt_d = 1.0f / std::sqrt((float)hd);
            if (run_cpu) {
                parallel_for(n_heads, [&](int h) {
                    std::vector<float> scores((size_t)N);
                    for (int i = 0; i < N; ++i) {
                        const float* qi = &q[((size_t)i * n_heads + h) * hd];
                        float mx = -1e30f;
                        for (int j = 0; j < N; ++j) {
                            const float* kj = &k[((size_t)j * n_heads + h) * hd];
                            float dot = 0.0f;
                            for (int d = 0; d < hd; ++d) dot += qi[d] * kj[d];
                            const float sc = dot * inv_sqrt_d;
                            scores[(size_t)j] = sc;
                            if (sc > mx) mx = sc;
                        }
                        float se = 0.0f;
                        for (int j = 0; j < N; ++j) {
                            const float e = std::exp(scores[(size_t)j] - mx);
                            scores[(size_t)j] = e;
                            se += e;
                        }
                        const float isum = 1.0f / std::max(se, 1e-12f);
                        float* oi = &attn_out[((size_t)i * n_heads + h) * hd];
                        std::memset(oi, 0, (size_t)hd * sizeof(float));
                        for (int j = 0; j < N; ++j) {
                            const float wj = scores[(size_t)j] * isum;
                            const float* vj = &v[((size_t)j * n_heads + h) * hd];
                            for (int d = 0; d < hd; ++d) oi[d] += wj * vj[d];
                        }
                    }
                });
            } else {
                std::vector<float> qh((size_t)N * H), kh((size_t)N * H), vh((size_t)N * H), oh((size_t)N * H);
                for (int h = 0; h < n_heads; ++h) {
                    for (int i = 0; i < N; ++i) {
                        std::memcpy(&qh[((size_t)h * N + i) * hd], &q[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                        std::memcpy(&kh[((size_t)h * N + i) * hd], &k[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                        std::memcpy(&vh[((size_t)h * N + i) * hd], &v[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                    }
                }
                if (cudaMemcpy(d_qh, qh.data(), qh.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy(d_kh, kh.data(), kh.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy(d_vh, vh.data(), vh.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                    (void)cudaGetLastError();
                    err = "mmproj attention cudaMemcpy(H2D) failed";
                    return false;
                }
                float alpha = 1.0f, beta = 0.0f;
                for (int h = 0; h < n_heads; ++h) {
                    const size_t hoff = (size_t)h * N * hd;
                    if (cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                     N, N, hd, &alpha,
                                     d_kh + hoff, CUDA_R_32F, hd,
                                     d_qh + hoff, CUDA_R_32F, hd, &beta,
                                     d_scores, CUDA_R_32F, N,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                        (void)cudaGetLastError();
                        err = "mmproj attention QK cublasGemmEx failed";
                        return false;
                    }
#ifdef __CUDACC__
                    k_mmproj_softmax_rows<<<N, 256>>>(d_scores, N, inv_sqrt_d);
                    if (cudaGetLastError() != cudaSuccess) {
                        err = "mmproj k_mmproj_softmax_rows failed";
                        return false;
                    }
#else
                    std::vector<float> h_sc((size_t)N * N);
                    if (cudaMemcpy(h_sc.data(), d_scores, h_sc.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        (void)cudaGetLastError();
                        err = "mmproj attention scores D2H failed";
                        return false;
                    }
                    for (int r = 0; r < N; ++r) {
                        float* rowp = h_sc.data() + (size_t)r * N;
                        float mx = -1e30f;
                        for (int j = 0; j < N; ++j) { rowp[j] *= inv_sqrt_d; if (rowp[j] > mx) mx = rowp[j]; }
                        float se = 0.0f;
                        for (int j = 0; j < N; ++j) { rowp[j] = std::exp(rowp[j] - mx); se += rowp[j]; }
                        const float isum = 1.0f / std::max(se, 1e-12f);
                        for (int j = 0; j < N; ++j) rowp[j] *= isum;
                    }
                    if (cudaMemcpy(d_scores, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                        (void)cudaGetLastError();
                        err = "mmproj attention scores H2D failed";
                        return false;
                    }
#endif
                    if (cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                     hd, N, N, &alpha,
                                     d_vh + hoff, CUDA_R_32F, hd,
                                     d_scores, CUDA_R_32F, N, &beta,
                                     d_oh + hoff, CUDA_R_32F, hd,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                        (void)cudaGetLastError();
                        err = "mmproj attention PV cublasGemmEx failed";
                        return false;
                    }
                }
                if (cudaMemcpy(oh.data(), d_oh, oh.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                    (void)cudaGetLastError();
                    err = "mmproj attention cudaMemcpy(D2H) failed";
                    return false;
                }
                for (int h = 0; h < n_heads; ++h) {
                    for (int i = 0; i < N; ++i) {
                        std::memcpy(&attn_out[((size_t)i * n_heads + h) * hd], &oh[((size_t)h * N + i) * hd], (size_t)hd * sizeof(float));
                    }
                }
            }

            if (!run_linear(bp + ".attn_out.weight", attn_out, N, H, H, proj)) { ok = false; break; }
            for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

            std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
            rmsnorm_inplace(hnorm.data(), ln2_[(size_t)bi].data(), N, H, cfg_.norm_eps);

            ok = run_linear(bp + ".ffn_gate.weight", hnorm, N, H, F, gate) &&
                 run_linear(bp + ".ffn_up.weight", hnorm, N, H, F, up);
            if (!ok) break;
            for (size_t i = 0; i < ff_in.size(); ++i) {
                float g = gate[i];
                ff_in[i] = (g / (1.0f + std::exp(-g))) * up[i];
            }
            if (!run_linear(bp + ".ffn_down.weight", ff_in, N, F, H, ff_out)) { ok = false; break; }
            for (size_t i = 0; i < x.size(); ++i) x[i] += ff_out[i];
        }

        if (ok) {
            rmsnorm_inplace(x.data(), mm_input_norm_.data(), N, H, cfg_.norm_eps);
            const int sm = cfg_.spatial_merge_size;
            const int mh = nh / sm;
            const int mw = nw / sm;
            const int M = mh * mw;
            const int merge_in_dim = sm * sm * H;
            std::vector<float> merged((size_t)M * H, 0.0f);
            parallel_for(M, [&](int midx) {
                const int my = midx / mw;
                const int mx = midx % mw;
                float* dst = merged.data() + (size_t)midx * H;
                std::vector<float> cat((size_t)merge_in_dim);
                for (int c = 0; c < H; ++c) {
                    for (int dy = 0; dy < sm; ++dy) {
                        for (int dx = 0; dx < sm; ++dx) {
                            const float* src = x.data() + (size_t)((my * sm + dy) * nw + (mx * sm + dx)) * H;
                            cat[(size_t)(c * sm * sm + dy * sm + dx)] = src[c];
                        }
                    }
                }
                for (int o = 0; o < H; ++o) {
                    const float* wrow = mm_patch_merger_.data() + (size_t)o * merge_in_dim;
                    double acc = 0.0;
                    for (int k_i = 0; k_i < merge_in_dim; ++k_i) acc += (double)cat[(size_t)k_i] * wrow[k_i];
                    dst[o] = (float)acc;
                }
            });

            std::vector<float> p1, p2;
            ok = run_linear("mm.1.weight", merged, M, H, cfg_.projection_dim, p1);
            if (ok) {
                for (float& v_i : p1) {
                    v_i = 0.5f * v_i * (1.0f + std::erff(v_i * 0.7071067811865475f));
                }
                ok = run_linear("mm.2.weight", p1, M, cfg_.projection_dim, cfg_.projection_dim, p2);
            }
            if (ok) {
                const bool has_brk = !img_break_.empty() && (int)img_break_.size() == cfg_.projection_dim;
                out_tokens = has_brk ? (mh * mw + std::max(0, mh - 1)) : M;
                out_bf16.resize((size_t)out_tokens * cfg_.projection_dim);
                size_t wpos = 0;
                for (int my = 0; my < mh; ++my) {
                    for (int mx = 0; mx < mw; ++mx) {
                        const float* src = p2.data() + (size_t)(my * mw + mx) * cfg_.projection_dim;
                        for (int d = 0; d < cfg_.projection_dim; ++d) {
                            out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(src[d]);
                        }
                    }
                    if (has_brk && my + 1 < mh) {
                        for (int d = 0; d < cfg_.projection_dim; ++d) {
                            out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(img_break_[(size_t)d]);
                        }
                    }
                }
                double sum2 = 0.0; int nans = 0;
                for (float v_i : p2) {
                    if (!std::isfinite(v_i)) nans++;
                    else sum2 += (double)v_i * v_i;
                }
                std::fprintf(stderr, "[mmproj/%s] %dx%d -> %dx%d patches -> %d vision tokens (rms=%.4f, nans=%d)\n",
                             run_cpu ? "cpu" : "gpu",
                             dst_w, dst_h, nw, nh, out_tokens, std::sqrt(sum2 / std::max<size_t>(1, p2.size())), nans);
            }
        }

        free_gpu();
        return ok;
    }

    // encode_rgb may throw from its parallel_for workers (bad_alloc, system_error).  Catch it here so the
    // callers (encode_image_file / encode_image_url, and the engine's request loop) get a graceful false +
    // err instead of an uncaught exception tearing the process down.
    bool encode_rgb_guarded(const uint8_t* rgb, int src_w, int src_h,
                            std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err) const {
        try {
            return encode_rgb(rgb, src_w, src_h, out_bf16, out_tokens, err);
        } catch (const std::exception& e) {
            err = std::string("mmproj encode failed: ") + e.what();
            return false;
        } catch (...) {
            err = "mmproj encode failed: unknown exception";
            return false;
        }
    }

private:
    static void rmsnorm_inplace(float* x, const float* w, int rows, int dim, float eps) {
        for (int r = 0; r < rows; ++r) {
            float* row = x + (size_t)r * dim;
            double ss = 0.0;
            for (int c = 0; c < dim; ++c) ss += (double)row[c] * row[c];
            float inv = 1.0f / std::sqrt((float)(ss / dim) + eps);
            for (int c = 0; c < dim; ++c) row[c] = row[c] * inv * w[c];
        }
    }

    static void build_2d_rope(int nh, int nw, int hd, float base, float* out_cos, float* out_sin) {
        // Pixtral 2D RoPE as in the model card: row and column positions rotate alternate frequency slots (interleaved).
        // Normal (non-NeoX) adjacent pairs (2*i, 2*i+1) in each half:
        //   first half  [0, hd/2):    pos_h (py), inv_freq_even = base^(-4*i / hd)
        //   second half [hd/2, hd):   pos_w (px), inv_freq_odd  = base^(-(4*i + 2) / hd)
        const int half = hd / 2;
        const int qtr = half / 2;
        std::vector<float> inv_h((size_t)qtr), inv_w((size_t)qtr);
        for (int i = 0; i < qtr; ++i) {
            inv_h[(size_t)i] = 1.0f / std::pow(base, (4.0f * i) / (float)hd);
            inv_w[(size_t)i] = 1.0f / std::pow(base, (4.0f * i + 2.0f) / (float)hd);
        }
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                float* c = out_cos + (size_t)(py * nw + px) * hd;
                float* s = out_sin + (size_t)(py * nw + px) * hd;
                for (int i = 0; i < qtr; ++i) {
                    const float th = py * inv_h[(size_t)i];
                    const float tw = px * inv_w[(size_t)i];
                    const float ch = std::cos(th), sh = std::sin(th);
                    const float cw = std::cos(tw), sw = std::sin(tw);
                    c[2 * i]            = ch; c[2 * i + 1]        = ch;
                    s[2 * i]            = sh; s[2 * i + 1]        = sh;
                    c[half + 2 * i]     = cw; c[half + 2 * i + 1] = cw;
                    s[half + 2 * i]     = sw; s[half + 2 * i + 1] = sw;
                }
            }
        }
    }

    static void apply_2d_rope(float* t, int N, int n_heads, int hd, const float* rcos, const float* rsin) {
        const int half = hd / 2;
        for (int tok = 0; tok < N; ++tok) {
            const float* c = rcos + (size_t)tok * hd;
            const float* s = rsin + (size_t)tok * hd;
            for (int h = 0; h < n_heads; ++h) {
                float* v = t + ((size_t)tok * n_heads + h) * hd;
                for (int i = 0; i < half; ++i) {
                    const float x0 = v[2 * i];
                    const float x1 = v[2 * i + 1];
                    v[2 * i]     = x0 * c[2 * i] - x1 * s[2 * i];
                    v[2 * i + 1] = x0 * s[2 * i] + x1 * c[2 * i];
                }
            }
        }
    }

    static std::vector<uint8_t> decode_base64(const char* s, size_t len) {
        static const std::array<int8_t, 256> T = [] {
            std::array<int8_t, 256> t{};
            t.fill(-1);
            const char* alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            for (int i = 0; i < 64; ++i) t[(uint8_t)alphabet[i]] = (int8_t)i;
            return t;
        }();
        std::vector<uint8_t> out;
        out.reserve((len * 3) / 4);
        uint32_t val = 0;
        int valb = -8;
        for (size_t i = 0; i < len; ++i) {
            int8_t d = T[(uint8_t)s[i]];
            if (d == -1) continue;
            val = (val << 6) + (uint32_t)d;
            valb += 6;
            if (valb >= 0) {
                out.push_back((uint8_t)((val >> valb) & 0xFF));
                valb -= 8;
            }
        }
        return out;
    }

    bool loaded_ = false;
    bool use_cpu_ = false;
    int cpu_threads_ = 0;
    int cuda_dev_ = 0;
    NcMmprojConfig cfg_;
    NcGgufDir gguf_;
    std::vector<float> patch_embd_, pre_ln_, mm_input_norm_, mm_patch_merger_, img_break_;
    std::vector<std::vector<float>> ln1_, ln2_;
};

} // namespace strata::nemochonk
