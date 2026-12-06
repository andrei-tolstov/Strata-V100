// src/kernels/cuda/loop_adapter.cu - Looped Qwen3.8-Flash-Next (qwen4_exp) safetensors loader & CUDA kernels.
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int kChunkTok = 256;
constexpr int kMaxRank = 128;
constexpr int kMaxDevices = 16;
constexpr int kCublasMinTok = 8;
constexpr int kMaxJsonDepth = 64;
constexpr size_t kCublasWsBytes = 4ull << 20;
constexpr float kRmsEps = 1e-6f;

struct HostTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

void fnv1a_update(uint64_t& h, const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
}

bool hex_val(char c, uint32_t& v) {
    if (c >= '0' && c <= '9') { v = (uint32_t) (c - '0'); return true; }
    if (c >= 'a' && c <= 'f') { v = (uint32_t) (c - 'a' + 10); return true; }
    if (c >= 'A' && c <= 'F') { v = (uint32_t) (c - 'A' + 10); return true; }
    return false;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back((char) cp);
    } else if (cp <= 0x7FFu) {
        out.push_back((char) (0xC0u | (cp >> 6)));
        out.push_back((char) (0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back((char) (0xE0u | (cp >> 12)));
        out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char) (0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back((char) (0xF0u | (cp >> 18)));
        out.push_back((char) (0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char) (0x80u | (cp & 0x3Fu)));
    }
}

// Minimal, zero-dependency JSON parser for safetensors header & sidecar ckpt_*.json.
struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
};

struct JsonParser {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool parse_hex4(uint32_t& out) {
        if (end - p < 4) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            uint32_t d = 0;
            if (!hex_val(p[i], d)) return false;
            v = (v << 4) | d;
        }
        p += 4;
        out = v;
        return true;
    }

    bool parse_str(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) return false;
                const char esc = *p++;
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu && end - p >= 2 && p[0] == '\\' && p[1] == 'u') {
                            p += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo) || lo < 0xDC00u || lo > 0xDFFFu) return false;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') return false;
        ++p;
        return true;
    }

    bool parse_val(JsonVal& out, int depth = 0) {
        if (depth > kMaxJsonDepth) return false;
        skip_ws();
        if (p >= end) return false;
        if (*p == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str);
        }
        if (*p == '{') {
            out.type = JsonVal::kObj;
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            for (;;) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JsonVal v;
                if (!parse_val(v, depth + 1)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
        }
        if (*p == '[') {
            out.type = JsonVal::kArr;
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            for (;;) {
                JsonVal v;
                if (!parse_val(v, depth + 1)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            out.type = JsonVal::kBool; out.b = true; p += 4; return true;
        }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            out.type = JsonVal::kBool; out.b = false; p += 5; return true;
        }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            out.type = JsonVal::kNull; p += 4; return true;
        }
        char* ep = nullptr;
        out.type = JsonVal::kNum;
        out.num = std::strtod(p, &ep);
        if (ep == p || !std::isfinite(out.num)) return false;
        p = ep;
        return true;
    }
};

bool parse_json(const std::string& text, JsonVal& root) {
    JsonParser jp{text.data(), text.data() + text.size()};
    if (!jp.parse_val(root, 0)) return false;
    jp.skip_ws();
    return jp.p == jp.end;
}

bool json_to_u64(const JsonVal& v, uint64_t& out) {
    if (v.type != JsonVal::kNum || !std::isfinite(v.num) || v.num < 0.0 ||
        v.num > 9007199254740992.0 || std::floor(v.num) != v.num) {
        return false;
    }
    out = static_cast<uint64_t>(v.num);
    return true;
}

bool load_safetensors_cpu(const std::string& path, std::map<std::string, HostTensor>& out, uint64_t& file_hash,
                          std::string& err) {
    out.clear();
    file_hash = 0;
    try {
        std::ifstream f(path, std::ios::binary);
        if (!f) { err = "loop_adapter: cannot open " + path; return false; }
        f.seekg(0, std::ios::end);
        const std::streamoff fsz_off = f.tellg();
        if (!f || fsz_off < 8) {
            err = "loop_adapter: invalid or truncated safetensors file " + path;
            return false;
        }
        const uint64_t file_size = static_cast<uint64_t>(fsz_off);
        f.seekg(0, std::ios::beg);

        uint64_t hdr_len = 0;
        f.read(reinterpret_cast<char*>(&hdr_len), 8);
        if (!f || hdr_len == 0 || hdr_len > (128ull << 20) || hdr_len > file_size - 8) {
            err = "loop_adapter: invalid safetensors header length in " + path;
            return false;
        }
        std::string hdr((size_t) hdr_len, '\0');
        f.read(hdr.data(), (std::streamsize) hdr_len);
        if (!f) { err = "loop_adapter: truncated safetensors header in " + path; return false; }
        JsonVal root;
        if (!parse_json(hdr, root) || root.type != JsonVal::kObj) {
            err = "loop_adapter: failed to parse safetensors JSON header in " + path;
            return false;
        }

        uint64_t hash = 14695981039346656037ull;
        fnv1a_update(hash, &hdr_len, sizeof(hdr_len));
        fnv1a_update(hash, hdr.data(), hdr.size());

        const uint64_t data_base = 8ull + hdr_len;
        const uint64_t data_avail = file_size - data_base;
        std::vector<uint8_t> raw;
        for (const auto& [name, val] : root.obj) {
            if (name == "__metadata__") continue;
            if (val.type != JsonVal::kObj) {
                err = "loop_adapter: malformed tensor entry '" + name + "'";
                return false;
            }
            auto it_dt = val.obj.find("dtype");
            auto it_sh = val.obj.find("shape");
            auto it_of = val.obj.find("data_offsets");
            if (it_dt == val.obj.end() || it_sh == val.obj.end() || it_of == val.obj.end() ||
                it_dt->second.type != JsonVal::kStr || it_sh->second.type != JsonVal::kArr ||
                it_of->second.type != JsonVal::kArr || it_of->second.arr.size() != 2) {
                err = "loop_adapter: malformed tensor entry '" + name + "'";
                return false;
            }
            const std::string& dtype = it_dt->second.str;
            uint64_t elem_bytes = 0;
            if (dtype == "F32") elem_bytes = 4;
            else if (dtype == "BF16" || dtype == "F16") elem_bytes = 2;
            else {
                err = "loop_adapter: unsupported dtype '" + dtype + "' for " + name;
                return false;
            }

            uint64_t off0 = 0, off1 = 0;
            if (!json_to_u64(it_of->second.arr[0], off0) || !json_to_u64(it_of->second.arr[1], off1) ||
                off1 < off0 || off1 > data_avail) {
                err = "loop_adapter: invalid offsets for " + name;
                return false;
            }
            const uint64_t nbytes = off1 - off0;

            HostTensor ht;
            uint64_t nelem = 1;
            for (const auto& d : it_sh->second.arr) {
                uint64_t dim_u64 = 0;
                if (!json_to_u64(d, dim_u64) || dim_u64 > static_cast<uint64_t>(INT64_MAX)) {
                    err = "loop_adapter: invalid dimension for " + name;
                    return false;
                }
                if (dim_u64 != 0 && nelem > UINT64_MAX / dim_u64) {
                    err = "loop_adapter: shape overflow for " + name;
                    return false;
                }
                nelem *= dim_u64;
                ht.shape.push_back(static_cast<int64_t>(dim_u64));
            }
            if (nelem > UINT64_MAX / elem_bytes || nbytes != nelem * elem_bytes ||
                nbytes > static_cast<uint64_t>(SIZE_MAX) || nelem > static_cast<uint64_t>(SIZE_MAX)) {
                err = "loop_adapter: " + dtype + " byte size mismatch for " + name;
                return false;
            }

            raw.resize((size_t) nbytes);
            if (nbytes > 0) {
                f.seekg((std::streamoff) (data_base + off0), std::ios::beg);
                f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) nbytes);
                if (!f) { err = "loop_adapter: truncated tensor data for " + name; return false; }
                fnv1a_update(hash, raw.data(), (size_t) nbytes);
            }

            ht.data.resize((size_t) nelem);
            if (dtype == "F32") {
                if (nbytes > 0) std::memcpy(ht.data.data(), raw.data(), (size_t) nbytes);
            } else if (dtype == "BF16") {
                const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
                for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = f32_from_bf16(src[i]);
            } else {
                const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
                for (uint64_t i = 0; i < nelem; ++i) {
                    ht.data[i] = __half2float(*reinterpret_cast<const __half*>(&src[i]));
                }
            }
            out.emplace(name, std::move(ht));
        }
        file_hash = (hash == 0) ? 1ull : hash;
        return true;
    } catch (const std::exception& e) {
        out.clear();
        file_hash = 0;
        err = std::string("loop_adapter: exception loading ") + path + ": " + e.what();
        return false;
    }
}

int clamp_slot(int idx, int n_slots, int max_slot) {
    int cap = n_slots - 1;
    if (max_slot >= 0) cap = std::min(cap, max_slot);
    return std::max(0, std::min(idx, cap));
}

struct WorkspaceEntryDev {
    float* norm_s_w = nullptr;   // [hc_dim]
    float* norm_a_w = nullptr;   // [hc_dim]
    float* entry_a = nullptr;    // [entry_rank, 2 * hc_dim]
    float* entry_b = nullptr;    // [hc_dim, entry_rank]
    std::vector<float*> gs_eff;  // per extra pass [hc_dim] (already tanh-folded)
    std::vector<float*> gm_eff;  // per extra pass [hc_dim]
};

struct CrossPassMixerStepDev {
    int rank = 0;
    float* norm_w = nullptr;     // [hc_dim]
    float* mix_a = nullptr;      // [rank, hc_dim]
    float* mix_b = nullptr;      // [hc_dim, rank]
    std::vector<float*> g_eff;   // per extra pass [hc_dim]
    std::vector<float*> dk_eff;  // per extra pass [hc_dim]
};

struct LoopAdapterStore {
    bool ready = false;
    int device = -1;
    cublasHandle_t blas = nullptr;
    cublasHandle_t sh_blas = nullptr;  // dedicated for shared-expert side stream
    std::vector<void*> dev_allocs;
    WorkspaceEntryDev we;
    std::vector<CrossPassMixerStepDev> mixers;  // [core_len]

    // Core LoRAs: [extra_passes][core_len][kCount]
    std::vector<LoopLoraPair> core_loras;
    // Coda LoRAs: [coda_lora_layers][kCount]
    std::vector<LoopLoraPair> coda_loras;

    // Fixed scratch buffers (zero token-path allocs, CUDA-Graph safe)
    float* d_lora_tmp = nullptr;     // [kChunkTok, kMaxRank]
    float* d_sh_lora_tmp = nullptr;  // [kChunkTok, kMaxRank] (dedicated for shared-expert stream!)
    float* d_f16_tmp = nullptr;      // [kChunkTok, max_f16_in_dim] (cuBLAS FP16->FP32 staging for prefill)
    float* d_sh_f16_tmp = nullptr;   // [kChunkTok, max_f16_in_dim] (dedicated for shared-expert stream!)
    int max_f16_in_dim = 0;
    float* d_ws_ns = nullptr;        // [kChunkTok, hc_dim]
    float* d_ws_na = nullptr;        // [kChunkTok, hc_dim]
    float* d_ws_rms = nullptr;       // [kChunkTok, hc]
    void* d_blas_ws = nullptr;       // [kCublasWsBytes]
    void* d_sh_blas_ws = nullptr;    // [kCublasWsBytes]

    void* alloc_dev(size_t bytes, std::string& err) {
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMalloc failed (") + std::to_string(bytes >> 20) + " MiB): " +
                  cudaGetErrorString(e);
            return nullptr;
        }
        dev_allocs.push_back(p);
        return p;
    }

    float* upload_f32(const std::vector<float>& v, std::string& err) {
        float* p = static_cast<float*>(alloc_dev(v.size() * sizeof(float), err));
        if (!p) return nullptr;
        const cudaError_t e = cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMemcpy failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        return p;
    }

    void reset() {
        if (device >= 0) {
            int prev = -1;
            cudaGetDevice(&prev);
            cudaSetDevice(device);
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            if (sh_blas != nullptr) { cublasDestroy(sh_blas); sh_blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
            if (prev >= 0 && prev != device) cudaSetDevice(prev);
        } else {
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            if (sh_blas != nullptr) { cublasDestroy(sh_blas); sh_blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
        }
        dev_allocs.clear();
        we = WorkspaceEntryDev{};
        mixers.clear();
        core_loras.clear();
        coda_loras.clear();
        d_lora_tmp = nullptr;
        d_sh_lora_tmp = nullptr;
        d_f16_tmp = nullptr;
        d_sh_f16_tmp = nullptr;
        max_f16_in_dim = 0;
        d_ws_ns = nullptr;
        d_ws_na = nullptr;
        d_ws_rms = nullptr;
        d_blas_ws = nullptr;
        d_sh_blas_ws = nullptr;
        ready = false;
        device = -1;
    }
};

std::mutex g_load_mu;
LoopAdapter g_pub;
LoopModelDims g_dims;
bool g_per_pass_cond = true;
LoopAdapterStore g_stores[kMaxDevices];

bool current_dev_checked(int& dev, std::string& err) {
    int d = -1;
    const cudaError_t e = cudaGetDevice(&d);
    if (e != cudaSuccess) {
        err = std::string("loop_adapter: cudaGetDevice failed: ") + cudaGetErrorString(e);
        return false;
    }
    if (d < 0 || d >= kMaxDevices) {
        err = "loop_adapter: CUDA device index " + std::to_string(d) + " out of range [0, " +
              std::to_string(kMaxDevices) + ")";
        return false;
    }
    dev = d;
    return true;
}

int current_dev() {
    int dev = -1;
    std::string err;
    if (!current_dev_checked(dev, err)) throw std::runtime_error(err);
    return dev;
}

LoopAdapterStore& current_store() { return g_stores[current_dev()]; }

LoopAdapterStore& require_ready_store() {
    LoopAdapterStore& st = current_store();
    if (!st.ready) {
        throw std::runtime_error("loop_adapter: device store is not ready on current CUDA device (missing replicate)");
    }
    return st;
}

void check_cublas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("loop_adapter: ") + what + " failed (cublasStatus=" +
                                 std::to_string((int) st) + ")");
    }
}

void check_cuda_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("loop_adapter: ") + what + " kernel launch failed: " +
                                 cudaGetErrorString(e));
    }
}

// ================================ CUDA KERNELS ================================

__device__ __forceinline__ float warp_sum_f(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

// Grouped RMSNorm: x [n_tok, hc * n_embd] -> out [n_tok, hc * n_embd]
// Optional rms_out [n_tok, hc] stores sqrt(mean(x^2) + eps) per (tok, stream).
// Launch: grid(hc, n_tok), block(256)
__global__ void grouped_rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                       float* __restrict__ out, float* __restrict__ rms_out, int n_embd, int hc,
                                       float eps) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* xr = x + base;
    const float* wr = w + (size_t) c * (size_t) n_embd;
    float* yr = out + base;

    float sum = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) {
            const float ms = tot / (float) n_embd + eps;
            smem[0] = rsqrtf(ms);
            if (rms_out != nullptr) rms_out[(size_t) t * (size_t) hc + (size_t) c] = sqrtf(ms);
        }
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        yr[i] = xr[i] * inv * wr[i];
    }
}

// Project A: tmp[t, r] = sum_k x[t, k] * A[r, k]
// Launch: grid(rank, n_tok), block(256)
__global__ void lora_proj_a_f32_kernel(const float* __restrict__ x, int x_ld, const float* __restrict__ a,
                                       float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += blockDim.x) sum += xr[k] * ar[k];
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

__global__ void lora_proj_a_f16_kernel(const uint16_t* __restrict__ x_f16, int x_ld, const float* __restrict__ a,
                                       float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const uint16_t* xr = x_f16 + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += blockDim.x) {
        const float xv = __half2float(*reinterpret_cast<const __half*>(&xr[k]));
        sum += xv * ar[k];
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Project A over concatenated [ns, na] of width 2 * hc_dim
// Launch: grid(rank, n_tok), block(256)
__global__ void workspace_proj_a_kernel(const float* __restrict__ ns, const float* __restrict__ na,
                                        const float* __restrict__ entry_a, float* __restrict__ tmp, int hc_dim,
                                        int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* nsr = ns + (size_t) t * (size_t) hc_dim;
    const float* nar = na + (size_t) t * (size_t) hc_dim;
    const float* ar = entry_a + (size_t) r * (size_t) (2 * hc_dim);
    float sum = 0.0f;
    for (int k = tid; k < hc_dim; k += blockDim.x) {
        sum += nsr[k] * ar[k] + nar[k] * ar[hc_dim + k];
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Project B and accumulate into y: y[t, o] += sum_r tmp[t, r] * b_eff[o, r]
// Launch: grid((out_dim + 255) / 256, n_tok), block(256)
__global__ void lora_proj_b_add_kernel(const float* __restrict__ tmp, const float* __restrict__ b_eff,
                                       float* __restrict__ y, int y_ld, int out_dim, int rank) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = b_eff + (size_t) o * (size_t) rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += tr[r] * br[r];
    y[(size_t) t * (size_t) y_ld + (size_t) o] += acc;
}

// WorkspaceEntry combine:
//   s_hat[t, j] = ns[t, j] * rms_a[t, j / n_embd]
//   delta[t, j] = sum_r tmp[t, r] * entry_b[j, r]
//   R_out[t, j] = anchor[t, j] + gs_eff[j] * (s_hat - anchor[t, j]) + gm_eff[j] * delta
// Launch: grid((hc_dim + 255) / 256, n_tok), block(256)
__global__ void workspace_combine_kernel(const float* anchor, const float* __restrict__ ns,
                                         const float* __restrict__ rms_a, const float* __restrict__ tmp,
                                         const float* __restrict__ entry_b, const float* __restrict__ gs_eff,
                                         const float* __restrict__ gm_eff, float* R_out, int n_embd,
                                         int hc, int hc_dim, int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const int c = j / n_embd;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float a = anchor[idx];
    const float s_hat = ns[idx] * rms_a[(size_t) t * (size_t) hc + (size_t) c];
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = entry_b + (size_t) j * (size_t) rank;
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r) delta += tr[r] * br[r];
    R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta;
}

// CrossPassMixer combine:
//   delta[t, j] = sum_r tmp[t, r] * mix_b[j, r]
//   R_out[t, j] = x[t, j] + dk_eff[j] * x[t, j] + g_eff[j] * delta
// Launch: grid((hc_dim + 255) / 256, n_tok), block(256)
__global__ void mixer_combine_kernel(const float* x, const float* __restrict__ tmp,
                                     const float* __restrict__ mix_b, const float* __restrict__ g_eff,
                                     const float* __restrict__ dk_eff, float* R_out, int hc_dim,
                                     int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float xv = x[idx];
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = mix_b + (size_t) j * (size_t) rank;
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r) delta += tr[r] * br[r];
    R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta;
}

// Elementwise FP16 -> FP32 row pack for cuBLAS prefill LoRA path
__global__ void f16_to_f32_rows_kernel(const uint16_t* __restrict__ src, int src_ld, float* __restrict__ dst,
                                       int cols, int rows) {
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t total = (size_t) rows * (size_t) cols;
    if (idx >= total) return;
    const int r = (int) (idx / (size_t) cols);
    const int c = (int) (idx % (size_t) cols);
    dst[idx] = __half2float(*reinterpret_cast<const __half*>(&src[(size_t) r * (size_t) src_ld + (size_t) c]));
}

// WorkspaceEntry elementwise combine after cuBLAS computed delta [nt, hc_dim]
__global__ void workspace_combine_delta_kernel(const float* anchor, const float* __restrict__ ns,
                                               const float* __restrict__ rms_a, const float* __restrict__ delta,
                                               const float* __restrict__ gs_eff, const float* __restrict__ gm_eff,
                                               float* R_out, int n_embd, int hc, int hc_dim) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const int c = j / n_embd;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float a = anchor[idx];
    const float s_hat = ns[idx] * rms_a[(size_t) t * (size_t) hc + (size_t) c];
    R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta[idx];
}

// CrossPassMixer elementwise combine after cuBLAS computed delta [nt, hc_dim]
__global__ void mixer_combine_delta_kernel(const float* x, const float* __restrict__ delta,
                                           const float* __restrict__ g_eff, const float* __restrict__ dk_eff,
                                           float* R_out, int hc_dim) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float xv = x[idx];
    R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta[idx];
}

// GDN alpha/beta epilogue: gate = softplus(alpha + dt) * ssm_a; beta = sigmoid(beta)
__global__ void gdn_ab_epilogue_kernel(const float* __restrict__ alpha, const float* __restrict__ beta,
                                       const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                       float* __restrict__ gate_out, float* __restrict__ beta_out, int hv,
                                       int n_tok) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tok * hv) return;
    const int h = idx % hv;
    const float a = alpha[idx] + dt[h];
    const float sp = (a > 20.0f) ? a : log1pf(expf(a));
    gate_out[idx] = sp * ssm_a[h];
    const float b = beta[idx];
    beta_out[idx] = 1.0f / (1.0f + expf(-b));
}

// Ratio-preserving LoopCD-Hidden with per-stream RMS match
// Launch: grid(hc, n_tok), block(256)
__global__ void loop_cd_hidden_kernel(const float* m_cur, const float* __restrict__ m_ref,
                                      float* R_out, float omega, int n_embd, int hc) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* cr = m_cur + base;
    const float* rr = m_ref + base;
    float* yr = R_out + base;

    float sc = 0.0f, sb = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        sc += cv * cv;
        sb += bv * bv;
    }
    __shared__ float s1[8], s2[8];
    const int lane = tid & 31, warp = tid >> 5;
    sc = warp_sum_f(sc);
    sb = warp_sum_f(sb);
    if (lane == 0) { s1[warp] = sc; s2[warp] = sb; }
    __syncthreads();
    if (warp == 0) {
        float t1 = (tid < (int) (blockDim.x >> 5)) ? s1[tid] : 0.0f;
        float t2 = (tid < (int) (blockDim.x >> 5)) ? s2[tid] : 0.0f;
        t1 = warp_sum_f(t1);
        t2 = warp_sum_f(t2);
        if (tid == 0) {
            const float rms_c = sqrtf(t1 / (float) n_embd + 1e-6f);
            const float rms_b = sqrtf(t2 / (float) n_embd + 1e-6f);
            s1[0] = rms_c / rms_b;
        }
    }
    __syncthreads();
    const float scale = s1[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        yr[i] = bv * scale;
    }
}

const char* target_suffix(LoopTarget t) {
    switch (t) {
        case LoopTarget::kGdnQkv: return "linear_attn.in_proj_qkv";
        case LoopTarget::kGdnZ: return "linear_attn.in_proj_z";
        case LoopTarget::kGdnA: return "linear_attn.in_proj_a";
        case LoopTarget::kGdnB: return "linear_attn.in_proj_b";
        case LoopTarget::kGdnOut: return "linear_attn.out_proj";
        case LoopTarget::kQsaQ: return "self_attn.q_proj";
        case LoopTarget::kQsaK: return "self_attn.k_proj";
        case LoopTarget::kQsaV: return "self_attn.v_proj";
        case LoopTarget::kQsaO: return "self_attn.o_proj";
        case LoopTarget::kMoeGate: return "mlp.gate";
        case LoopTarget::kShGate: return "mlp.shared_expert.gate_proj";
        case LoopTarget::kShUp: return "mlp.shared_expert.up_proj";
        case LoopTarget::kShDown: return "mlp.shared_expert.down_proj";
        default: return "";
    }
}

bool expected_target_dims(LoopTarget t, const LoopModelDims& d, int64_t& exp_in, int64_t& exp_out) {
    switch (t) {
        case LoopTarget::kGdnQkv: exp_in = d.n_embd; exp_out = d.ssm_conv_channels; break;
        case LoopTarget::kGdnZ: exp_in = d.n_embd; exp_out = d.ssm_value_dim; break;
        case LoopTarget::kGdnA:
        case LoopTarget::kGdnB: exp_in = d.n_embd; exp_out = d.ssm_v_heads; break;
        case LoopTarget::kGdnOut: exp_in = d.ssm_value_dim; exp_out = d.n_embd; break;
        case LoopTarget::kQsaQ: exp_in = d.n_embd; exp_out = d.n_head * 2 * d.head_dim; break;
        case LoopTarget::kQsaK:
        case LoopTarget::kQsaV: exp_in = d.n_embd; exp_out = d.n_head_kv * d.head_dim; break;
        case LoopTarget::kQsaO: exp_in = d.n_head * d.head_dim; exp_out = d.n_embd; break;
        case LoopTarget::kMoeGate: exp_in = d.n_embd; exp_out = d.n_expert; break;
        case LoopTarget::kShGate:
        case LoopTarget::kShUp: exp_in = d.n_embd; exp_out = d.n_ff; break;
        case LoopTarget::kShDown: exp_in = d.n_ff; exp_out = d.n_embd; break;
        default: return false;
    }
    return exp_in > 0 && exp_out > 0;
}

bool upload_folded_lora(LoopAdapterStore& st, const std::map<std::string, HostTensor>& tensors,
                        const std::string& pfx, int64_t exp_in, int64_t exp_out, float lora_alpha, int p_idx,
                        int rem_idx, bool per_pass, int max_slot, const float* shared_a, LoopLoraPair& dst,
                        std::string& err) {
    auto ita = tensors.find(pfx + ".lora_a");
    auto itb = tensors.find(pfx + ".lora_b");
    if (ita == tensors.end() && itb == tensors.end()) return true;  // absent is normal (e.g. GDN vs QSA)
    if (ita == tensors.end() || itb == tensors.end()) {
        err = "loop_adapter: incomplete LoRA pair (missing lora_a or lora_b) for " + pfx;
        return false;
    }
    const HostTensor& ta = ita->second;
    const HostTensor& tb = itb->second;
    if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1]) {
        err = "loop_adapter: invalid LoRA shapes for " + pfx;
        return false;
    }
    if (ta.shape[1] != exp_in || tb.shape[0] != exp_out) {
        err = "loop_adapter: LoRA dims mismatch for " + pfx + " (got [" + std::to_string(tb.shape[0]) + ", " +
              std::to_string(ta.shape[1]) + "], expected [" + std::to_string(exp_out) + ", " +
              std::to_string(exp_in) + "])";
        return false;
    }
    const int rank = (int) ta.shape[0];
    const int in_dim = (int) ta.shape[1];
    const int out_dim = (int) tb.shape[0];
    if (rank <= 0 || rank > kMaxRank) {
        err = "loop_adapter: unsupported LoRA rank " + std::to_string(rank) + " for " + pfx;
        return false;
    }
    const float scale = (lora_alpha > 0.0f) ? (lora_alpha / (float) rank) : 1.0f;
    std::vector<float> gate((size_t) rank, 1.0f);
    if (per_pass && p_idx >= 0 && rem_idx >= 0) {
        auto itp = tensors.find(pfx + ".pass_delta");
        auto itr = tensors.find(pfx + ".rem_delta");
        const bool has_p = (itp != tensors.end());
        const bool has_r = (itr != tensors.end());
        if (has_p != has_r) {
            err = "loop_adapter: incomplete pass/rem_delta pair for " + pfx;
            return false;
        }
        if (has_p) {
            if (itp->second.shape.size() != 2 || itr->second.shape != itp->second.shape ||
                itp->second.shape[0] <= 0 || itp->second.shape[1] != rank) {
                err = "loop_adapter: invalid pass/rem_delta shapes for " + pfx;
                return false;
            }
            const int ns = (int) itp->second.shape[0];
            const int pi = clamp_slot(p_idx, ns, max_slot);
            const int ri = clamp_slot(rem_idx, ns, max_slot);
            for (int r = 0; r < rank; ++r) {
                gate[(size_t) r] += itp->second.data[(size_t) pi * (size_t) rank + (size_t) r] +
                                    itr->second.data[(size_t) ri * (size_t) rank + (size_t) r];
            }
        }
    }
    std::vector<float> b_eff((size_t) out_dim * (size_t) rank);
    for (int o = 0; o < out_dim; ++o) {
        for (int r = 0; r < rank; ++r) {
            b_eff[(size_t) o * (size_t) rank + (size_t) r] =
                tb.data[(size_t) o * (size_t) rank + (size_t) r] * (gate[(size_t) r] * scale);
        }
    }
    dst.a = shared_a ? shared_a : st.upload_f32(ta.data, err);
    if (!dst.a) return false;
    dst.b_eff = st.upload_f32(b_eff, err);
    if (!dst.b_eff) return false;
    dst.in_dim = in_dim;
    dst.out_dim = out_dim;
    dst.rank = rank;
    return true;
}

bool upload_to_store(LoopAdapterStore& st, int dev, const std::map<std::string, HostTensor>& tensors,
                     const LoopModelDims& dims, LoopAdapter& cfg, bool per_pass_cond, std::string& err) {
    st.reset();
    st.device = dev;

    auto req = [&](const std::string& name) -> const HostTensor* {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "loop_adapter: missing tensor '" + name + "'"; return nullptr; }
        return &it->second;
    };

    const int num_passes = cfg.num_passes;
    const int extra_p = num_passes - 1;
    const int core_len = cfg.core_end - cfg.core_start;
    const int max_slot = (cfg.t_max >= 2) ? std::max(0, cfg.t_max - 2) : -1;

    // 1. WorkspaceEntry (shared norm_s, norm_a, entry_a, entry_b + per-pass gs_eff, gm_eff)
    {
        const HostTensor* ns_w = req("workspace_entry.norm_s.weight");
        const HostTensor* na_w = req("workspace_entry.norm_a.weight");
        const HostTensor* ea = req("workspace_entry.entry_a");
        const HostTensor* eb = req("workspace_entry.entry_b");
        const HostTensor* gsb = req("workspace_entry.g_state_base");
        const HostTensor* gmb = req("workspace_entry.g_mix_base");
        if (!ns_w || !na_w || !ea || !eb || !gsb || !gmb) { st.reset(); return false; }
        if ((int64_t) ns_w->data.size() != cfg.hc_dim || (int64_t) na_w->data.size() != cfg.hc_dim ||
            (int64_t) gsb->data.size() != cfg.hc_dim || (int64_t) gmb->data.size() != cfg.hc_dim ||
            ea->shape.size() != 2 || ea->shape[1] != 2 * cfg.hc_dim || eb->shape.size() != 2 ||
            eb->shape[0] != cfg.hc_dim || eb->shape[1] != ea->shape[0]) {
            err = "loop_adapter: workspace_entry tensor shape mismatch";
            st.reset();
            return false;
        }
        if (ea->shape[0] < 1 || ea->shape[0] > kMaxRank) {
            err = "loop_adapter: workspace_entry rank " + std::to_string(ea->shape[0]) + " out of range [1, " +
                  std::to_string(kMaxRank) + "]";
            st.reset();
            return false;
        }
        cfg.entry_rank = (int) ea->shape[0];
        st.we.norm_s_w = st.upload_f32(ns_w->data, err);
        st.we.norm_a_w = st.upload_f32(na_w->data, err);
        st.we.entry_a = st.upload_f32(ea->data, err);
        st.we.entry_b = st.upload_f32(eb->data, err);
        if (!st.we.norm_s_w || !st.we.norm_a_w || !st.we.entry_a || !st.we.entry_b) {
            st.reset();
            return false;
        }
        st.we.gs_eff.resize((size_t) extra_p, nullptr);
        st.we.gm_eff.resize((size_t) extra_p, nullptr);
        auto it_gsp = tensors.find("workspace_entry.g_state_pass");
        auto it_gsr = tensors.find("workspace_entry.g_state_rem");
        auto it_gmp = tensors.find("workspace_entry.g_mix_pass");
        auto it_gmr = tensors.find("workspace_entry.g_mix_rem");
        const int n_we_cond = (int) (it_gsp != tensors.end()) + (int) (it_gsr != tensors.end()) +
                              (int) (it_gmp != tensors.end()) + (int) (it_gmr != tensors.end());
        const bool has_we_cond = (per_pass_cond && n_we_cond > 0);
        if (has_we_cond) {
            if (n_we_cond != 4 || it_gsp->second.shape.size() != 2 ||
                it_gsr->second.shape != it_gsp->second.shape ||
                it_gmp->second.shape != it_gsp->second.shape ||
                it_gmr->second.shape != it_gsp->second.shape ||
                it_gsp->second.shape[0] <= 0 || it_gsp->second.shape[1] != cfg.hc_dim) {
                err = "loop_adapter: workspace_entry pass/rem tensor shape mismatch";
                st.reset();
                return false;
            }
        }
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gs = gsb->data;
            std::vector<float> gm = gmb->data;
            if (has_we_cond) {
                const int nsl = (int) it_gsp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gs[(size_t) j] += it_gsp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gsr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    gm[(size_t) j] += it_gmp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gmr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            for (float& v : gs) v = std::tanh(v);
            st.we.gs_eff[(size_t) p_idx] = st.upload_f32(gs, err);
            st.we.gm_eff[(size_t) p_idx] = st.upload_f32(gm, err);
            if (!st.we.gs_eff[(size_t) p_idx] || !st.we.gm_eff[(size_t) p_idx]) {
                st.reset();
                return false;
            }
        }
    }

    // 2. CrossPassMixers [core_len]
    st.mixers.resize((size_t) core_len);
    cfg.mixer_rank = 0;
    for (int i = 0; i < core_len; ++i) {
        const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
        const HostTensor* nw = req(pfx + "norm.weight");
        const HostTensor* ma = req(pfx + "mix_a");
        const HostTensor* mb = req(pfx + "mix_b");
        const HostTensor* gm = req(pfx + "gamma");
        const HostTensor* dk = req(pfx + "delta_kappa");
        if (!nw || !ma || !mb || !gm || !dk) { st.reset(); return false; }
        if ((int64_t) nw->data.size() != cfg.hc_dim || (int64_t) gm->data.size() != cfg.hc_dim ||
            (int64_t) dk->data.size() != cfg.hc_dim || ma->shape.size() != 2 || ma->shape[1] != cfg.hc_dim ||
            mb->shape.size() != 2 || mb->shape[0] != cfg.hc_dim || mb->shape[1] != ma->shape[0]) {
            err = "loop_adapter: mixer shape mismatch at core step " + std::to_string(i);
            st.reset();
            return false;
        }
        if (ma->shape[0] < 1 || ma->shape[0] > kMaxRank) {
            err = "loop_adapter: mixer rank " + std::to_string(ma->shape[0]) + " out of range [1, " +
                  std::to_string(kMaxRank) + "] at core step " + std::to_string(i);
            st.reset();
            return false;
        }
        const int mrank = (int) ma->shape[0];
        cfg.mixer_rank = std::max(cfg.mixer_rank, mrank);
        auto& mx = st.mixers[(size_t) i];
        mx.rank = mrank;
        mx.norm_w = st.upload_f32(nw->data, err);
        mx.mix_a = st.upload_f32(ma->data, err);
        mx.mix_b = st.upload_f32(mb->data, err);
        if (!mx.norm_w || !mx.mix_a || !mx.mix_b) { st.reset(); return false; }
        mx.g_eff.resize((size_t) extra_p, nullptr);
        mx.dk_eff.resize((size_t) extra_p, nullptr);
        auto it_gp = tensors.find(pfx + "gamma_pass");
        auto it_gr = tensors.find(pfx + "gamma_rem");
        auto it_dp = tensors.find(pfx + "dkappa_pass");
        auto it_dr = tensors.find(pfx + "dkappa_rem");
        const int n_mx_cond = (int) (it_gp != tensors.end()) + (int) (it_gr != tensors.end()) +
                              (int) (it_dp != tensors.end()) + (int) (it_dr != tensors.end());
        const bool has_mx_cond = (per_pass_cond && n_mx_cond > 0);
        if (has_mx_cond) {
            if (n_mx_cond != 4 || it_gp->second.shape.size() != 2 ||
                it_gr->second.shape != it_gp->second.shape ||
                it_dp->second.shape != it_gp->second.shape ||
                it_dr->second.shape != it_gp->second.shape ||
                it_gp->second.shape[0] <= 0 || it_gp->second.shape[1] != cfg.hc_dim) {
                err = "loop_adapter: mixer pass/rem tensor shape mismatch at core step " + std::to_string(i);
                st.reset();
                return false;
            }
        }
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gv = gm->data;
            std::vector<float> dv = dk->data;
            if (has_mx_cond) {
                const int nsl = (int) it_gp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gv[(size_t) j] += it_gp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    dv[(size_t) j] += it_dp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_dr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            mx.g_eff[(size_t) p_idx] = st.upload_f32(gv, err);
            mx.dk_eff[(size_t) p_idx] = st.upload_f32(dv, err);
            if (!mx.g_eff[(size_t) p_idx] || !mx.dk_eff[(size_t) p_idx]) { st.reset(); return false; }
        }
    }

    // 3. Core per-pass LoRAs (share lora_a across extra passes)
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    st.core_loras.resize((size_t) extra_p * (size_t) core_len * n_tgt);
    int total_hooks = 0;
    int max_in_dim = (int) cfg.n_embd;
    for (int p = 1; p < num_passes; ++p) {
        const int p_idx = p - 1;
        const int rem_idx = num_passes - 1 - p;
        for (int i = 0; i < core_len; ++i) {
            const std::string lpfx = "core_steps." + std::to_string(i) + ".layer.";
            for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
                int64_t exp_in = 0, exp_out = 0;
                if (!expected_target_dims((LoopTarget) t, dims, exp_in, exp_out)) {
                    err = "loop_adapter: invalid model dimensions for target " + std::to_string(t);
                    st.reset();
                    return false;
                }
                const float* shared_a =
                    (p > 1) ? st.core_loras[((size_t) 0 * (size_t) core_len + (size_t) i) * n_tgt + (size_t) t].a
                            : nullptr;
                LoopLoraPair& dst =
                    st.core_loras[((size_t) p_idx * (size_t) core_len + (size_t) i) * n_tgt + (size_t) t];
                if (!upload_folded_lora(st, tensors, lpfx + target_suffix((LoopTarget) t), exp_in, exp_out,
                                        cfg.lora_alpha, p_idx, rem_idx, per_pass_cond, max_slot, shared_a, dst,
                                        err)) {
                    st.reset();
                    return false;
                }
                if (dst.valid()) {
                    ++total_hooks;
                    if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
                }
            }
        }
    }

    // 4. Coda LoRAs
    const int n_coda = std::min(cfg.coda_lora_layers, (int) (cfg.n_layers - cfg.core_end));
    cfg.coda_lora_layers = std::max(0, n_coda);
    st.coda_loras.resize((size_t) cfg.coda_lora_layers * n_tgt);
    for (int j = 0; j < cfg.coda_lora_layers; ++j) {
        const std::string cpfx = "coda." + std::to_string(j) + ".";
        for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
            int64_t exp_in = 0, exp_out = 0;
            if (!expected_target_dims((LoopTarget) t, dims, exp_in, exp_out)) {
                err = "loop_adapter: invalid model dimensions for target " + std::to_string(t);
                st.reset();
                return false;
            }
            LoopLoraPair& dst = st.coda_loras[(size_t) j * n_tgt + (size_t) t];
            if (!upload_folded_lora(st, tensors, cpfx + target_suffix((LoopTarget) t), exp_in, exp_out,
                                    cfg.lora_alpha, -1, -1, false, max_slot, nullptr, dst, err)) {
                st.reset();
                return false;
            }
            if (dst.valid()) {
                ++total_hooks;
                if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
            }
        }
    }

    // 5. Fixed scratch buffers + isolated cuBLAS handles & workspaces (main vs shared-expert stream)
    st.max_f16_in_dim = max_in_dim;
    st.d_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_sh_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_f16_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) max_in_dim * sizeof(float), err));
    st.d_sh_f16_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) max_in_dim * sizeof(float), err));
    st.d_ws_ns = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(float), err));
    st.d_ws_na = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(float), err));
    st.d_ws_rms = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc * sizeof(float), err));
    st.d_blas_ws = st.alloc_dev(kCublasWsBytes, err);
    st.d_sh_blas_ws = st.alloc_dev(kCublasWsBytes, err);
    if (!st.d_lora_tmp || !st.d_sh_lora_tmp || !st.d_f16_tmp || !st.d_sh_f16_tmp || !st.d_ws_ns || !st.d_ws_na ||
        !st.d_ws_rms || !st.d_blas_ws || !st.d_sh_blas_ws) {
        st.reset();
        return false;
    }
    auto init_blas = [&](cublasHandle_t& handle, void* ws, const char* label) {
        cublasStatus_t st_c = cublasCreate(&handle);
        if (st_c != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "loop_adapter: cublasCreate(%s) failed (%d), falling back to custom kernels\n",
                         label, (int) st_c);
            handle = nullptr;
            return;
        }
        st_c = cublasSetWorkspace(handle, ws, kCublasWsBytes);
        if (st_c != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "loop_adapter: cublasSetWorkspace(%s) failed (%d), falling back to custom kernels\n",
                         label, (int) st_c);
            cublasDestroy(handle);
            handle = nullptr;
        }
    };
    init_blas(st.blas, st.d_blas_ws, "main");
    init_blas(st.sh_blas, st.d_sh_blas_ws, "shared_expert");

    cfg.total_lora_hooks = total_hooks;
    st.ready = true;
    return true;
}

}  // namespace

const LoopAdapter& loop_adapter() { return g_pub; }

uint64_t LoopAdapter::identity_hash() const {
    if (!loaded()) return 0;
    uint64_t h = 14695981039346656037ull;
    const float omega_norm = (cd_omega == 0.0f) ? 0.0f : cd_omega;
    uint32_t omega_bits = 0;
    std::memcpy(&omega_bits, &omega_norm, sizeof(omega_bits));
    fnv1a_update(h, &adapter_hash, sizeof(adapter_hash));
    fnv1a_update(h, &num_passes, sizeof(num_passes));
    fnv1a_update(h, &core_start, sizeof(core_start));
    fnv1a_update(h, &core_end, sizeof(core_end));
    fnv1a_update(h, &coda_lora_layers, sizeof(coda_lora_layers));
    fnv1a_update(h, &omega_bits, sizeof(omega_bits));
    return (h == 0) ? 1ull : h;
}

const LoopLoraPair* LoopAdapter::lora(int pass, int64_t layer, LoopTarget target) const {
    if (!loaded()) return nullptr;
    const LoopAdapterStore& st = require_ready_store();
    const int ti = (int) target;
    if (ti < 0 || ti >= (int) LoopTarget::kCount) return nullptr;
    if (pass >= 1 && pass < num_passes && layer >= core_start && layer < core_end) {
        const size_t idx =
            ((size_t) (pass - 1) * (size_t) core_len() + (size_t) (layer - core_start)) * (size_t) LoopTarget::kCount +
            (size_t) ti;
        if (idx < st.core_loras.size() && st.core_loras[idx].valid()) return &st.core_loras[idx];
        return nullptr;
    }
    if (pass == 0 && layer >= core_end && layer < core_end + coda_lora_layers) {
        const size_t idx = (size_t) (layer - core_end) * (size_t) LoopTarget::kCount + (size_t) ti;
        if (idx < st.coda_loras.size() && st.coda_loras[idx].valid()) return &st.coda_loras[idx];
        return nullptr;
    }
    return nullptr;
}

void loop_adapter_free() {
    std::lock_guard<std::mutex> lk(g_load_mu);
    for (int d = 0; d < kMaxDevices; ++d) g_stores[d].reset();
    g_pub = LoopAdapter{};
    g_dims = LoopModelDims{};
}

bool loop_adapter_load(const std::string& safetensors_path, int num_passes, float cd_omega, const LoopModelDims& dims,
                       std::string& summary, std::string& err) {
    std::lock_guard<std::mutex> lk(g_load_mu);
    for (int d = 0; d < kMaxDevices; ++d) g_stores[d].reset();
    g_pub = LoopAdapter{};
    g_dims = LoopModelDims{};

    if (num_passes < 2) {
        err = "loop_adapter: --loop-passes must be >= 2 (got " + std::to_string(num_passes) + ")";
        return false;
    }
    if (num_passes > 8) {
        err = "loop_adapter: --loop-passes > 8 is not supported";
        return false;
    }
    if (!std::isfinite(cd_omega)) {
        err = "loop_adapter: --loop-cd-omega must be finite";
        return false;
    }
    if (dims.n_layers <= 0 || dims.n_embd <= 0 || dims.hc <= 0) {
        err = "loop_adapter: invalid model dimensions";
        return false;
    }

    LoopAdapter cfg;
    cfg.num_passes = num_passes;
    cfg.cd_omega = cd_omega;
    cfg.n_layers = dims.n_layers;
    cfg.n_embd = dims.n_embd;
    cfg.hc = dims.hc;
    cfg.hc_dim = dims.n_embd * dims.hc;
    cfg.ckpt_path = safetensors_path;
    bool per_pass_cond = true;

    // Try sidecar JSON (<stem>.json) for core_start, core_end, coda_lora_layers, lora_alpha, t_max, mode.
    {
        std::string jpath = safetensors_path;
        const size_t dot = jpath.rfind(".safetensors");
        if (dot != std::string::npos && dot + 12 == jpath.size()) jpath.replace(dot, 12, ".json");
        std::ifstream jf(jpath);
        if (jf) {
            std::string jtxt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
            JsonVal jroot;
            if (!parse_json(jtxt, jroot) || jroot.type != JsonVal::kObj) {
                err = "loop_adapter: invalid sidecar JSON in " + jpath;
                return false;
            }
            auto get_int = [&](const char* k, int& dst) {
                auto it = jroot.obj.find(k);
                if (it != jroot.obj.end() && it->second.type == JsonVal::kNum) dst = (int) it->second.num;
            };
            auto get_flt = [&](const char* k, float& dst) {
                auto it = jroot.obj.find(k);
                if (it != jroot.obj.end() && it->second.type == JsonVal::kNum) dst = (float) it->second.num;
            };
            auto get_bool = [&](const char* k, bool& dst) {
                auto it = jroot.obj.find(k);
                if (it != jroot.obj.end() && it->second.type == JsonVal::kBool) dst = it->second.b;
            };
            auto get_str = [&](const char* k, std::string& dst) {
                auto it = jroot.obj.find(k);
                if (it != jroot.obj.end() && it->second.type == JsonVal::kStr) dst = it->second.str;
            };
            get_int("core_start", cfg.core_start);
            get_int("core_end", cfg.core_end);
            get_int("coda_lora_layers", cfg.coda_lora_layers);
            get_int("t_max", cfg.t_max);
            get_flt("lora_alpha", cfg.lora_alpha);
            get_bool("per_pass_conditioning", per_pass_cond);
            get_str("mode", cfg.mode);
        }
    }

    if (cfg.core_start < 0 || cfg.core_end <= cfg.core_start || cfg.core_end > dims.n_layers) {
        err = "loop_adapter: invalid core range [" + std::to_string(cfg.core_start) + ", " +
              std::to_string(cfg.core_end) + ") for n_layers=" + std::to_string(dims.n_layers);
        return false;
    }
    if (cfg.mode != "gated_workspace") {
        err = "loop_adapter: only mode='gated_workspace' is currently implemented (got '" + cfg.mode + "')";
        return false;
    }
    if (cfg.t_max < 2) {
        std::fprintf(stderr, "loop_adapter: warning: sidecar t_max=%d < 2, pass-slot clamping disabled\n", cfg.t_max);
    } else if (num_passes > cfg.t_max) {
        std::fprintf(stderr,
                     "loop_adapter: warning: num_passes=%d exceeds trained t_max=%d; pass slots will clamp\n",
                     num_passes, cfg.t_max);
    }

    std::map<std::string, HostTensor> tensors;
    uint64_t file_hash = 0;
    if (!load_safetensors_cpu(safetensors_path, tensors, file_hash, err)) return false;
    cfg.adapter_hash = file_hash;

    int dev = -1;
    if (!current_dev_checked(dev, err)) return false;
    if (!upload_to_store(g_stores[dev], dev, tensors, dims, cfg, per_pass_cond, err)) return false;

    cfg.is_loaded = true;
    g_pub = cfg;
    g_dims = dims;
    g_per_pass_cond = per_pass_cond;

    char buf[256];
    std::snprintf(buf, sizeof buf, "T=%d core=[%d,%d) coda=%d hooks=%d mode=%s cd_omega=%.3f", cfg.num_passes,
                  cfg.core_start, cfg.core_end, cfg.coda_lora_layers, cfg.total_lora_hooks, cfg.mode.c_str(),
                  cfg.cd_omega);
    summary = buf;
    return true;
}

bool loop_adapter_replicate(std::string& err) {
    std::lock_guard<std::mutex> lk(g_load_mu);
    if (!g_pub.loaded()) return true;
    int dev = -1;
    if (!current_dev_checked(dev, err)) return false;
    if (g_stores[dev].ready) return true;
    std::map<std::string, HostTensor> tensors;
    uint64_t file_hash = 0;
    if (!load_safetensors_cpu(g_pub.ckpt_path, tensors, file_hash, err)) return false;
    if (file_hash != g_pub.adapter_hash) {
        err = "loop_adapter: checkpoint file changed on disk between primary load and replicate";
        return false;
    }
    LoopAdapter cfg_copy = g_pub;
    return upload_to_store(g_stores[dev], dev, tensors, g_dims, cfg_copy, g_per_pass_cond, err);
}

int64_t loop_extra_gdn_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || layer_lo > la.core_start || layer_hi < la.core_end) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_gdn = 0;
    for (int64_t l = la.core_start; l < la.core_end; ++l) {
        if ((l % I) != (I - 1)) ++n_core_gdn;
    }
    return n_core_gdn * (int64_t) la.extra_passes();
}

int64_t loop_extra_qsa_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || layer_lo > la.core_start || layer_hi < la.core_end) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_qsa = 0;
    for (int64_t l = la.core_start; l < la.core_end; ++l) {
        if ((l % I) == (I - 1)) ++n_core_qsa;
    }
    return n_core_qsa * (int64_t) la.extra_passes();
}

std::vector<LoopStep> build_loop_schedule(int64_t n_layers, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi) {
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    if (layer_hi < 0 || layer_hi > n_layers) layer_hi = n_layers;
    if (layer_lo < 0) layer_lo = 0;

    std::vector<int64_t> base_gdn((size_t) n_layers, -1);
    std::vector<int64_t> base_qsa((size_t) n_layers, -1);
    int64_t gi = 0, qi = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        if ((l % I) == (I - 1)) base_qsa[(size_t) l] = qi++;
        else base_gdn[(size_t) l] = gi++;
    }

    const LoopAdapter& la = g_pub;
    std::vector<LoopStep> out;
    if (!la.loaded()) {
        out.reserve((size_t) (layer_hi - layer_lo));
        for (int64_t l = layer_lo; l < layer_hi; ++l) {
            LoopStep s;
            s.layer = l;
            s.pass = 0;
            s.gdn_slot = base_gdn[(size_t) l];
            s.qsa_slot = base_qsa[(size_t) l];
            s.materialize_after = (l == n_layers - 1) || (l == layer_hi - 1 && layer_hi < n_layers);
            s.pending_before = (l > layer_lo);
            out.push_back(s);
        }
        return out;
    }

    // Extra slots in SessionState immediately follow this stage's base range [ord0, ord0 + base_range).
    int64_t next_extra_gdn = layer_hi - layer_hi / I;
    int64_t next_extra_qsa = layer_hi / I;
    // Prelude + Core pass 0
    for (int64_t l = layer_lo; l < std::min<int64_t>(layer_hi, (int64_t) la.core_end); ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        s.save_anchor_before = (layer_lo == la.core_start && l == la.core_start);
        s.save_anchor_after = (l == la.core_start - 1 && layer_hi >= la.core_end);
        s.save_mprev_after = (l == la.core_end - 1 && layer_lo <= la.core_start);
        out.push_back(s);
    }
    // Extra passes p = 1..T-1 over [core_start, core_end)
    if (layer_lo <= la.core_start && layer_hi >= la.core_end) {
        for (int p = 1; p < la.num_passes; ++p) {
            for (int i = 0; i < la.core_len(); ++i) {
                const int64_t l = la.core_start + i;
                LoopStep s;
                s.layer = l;
                s.pass = p;
                s.core_step = i;
                if ((l % I) == (I - 1)) s.qsa_slot = next_extra_qsa++;
                else s.gdn_slot = next_extra_gdn++;
                s.run_workspace_entry = (i == 0);
                s.run_cross_pass_mixer = true;
                s.save_mprev_after = (i == la.core_len() - 1) && (p < la.num_passes - 1 || la.cd_omega != 0.0f);
                out.push_back(s);
            }
        }
    }
    // Coda [core_end, layer_hi)
    for (int64_t l = std::max<int64_t>(layer_lo, (int64_t) la.core_end); l < layer_hi; ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        out.push_back(s);
    }

    // Mark materialization and pending FFN write flags consistently across all step boundaries
    for (size_t idx = 0; idx < out.size(); ++idx) {
        LoopStep& cur = out[idx];
        const bool next_needs_r =
            (idx + 1 < out.size()) &&
            (out[idx + 1].run_workspace_entry || out[idx + 1].run_cross_pass_mixer || out[idx + 1].save_anchor_before);
        const bool stage_exit = (idx + 1 == out.size() && layer_hi < n_layers);
        cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || stage_exit || cur.save_anchor_after ||
                                cur.save_mprev_after || next_needs_r;
        cur.pending_before = (idx > 0) && !out[idx - 1].materialize_after;
    }
    return out;
}

void loop_workspace_entry(const float* anchor, const float* m_prev, float* R_out, int pass_idx, int n_tok,
                          void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    LoopAdapterStore& st = require_ready_store();
    if (pass_idx < 0 || pass_idx >= la.extra_passes() ||
        (size_t) pass_idx >= st.we.gs_eff.size() || (size_t) pass_idx >= st.we.gm_eff.size()) {
        throw std::runtime_error("loop_workspace_entry: pass_idx out of range");
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int hc_dim = (int) la.hc_dim;
    const int n_embd = (int) la.n_embd;
    const int hc = (int) la.hc;
    const int rank = la.entry_rank;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) check_cublas(cublasSetStream(st.blas, cs), "cublasSetStream(workspace_entry)");

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* a_ptr = anchor + (size_t) t0 * (size_t) hc_dim;
        const float* s_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;

        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            s_ptr, st.we.norm_s_w, st.d_ws_ns, nullptr, n_embd, hc, kRmsEps);
        check_cuda_launch("workspace_entry norm_s");
        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            a_ptr, st.we.norm_a_w, st.d_ws_na, st.d_ws_rms, n_embd, hc, kRmsEps);
        check_cuda_launch("workspace_entry norm_a");
        if (use_blas) {
            // entry_a is [rank, 2*hc_dim] row-major; split into A_left and A_right with lda = 2*hc_dim
            check_cublas(cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, st.we.entry_a,
                                     2 * hc_dim, st.d_ws_ns, hc_dim, &zero, st.d_lora_tmp, rank),
                         "cublasSgemm(entry_a_left)");
            check_cublas(cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one,
                                     st.we.entry_a + hc_dim, 2 * hc_dim, st.d_ws_na, hc_dim, &one, st.d_lora_tmp,
                                     rank),
                         "cublasSgemm(entry_a_right)");
            // Reuse st.d_ws_na as delta [nt, hc_dim] = tmp @ entry_b^T
            check_cublas(cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, st.we.entry_b, rank,
                                     st.d_lora_tmp, rank, &zero, st.d_ws_na, hc_dim),
                         "cublasSgemm(entry_b)");
            workspace_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_ws_na, st.we.gs_eff[(size_t) pass_idx],
                st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim);
            check_cuda_launch("workspace_combine_delta");
        } else {
            workspace_proj_a_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                st.d_ws_ns, st.d_ws_na, st.we.entry_a, st.d_lora_tmp, hc_dim, rank);
            check_cuda_launch("workspace_proj_a");
            workspace_combine_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_lora_tmp, st.we.entry_b, st.we.gs_eff[(size_t) pass_idx],
                st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim, rank);
            check_cuda_launch("workspace_combine");
        }
    }
}

void loop_cross_pass_mixer(const float* x, const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                           void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    LoopAdapterStore& st = require_ready_store();
    if (core_step < 0 || (size_t) core_step >= st.mixers.size()) {
        throw std::runtime_error("loop_cross_pass_mixer: core_step out of range");
    }
    const auto& mx = st.mixers[(size_t) core_step];
    if (pass_idx < 0 || pass_idx >= la.extra_passes() ||
        (size_t) pass_idx >= mx.g_eff.size() || (size_t) pass_idx >= mx.dk_eff.size()) {
        throw std::runtime_error("loop_cross_pass_mixer: pass_idx out of range");
    }
    if (mx.rank <= 0 || mx.rank > kMaxRank) {
        throw std::runtime_error("loop_cross_pass_mixer: invalid mixer rank");
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int hc_dim = (int) la.hc_dim;
    const int n_embd = (int) la.n_embd;
    const int hc = (int) la.hc;
    const int rank = mx.rank;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) check_cublas(cublasSetStream(st.blas, cs), "cublasSetStream(cross_pass_mixer)");

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* x_ptr = x + (size_t) t0 * (size_t) hc_dim;
        const float* mp_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;

        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            mp_ptr, mx.norm_w, st.d_ws_ns, nullptr, n_embd, hc, kRmsEps);
        check_cuda_launch("cross_pass_mixer norm");
        if (use_blas) {
            check_cublas(cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, mx.mix_a, hc_dim,
                                     st.d_ws_ns, hc_dim, &zero, st.d_lora_tmp, rank),
                         "cublasSgemm(mix_a)");
            check_cublas(cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, mx.mix_b, rank,
                                     st.d_lora_tmp, rank, &zero, st.d_ws_na, hc_dim),
                         "cublasSgemm(mix_b)");
            mixer_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                x_ptr, st.d_ws_na, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr, hc_dim);
            check_cuda_launch("mixer_combine_delta");
        } else {
            lora_proj_a_f32_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                st.d_ws_ns, hc_dim, mx.mix_a, st.d_lora_tmp, hc_dim, rank);
            check_cuda_launch("mixer_proj_a");
            mixer_combine_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                x_ptr, st.d_lora_tmp, mx.mix_b, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr,
                hc_dim, rank);
            check_cuda_launch("mixer_combine");
        }
    }
}

void loop_lora_add(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                   int n_tok, void* stream) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    if (x_ld < lp->in_dim || y_ld < lp->out_dim) {
        throw std::runtime_error("loop_adapter: invalid stride for target " + std::to_string((int) target) +
                                 " (x_ld=" + std::to_string(x_ld) + ", in_dim=" + std::to_string(lp->in_dim) +
                                 ", y_ld=" + std::to_string(y_ld) + ", out_dim=" + std::to_string(lp->out_dim) +
                                 ")");
    }
    LoopAdapterStore& st = require_ready_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp = is_sh ? st.d_sh_lora_tmp : st.d_lora_tmp;
    cublasHandle_t handle = is_sh ? st.sh_blas : st.blas;
    // Note: shared_expert in verify decode runs on a side stream (n_tok <= 8); prefill is single-stream.
    const bool use_blas = (n_tok >= kCublasMinTok && handle != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) check_cublas(cublasSetStream(handle, cs), "cublasSetStream(lora_add)");

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* xp = x + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            check_cublas(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a,
                                     lp->in_dim, xp, x_ld, &zero, tmp, lp->rank),
                         "cublasSgemm(lora_a)");
            check_cublas(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff,
                                     lp->rank, tmp, lp->rank, &one, yp, y_ld),
                         "cublasSgemm(lora_b)");
        } else {
            lora_proj_a_f32_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                             lp->in_dim, lp->rank);
            check_cuda_launch("lora_proj_a_f32");
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
            check_cuda_launch("lora_proj_b_add");
        }
    }
}

void loop_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int pass, int64_t layer,
                       LoopTarget target, int n_tok, void* stream) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    if (x_ld < lp->in_dim || y_ld < lp->out_dim) {
        throw std::runtime_error("loop_adapter: invalid stride for target " + std::to_string((int) target) +
                                 " (x_ld=" + std::to_string(x_ld) + ", in_dim=" + std::to_string(lp->in_dim) +
                                 ", y_ld=" + std::to_string(y_ld) + ", out_dim=" + std::to_string(lp->out_dim) +
                                 ")");
    }
    LoopAdapterStore& st = require_ready_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp = is_sh ? st.d_sh_lora_tmp : st.d_lora_tmp;
    float* f16_tmp = is_sh ? st.d_sh_f16_tmp : st.d_f16_tmp;
    cublasHandle_t handle = is_sh ? st.sh_blas : st.blas;
    const bool use_blas = (n_tok >= kCublasMinTok && handle != nullptr && f16_tmp != nullptr &&
                           lp->in_dim <= st.max_f16_in_dim);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) check_cublas(cublasSetStream(handle, cs), "cublasSetStream(lora_add_f16)");

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const uint16_t* xp = x_f16 + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            const size_t total = (size_t) nt * (size_t) lp->in_dim;
            f16_to_f32_rows_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, cs>>>(xp, x_ld, f16_tmp,
                                                                                     lp->in_dim, nt);
            check_cuda_launch("f16_to_f32_rows");
            check_cublas(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a,
                                     lp->in_dim, f16_tmp, lp->in_dim, &zero, tmp, lp->rank),
                         "cublasSgemm(lora_a_f16)");
            check_cublas(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff,
                                     lp->rank, tmp, lp->rank, &one, yp, y_ld),
                         "cublasSgemm(lora_b_f16)");
        } else {
            lora_proj_a_f16_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                             lp->in_dim, lp->rank);
            check_cuda_launch("lora_proj_a_f16");
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
            check_cuda_launch("lora_proj_b_add_f16");
        }
    }
}

void loop_gdn_ab_epilogue(const float* alpha, const float* beta, const float* dt, const float* ssm_a,
                          float* gate_out, float* beta_out, int hv, int n_tok, void* stream) {
    if (n_tok <= 0 || hv <= 0) return;
    const int n = n_tok * hv;
    gdn_ab_epilogue_kernel<<<(unsigned) ((n + 127) / 128), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        alpha, beta, dt, ssm_a, gate_out, beta_out, hv, n_tok);
    check_cuda_launch("loop_gdn_ab_epilogue");
}

void loop_cd_hidden(const float* m_cur, const float* m_ref, float* R_out, float omega, int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || omega == 0.0f || n_tok <= 0) return;
    if (!std::isfinite(omega)) {
        throw std::runtime_error("loop_cd_hidden: non-finite omega");
    }
    (void) require_ready_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const size_t hc_dim = (size_t) la.hc_dim;
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const size_t off = (size_t) t0 * hc_dim;
        loop_cd_hidden_kernel<<<dim3((unsigned) la.hc, (unsigned) nt), 256, 0, cs>>>(
            m_cur + off, m_ref + off, R_out + off, omega, (int) la.n_embd, (int) la.hc);
        check_cuda_launch("loop_cd_hidden");
    }
}

}  // namespace strata::kernels
