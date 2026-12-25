#include <cuda_runtime.h>
#include <float.h>

// One warp computes 16 queries. Eight lanes cooperate on each group of four
// queries, with four keys and eight output channels per lane.
namespace {
constexpr int Width = 64;
constexpr int Hidden = 16 * Width;
constexpr int Queries = 64;
constexpr int Keys = 32;

__device__ float4 load_biased(const float* src, const float* bias, int row, int col) {
    float4 x = *reinterpret_cast<const float4*>(src + row * Hidden + col);
    float4 b = *reinterpret_cast<const float4*>(bias + col);
    return make_float4(x.x + b.x, x.y + b.y, x.z + b.z, x.w + b.w);
}

template<int Rows>
__device__ void load_tile(float* tile, const float* src, const float* bias,
                          int base, int n, const float* cos, const float* sin) {
    int col = threadIdx.x % 16 * 4;
    #pragma unroll
    for (int i = threadIdx.x / 16; i < Rows; i += 8) {
        int row = base + i;
        float4 u = {};
        if (row < n) {
            u = load_biased(src, bias, row, col);
            // RoPE applies only to the first 64 channels of the unsplit projection.
            if (blockIdx.y == 0) {
                int offset = row * 32 + col / 2;
                float2 c = *reinterpret_cast<const float2*>(cos + offset);
                float2 s = *reinterpret_cast<const float2*>(sin + offset);
                u = make_float4(u.x * c.x - u.y * s.x, u.x * s.x + u.y * c.x,
                                u.z * c.y - u.w * s.y, u.z * s.y + u.w * c.y);
            }
        }
        // Skew each row to avoid shared-memory bank conflicts on the transpose.
        float* dst = tile + col * (Rows + 4) + i;
        dst[0] = u.x;
        dst[Rows + 4] = u.y;
        dst[2 * (Rows + 4)] = u.z;
        dst[3 * (Rows + 4)] = u.w;
    }
}
}  // namespace

// Each block owns one head and 64 consecutive query rows. Keep only a tile
// of logits and each row's running maximum, normalization and weighted sum.
extern "C" __global__ void dit_attention_f32(
    float* out, const float* q, const float* qb, const float* k, const float* kb,
    const float* v, const float* vb, const float* cos, const float* sin, int n, int skip) {
    __shared__ __align__(16) float qs[Width * (Queries + 4)];
    __shared__ __align__(16) float kv[Width * (Keys + 4)];
    int base = blockIdx.x * Queries + skip;
    int head = blockIdx.y * Width;
    // Guidance shares biases and positions, never keys or values.
    int offset = blockIdx.z * n * Hidden;
    q += offset;
    k += offset;
    v += offset;
    out += blockIdx.z * (n - skip) * Hidden;
    int first = threadIdx.x / 8 * 4;
    int col = threadIdx.x % 8 * 4;
    load_tile<Queries>(qs, q + head, qb + head, base, n, cos, sin);
    float accum[4][8] = {};
    float hi[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float sum[4] = {};

    for (int start = 0; start < n; start += Keys) {
        load_tile<Keys>(kv, k + head, kb + head, start, n, cos, sin);
        __syncthreads();
        float p[4][4] = {};
        #pragma unroll 4
        for (int d = 0; d < Width; ++d) {
            float4 a = *reinterpret_cast<float4*>(qs + d * (Queries + 4) + first);
            float4 b = *reinterpret_cast<float4*>(kv + d * (Keys + 4) + col);
            float av[] = {a.x, a.y, a.z, a.w};
            float bv[] = {b.x, b.y, b.z, b.w};
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) p[r][c] += av[r] * bv[c];
            }
        }
        __syncthreads();
        // Reuse the key tile for values while applying online softmax.
        #pragma unroll
        for (int i = threadIdx.x; i < Keys * 16; i += 128) {
            int row = start + i / 16;
            reinterpret_cast<float4*>(kv)[i] = row < n
                ? load_biased(v, vb, row, head + i % 16 * 4)
                : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float m = hi[r];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                p[r][c] = start + col + c < n ? p[r][c] * 0.125f : -FLT_MAX;
                m = fmaxf(m, p[r][c]);
            }
            #pragma unroll
            for (int i = 4; i > 0; i /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, i, 8));
            float scale = expf(hi[r] - m);
            hi[r] = m;
            sum[r] *= scale;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                p[r][c] = expf(p[r][c] - m);
                sum[r] += p[r][c];
            }
            #pragma unroll
            for (int c = 0; c < 8; ++c) accum[r][c] *= scale;
        }
        __syncthreads();
        #pragma unroll 2
        for (int lane = 0; lane < 8; ++lane) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float* row = kv + (4 * lane + j) * Width + col;
                float4 a = *reinterpret_cast<float4*>(row);
                float4 b = *reinterpret_cast<float4*>(row + 32);
                float values[] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float w = __shfl_sync(0xffffffff, p[r][j], lane, 8);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) accum[r][c] += w * values[c];
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float denom = sum[r];
        #pragma unroll
        for (int i = 4; i > 0; i /= 2) denom += __shfl_xor_sync(0xffffffff, denom, i, 8);
        float inv = 1.f / denom;
        int row = base + first + r;
        if (row < n) {
            #pragma unroll
            for (int j = 0; j < 8; j += 4) {
                float* dst = out + (row - skip) * Hidden + head + col + j * 8;
                *reinterpret_cast<float4*>(dst) = make_float4(
                    accum[r][j] * inv, accum[r][j + 1] * inv,
                    accum[r][j + 2] * inv, accum[r][j + 3] * inv);
            }
        }
    }
}

// Each row has a whole number of 256-thread blocks, with no padding.
extern "C" __global__ void dit_gelu_f32(float* out, const float* z, const float* bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = z[i] + bias[i % 2048];
    float cube = x * x * x;
    out[i] = 0.5f * x * (1.f + tanhf(0.7978845608f * (x + 0.044715f * cube)));
}

extern "C" __global__ void dit_residual_f32(float* out, const float* z, const float* bias,
                                            const float* gate, const float* residual) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int c = i % 1024;
    // Preserve the separate rounding of Candle's gate multiplication and addition.
    out[i] = residual[i] + __fmul_rn(gate[c], z[i] + bias[c]);
}

// Each block generates 128 original-rate samples. The extra 11 interpolation
// positions are the left and right support of the 12-tap decimation filter.
extern "C" __global__ void snake_f32(
    float* out, const float* x, const float* up, const float* down,
    const float* alpha, const float* inverse_beta, int length, int channels) {
    constexpr int tile = 128;
    __shared__ float filtered[2 * tile + 11];
    int base = blockIdx.x * tile;
    int row = blockIdx.y;
    int ch = row % channels;
    int tid = threadIdx.x;
    x += row * length;
    // The transposed FIR has stride two. Removing five replicated samples
    // and five samples of delay shifts its index by 15 - 2 * 5.
    for (int i = tid; i < 2 * tile + 11; i += tile) {
        int t = min(max(2 * base + i - 5, 0), 2 * length - 1);
        int pos = t + 5;
        float y = 0.f;
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
            int k = (pos & 1) + 2 * j;
            int s = min(max(pos / 2 - j, 0), length - 1);
            y += __fmul_rn(x[s], up[k]);
        }
        y *= 2.f;
        float a = sinf(y * alpha[ch]);
        filtered[i] = y + __fmul_rn(a * a, inverse_beta[ch]);
    }
    __syncthreads();
    if (base + tid < length) {
        float y = 0.f;
        #pragma unroll
        for (int j = 0; j < 12; ++j) y += filtered[2 * tid + j] * down[j];
        out[row * length + base + tid] = y;
    }
}

// HiFi-GAN residual layers and DiT position convolutions share stride one
// and odd, centered filters. The latter use groups of 64 channels. Each
// warp accumulates 8 output channels at 128 consecutive sample positions.
// Stage 8 input channels (including the dilation halo) at a time, so there
// the kernel writes channel-major output without a global window buffer.
namespace {
template<int K, bool Position>
__device__ void centered_conv(float* out, const float* x, const float* weight, const float* bias,
                             int n, int channels, int dilation) {
    constexpr int Tile = 128;
    constexpr int Span = Tile + (Position ? 1 : 5) * (K - 1);
    constexpr int Batch = 8;
    __shared__ float samples[Batch][Span];
    __shared__ float filters[32][Batch * K];
    int base = blockIdx.x * Tile;
    int first = blockIdx.y * 32;
    int inputs = Position ? 64 : channels;
    int start = Position ? first / 64 * 64 : 0;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    float acc[8][4] = {};
    for (int group = 0; group < inputs; group += Batch) {
        for (int i = threadIdx.x; i < Batch * Span; i += blockDim.x) {
            int c = i / Span, t = i % Span;
            int pos = base + t - dilation * (K / 2);
            float a = unsigned(pos) < unsigned(n) ? x[(start + group + c) * n + pos] : 0.f;
            samples[c][t] = Position || a >= 0.f ? a : a * 0.1f;
        }
        for (int i = threadIdx.x; i < min(channels, 32) * Batch * K; i += blockDim.x) {
            int c = i / (Batch * K), p = i % (Batch * K);
            filters[c][p] = weight[((first + c) * inputs + group) * K + p];
        }
        __syncthreads();
        #pragma unroll 2
        for (int c = 0; c < Batch; ++c) {
            #pragma unroll
            for (int j = 0; j < K; ++j) {
                float values[4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) values[t] = samples[c][lane + 32 * t + dilation * j];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    float w = filters[warp * 8 + r][c * K + j];
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) acc[r][t] += values[t] * w;
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int c = first + warp * 8 + r;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            int pos = base + lane + 32 * t;
            if (pos < n) out[c * n + pos] = acc[r][t] + bias[c];
        }
    }
}
}  // namespace

#define HIFIGAN_CONV(K)                                                                        \
extern "C" __global__ void hifigan_conv##K##_f32(                                              \
    float* out, const float* x, const float* w, const float* b, int n, int c, int dilation) {  \
    centered_conv<K, false>(out, x, w, b, n, c, dilation);                                     \
}
HIFIGAN_CONV(3)
HIFIGAN_CONV(7)
HIFIGAN_CONV(11)
#undef HIFIGAN_CONV

extern "C" __global__ void dit_position_f32(
    float* out, const float* x, const float* w, const float* b, int n) {
    centered_conv<31, true>(out, x, w, b, n, 1024, 1);
}
