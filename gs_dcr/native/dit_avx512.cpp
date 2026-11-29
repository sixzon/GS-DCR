// FP32 DDIM sampling for the fixed 12-asset AssetDiT.
// Each SIMD lane carries a separate scenario, including in LayerNorm and softmax.
#include <cmath>
#include <immintrin.h>

using Paths = __m512;
constexpr int assets = 12;
constexpr int width = 24;
constexpr int head_width = 8;
constexpr int lanes = 16;

static inline Paths broadcast(float value) { return _mm512_set1_ps(value); }
static inline Paths madd(Paths x, Paths y, Paths z) { return _mm512_fmadd_ps(x, y, z); }
// Vector math functions exported by glibc's libmvec.
extern "C" Paths _ZGVeN16v_expf(Paths);
extern "C" Paths _ZGVeN16v_erff(Paths);

template <int inputs, int outputs>
static inline void linear(const Paths* x, Paths* y, const float* weights,
                          const float* bias) {
    static_assert(outputs % 4 == 0);
    // Four independent accumulators reuse an input vector from all 16 scenarios.
    for (int j = 0; j < outputs; j += 4) {
        Paths a = broadcast(bias[j]), b = broadcast(bias[j + 1]);
        Paths c = broadcast(bias[j + 2]), d = broadcast(bias[j + 3]);
        for (int k = 0; k < inputs; ++k) {
            Paths v = x[k];
            a = madd(v, broadcast(weights[j * inputs + k]), a);
            b = madd(v, broadcast(weights[(j + 1) * inputs + k]), b);
            c = madd(v, broadcast(weights[(j + 2) * inputs + k]), c);
            d = madd(v, broadcast(weights[(j + 3) * inputs + k]), d);
        }
        y[j] = a;
        y[j + 1] = b;
        y[j + 2] = c;
        y[j + 3] = d;
    }
}

static inline void adaptive_norm(const Paths* x, Paths* y,
                                 const float* scale, const float* bias) {
    Paths mean = broadcast(0), variance = broadcast(0);
    for (int k = 0; k < width; ++k) mean += x[k];
    mean *= broadcast(1.f / width);
    for (int k = 0; k < width; ++k) {
        y[k] = x[k] - mean;
        variance = madd(y[k], y[k], variance);
    }
    Paths inverse_sd = broadcast(1) / _mm512_sqrt_ps(
        madd(variance, broadcast(1.f / width), broadcast(1e-5f)));
    for (int k = 0; k < width; ++k)
        y[k] = madd(y[k] * inverse_sd, broadcast(scale[k] + 1.f), broadcast(bias[k]));
}

static inline void attend(const Paths (&qkv)[assets][3 * width], int asset,
                          Paths* output) {
    for (int head = 0; head < 3; ++head) {
        int offset = head * head_width;
        Paths scores[assets], maximum = broadcast(-1e20f), total = broadcast(0);
        for (int other = 0; other < assets; ++other) {
            Paths dot = broadcast(0);
            for (int k = 0; k < head_width; ++k)
                dot = madd(qkv[asset][offset + k], qkv[other][width + offset + k], dot);
            scores[other] = dot * broadcast(.3535533905932738f);
            maximum = _mm512_max_ps(maximum, scores[other]);
        }
        for (int other = 0; other < assets; ++other) {
            scores[other] = _ZGVeN16v_expf(scores[other] - maximum);
            total += scores[other];
        }
        Paths inverse_total = broadcast(1) / total;
        for (int k = 0; k < head_width; ++k) {
            Paths sum = broadcast(0);
            for (int other = 0; other < assets; ++other)
                sum = madd(scores[other], qkv[other][2 * width + offset + k], sum);
            output[offset + k] = sum * inverse_total;
        }
    }
}

extern "C" void ddim(int n, float* z, const float* intercept, const float* noise_weight,
                     const float* modulation, const float* qkv_weight, const float* qkv_bias,
                     const float* attention_weight, const float* attention_bias,
                     const float* ff1, const float* ff1_bias, const float* ff2,
                     const float* ff2_bias, const float* head, float head_bias,
                     float alpha, float beta) {
    for (int first = 0; first < n; first += lanes) {
        Paths noisy[assets], hidden[assets][width], qkv[assets][3 * width];
        Paths normalized[width], attention[width], projected[width], expanded[2 * width];
        alignas(64) float lane[lanes];
        for (int asset = 0; asset < assets; ++asset) {
            for (int p = 0; p < lanes; ++p)
                lane[p] = first + p < n ? z[(first + p) * assets + asset] : 0;
            noisy[asset] = _mm512_load_ps(lane);
        }
        for (int step = 0; step < 6; ++step) {
            const float* condition = modulation + step * 4 * width;
            for (int asset = 0; asset < assets; ++asset) {
                for (int k = 0; k < width; ++k)
                    hidden[asset][k] = madd(noisy[asset], broadcast(noise_weight[k]),
                                            broadcast(intercept[asset * width + k]));
                adaptive_norm(hidden[asset], normalized, condition, condition + width);
                linear<width, 3 * width>(normalized, qkv[asset], qkv_weight, qkv_bias);
            }
            for (int asset = 0; asset < assets; ++asset) {
                attend(qkv, asset, attention);
                linear<width, width>(attention, projected, attention_weight, attention_bias);
                for (int k = 0; k < width; ++k) hidden[asset][k] += projected[k];
                adaptive_norm(hidden[asset], normalized, condition + 2 * width, condition + 3 * width);
                linear<width, 2 * width>(normalized, expanded, ff1, ff1_bias);
                for (int k = 0; k < 2 * width; ++k)
                    expanded[k] = (broadcast(.5f) * expanded[k]) *
                        (broadcast(1) + _ZGVeN16v_erff(expanded[k] * broadcast(.7071067811865475f)));
                linear<2 * width, width>(expanded, projected, ff2, ff2_bias);
                Paths velocity = broadcast(head_bias);
                for (int k = 0; k < width; ++k)
                    velocity = madd(hidden[asset][k] + projected[k], broadcast(head[k]), velocity);
                noisy[asset] = madd(broadcast(beta), velocity, broadcast(alpha) * noisy[asset]);
            }
        }
        for (int asset = 0; asset < assets; ++asset) {
            _mm512_store_ps(lane, noisy[asset]);
            for (int p = 0; p < lanes && first + p < n; ++p)
                z[(first + p) * assets + asset] = lane[p];
        }
    }
}
