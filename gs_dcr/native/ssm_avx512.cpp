// FP32 selective state space recurrence for the 12-asset, width-8, two-state model.
#include <immintrin.h>
using Paths = __m512;
extern "C" Paths _ZGVeN16v_expf(Paths);
extern "C" Paths _ZGVeN16v_log1pf(Paths);
static inline Paths broadcast(float x) { return _mm512_set1_ps(x); }
static inline Paths silu(Paths x) {
    return x / (broadcast(1) + _ZGVeN16v_expf(-x));
}
template <int outputs>
static inline void linear(const Paths* x, Paths* y, const float* weight, const float* bias) {
    for (int out = 0; out < outputs; ++out) {
        Paths v = broadcast(bias[out]);
        for (int k = 0; k < 8; ++k)
            v = _mm512_fmadd_ps(x[k], broadcast(weight[out * 8 + k]), v);
        y[out] = v;
    }
}
extern "C" void ssm_ddim(int n, float* z, const float* initial, const float* noise_weight,
                         const float* gate_weight, const float* gate_bias, const float* conv,
                         const float* conv_bias, const float* select_weight, const float* select_bias,
                         const float* rate, const float* skip, const float* head,
                         float head_bias, float alpha, float beta) {
    constexpr int assets = 12, width = 8, lanes = 16;
    for (int base = 0; base < n; base += lanes) {
        Paths noisy[assets], input[assets][width];
        alignas(64) float values[lanes];
        for (int asset = 0; asset < assets; ++asset) {
            for (int p = 0; p < lanes; ++p)
                values[p] = base + p < n ? z[(base + p) * assets + asset] : 0;
            noisy[asset] = _mm512_load_ps(values);
        }
        for (int step = 0; step < 6; ++step) {
            Paths state[width][2] = {};
            for (int asset = 0; asset < assets; ++asset) {
                Paths gate[width], hidden[width], selected[12];
                for (int k = 0; k < width; ++k) {
                    input[asset][k] = _mm512_fmadd_ps(noisy[asset], broadcast(noise_weight[k]),
                        broadcast(initial[(step * assets + asset) * width + k]));
                    Paths v = broadcast(conv_bias[k]);
                    for (int tap = 0; tap < 3; ++tap)
                        if (asset + tap >= 2)
                            v = _mm512_fmadd_ps(input[asset + tap - 2][k], broadcast(conv[k * 3 + tap]), v);
                    hidden[k] = silu(v);
                }
                linear<8>(input[asset], gate, gate_weight, gate_bias);
                linear<12>(hidden, selected, select_weight, select_bias);
                Paths velocity = broadcast(head_bias);
                for (int k = 0; k < width; ++k) {
                    // Clamping before softplus avoids overflow above the final delta cap.
                    Paths delta = _mm512_min_ps(broadcast(2),
                        _ZGVeN16v_log1pf(_ZGVeN16v_expf(_mm512_min_ps(selected[k],broadcast(2)))));
                    Paths y = broadcast(skip[k]) * hidden[k];
                    for (int s = 0; s < 2; ++s) {
                        Paths decay = _ZGVeN16v_expf(-delta * broadcast(rate[k * 2 + s]));
                        Paths innovation = (delta * hidden[k]) * selected[width + s];
                        state[k][s] = _mm512_fmadd_ps(decay, state[k][s], innovation);
                        y = _mm512_fmadd_ps(state[k][s], selected[width + 2 + s], y);
                    }
                    Paths token = _mm512_fmadd_ps(silu(gate[k]), y, input[asset][k]);
                    velocity = _mm512_fmadd_ps(token, broadcast(head[k]), velocity);
                }
                noisy[asset] = _mm512_fmadd_ps(broadcast(beta), velocity, broadcast(alpha) * noisy[asset]);
            }
        }
        for (int asset = 0; asset < assets; ++asset) {
            _mm512_store_ps(values,noisy[asset]);
            for (int p = 0; p < lanes && base + p < n; ++p)
                z[(base + p) * assets + asset] = values[p];
        }
    }
}
