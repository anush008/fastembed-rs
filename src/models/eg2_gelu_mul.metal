// EG2's MLP activation, `gelu_tanh(gate) * up`, in one pass.
//
// One thread per element of two contiguous tensors of the same shape. Both values are read as
// float, the PyTorch tanh approximation of GELU is computed in float and rounded once to T,
// where candle's `gelu` then `mul` round twice and write the [T, intermediate] gate output
// back to memory in between.
#include <metal_stdlib>
using namespace metal;

template <typename T>
METAL_FUNC void gelu_mul(
    constant uint &n,
    device const T *gate,
    device const T *up,
    device T *dst,
    uint i
) {
    if (i >= n) {
        return;
    }
    const float g = static_cast<float>(gate[i]);
    const float u = static_cast<float>(up[i]);
    // Clamp before tanh: Metal's tanh overflows exp(2x) for large x and
    // returns NaN; tanh(+/-10) is already +/-1.0 in f32.
    const float x = clamp(0.7978845608028654f * (g + 0.044715f * g * g * g), -10.0f, 10.0f);
    dst[i] = static_cast<T>(0.5f * g * (1.0f + tanh(x)) * u);
}

#define GELU_MUL(NAME, T)                                   \
kernel void NAME(                                           \
    constant uint &n,                                       \
    device const T *gate,                                   \
    device const T *up,                                     \
    device T *dst,                                          \
    uint i [[ thread_position_in_grid ]]                    \
) {                                                         \
    gelu_mul<T>(n, gate, up, dst, i);                       \
}

GELU_MUL(gelu_mul_f32, float)
GELU_MUL(gelu_mul_f16, half)
#if defined(__HAVE_BFLOAT__)
GELU_MUL(gelu_mul_bf16, bfloat)
#endif
