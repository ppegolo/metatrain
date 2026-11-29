// Chain of CG iterations of one feature group (see node.py), fp32 SIMT, no shared memory
// so that L1 holds the weights:
//
//     Y = X + P W_out,  P = r^2 U U,  U = X W_in,  r^2 = 1 / (mean X^2 + eps)
//
// X [N, R = d * d, K = 64], hidden width K2 = 128. A group of AT atoms (RT = AT * R
// rows) is served by 16 lanes (two groups per warp). Lane l keeps its rows' channels
// 4l..4l+3 ("x layout") and computes hidden channels 8l..8l+7 of all rows, so the d x d
// products are local; in the second GEMM lane l computes output channels 8 (l % 8)..
// over half of the hidden channels. Operands are broadcast with shuffles.

#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

constexpr unsigned FULL = 0xffffffffu;

__device__ __forceinline__ void load8(const float* p, float (&w)[8]) {
    float4 a = __ldg(reinterpret_cast<const float4*>(p));
    float4 b = __ldg(reinterpret_cast<const float4*>(p) + 1);
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
}

__device__ __forceinline__ float group_sum(float v) {
#pragma unroll
    for (int o = 8; o > 0; o /= 2) v += __shfl_xor_sync(FULL, v, o, 16);
    return v;
}

template <int R, int AT>
__device__ __forceinline__ void load_x(const float* __restrict__ X, int a0, int n_atoms, int l, float (&x)[AT * R][4]) {
#pragma unroll
    for (int r = 0; r < AT * R; ++r) {
        const int a = a0 + r / R;
        float4 v = a < n_atoms ? __ldg(reinterpret_cast<const float4*>(X + ((size_t)a * R + r % R) * 64 + 4 * l))
                               : make_float4(0.f, 0.f, 0.f, 0.f);
        x[r][0] = v.x; x[r][1] = v.y; x[r][2] = v.z; x[r][3] = v.w;
    }
}

template <int R, int AT>
__device__ __forceinline__ void store_x(float* __restrict__ X, int a0, int n_atoms, int l, const float (&x)[AT * R][4]) {
#pragma unroll
    for (int r = 0; r < AT * R; ++r) {
        const int a = a0 + r / R;
        if (a < n_atoms)
            *reinterpret_cast<float4*>(X + ((size_t)a * R + r % R) * 64 + 4 * l) = make_float4(x[r][0], x[r][1], x[r][2], x[r][3]);
    }
}

// acc[r][j] = sum_k x[r][k] W[k][8l + j] with x in x layout, W [64][128]
template <int RT>
__device__ __forceinline__ void gemm_k(const float (&x)[RT][4], const float* __restrict__ W, int l, float (&acc)[RT][8]) {
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[r][j] = 0.0f;
    float wn[4][8];
#pragma unroll
    for (int c = 0; c < 4; ++c) load8(W + c * 128 + 8 * l, wn[c]);
#pragma unroll 1
    for (int s = 0; s < 16; ++s) {
        float w[4][8];
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int j = 0; j < 8; ++j) w[c][j] = wn[c][j];
        if (s < 15) {
#pragma unroll
            for (int c = 0; c < 4; ++c) load8(W + (4 * s + 4 + c) * 128 + 8 * l, wn[c]);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                const float v = __shfl_sync(FULL, x[r][c], s, 16);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[r][j] = fmaf(v, w[c][j], acc[r][j]);
            }
    }
}

// z[r][o] = sum_h p[r][h] W[h][8 (l % 8) + o] with p in hidden layout (lane l holds
// h = 8l..8l+7), W [128][64]; lanes l and l ^ 8 end with the same sums
template <int RT>
__device__ __forceinline__ void gemm_h(const float (&p)[RT][8], const float* __restrict__ W, int l, float (&z)[RT][8]) {
    const int ob = l % 8, s0 = 8 * (l / 8);
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int o = 0; o < 8; ++o) z[r][o] = 0.0f;
#pragma unroll 1
    for (int s = s0; s < s0 + 8; ++s) {
        // hidden channels 8s..8s+7, held by lane s
#pragma unroll
        for (int jh = 0; jh < 8; jh += 4) {
            float w[4][8];
#pragma unroll
            for (int c = 0; c < 4; ++c) load8(W + (8 * s + jh + c) * 64 + 8 * ob, w[c]);
#pragma unroll
            for (int c = 0; c < 4; ++c)
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    const float v = __shfl_sync(FULL, p[r][jh + c], s, 16);
#pragma unroll
                    for (int o = 0; o < 8; ++o) z[r][o] = fmaf(v, w[c][o], z[r][o]);
                }
        }
    }
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int o = 0; o < 8; ++o) z[r][o] += __shfl_xor_sync(FULL, z[r][o], 8, 16);
}

// x[r][q] += z[r][4l + q], with z in output layout (lane l: channels 8 (l % 8)..)
template <int RT>
__device__ __forceinline__ void add_output(const float (&z)[RT][8], int l, float (&x)[RT][4]) {
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float lo = __shfl_sync(FULL, z[r][q], l / 2, 16);
            const float hi = __shfl_sync(FULL, z[r][4 + q], l / 2, 16);
            x[r][q] += l % 2 ? hi : lo;
        }
}

template <int D, int AT>
__device__ __forceinline__ void inverse_ms(const float (&x)[AT * D * D][4], float eps, float (&r2)[AT]) {
    constexpr int R = D * D;
#pragma unroll
    for (int b = 0; b < AT; ++b) {
        float ss = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int q = 0; q < 4; ++q) ss = fmaf(x[b * R + r][q], x[b * R + r][q], ss);
        r2[b] = 1.0f / (group_sum(ss) / (R * 64) + eps);
    }
}

template <int D, int AT>
__device__ __forceinline__ void square(float (&u)[AT * D * D][8], const float (&r2)[AT]) {
    // u <- r^2 u u, in place
    constexpr int R = D * D;
#pragma unroll
    for (int b = 0; b < AT; ++b)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float p[R];
#pragma unroll
            for (int i = 0; i < D; ++i)
#pragma unroll
                for (int m = 0; m < D; ++m) {
                    float v = 0.0f;
#pragma unroll
                    for (int q = 0; q < D; ++q) v = fmaf(u[b * R + i * D + q][j], u[b * R + q * D + m][j], v);
                    p[i * D + m] = r2[b] * v;
                }
#pragma unroll
            for (int r = 0; r < R; ++r) u[b * R + r][j] = p[r];
        }
}

// NT iterations; Xs[t] receives the input of iteration t > 0, Y the output
template <int D, int AT>
__global__ void __launch_bounds__(128, 3) cg_chain_forward_kernel(
    const float* __restrict__ X, const float* __restrict__ W_in, const float* __restrict__ W_out,
    float* __restrict__ Xs, float* __restrict__ Y, int n_atoms, int NT, float eps
) {
    constexpr int RT = AT * D * D;
    const int l = threadIdx.x % 16;
    const int a0 = (blockIdx.x * 8 + threadIdx.x / 16) * AT;
    float x[RT][4];
    load_x<D * D, AT>(X, a0, n_atoms, l, x);
#pragma unroll 1
    for (int t = 0; t < NT; ++t) {
        // the input of the iteration is reloaded for the residual, so that it does not
        // occupy registers during the GEMMs
        const float* x_in = X;
        if (t > 0) {
            x_in = Xs + (size_t)t * n_atoms * D * D * 64;
            store_x<D * D, AT>(Xs + (size_t)t * n_atoms * D * D * 64, a0, n_atoms, l, x);
        }
        float r2[AT];
        inverse_ms<D, AT>(x, eps, r2);
        float u[RT][8];
        gemm_k<RT>(x, W_in + t * 64 * 128, l, u);
        square<D, AT>(u, r2);
        float z[RT][8];
        gemm_h<RT>(u, W_out + t * 128 * 64, l, z);
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            const int a = a0 + r / (D * D);
            float4 v = a < n_atoms ? *reinterpret_cast<const float4*>(x_in + ((size_t)a * D * D + r % (D * D)) * 64 + 4 * l)
                                   : make_float4(0.f, 0.f, 0.f, 0.f);
            x[r][0] = v.x; x[r][1] = v.y; x[r][2] = v.z; x[r][3] = v.w;
        }
        add_output<RT>(z, l, x);
    }
    store_x<D * D, AT>(Y, a0, n_atoms, l, x);
}

// gradient through NT iterations: dX from dL/dY = Gy, with the inputs X (iteration 0)
// and Xs[t] (t > 0) of the forward pass and the transposed weights
template <int D, int AT>
__global__ void __launch_bounds__(128, 2) cg_chain_backward_kernel(
    const float* __restrict__ X, const float* __restrict__ Xs, const float* __restrict__ Gy,
    const float* __restrict__ W_in, const float* __restrict__ W_in_t, const float* __restrict__ W_out_t,
    float* __restrict__ dX, int n_atoms, int NT, float eps
) {
    constexpr int R = D * D, RT = AT * R;
    const int l = threadIdx.x % 16;
    const int a0 = (blockIdx.x * 8 + threadIdx.x / 16) * AT;
    float g[RT][4];
    load_x<R, AT>(Gy, a0, n_atoms, l, g);
#pragma unroll 1
    for (int tt = 0; tt < NT; ++tt) {
        const int t = NT - 1 - tt;
        const float* x_in = t == 0 ? X : Xs + (size_t)t * n_atoms * R * 64;
        float r2[AT];
        float u[RT][8];
        {
            float x[RT][4];
            load_x<R, AT>(x_in, a0, n_atoms, l, x);
            inverse_ms<D, AT>(x, eps, r2);
            gemm_k<RT>(x, W_in + t * 64 * 128, l, u);
        }
        float gw[RT][8];
        gemm_k<RT>(g, W_out_t + t * 64 * 128, l, gw);
        // gw <- dU = r^2 (GW U^T + U^T GW), and c = -2 r^4 sum(GW * U U) / (R K)
        float c[AT];
#pragma unroll
        for (int b = 0; b < AT; ++b) {
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float du[R];
#pragma unroll
                for (int i = 0; i < D; ++i)
#pragma unroll
                    for (int m = 0; m < D; ++m) {
                        float p = 0.0f, d = 0.0f;
#pragma unroll
                        for (int q = 0; q < D; ++q) {
                            p = fmaf(u[b * R + i * D + q][j], u[b * R + q * D + m][j], p);
                            d = fmaf(gw[b * R + i * D + q][j], u[b * R + m * D + q][j], d);
                            d = fmaf(u[b * R + q * D + i][j], gw[b * R + q * D + m][j], d);
                        }
                        s = fmaf(gw[b * R + i * D + m][j], p, s);
                        du[i * D + m] = r2[b] * d;
                    }
#pragma unroll
                for (int r = 0; r < R; ++r) gw[b * R + r][j] = du[r];
            }
            c[b] = -2.0f * r2[b] * r2[b] * group_sum(s) / (R * 64);
        }
        float z[RT][8];
        gemm_h<RT>(gw, W_in_t + t * 128 * 64, l, z);
        add_output<RT>(z, l, g);
        float x[RT][4];
        load_x<R, AT>(x_in, a0, n_atoms, l, x);
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int q = 0; q < 4; ++q) g[r][q] = fmaf(c[r / R], x[r][q], g[r][q]);
    }
    store_x<R, AT>(dX, a0, n_atoms, l, g);
}

template <int D, int AT>
void launch(torch::Tensor X, torch::Tensor W_in, torch::Tensor W_out, torch::Tensor Xs, torch::Tensor Y, double eps) {
    const int n_atoms = X.size(0);
    const int blocks = ((n_atoms + AT - 1) / AT + 7) / 8;
    cg_chain_forward_kernel<D, AT><<<blocks, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        X.data_ptr<float>(), W_in.data_ptr<float>(), W_out.data_ptr<float>(), Xs.data_ptr<float>(),
        Y.data_ptr<float>(), n_atoms, W_in.size(0), (float)eps
    );
}

template <int D, int AT>
void launch_backward(torch::Tensor X, torch::Tensor Xs, torch::Tensor G, torch::Tensor W_in, torch::Tensor W_in_t,
                     torch::Tensor W_out_t, torch::Tensor dX, double eps) {
    const int n_atoms = X.size(0);
    const int blocks = ((n_atoms + AT - 1) / AT + 7) / 8;
    cg_chain_backward_kernel<D, AT><<<blocks, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        X.data_ptr<float>(), Xs.data_ptr<float>(), G.data_ptr<float>(), W_in.data_ptr<float>(),
        W_in_t.data_ptr<float>(), W_out_t.data_ptr<float>(), dX.data_ptr<float>(), n_atoms, W_in.size(0), (float)eps
    );
}

// X [N, d, d, 64], W_in [NT, 64, 128], W_out [NT, 128, 64]; Xs [NT, N, d, d, 64] receives
// the inputs of the iterations t > 0
void forward(torch::Tensor X, torch::Tensor W_in, torch::Tensor W_out, torch::Tensor Xs, torch::Tensor Y, double eps) {
    if (X.size(1) == 3) launch<3, 1>(X, W_in, W_out, Xs, Y, eps);
    else launch<1, 4>(X, W_in, W_out, Xs, Y, eps);
}

void backward(torch::Tensor X, torch::Tensor Xs, torch::Tensor G, torch::Tensor W_in, torch::Tensor W_in_t,
              torch::Tensor W_out_t, torch::Tensor dX, double eps) {
    if (X.size(1) == 3) launch_backward<3, 1>(X, Xs, G, W_in, W_in_t, W_out_t, dX, eps);
    else launch_backward<1, 4>(X, Xs, G, W_in, W_in_t, W_out_t, dX, eps);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward);
    m.def("backward", &backward);
}
