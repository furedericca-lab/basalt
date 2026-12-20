// The Nano encoder's activation planes and native projections, exercised without a checkpoint.
#pragma once

#include "basalt/kernels/elementwise.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "kernel_test.hpp"

#include <cublas_v2.h>

#include <array>

namespace basalt::models::mistral5::kernel_test {

namespace mx = basalt::prefill::mxfp8;

inline uint16_t vision_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return static_cast<uint16_t>(u >> 16);
}

inline bool vision_mxfp8_activations() {
    constexpr int n = 3, W = 2048, F = 6144;
    constexpr uint8_t codes[]{126, 254, 56, 192, 48, 1, 129, 0};
    const size_t act_bytes = mx::act_bytes(n, F);
    auto* planes = zeros<uint8_t>(act_bytes);
    std::vector<uint16_t> x((size_t) n * W);
    std::vector<uint8_t> want(mx::act_bytes(n, W));
    for (int i = 0; i < n * W; ++i) {
        const int e = (i / 32) % 11 - 8;
        const uint8_t code = codes[(i + i / W) % 8];
        x[i] = vision_bf16_bits(std::ldexp(e4m3(code), e));
        want[i] = code;
        want[(size_t) n * W + i / 32] = static_cast<uint8_t>(e + 127);
    }
    auto* d_x = dev(x);
    v_bf16_mxfp8(d_x, n, W, planes, nullptr);
    bool ok = host(planes, want.size()) == want;

    // Independently compute norms and SwiGLU in double precision. Compare after the GPU's documented FP8 rounding.
    const auto check_act = [&](int width, const std::vector<double>& ref, const char* name) {
        const auto b = host(planes, mx::act_bytes(n, width));
        std::vector<float> got(ref.size());
        for (size_t i = 0; i < ref.size(); ++i)
            got[i] = std::ldexp(e4m3(b[i]), static_cast<int>(b[(size_t) n * width + i / 32]) - 127);
        report_error(name, got, ref);
        return std::all_of(got.begin(), got.end(), [](float v) { return std::isfinite(v); })
            && rel_err(got, ref, .02) < .08;
    };
    auto nf = rnd((size_t) n * W, -2, 2, 88);
    auto norm = rnd(W, .5, 1.5, 89);
    auto* d_nf = dev(nf);
    auto* d_norm = dev(norm);
    v_rms_mxfp8(d_nf, d_norm, n, W, 1e-5f, planes, nullptr);
    std::vector<double> ref(nf.size());
    for (int r = 0; r < n; ++r) {
        double sum = 0.;
        for (int i = 0; i < W; ++i) sum += (double) nf[r * W + i] * nf[r * W + i];
        const double inv = 1. / std::sqrt(sum / W + 1e-5);
        for (int i = 0; i < W; ++i) ref[r * W + i] = nf[r * W + i] * inv * norm[i];
    }
    ok = check_act(W, ref, "vision MXFP8 RMS") && ok;

    auto gu = rnd((size_t) n * 2 * F, -3, 3, 90);
    auto* d_gu = dev(gu);
    v_swiglu_mxfp8(d_gu, n, F, planes, nullptr);
    ref.resize((size_t) n * F);
    for (int r = 0; r < n; ++r)
        for (int i = 0; i < F; ++i) {
            const double g = gu[(size_t) r * 2 * F + i];
            ref[(size_t) r * F + i] = g * sig(g) * gu[(size_t) r * 2 * F + F + i];
        }
    ok = check_act(F, ref, "vision MXFP8 SwiGLU") && ok;
    cudaFree(d_gu);
    cudaFree(d_norm);
    cudaFree(d_nf);
    cudaFree(d_x);
    cudaFree(planes);
    return ok;
}

inline bool vision_mxfp8_products() {
    constexpr int W = 2048, F = 6144;
    struct Shape { int rows, out, in; };
    // QKV, attention output (one full tile plus a tail), gate/up and down.
    const Shape shapes[]{{4, 3 * W, W}, {129, W, W}, {5, 2 * F, W}, {3, W, F}};
    bool ok = true;
    for (const auto [rows, out, in] : shapes) {
        const size_t stride = (size_t) (in / 128) * 132;
        const std::array cols{0, 32, 127, 128, in / 2, in / 2 + 31, in - 1};
        std::vector<uint8_t> weights((size_t) out * stride);
        Rng rng(174);
        for (int m = 0; m < out; ++m)
            for (int g = 0; g < in / 128; ++g) {
                auto* b = weights.data() + m * stride + (size_t) g * 132;
                for (int i = 0; i < 4; ++i) b[i] = static_cast<uint8_t>(114 + rng.next() % 7);
                for (int i = 0; i < 128; ++i) {
                    const auto r = rng.next();
                    b[4 + i] = static_cast<uint8_t>((r & 0x80) | (r % 80));
                }
            }
        std::vector<uint16_t> x((size_t) rows * in);
        for (int r = 0; r < rows; ++r)
            for (size_t i = 0; i < cols.size(); ++i)
                x[(size_t) r * in + cols[i]] = vision_bf16_bits(std::ldexp((i & 1 ? -1.f : 1.f) * 448.f, (r + static_cast<int>(i)) % 7 - 9));
        auto* d_w = dev(weights);
        auto* d_x = dev(x);
        auto* d_a = zeros<uint8_t>(mx::act_bytes(rows, in));
        const size_t count = (size_t) rows * out;
        const int guard = 32;
        auto* d_y = zeros<float>(count + guard);
        auto* d_res = dev(std::vector<float>(count, 0.5f));
        auto* d_bounds = dev(std::vector<int32_t>{0, rows});
        auto* d_blocks = zeros<int32_t>(2);
        mx::Product p{};
        p.base = d_w;
        p.w_rows = out;
        p.w_cols = in;
        p.n = 1;
        p.act = d_a;
        p.act_rows = rows;
        p.bounds = d_bounds;
        p.blk_off = d_blocks;
        p.blocks = (rows + mx::kBlockTokens - 1) / mx::kBlockTokens;
        p.dst = d_y;
        p.ld_dst = out;
        v_bf16_mxfp8(d_x, rows, in, d_a, nullptr);
        mx::plan_blocks(d_bounds, 1, d_blocks, nullptr);
        mx::run(p, nullptr);
        const auto y = host(d_y, count + guard);
        basalt::kernels::add_inplace(d_res, d_y, count, nullptr);
        const auto residual = host(d_res, count);
        std::vector<double> ref(count);
        for (int r = 0; r < rows; ++r)
            for (int m = 0; m < out; ++m) {
                double sum = 0.;
                for (int k : cols) {
                    const auto* b = weights.data() + m * stride + (k / 128) * 132;
                    const double w = std::ldexp(e4m3(b[4 + k % 128]), (int) b[k % 128 / 32] - 127);
                    sum += w * bf16(x[(size_t) r * in + k]);
                }
                const size_t i = (size_t) r * out + m;
                ref[i] = sum;
                ok = ok && std::fabs(y[i] - sum) <= 2e-6 * (std::fabs(sum) + 1.)
                        && std::fabs(residual[i] - (sum + 0.5)) <= 2e-6 * (std::fabs(sum + 0.5) + 1.);
            }
        ok = ok && std::all_of(y.begin() + count, y.end(), [](float v) { return v == 0; });
        const auto label = "vision native MXFP8 " + std::to_string(rows) + "x" + std::to_string(out) + "x" + std::to_string(in);
        report_error(label.c_str(), y, ref);
        if (rows > mx::kBlockTokens) {
            const int32_t tail[]{0, 1};
            cudaMemcpy(d_bounds, tail, sizeof tail, cudaMemcpyHostToDevice);
            v_bf16_mxfp8(d_x + (size_t) (rows - 1) * in, 1, in, d_a, nullptr);
            mx::plan_blocks(d_bounds, 1, d_blocks, nullptr);
            p.act_rows = p.blocks = 1;
            mx::run(p, nullptr);
            const auto single = host(d_y, out);
            ok = ok && std::equal(single.begin(), single.end(), y.begin() + (size_t) (rows - 1) * out);
        }
        for (void* x : {(void*) d_w, (void*) d_x, (void*) d_a, (void*) d_y, (void*) d_res,
                        (void*) d_bounds, (void*) d_blocks})
            cudaFree(x);
    }
    return ok;
}

inline bool vision_mxfp8_dense_bf16() {
    constexpr int rows = mx::kBlockTokens + 3, out = 256, in = 256;
    constexpr uint8_t codes[]{0x60, 0x68, 0x6c, 0x70, 0x74, 0x78, 0x7c, 0x7e};
    constexpr size_t stride = in / 128 * 132, count = (size_t) rows * out;
    Rng rng(275);
    const auto next_code = [&](int i) -> uint8_t {
        const uint64_t r = rng.next();
        return (i % 32 ? codes[r % 8] : codes[7]) | (r & 0x80);
    };
    std::vector<uint8_t> packed((size_t) out * stride);
    std::vector<uint16_t> w((size_t) out * in), x((size_t) rows * in);
    for (int r = 0; r < out; ++r)
        for (int g = 0; g < in / 128; ++g) {
            auto* b = packed.data() + (size_t) r * stride + g * 132;
            for (int s = 0; s < 4; ++s) b[s] = static_cast<uint8_t>(117 + rng.next() % 4);
            for (int i = 0; i < 128; ++i) {
                b[4 + i] = next_code(i);
                w[(size_t) r * in + g * 128 + i] = vision_bf16_bits(std::ldexp(e4m3(b[4 + i]), (int) b[i / 32] - 127));
            }
        }
    for (int r = 0; r < rows; ++r)
        for (int k = 0; k < in; k += 32) {
            const int e = -10 + static_cast<int>(rng.next() % 4);
            for (int i = 0; i < 32; ++i)
                x[(size_t) r * in + k + i] = vision_bf16_bits(std::ldexp(e4m3(next_code(i)), e));
        }
    cublasHandle_t blas = nullptr;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) return false;
    auto* d_w = dev(w);
    auto* d_packed = dev(packed);
    auto* d_x = dev(x);
    auto* d_a = zeros<uint8_t>(mx::act_bytes(rows, in));
    auto* d_native = zeros<float>(count);
    auto* d_legacy = zeros<float>(count);
    auto* d_bounds = dev(std::vector<int32_t>{0, rows});
    auto* d_blocks = zeros<int32_t>(2);
    mx::plan_blocks(d_bounds, 1, d_blocks, nullptr);
    mx::Product p{};
    p.base = d_packed;
    p.w_rows = out;
    p.w_cols = in;
    p.n = 1;
    p.act = d_a;
    p.act_rows = rows;
    p.bounds = d_bounds;
    p.blk_off = d_blocks;
    p.blocks = (rows + mx::kBlockTokens - 1) / mx::kBlockTokens;
    p.dst = d_native;
    p.ld_dst = out;
    const auto both_products = [&]() {
        const float one = 1.f, zero = 0.f;
        if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &one, d_w, CUDA_R_16BF, in,
                         d_x, CUDA_R_16BF, in, &zero, d_legacy, CUDA_R_32F, out,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) return false;
        v_bf16_mxfp8(d_x, rows, in, d_a, nullptr);
        mx::run(p, nullptr);
        return cudaDeviceSynchronize() == cudaSuccess;
    };
    bool ok = cublasSetMathMode(blas, CUBLAS_DEFAULT_MATH) == CUBLAS_STATUS_SUCCESS && both_products();
    if (ok) {
        const auto native = host(d_native, count), legacy = host(d_legacy, count);
        std::vector<double> ref(count);
        // Every product is a multiple of 2^-10 and the maximum absolute row sum is below 2^24 of those
        // units. These nonzero dense inputs should agree exactly regardless of FP32 accumulation order.
        for (int r = 0; r < rows; ++r)
            for (int m = 0; m < out; ++m) {
                double sum = 0.;
                for (int k = 0; k < in; ++k) sum += (double) bf16(x[(size_t) r * in + k]) * bf16(w[(size_t) m * in + k]);
                const size_t i = (size_t) r * out + m;
                ref[i] = sum;
                ok = ok && native[i] == sum && legacy[i] == sum;
            }
        report_error("vision dense native MXFP8 (same rounded operands)", native, ref);
        report_error("vision dense cuBLAS BF16 (same rounded operands)", legacy, ref);
    }
    if (ok) {
        // Deliberately nonrepresentable BF16 activations: report drift relative to legacy, not a quality threshold.
        const auto random = rnd(x.size(), -3.5f, 3.5f, 276);
        for (size_t i = 0; i < x.size(); ++i) x[i] = vision_bf16_bits(bf16_round(random[i]));
        ok = cudaMemcpy(d_x, x.data(), x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess && both_products();
        if (ok) {
            const auto native = host(d_native, count), legacy = host(d_legacy, count);
            double abs = 0., error2 = 0., signal2 = 0.;
            for (size_t i = 0; i < count; ++i) {
                ok = ok && std::isfinite(native[i]) && std::isfinite(legacy[i]);
                const double e = (double) native[i] - legacy[i];
                abs = std::max(abs, std::fabs(e));
                error2 += e * e;
                signal2 += (double) legacy[i] * legacy[i];
            }
            if (ok && signal2 > 0.)
                std::printf("vision dense activation rounding vs cuBLAS BF16: max abs %.3e relative L2 %.3e\n",
                            abs, std::sqrt(error2 / signal2));
            else
                ok = false;
        }
    }
    cublasDestroy(blas);
    for (void* data : {(void*) d_w, (void*) d_packed, (void*) d_x, (void*) d_a, (void*) d_native,
                       (void*) d_legacy, (void*) d_bounds, (void*) d_blocks})
        cudaFree(data);
    return ok;
}

}  // namespace basalt::models::mistral5::kernel_test
