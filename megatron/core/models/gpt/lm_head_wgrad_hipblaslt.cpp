#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt-version.h>

static_assert(HIPBLASLT_VERSION_MAJOR == 1 && HIPBLASLT_VERSION_MINOR == 4
              && HIPBLASLT_VERSION_PATCH == 1);

namespace {
constexpr int hidden = 3584, tokens = 512, vocab = 200064, tile = 8192;
constexpr float one = 1.f;

struct Wgrad {
    hipblasLtHandle_t handle{};
    hipblasLtMatmulDesc_t desc{};
    hipblasLtMatrixLayout_t a{}, b[2]{}, cd[2]{};
    hipblasLtMatmulAlgo_t algo[2]{};

    ~Wgrad() {
        for (auto layout : cd) if (layout) hipblasLtMatrixLayoutDestroy(layout);
        for (auto layout : b) if (layout) hipblasLtMatrixLayoutDestroy(layout);
        if (a) hipblasLtMatrixLayoutDestroy(a);
        if (desc) hipblasLtMatmulDescDestroy(desc);
        if (handle) hipblasLtDestroy(handle);
    }
};

#define LT(expr) do { \
    auto status = (expr); \
    if (status != HIPBLAS_STATUS_SUCCESS) { \
        std::fprintf(stderr, "%s failed: %d\n", #expr, int(status)); \
        return int(status); \
    } \
} while (false)
}  // namespace

extern "C" int lm_head_wgrad_create(int full, int tail, void** out) {
    auto p = std::make_unique<Wgrad>();
    LT(hipblasLtCreate(&p->handle));
    int version = 0;
    char revision[128]{};
    LT(hipblasLtGetVersion(p->handle, &version));
    LT(hipblasLtGetGitRevision(p->handle, revision));
    if (version != 100401 || std::strncmp(revision, "39d8d603", 8) != 0) return -1;
    LT(hipblasLtMatmulDescCreate(&p->desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    const hipblasOperation_t na = HIPBLAS_OP_N, tb = HIPBLAS_OP_T;
    LT(hipblasLtMatmulDescSetAttribute(p->desc, HIPBLASLT_MATMUL_DESC_TRANSA, &na, sizeof(na)));
    LT(hipblasLtMatmulDescSetAttribute(p->desc, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    LT(hipblasLtMatrixLayoutCreate(&p->a, HIP_R_16BF, hidden, tokens, hidden));
    for (int i = 0; i < 2; ++i) {
        const int n = i ? vocab % tile : tile;
        const int id = i ? tail : full;
        LT(hipblasLtMatrixLayoutCreate(&p->b[i], HIP_R_16BF, n, tokens, vocab));
        LT(hipblasLtMatrixLayoutCreate(&p->cd[i], HIP_R_32F, hidden, n, hidden));
        std::vector<int> ids{id};
        std::vector<hipblasLtMatmulHeuristicResult_t> choices;
        LT(hipblaslt_ext::getAlgosFromIndex(p->handle, ids, choices));
        if (choices.size() != 1) return -2;
        p->algo[i] = choices.front().algo;
        size_t bytes = 0;
        LT(hipblaslt_ext::matmulIsAlgoSupported(p->handle, p->desc, &one, p->a, p->b[i], &one,
                                              p->cd[i], p->cd[i], p->algo[i], bytes));
        if (bytes || hipblaslt_ext::getIndexFromAlgo(p->algo[i]) != id) return -3;
    }
    *out = p.release();  // One handle per head rank for the life of the process.
    return 0;
}

extern "C" int lm_head_wgrad_add(Wgrad* p, const void* x, const void* dy, float* dw,
                                 hipStream_t stream) {
    // The B view retains the full vocabulary stride. C/D are the same FP32 tile.
    for (int lo = 0; lo < vocab; lo += tile) {
        const int i = vocab - lo < tile;
        auto* c = dw + static_cast<size_t>(lo) * hidden;
        const auto* b = static_cast<const std::uint8_t*>(dy) + 2 * lo;
        LT(hipblasLtMatmul(p->handle, p->desc, &one, x, p->a, b, p->b[i], &one,
                         c, p->cd[i], c, p->cd[i], &p->algo[i], nullptr, 0, stream));
    }
    return 0;
}
