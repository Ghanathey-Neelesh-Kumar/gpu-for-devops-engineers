#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(err)); \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

__global__ void add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    constexpr int n = 1 << 20;
    constexpr int threads = 256;
    const size_t bytes = n * sizeof(float);
    std::vector<float> a(n, 2.0f), b(n, 3.0f), c(n);
    float *da = nullptr, *db = nullptr, *dc = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&da), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&db), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dc), bytes));
    CUDA_CHECK(cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice));
    add<<<(n + threads - 1) / threads, threads>>>(da, db, dc, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(c.data(), dc, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(da));
    CUDA_CHECK(cudaFree(db));
    CUDA_CHECK(cudaFree(dc));
    for (float value : c) {
        if (value != 5.0f) {
            std::fprintf(stderr, "FAIL: incorrect result\n");
            return EXIT_FAILURE;
        }
    }
    std::printf("PASS: %d vector elements verified\n", n);
    return EXIT_SUCCESS;
}
