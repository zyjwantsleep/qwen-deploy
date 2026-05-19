#include <cuda_runtime.h>
#include <stdint.h>

extern "C" {

int qfast_int4_gemv_smoke() {
    int device = -1;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess) return 10 + static_cast<int>(err);
    return device >= 0 ? 0 : 1;
}

}

