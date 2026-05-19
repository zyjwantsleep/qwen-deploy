#include <cuda_runtime.h>

extern "C" {

int qfast_attention_smoke() {
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : 10 + static_cast<int>(err);
}

}

