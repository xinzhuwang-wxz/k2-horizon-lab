#include <cuda_runtime.h>
#include <cstdio>

__global__ void write_value(int* value) {
    *value = 42;
}

int main() {
    int* device = nullptr;
    int host = 0;
    int runtime = 0;
    int driver = 0;
    if (cudaRuntimeGetVersion(&runtime) != cudaSuccess ||
        cudaDriverGetVersion(&driver) != cudaSuccess ||
        cudaMalloc(&device, sizeof(int)) != cudaSuccess) return 1;
    write_value<<<1, 1>>>(device);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpy(&host, device, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaFree(device) != cudaSuccess || host != 42) return 2;
    std::printf("CUDA runtime=%d driver=%d sm_89 device result=%d\n", runtime, driver, host);
}
