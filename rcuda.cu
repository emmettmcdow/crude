// Example vector_add kernel
// nvcc -ptx rcuda.cu -o rcuda.ptx

#include <cuda_runtime.h>

__global__ void vector_add(const float* A, const float* B, float* C, int N) {
    int workIndex = threadIdx.x + blockIdx.x * blockDim.x;
    if (workIndex < N)
        C[workIndex] = A[workIndex] + B[workIndex];
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    vector_add<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, N);
    cudaDeviceSynchronize();
}
