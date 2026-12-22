/* k-NN on the GPU with CUDA: one GPU thread classifies one flow.
 * The steps are the same as in knn_cpu.c. */
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include "flow.h"

#define BLOCK 256           /* GPU threads per block */

__global__ void knn_kernel(const float *known, const int *known_type, int n_known,
                           const float *x, int n, int *predicted)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;      /* my flow number */
    if (i >= n) return;

    float best[K];
    int   type[K];
    for (int k = 0; k < K; k++) { best[k] = 1e30f; type[k] = 0; }

    /* 1. compare this flow with every known flow */
    for (int t = 0; t < n_known; t++) {
        float distance = 0;
        for (int j = 0; j < N_FEATURES; j++) {
            float d = x[i * N_FEATURES + j] - known[t * N_FEATURES + j];
            distance += d * d;
        }
        /* 2. keep it if it is one of the K nearest */
        if (distance < best[K - 1]) {
            int p = K - 1;
            while (p > 0 && best[p - 1] > distance) {
                best[p] = best[p - 1];
                type[p] = type[p - 1];
                p--;
            }
            best[p] = distance;
            type[p] = known_type[t];
        }
    }

    /* 3. the K nearest flows vote */
    int votes[N_TYPES] = {0}, winner = 0;
    for (int k = 0; k < K; k++) votes[type[k]]++;
    for (int c = 1; c < N_TYPES; c++)
        if (votes[c] > votes[winner]) winner = c;
    predicted[i] = winner;
}

/* Stop with a clear message if a CUDA call fails. */
static void check(cudaError_t error)
{
    if (error != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(error));
        exit(1);
    }
}

extern "C" void knn_gpu(const Model *m, float (*x)[N_FEATURES], int n, int *predicted)
{
    static float *gpu_known = NULL, *gpu_x;
    static int   *gpu_type, *gpu_predicted;

    /* First call only: reserve GPU memory and send the known flows once. */
    if (!gpu_known) {
        check(cudaMalloc((void **)&gpu_known, m->n * sizeof(m->x[0])));
        check(cudaMalloc((void **)&gpu_type, m->n * sizeof(int)));
        check(cudaMalloc((void **)&gpu_x, WINDOW * sizeof(x[0])));
        check(cudaMalloc((void **)&gpu_predicted, WINDOW * sizeof(int)));
        check(cudaMemcpy(gpu_known, m->x, m->n * sizeof(m->x[0]), cudaMemcpyHostToDevice));
        check(cudaMemcpy(gpu_type, m->type, m->n * sizeof(int), cudaMemcpyHostToDevice));
    }
    if (n == 0) return;

    int blocks = (n + BLOCK - 1) / BLOCK;               /* round up */
    check(cudaMemcpy(gpu_x, x, n * sizeof(x[0]), cudaMemcpyHostToDevice));
    knn_kernel<<<blocks, BLOCK>>>(gpu_known, gpu_type, m->n, gpu_x, n, gpu_predicted);
    check(cudaGetLastError());                          /* did the kernel start? */
    check(cudaMemcpy(predicted, gpu_predicted, n * sizeof(int), cudaMemcpyDeviceToHost));
}
