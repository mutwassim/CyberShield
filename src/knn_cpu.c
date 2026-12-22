/* k-NN on the CPU with OpenMP: each thread classifies different flows. */
#include "flow.h"

void knn_cpu(const Model *m, float (*x)[N_FEATURES], int n, int *predicted)
{
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        float best[K];                     /* K smallest distances, sorted */
        int   type[K];                     /* and the types of those flows */
        for (int k = 0; k < K; k++) { best[k] = 1e30f; type[k] = 0; }

        /* 1. compare this flow with every known flow */
        for (int t = 0; t < m->n; t++) {
            float distance = 0;
            #pragma omp simd reduction(+ : distance)
            for (int j = 0; j < N_FEATURES; j++) {
                float d = x[i][j] - m->x[t][j];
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
                type[p] = m->type[t];
            }
        }

        /* 3. the K nearest flows vote */
        int votes[N_TYPES] = {0}, winner = 0;
        for (int k = 0; k < K; k++) votes[type[k]]++;
        for (int c = 1; c < N_TYPES; c++)
            if (votes[c] > votes[winner]) winner = c;
        predicted[i] = winner;
    }
}
