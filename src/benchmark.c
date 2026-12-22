/* Times each parallel part with 1, 2, 4, ... threads, and the GPU if present. */
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include "flow.h"

#define N_COUNT 20000000    /* counting is very fast, so it needs more data */
#define REPEATS 7

static Model model;
static char  lines[WINDOW][LINE_LEN];
static float x[WINDOW][N_FEATURES];
static int   actual[WINDOW], predicted[WINDOW];
static int   *big;
static int   n;
static long  matrix[N_TYPES * N_TYPES];

static void do_parse(void) { parse_flows(lines, n, x, actual); scale_flows(&model, x, n); }
static void do_count(void) { count_types(big, big, N_COUNT, matrix); }
static void do_knn(void)   { knn_cpu(&model, x, n, predicted); }
#ifdef USE_GPU
static int gpu_predicted[WINDOW];
static void do_gpu(void)   { knn_gpu(&model, x, n, gpu_predicted); }
#endif

/* Best of several runs, in milliseconds. */
static double time_ms(void (*work)(void))
{
    double best = 1e9;
    for (int r = 0; r < REPEATS; r++) {
        double t = omp_get_wtime();
        work();
        t = 1000 * (omp_get_wtime() - t);
        if (t < best) best = t;
    }
    return best;
}

int main(void)
{
    FILE *in = fopen("dataset/stream.csv", "r"), *out = fopen("results/speedup.csv", "w");
    if (!in || !out || !load_model("dataset/train.csv", &model)) {
        fprintf(stderr, "Cannot open the input files. Run: python3 prepare_data.py\n");
        return 1;
    }
    while (n < WINDOW && fgets(lines[n], LINE_LEN, in)) n++;
    big = malloc(N_COUNT * sizeof(int));
    for (int i = 0; i < N_COUNT; i++) big[i] = rand() % N_TYPES;

    const char *names[] = {"parse", "count", "knn"};
    void (*work[])(void) = {do_parse, do_count, do_knn};
    double one[3] = {0}, knn_best = 0;
    int max = omp_get_max_threads();

    printf("%-8s%8s%12s%10s\n", "part", "threads", "ms", "speedup");
    fprintf(out, "part,threads,ms,speedup\n");
    for (int w = 0; w < 3; w++) {
        for (int t = 1; t <= max; t *= 2) {
            omp_set_num_threads(t);
            double ms = time_ms(work[w]);
            if (t == 1) one[w] = ms;
            if (w == 2 && (t == 1 || ms < knn_best)) knn_best = ms;
            printf("%-8s%8d%12.2f%9.2fx\n", names[w], t, ms, one[w] / ms);
            fprintf(out, "%s,%d,%.2f,%.2f\n", names[w], t, ms, one[w] / ms);
        }
    }
#ifdef USE_GPU
    do_gpu();                                           /* first call starts the GPU */
    double ms = time_ms(do_gpu);
    int different = 0;
    for (int i = 0; i < n; i++) different += predicted[i] != gpu_predicted[i];
    printf("%-8s%8s%12.2f%9.2fx  (%.2fx the best CPU time)\n", "knn", "gpu", ms, one[2] / ms, knn_best / ms);
    printf("Flows where the GPU and CPU disagree: %d of %d\n", different, n);
    fprintf(out, "knn,gpu,%.2f,%.2f\n", ms, one[2] / ms);
#else
    printf("GPU not timed: built without CUDA (nvcc not found)\n");
#endif
    fclose(out);
    return 0;
}
