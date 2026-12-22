/* Small checks of every building block. Stops at the first failure. */
#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <string.h>
#include "flow.h"

static Model model;
static float x[WINDOW][N_FEATURES];
static int   actual[WINDOW], predicted[WINDOW];

/* Builds a CSV line: every number is `value`, and the label is at the end. */
static void make_line(char *line, const char *value, const char *label)
{
    strcpy(line, "id,10.0.0.1,1234,10.0.0.2,80,6,date");
    for (int c = 7; c < 84; c++) { strcat(line, ","); strcat(line, value); }
    strcat(line, ","); strcat(line, label); strcat(line, "\r\n");
}

static void test_reading(void)
{
    static char lines[3][LINE_LEN];
    char ip[16];
    make_line(lines[0], "1", "BENIGN");
    make_line(lines[1], "Infinity", "DoS Hulk");
    make_line(lines[2], "-1", "DDoS");
    parse_flows(lines, 3, x, actual);
    get_field(lines[0], 3, ip, sizeof ip);
    assert(strcmp(ip, "10.0.0.2") == 0);
    assert(actual[0] == 0 && actual[1] == 1 && actual[2] == 2);
    for (int j = 0; j < N_FEATURES; j++) {
        assert(fabs(x[0][j] - log(2)) < 1e-6);      /* log(1 + 1) */
        assert(x[1][j] == 0);                       /* Infinity becomes 0 */
        assert(fabs(x[2][j] + log(2)) < 1e-6);
    }
    assert(label_to_type("SSH-Patator") == 4 && label_to_type("Heartbleed") == 7);
    printf("PASS reading and labels\n");
}

static void test_counting(void)
{
    long matrix[N_TYPES * N_TYPES];
    for (int i = 0; i < WINDOW; i++) { actual[i] = i % N_TYPES; predicted[i] = 0; }
    for (int threads = 1; threads <= 8; threads *= 2) {
        omp_set_num_threads(threads);
        count_types(actual, predicted, WINDOW, matrix);
        for (int a = 0; a < N_TYPES; a++) assert(matrix[a * N_TYPES] == WINDOW / N_TYPES);
    }
    printf("PASS reduction gives the same counts with 1, 2, 4 and 8 threads\n");
}

static void test_knn(void)
{
    /* Known flows: ten of each type t, with every feature close to 10 * t. */
    model.n = 10 * N_TYPES;
    for (int i = 0; i < model.n; i++) {
        model.type[i] = i % N_TYPES;
        for (int j = 0; j < N_FEATURES; j++) model.x[i][j] = 10 * model.type[i] + 0.01f * i;
    }
    for (int i = 0; i < WINDOW; i++)
        for (int j = 0; j < N_FEATURES; j++) x[i][j] = 10 * (i % N_TYPES) + 1;

    knn_cpu(&model, x, WINDOW, predicted);
    for (int i = 0; i < WINDOW; i++) assert(predicted[i] == i % N_TYPES);
    printf("PASS k-NN on the CPU\n");
#ifdef USE_GPU
    memset(predicted, 0, sizeof predicted);
    knn_gpu(&model, x, WINDOW, predicted);
    for (int i = 0; i < WINDOW; i++) assert(predicted[i] == i % N_TYPES);
    printf("PASS k-NN on the GPU\n");
#endif
}

int main(void)
{
    setbuf(stdout, NULL);           /* show each PASS at once, even before a crash */
    test_reading();
    test_counting();
    test_knn();
    return 0;
}
