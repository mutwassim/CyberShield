/* Shared constants and function list for the whole project. */
#ifndef FLOW_H
#define FLOW_H

#define WINDOW     10000    /* flows processed together (the 1-second target) */
#define LINE_LEN   1024     /* longest CSV line we accept */
#define N_FEATURES 21       /* numbers taken from each flow */
#define N_TYPES    8        /* NORMAL + 7 attack types */
#define MAX_TRAIN  30000    /* most known flows the k-NN can hold */
#define K          5        /* neighbours that vote */

/* The k-NN "model" is simply a list of known flows and their types. */
typedef struct {
    int   n;
    float x[MAX_TRAIN][N_FEATURES];
    int   type[MAX_TRAIN];
    float mean[N_FEATURES], std[N_FEATURES];   /* used to scale the features */
} Model;

extern const char *TYPE_NAMES[N_TYPES];

#ifdef __cplusplus
extern "C" {
#endif

/* flow.c : CSV reading and OpenMP loops */
void get_field(const char *line, int column, char *out, int size);
int  label_to_type(const char *label);
void parse_flows(char (*lines)[LINE_LEN], int n, float (*x)[N_FEATURES], int *type);
void scale_flows(const Model *m, float (*x)[N_FEATURES], int n);
void count_types(const int *actual, const int *predicted, int n, long matrix[N_TYPES * N_TYPES]);
int  load_model(const char *path, Model *m);

/* knn_cpu.c (OpenMP) and knn_gpu.cu (CUDA) : same job, same answer */
void knn_cpu(const Model *m, float (*x)[N_FEATURES], int n, int *predicted);
void knn_gpu(const Model *m, float (*x)[N_FEATURES], int n, int *predicted);

#ifdef __cplusplus
}
#endif
#endif
