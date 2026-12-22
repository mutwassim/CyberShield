/* Reads flow records and prepares them for the classifier.
 * OpenMP is used for parsing, scaling and counting. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "flow.h"

const char *TYPE_NAMES[N_TYPES] = {"NORMAL", "DoS", "DDoS", "PortScan",
                                   "BruteForce", "WebAttack", "Bot", "Other"};

/* CSV columns used as features (first column = 0), in increasing order. */
static const int COLUMNS[N_FEATURES] = {
    7,  8,  9,  10, 11,     /* duration, packets and bytes in each direction */
    12, 14, 16, 18,         /* packet length max and mean in each direction  */
    20, 21, 22, 23, 24,     /* bytes/s, packets/s, time between packets      */
    49, 50, 51, 52, 53,     /* FIN, SYN, RST, PSH, ACK flags                 */
    72, 73                  /* TCP window sizes                              */
};
#define LABEL_COLUMN 84

/* Copy one comma-separated field of a line into out. */
void get_field(const char *line, int column, char *out, int size)
{
    for (int c = 0; c < column && line; c++) {
        line = strchr(line, ',');
        if (line) line++;
    }
    int i = 0;
    while (line && line[i] && line[i] != ',' && line[i] != '\r' && line[i] != '\n' && i < size - 1) {
        out[i] = line[i];
        i++;
    }
    out[i] = '\0';
}

/* Turn a dataset label such as "DoS Hulk" into a type number. */
int label_to_type(const char *label)
{
    if (strncmp(label, "BENIGN", 6) == 0) return 0;
    if (strncmp(label, "DoS", 3) == 0)    return 1;
    if (strncmp(label, "DDoS", 4) == 0)   return 2;
    if (strncmp(label, "PortScan", 8) == 0) return 3;
    if (strstr(label, "Patator"))         return 4;
    if (strncmp(label, "Web", 3) == 0)    return 5;
    if (strncmp(label, "Bot", 3) == 0)    return 6;
    return 7;                             /* Infiltration, Heartbleed */
}

/* Read the needed columns of one line. */
static void parse_line(const char *line, float *x, int *type)
{
    int column = 0, f = 0;
    for (int j = 0; j < N_FEATURES; j++) x[j] = 0;
    *type = 0;

    while (line) {
        if (f < N_FEATURES && column == COLUMNS[f]) {
            double v = atof(line);
            if (!isfinite(v)) v = 0;                    /* "Infinity" and "NaN" */
            /* log makes huge values (bytes, microseconds) comparable */
            x[f++] = v >= 0 ? log1p(v) : -log1p(-v);
        } else if (column == LABEL_COLUMN) {
            *type = label_to_type(line);
        }
        line = strchr(line, ',');                       /* go to the next field */
        if (line) line++;
        column++;
    }
}

/* Each thread parses different lines, so no locking is needed. */
void parse_flows(char (*lines)[LINE_LEN], int n, float (*x)[N_FEATURES], int *type)
{
    #pragma omp parallel for
    for (int i = 0; i < n; i++)
        parse_line(lines[i], x[i], &type[i]);
}

/* Give every feature the same importance: (value - mean) / std. */
void scale_flows(const Model *m, float (*x)[N_FEATURES], int n)
{
    #pragma omp parallel for
    for (int i = 0; i < n; i++)
        for (int j = 0; j < N_FEATURES; j++)
            x[i][j] = (x[i][j] - m->mean[j]) / m->std[j];
}

/* matrix[actual * N_TYPES + predicted] = number of flows.
 * All threads update the same counters. The reduction gives each thread a
 * private copy and adds the copies together at the end. */
void count_types(const int *actual, const int *predicted, int n, long matrix[N_TYPES * N_TYPES])
{
    for (int c = 0; c < N_TYPES * N_TYPES; c++) matrix[c] = 0;

    #pragma omp parallel for reduction(+ : matrix[:N_TYPES * N_TYPES])
    for (int i = 0; i < n; i++)
        matrix[actual[i] * N_TYPES + predicted[i]]++;
}

/* Load the known flows and work out the mean and std of each feature. */
int load_model(const char *path, Model *m)
{
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char (*lines)[LINE_LEN] = malloc((size_t)MAX_TRAIN * LINE_LEN);
    m->n = 0;
    while (m->n < MAX_TRAIN && fgets(lines[m->n], LINE_LEN, f)) m->n++;
    fclose(f);

    parse_flows(lines, m->n, m->x, m->type);
    free(lines);

    for (int j = 0; j < N_FEATURES; j++) {
        double sum = 0, squares = 0;
        for (int i = 0; i < m->n; i++) sum += m->x[i][j];
        double mean = sum / m->n;
        for (int i = 0; i < m->n; i++) squares += (m->x[i][j] - mean) * (m->x[i][j] - mean);
        m->mean[j] = mean;
        m->std[j] = sqrt(squares / m->n);
        if (m->std[j] < 1e-6) m->std[j] = 1;            /* constant column */
    }
    scale_flows(m, m->x, m->n);
    return m->n;
}
