/* CyberShield: network intrusion detection with MPI + OpenMP + CUDA.
 *
 *   mpirun -n 4 build/cybershield dataset/stream.csv cpu
 *   mpirun -n 4 build/cybershield dataset/stream.csv gpu
 *   tail -n +1 -f live.csv | mpirun -n 4 build/cybershield - cpu      (live traffic)
 *
 * Process 0 reads 10,000 flows at a time and shares them out by source IP. */
#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "flow.h"

#define MAX_WINDOWS 100000

typedef struct {
    int  window, type;
    char src_ip[16], dst_ip[16], dst_port[8];
} Alert;

static Model model;
static char  lines[WINDOW][LINE_LEN];      /* window read by process 0      */
static char  sorted[WINDOW][LINE_LEN];     /* same lines, grouped by process */
static char  mine[WINDOW][LINE_LEN];       /* lines this process received    */
static float x[WINDOW][N_FEATURES];
static int   actual[WINDOW], predicted[WINDOW];
static Alert my_alerts[WINDOW], all_alerts[WINDOW];
static double latency[MAX_WINDOWS];
static double stage[4];                    /* total seconds: share, compute, collect, write */
static char  read_buffer[1 << 22], write_buffer[1 << 20];

/* The same IP always gives the same process number. */
static int owner_of(const char *line, int size)
{
    char ip[16];
    unsigned int hash = 5381;
    get_field(line, 1, ip, sizeof ip);
    for (int i = 0; ip[i]; i++) hash = hash * 33 + ip[i];
    return hash % size;
}

/* starts[p] = position of the first item that belongs to process p. */
static void find_starts(const int *counts, int *starts, int size)
{
    starts[0] = 0;
    for (int p = 1; p < size; p++) starts[p] = starts[p - 1] + counts[p - 1];
}

/* Group the lines by owner so that MPI_Scatterv can send them. */
static void group_by_source(int n, int *counts, int *starts, int size)
{
    static int owner[WINDOW];
    int next[size];
    memset(counts, 0, size * sizeof(int));
    for (int i = 0; i < n; i++) {
        owner[i] = owner_of(lines[i], size);
        counts[owner[i]]++;
    }
    find_starts(counts, starts, size);
    memcpy(next, starts, size * sizeof(int));
    for (int i = 0; i < n; i++)
        strcpy(sorted[next[owner[i]]++], lines[i]);
}

static void print_report(const long *matrix, int windows, long flows, double seconds,
                         double balance, int size, const char *device)
{
    long tp = 0, fp = 0, fn = 0, tn = 0, right = 0;
    printf("\n%-12s", "actual");
    for (int c = 0; c < N_TYPES; c++) printf("%11s", TYPE_NAMES[c]);
    printf("   detected\n");
    for (int a = 0; a < N_TYPES; a++) {
        const long *row = &matrix[a * N_TYPES];
        long total = 0;
        printf("%-12s", TYPE_NAMES[a]);
        for (int c = 0; c < N_TYPES; c++) { printf("%11ld", row[c]); total += row[c]; }
        /* for an attack: how many were flagged as any attack */
        if (a > 0 && total > 0) printf("%10.1f%%", 100.0 * (total - row[0]) / total);
        printf("\n");
        right += row[a];
        if (a == 0) { tn = row[0]; fp = total - row[0]; }
        else        { fn += row[0]; tp += total - row[0]; }
    }

    double sum = 0, worst = 0;
    int on_time = 0;
    for (int w = 0; w < windows; w++) {
        sum += latency[w];
        if (latency[w] > worst) worst = latency[w];
        if (latency[w] <= 1.0) on_time++;
    }
    double mean = 1000 * sum / windows, f1 = 0;
    if (tp > 0) f1 = 2.0 * tp / (2.0 * tp + fp + fn);
    if (tp > 0) printf("\nPrecision %.4f  Recall %.4f  F1 %.4f  False alarms %.2f%%  Correct type %.2f%%\n",
           (double)tp / (tp + fp), (double)tp / (tp + fn), f1,
           100.0 * fp / (fp + tn), 100.0 * right / flows);
    printf("Latency per window: mean %.1f ms, worst %.1f ms, within 1 s: %d of %d\n",
           mean, 1000 * worst, on_time, windows);
    for (int s = 0; s < 4; s++) stage[s] *= 1000.0 / windows;       /* mean ms per window */
    printf("Of which: share %.1f, compute %.1f, collect %.1f, write %.1f ms\n",
           stage[0], stage[1], stage[2], stage[3]);
    printf("Speed: %.0f flows/s   Busiest process has %.2f x the average load\n",
           flows / seconds, balance);

    FILE *f = fopen("results/pipeline.csv", "a");
    if (f) {
        fprintf(f, "%s,%d,%d,%ld,%.0f,%.1f,%.1f,%d,%d,%.2f,%.4f,%.1f,%.1f,%.1f,%.1f\n", device, size,
                omp_get_max_threads(), flows, flows / seconds, mean, 1000 * worst,
                on_time, windows, balance, f1, stage[0], stage[1], stage[2], stage[3]);
        fclose(f);
    }
}

int main(int argc, char **argv)
{
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const char *path   = argc > 1 ? argv[1] : "dataset/stream.csv";
    const char *device = argc > 2 ? argv[2] : "cpu";
    int use_gpu = strcmp(device, "gpu") == 0;
    FILE *input = NULL, *alert_file = NULL;

    /* Process 0 opens the files and loads the known flows. */
    if (rank == 0) {
        input = strcmp(path, "-") == 0 ? stdin : fopen(path, "r");
        alert_file = fopen("results/alerts.csv", "w");
        if (!input || !alert_file || !load_model("dataset/train.csv", &model)) {
            fprintf(stderr, "Cannot open the input files. Run: python3 prepare_data.py\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        /* Use the disk in big blocks: thousands of small reads are very slow in WSL. */
        setvbuf(input, read_buffer, _IOFBF, sizeof read_buffer);
        setvbuf(alert_file, write_buffer, _IOFBF, sizeof write_buffer);
        fprintf(alert_file, "window,src_ip,dst_ip,dst_port,attack\n");
        printf("%d process(es) x %d thread(s), %s, %d known flows\n",
               size, omp_get_max_threads(), device, model.n);
    }

    /* BROADCAST: every process gets a copy of the model. */
    MPI_Bcast(&model, sizeof model, MPI_BYTE, 0, MPI_COMM_WORLD);

    /* Tell MPI the size of one line and one alert. */
    MPI_Datatype LINE, ALERT;
    MPI_Type_contiguous(LINE_LEN, MPI_CHAR, &LINE);
    MPI_Type_contiguous(sizeof(Alert), MPI_BYTE, &ALERT);
    MPI_Type_commit(&LINE);
    MPI_Type_commit(&ALERT);

    void (*classify)(const Model *, float (*)[N_FEATURES], int, int *) = knn_cpu;
#ifdef USE_GPU
    if (use_gpu) {
        classify = knn_gpu;
        knn_gpu(&model, x, 0, predicted);       /* start the GPU before timing */
    }
#else
    if (use_gpu) {
        if (rank == 0) fprintf(stderr, "Built without CUDA. Install nvcc and run make again.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
#endif

    int counts[size], starts[size];
    long total_matrix[N_TYPES * N_TYPES] = {0}, flows = 0;
    double busy = 0;
    int windows = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    while (windows < MAX_WINDOWS) {
        /* 1. Process 0 reads one window of flows. */
        int n = 0;
        double t0 = 0;
        if (rank == 0) {
            while (n < WINDOW && fgets(lines[n], LINE_LEN, input)) n++;
            t0 = MPI_Wtime();                   /* the window is full: start the clock */
            group_by_source(n, counts, starts, size);
        }
        MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (n == 0) break;                      /* end of the stream */

        /* 2. SCATTER the flows by source IP. */
        int my_n;
        MPI_Scatter(counts, 1, MPI_INT, &my_n, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Scatterv(sorted, counts, starts, LINE, mine, my_n, LINE, 0, MPI_COMM_WORLD);
        double t1 = MPI_Wtime();

        /* 3. Every process works on its own flows (OpenMP / CUDA). */
        long matrix[N_TYPES * N_TYPES], window_matrix[N_TYPES * N_TYPES];
        parse_flows(mine, my_n, x, actual);
        scale_flows(&model, x, my_n);
        classify(&model, x, my_n, predicted);
        count_types(actual, predicted, my_n, matrix);

        int my_count = 0;
        for (int i = 0; i < my_n; i++) {
            if (predicted[i] == 0) continue;
            Alert *a = &my_alerts[my_count++];
            a->window = windows;
            a->type = predicted[i];
            get_field(mine[i], 1, a->src_ip, sizeof a->src_ip);
            get_field(mine[i], 3, a->dst_ip, sizeof a->dst_ip);
            get_field(mine[i], 4, a->dst_port, sizeof a->dst_port);
        }

        double t2 = MPI_Wtime();

        /* 4. REDUCE the counters and GATHER the alerts on process 0. */
        int alert_counts[size], alert_starts[size];
        MPI_Reduce(matrix, window_matrix, N_TYPES * N_TYPES, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Gather(&my_count, 1, MPI_INT, alert_counts, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (rank == 0) find_starts(alert_counts, alert_starts, size);
        MPI_Gatherv(my_alerts, my_count, ALERT, all_alerts, alert_counts, alert_starts, ALERT,
                    0, MPI_COMM_WORLD);
        double t3 = MPI_Wtime();

        /* 5. Process 0 writes the alerts and checks the 1-second limit. */
        if (rank == 0) {
            int alerts = alert_starts[size - 1] + alert_counts[size - 1], biggest = 0;
            for (int i = 0; i < alerts; i++)
                fprintf(alert_file, "%d,%s,%s,%s,%s\n", all_alerts[i].window, all_alerts[i].src_ip,
                        all_alerts[i].dst_ip, all_alerts[i].dst_port, TYPE_NAMES[all_alerts[i].type]);
            fflush(alert_file);
            double t4 = MPI_Wtime();
            latency[windows] = t4 - t0;
            stage[0] += t1 - t0;
            stage[1] += t2 - t1;
            stage[2] += t3 - t2;            /* includes waiting for the slowest process */
            stage[3] += t4 - t3;

            for (int c = 0; c < N_TYPES * N_TYPES; c++) total_matrix[c] += window_matrix[c];
            for (int p = 0; p < size; p++) if (counts[p] > biggest) biggest = counts[p];
            busy += (double)biggest * size / n;
            flows += n;
            printf("window %3d: %5d flows, %5d alerts, %6.1f ms %s\n", windows, n, alerts,
                   1000 * latency[windows], latency[windows] <= 1.0 ? "OK" : "LATE");
            fflush(stdout);
        }
        windows++;
    }

    if (rank == 0 && windows > 0) {
        print_report(total_matrix, windows, flows, MPI_Wtime() - start, busy / windows, size, device);
        fclose(alert_file);
    }
    MPI_Finalize();
    return 0;
}
