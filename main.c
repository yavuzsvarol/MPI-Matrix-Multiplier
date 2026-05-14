#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#include <string.h>

void readmatrix(const char *filename, int *N, double **matrix) {
    FILE *file = fopen(filename, "r");

    fscanf(file, "%d", N);
    printf("Size of %s: %d\n", filename, *N);
    *matrix = (double *)malloc((*N) * (*N) * sizeof(double));

    char line[10000];
    int idx = 0;

    while (fgets(line, sizeof(line), file)) {

        char *token = strtok(line, ",\n");

        while (token != NULL) {
            (*matrix)[idx++] = atof(token);
            token = strtok(NULL, ",\n");
        }
    }

    fclose(file);
}

int main(int argc, char *argv[]) {

    int rank, size;

    MPI_Init(&argc, &argv);

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int N;

    double *A = NULL;
    double *B = NULL;
    double *C = NULL;

    double start, end;

if (rank == 0) {
        int N_ilk, N2_ilk;
        double *A_ilk = NULL;
        double *B_ilk = NULL;

        readmatrix("a.csv", &N_ilk, &A_ilk);
        readmatrix("b.csv", &N2_ilk, &B_ilk);

        if (N_ilk % size == 0) {
            N = N_ilk;
        } 
        else {
            N = ((N_ilk / size) + 1) * size;
        }

        A = (double *)malloc(N * N * sizeof(double));
        B = (double *)malloc(N * N * sizeof(double));
        C = (double *)malloc(N * N * sizeof(double));

        for (int i = 0; i < N_ilk; i++) {
            for (int j = 0; j < N_ilk; j++) {
                A[i * N + j] = A_ilk[i * N_ilk + j];
                B[i * N + j] = B_ilk[i * N_ilk + j];
            }
        }
    }

    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);

    int rows = N / size;

    double *localA = (double *)malloc(rows * N * sizeof(double));
    double *localC = (double *)malloc(rows * N * sizeof(double));

    if (rank != 0) {
        B = (double *)malloc(N * N * sizeof(double));
    }

    MPI_Bcast(B, N * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    MPI_Scatter(A, rows * N, MPI_DOUBLE, localA, rows * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    start = MPI_Wtime();

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < N; j++) {
            localC[i * N + j] = 0;
            for (int k = 0; k < N; k++) {
                localC[i * N + j] += localA[i * N + k] * B[k * N + j];

            }
            if (rank == 0 && i == 0 && j == 0) {
            printf("Value of C[0][0]: %f\n", localC[i * N + j]); }
        }
    }

    end = MPI_Wtime();

    MPI_Gather(localC, rows * N, MPI_DOUBLE,
               C, rows * N, MPI_DOUBLE,
               0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Parallel Time: %f s\n", end - start);
    }

    free(localA);
    free(localC);
    free(B);

    if (rank == 0) {
        free(A);
        free(C);
    }

    MPI_Finalize();
    return 0;
}