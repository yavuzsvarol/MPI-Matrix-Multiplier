from mpi4py import MPI
import numpy as np

rank = MPI.COMM_WORLD.Get_rank()
size = MPI.COMM_WORLD.Get_size()

def readmatrix(filename):
    with open(filename, "r") as f:

        N = int(f.readline())

        data = []

        for line in f:
            data.extend([float(x) for x in line.split(",")])

        matrix = np.array(data).reshape(N, N)

    return N, matrix

if rank == 0:

    N, A = readmatrix("a.csv")
    N2, B = readmatrix("b.csv")

    if N != N2:
        print("Matrix sizes don't match")
        MPI.COMM_WORLD.Abort()

    if N % size != 0:
        print("N must be divisible by process count")
        MPI.COMM_WORLD.Abort()

else:
    N = None
    A = None
    B = None

N = MPI.COMM_WORLD.bcast(N, root=0)

rows = N // size

localA = np.zeros((rows, N))
localC = np.zeros((rows, N))

if rank != 0:
    B = np.zeros((N, N))

MPI.COMM_WORLD.Bcast(B, root=0)

MPI.COMM_WORLD.Scatter(A, localA, root=0)

start = MPI.Wtime()

for i in range(rows):
    for j in range(N):

        total = 0

        for k in range(N):
            total += localA[i][k] * B[k][j]

        localC[i][j] = total

end = MPI.Wtime()

if rank == 0:
    C = np.zeros((N, N))
else:
    C = None

MPI.COMM_WORLD.Gather(localC, C, root=0)

if rank == 0:

    print("Parallel Time:", end - start, "s")
