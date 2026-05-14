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
else:
    N = None
    A = None
    B = None

N = MPI.COMM_WORLD.bcast(N, root=0)

rows = (N + size - 1) // size 

pad_N = rows * size 

if rank == 0 and pad_N > N:
    A = np.pad(A, ((0, pad_N - N), (0, 0)), mode='constant')
    # Force the padded array to be contiguous in memory for MPI
    A = np.ascontiguousarray(A)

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
    C = np.zeros((pad_N, N))
else:
    C = None

MPI.COMM_WORLD.Gather(localC, C, root=0)

if rank == 0:
    if pad_N > N:
        C = C[:N, :] 
        
    print("Parallel Time:", end - start, "s")