import random

N = 512 #Desired matrix size - N x N

with open("a.txt", "w") as f:
    f.write(str(N) + "\n")

    for i in range(N):
        row = [str(random.randint(1, 9)) for _ in range(N)]
        f.write(" ".join(row) + "\n")

with open("b.txt", "w") as f:
    f.write(str(N) + "\n")

    for i in range(N):
        row = [str(random.randint(1, 9)) for _ in range(N)]
        f.write(" ".join(row) + "\n")
