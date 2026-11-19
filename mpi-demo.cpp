#include <iostream>

#include <mpi.h>

int main(int argc, char* argv[]) {
  MPI_Init(&argc, &argv);

  int rank = 0;
  int size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  int rank_sum = 0;
  MPI_Reduce(&rank, &rank_sum, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
  if (rank == 0) {
    std::cout << "MPI processes: " << size << ", sum of ranks: " << rank_sum << '\n';
  }

  MPI_Finalize();
  return 0;
}
