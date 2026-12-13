#include <cuda_runtime.h>
#include <mpi.h>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <vector>

void check_cuda(cudaError_t status, const char* operation, int rank) {
  if (status != cudaSuccess) {
    std::cerr << "Rank " << rank << ": " << operation << ": "
              << cudaGetErrorString(status) << std::endl;
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
}

int main(int argc, char* argv[]) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  int ranks = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);

  MPI_Comm local_comm;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                      MPI_INFO_NULL, &local_comm);
  int local_ranks = 0;
  MPI_Comm_size(local_comm, &local_ranks);
  MPI_Comm_free(&local_comm);
  if (ranks != 2 || local_ranks != 2) {
    if (rank == 0) {
      std::cerr << "Run with two MPI ranks on the same node.\n";
    }
    MPI_Finalize();
    return EXIT_FAILURE;
  }

  int devices = 0;
  check_cuda(cudaGetDeviceCount(&devices), "cudaGetDeviceCount", rank);
  if (devices < 2) {
    std::cerr << "Rank " << rank << ": both GPUs must be visible." << std::endl;
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  const int peer = 1 - rank;
  check_cuda(cudaSetDevice(rank), "cudaSetDevice", rank);

  constexpr int bytes = 1024 * 1024;
  void* source = nullptr;
  void* destination = nullptr;
  check_cuda(cudaMalloc(&source, bytes), "cudaMalloc(source)", rank);
  check_cuda(cudaMalloc(&destination, bytes), "cudaMalloc(destination)", rank);
  check_cuda(cudaMemset(source, rank + 1, bytes), "cudaMemset", rank);
  check_cuda(cudaDeviceSynchronize(), "source initialization", rank);

  MPI_Request requests[2];
  MPI_Irecv(destination, bytes, MPI_BYTE, peer, 0, MPI_COMM_WORLD, &requests[0]);
  MPI_Isend(source, bytes, MPI_BYTE, peer, 0, MPI_COMM_WORLD, &requests[1]);
  MPI_Waitall(2, requests, MPI_STATUSES_IGNORE);

  // The host copy is only for checking what arrived in the GPU buffer.
  std::vector<unsigned char> received(bytes);
  check_cuda(cudaMemcpy(received.data(), destination, bytes, cudaMemcpyDeviceToHost),
             "verification copy", rank);
  const int valid = std::all_of(received.begin(), received.end(),
                               [peer](unsigned char value) { return value == peer + 1; });
  int passed = 0;
  MPI_Allreduce(&valid, &passed, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

  check_cuda(cudaFree(source), "cudaFree(source)", rank);
  check_cuda(cudaFree(destination), "cudaFree(destination)", rank);
  if (rank == 0) {
    std::cout << (passed ? "PASS" : "FAIL")
              << ": CUDA-aware MPI, " << bytes << " bytes in each direction\n";
  }
  MPI_Finalize();
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
