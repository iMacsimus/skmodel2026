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
  int can_access_peer = 0;
  check_cuda(cudaDeviceCanAccessPeer(&can_access_peer, rank, peer),
             "cudaDeviceCanAccessPeer", rank);
  int both_directions = 0;
  MPI_Allreduce(&can_access_peer, &both_directions, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!both_directions) {
    if (rank == 0) {
      std::cerr << "The selected GPUs do not support peer access in both directions.\n";
    }
    MPI_Finalize();
    return EXIT_FAILURE;
  }

  constexpr size_t bytes = 1024 * 1024;
  void* source = nullptr;
  void* destination = nullptr;
  cudaStream_t stream;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
             "cudaStreamCreateWithFlags", rank);
  check_cuda(cudaMalloc(&source, bytes), "cudaMalloc(source)", rank);
  check_cuda(cudaMalloc(&destination, bytes), "cudaMalloc(destination)", rank);
  check_cuda(cudaMemsetAsync(source, rank + 1, bytes, stream), "cudaMemsetAsync", rank);
  check_cuda(cudaStreamSynchronize(stream), "source initialization", rank);

  cudaIpcMemHandle_t handle, peer_handle;
  check_cuda(cudaIpcGetMemHandle(&handle, source), "cudaIpcGetMemHandle", rank);
  const int handle_bytes = (int)sizeof(handle);
  MPI_Sendrecv(&handle, handle_bytes, MPI_BYTE, peer, 0,
               &peer_handle, handle_bytes, MPI_BYTE, peer, 0,
               MPI_COMM_WORLD, MPI_STATUS_IGNORE);

  void* peer_source = nullptr;
  check_cuda(cudaIpcOpenMemHandle(&peer_source, peer_handle, cudaIpcMemLazyEnablePeerAccess),
             "cudaIpcOpenMemHandle", rank);
  check_cuda(cudaMemcpyPeerAsync(destination, rank, peer_source, peer, bytes, stream),
             "cudaMemcpyPeerAsync", rank);
  check_cuda(cudaStreamSynchronize(stream), "peer copy completion", rank);

  // The host copy is only for checking the result of the peer transfer.
  std::vector<unsigned char> received(bytes);
  check_cuda(cudaMemcpy(received.data(), destination, bytes, cudaMemcpyDeviceToHost),
             "verification copy", rank);
  const int valid = std::all_of(received.begin(), received.end(),
                               [peer](unsigned char value) { return value == peer + 1; });
  int passed = 0;
  MPI_Allreduce(&valid, &passed, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

  check_cuda(cudaIpcCloseMemHandle(peer_source), "cudaIpcCloseMemHandle", rank);
  MPI_Barrier(MPI_COMM_WORLD);
  check_cuda(cudaFree(source), "cudaFree(source)", rank);
  check_cuda(cudaFree(destination), "cudaFree(destination)", rank);
  check_cuda(cudaStreamDestroy(stream), "cudaStreamDestroy", rank);

  if (rank == 0) {
    std::cout << (passed ? "PASS" : "FAIL")
              << ": CUDA IPC peer copy, " << bytes << " bytes in each direction\n";
  }
  MPI_Finalize();
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
