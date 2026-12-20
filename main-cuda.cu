#include <cuda_runtime.h>
#include <mpi.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "common.h"
#include "cuda-kernels.cuh"

int rank = 0;
int size = 0;
double L = 1.0;

void mpi_assert_impl(bool condition, const char* expression,
                     const char* file, int line) {
  if (condition) {
    return;
  }

  std::cerr << "mpi assertion failed: " << expression << " ("
            << file << ':' << line << ", rank " << rank << ')' << std::endl;
  MPI_Finalize();
  std::exit(EXIT_FAILURE);
}
#define mpi_assert(condition) mpi_assert_impl((condition), #condition, __FILE__, __LINE__)

void check_cuda(cudaError_t status, const char* call, int line) {
  if (status != cudaSuccess) {
    std::cerr << "Rank " << rank << ", line " << line << ": " << call
              << ": " << cudaGetErrorString(status) << std::endl;
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
}
#define CUDA_CALL(call) check_cuda((call), #call, __LINE__)

struct DeviceData {
  double* layers[3] = {};
  double* x_comp = nullptr;
  double* y_comp = nullptr;
  double* z_comp = nullptr;
  double* error_a = nullptr;
  double* error_b = nullptr;
  double* storage = nullptr;
  double* host_planes = nullptr;
  cudaStream_t transfer_stream;
  cudaEvent_t internal_start, internal_end;
  cudaEvent_t iteration_start;
  cudaEvent_t exchange_begin, received_faces_ready;
  cudaEvent_t boundary_download_start, boundary_download_end, boundary_upload_start;
};

using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;

double elapsed(Clock::time_point start) {
  return Seconds(Clock::now() - start).count();
}

size_t div_ceil(size_t count, size_t width) {
  return (count + width - 1) / width;
}

Grid split_grid(int n) {
  const int axis_sizes[3] = {n, n - 1, n - 1};
  const int base = axis_sizes[2] / size;
  const int remainder = axis_sizes[2] % size;
  return {{axis_sizes[0], axis_sizes[1], base + (rank < remainder)},
          {0, 0, rank * base + std::min(rank, remainder)},
          axis_sizes[0] * axis_sizes[1], L / (n - 1)};
}

void select_device() {
  MPI_Comm local;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
  int local_rank = 0;
  MPI_Comm_rank(local, &local_rank);
  MPI_Comm_free(&local);

  int devices = 0;
  CUDA_CALL(cudaGetDeviceCount(&devices));
  if (devices == 0) {
    std::cerr << "Rank " << rank << ": no visible CUDA device." << std::endl;
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  const int device = local_rank % devices;
  CUDA_CALL(cudaSetDevice(device));
}

enum Phase {
  ComponentPreparation,
  ComponentPrecompute,
  ComponentUpload,
  InitialLayerComputation,
  InteriorComputation,
  BoundaryExchange,
  BoundaryExchangeStall,
  BoundaryDownload,
  BoundaryMpiExchange,
  BoundaryMpiWait,
  BoundaryUpload,
  BoundaryComputation,
  ErrorComputation,
  ErrorReduction,
  ErrorGpuReduction,
  ErrorDownload,
  ErrorMpiReduction,
  PhaseCount
};
const char *PhaseStr[PhaseCount] = {"Component preparation and upload",
                                   "Component precompute",
                                   "Components host to device",
                                   "Initial layer computation",
                                   "Interior computation",
                                   "Boundary exchange (rank average)",
                                   "Boundary exchange stall (rank average)",
                                   "Boundary device to host (rank average)",
                                   "Boundary MPI exchange (rank average)",
                                   "Boundary MPI wait (rank average)",
                                   "Boundary host to device (rank average)",
                                   "Boundary computation",
                                   "Error computation",
                                   "Error reduction",
                                   "Error GPU reduction",
                                   "Error device to host",
                                   "Error MPI reduction"};

void allocate_data(const Grid& grid, bool compute_error, DeviceData& data) {
  const size_t layer_size = (size_t)grid.plane_size * (grid.sizes[2] + 2);
  const size_t owned = (size_t)grid.plane_size * grid.sizes[2];
  const size_t first_pass = compute_error ? div_ceil(owned, REDUCE_PER_THREAD) : 0;
  const size_t second_pass = div_ceil(first_pass, REDUCE_PER_THREAD);
  const size_t count = 3 * layer_size + grid.sizes[0] + grid.sizes[1] + grid.sizes[2] + first_pass + second_pass;
  CUDA_CALL(cudaMalloc(&data.storage, count * sizeof(double)));
  data.layers[0] = data.storage;
  data.layers[1] = data.layers[0] + layer_size;
  data.layers[2] = data.layers[1] + layer_size;
  data.x_comp = data.layers[2] + layer_size;
  data.y_comp = data.x_comp + grid.sizes[0];
  data.z_comp = data.y_comp + grid.sizes[1];
  if (compute_error) {
    data.error_a = data.z_comp + grid.sizes[2];
    data.error_b = data.error_a + first_pass;
    CUDA_CALL(cudaMemset(data.error_a, 0, first_pass * sizeof(double)));
    CUDA_CALL(cudaDeviceSynchronize());
  }
}

void upload_components(const Grid& grid, const DeviceData& data, cudaStream_t stream,
                       double (&times)[PhaseCount]) {
  const auto precompute_start = Clock::now();
  std::vector<double> components(grid.sizes[0] + grid.sizes[1] + grid.sizes[2]);
  double* x = components.data();
  double* y = x + grid.sizes[0];
  double* z = y + grid.sizes[1];
  for (int i = 0; i < grid.sizes[0]; ++i) {
    x[i] = u_analytical_x_comp((grid.offsets[0] + i) * grid.h);
  }
  for (int j = 0; j < grid.sizes[1]; ++j) {
    y[j] = u_analytical_y_comp((grid.offsets[1] + j) * grid.h);
  }
  for (int k = 0; k < grid.sizes[2]; ++k) {
    z[k] = u_analytical_z_comp((grid.offsets[2] + k) * grid.h);
  }
  const auto copy_start = Clock::now();
  times[ComponentPrecompute] = Seconds(copy_start - precompute_start).count();
  CUDA_CALL(cudaMemcpyAsync(data.x_comp, components.data(), components.size() * sizeof(double),
                            cudaMemcpyHostToDevice, stream));
  CUDA_CALL(cudaStreamSynchronize(stream));
  times[ComponentUpload] = elapsed(copy_start);
}

void compute_planes(const Grid& grid, const DeviceData& data, int iter, int first,
                    int count, int step, cudaStream_t stream, double time_comp = 0.0) {
  const dim3 threads(32, 8, 1);
  const dim3 blocks(div_ceil(grid.sizes[0], threads.x),
                    div_ceil(grid.sizes[1], threads.y), count);
  next_layer<<<blocks, threads, 0, stream>>>(
      grid, iter, first, step, size == 1, data.layers[0], data.layers[1], data.layers[2],
      data.x_comp, data.y_comp, data.z_comp, time_comp);
  CUDA_CALL(cudaGetLastError());
}

double event_seconds(cudaEvent_t begin, cudaEvent_t end) {
  float milliseconds = 0.0f;
  CUDA_CALL(cudaEventElapsedTime(&milliseconds, begin, end));
  return milliseconds / 1000.0;
}

void compute_iter(const Grid& grid, DeviceData& data, int iter,
                  cudaStream_t stream, double (&times)[PhaseCount]) {
  if (size == 2) {
    CUDA_CALL(cudaEventRecord(data.iteration_start, stream));
    CUDA_CALL(cudaEventSynchronize(data.iteration_start));
  }

  CUDA_CALL(cudaEventRecord(data.internal_start, stream));
  compute_planes(grid, data, iter, 2, grid.sizes[2] - 2, 1, stream);
  CUDA_CALL(cudaEventRecord(data.internal_end, stream));

  if (size == 2) {
    CUDA_CALL(cudaEventRecord(data.exchange_begin, data.transfer_stream));
    const int peer = 1 - rank;
    const size_t plane = grid.plane_size;
    const size_t bytes = plane * sizeof(double);
    double* const current = data.layers[1];
    double* const recv_low = data.host_planes;
    double* const recv_high = recv_low + plane;
    double* const send_low = recv_high + plane;
    double* const send_high = send_low + plane;
    MPI_Request requests[4];
    const auto recv_start = Clock::now();
    MPI_Irecv(recv_low, grid.plane_size, MPI_DOUBLE, peer, 1, MPI_COMM_WORLD, &requests[0]);
    MPI_Irecv(recv_high, grid.plane_size, MPI_DOUBLE, peer, 0, MPI_COMM_WORLD, &requests[1]);
    times[BoundaryMpiExchange] += elapsed(recv_start);

    CUDA_CALL(cudaEventRecord(data.boundary_download_start, data.transfer_stream));
    CUDA_CALL(cudaMemcpyAsync(send_low, current + plane, bytes,
                              cudaMemcpyDeviceToHost, data.transfer_stream));
    CUDA_CALL(cudaMemcpyAsync(send_high, current + grid.sizes[2] * plane, bytes,
                              cudaMemcpyDeviceToHost, data.transfer_stream));
    CUDA_CALL(cudaEventRecord(data.boundary_download_end, data.transfer_stream));
    CUDA_CALL(cudaStreamSynchronize(data.transfer_stream));

    const auto send_start = Clock::now();
    MPI_Isend(send_low, grid.plane_size, MPI_DOUBLE, peer, 0, MPI_COMM_WORLD, &requests[2]);
    MPI_Isend(send_high, grid.plane_size, MPI_DOUBLE, peer, 1, MPI_COMM_WORLD, &requests[3]);
    const auto wait_start = Clock::now();
    MPI_Waitall(4, requests, MPI_STATUSES_IGNORE);
    const auto mpi_end = Clock::now();
    times[BoundaryMpiExchange] += Seconds(mpi_end - send_start).count();
    times[BoundaryMpiWait] += Seconds(mpi_end - wait_start).count();

    CUDA_CALL(cudaEventRecord(data.boundary_upload_start, data.transfer_stream));
    CUDA_CALL(cudaMemcpyAsync(current, recv_low, bytes,
                              cudaMemcpyHostToDevice, data.transfer_stream));
    CUDA_CALL(cudaMemcpyAsync(current + (grid.sizes[2] + 1) * plane, recv_high, bytes,
                              cudaMemcpyHostToDevice, data.transfer_stream));
    CUDA_CALL(cudaEventRecord(data.received_faces_ready, data.transfer_stream));
    CUDA_CALL(cudaStreamSynchronize(data.transfer_stream));
  }

  CUDA_CALL(cudaEventSynchronize(data.internal_end));
  const auto start = Clock::now();
  compute_planes(grid, data, iter, 1, 2, grid.sizes[2] - 1, stream);
  CUDA_CALL(cudaStreamSynchronize(stream));
  times[BoundaryComputation] += elapsed(start);

  times[InteriorComputation] += event_seconds(data.internal_start, data.internal_end);
  if (size == 2) {
    const double exchange_time = event_seconds(data.exchange_begin, data.received_faces_ready);
    const double compute_end = event_seconds(data.iteration_start, data.internal_end);
    const double transfer_end = event_seconds(data.iteration_start, data.received_faces_ready);
    times[BoundaryExchange] += exchange_time;
    times[BoundaryExchangeStall] += std::min(exchange_time, std::max(0.0, transfer_end - compute_end));
    times[BoundaryDownload] += event_seconds(data.boundary_download_start, data.boundary_download_end);
    times[BoundaryUpload] += event_seconds(data.boundary_upload_start, data.received_faces_ready);
  }
}

void accumulate_error(const Grid& grid, const DeviceData& data, double time_comp,
                      cudaStream_t stream) {
  const size_t owned = (size_t)grid.plane_size * grid.sizes[2];
  const size_t threads = div_ceil(owned, REDUCE_PER_THREAD);
  accumulate_error<<<div_ceil(threads, BLOCK_THREADS), BLOCK_THREADS, 0, stream>>>(
      grid, owned, data.layers[0], data.x_comp, data.y_comp, data.z_comp, time_comp, data.error_a);
  CUDA_CALL(cudaGetLastError());
  CUDA_CALL(cudaStreamSynchronize(stream));
}

void solve(const Grid& grid, DeviceData& data, bool compute_error,
           cudaStream_t stream, double (&times)[PhaseCount]) {
  for (int iter = 0; iter <= K; ++iter) {
    const double time_comp = (iter == 0 || compute_error) ? u_analytical_t_comp(iter * tau) : 0.0;
    if (iter == 0) {
      const auto phase = Clock::now();
      compute_planes(grid, data, iter, 1, grid.sizes[2], 1, stream, time_comp);
      CUDA_CALL(cudaStreamSynchronize(stream));
      times[InitialLayerComputation] = elapsed(phase);
    } else {
      compute_iter(grid, data, iter, stream, times);
    }

    if (compute_error) {
      const auto phase = Clock::now();
      accumulate_error(grid, data, time_comp, stream);
      times[ErrorComputation] += elapsed(phase);
    }

    double* recycled = data.layers[2];
    data.layers[2] = data.layers[1];
    data.layers[1] = data.layers[0];
    data.layers[0] = recycled;
  }
}

double collect_error(const Grid& grid, const DeviceData& data, cudaStream_t stream,
                     double (&times)[PhaseCount]) {
  const auto start = Clock::now();
  double local_error = 0.0;
  double* input = data.error_a;
  double* output = data.error_b;
  size_t count = div_ceil((size_t)grid.plane_size * grid.sizes[2], REDUCE_PER_THREAD);
  while (count > 1) {
    const size_t output_count = div_ceil(count, REDUCE_PER_THREAD);
    const size_t block_count = div_ceil(output_count, BLOCK_THREADS);
    reduce_max<<<block_count, BLOCK_THREADS, 0, stream>>>(input, count, output);
    CUDA_CALL(cudaGetLastError());
    std::swap(input, output);
    count = output_count;
  }
  CUDA_CALL(cudaStreamSynchronize(stream));

  const auto copy_start = Clock::now();
  times[ErrorGpuReduction] = Seconds(copy_start - start).count();
  CUDA_CALL(cudaMemcpy(&local_error, input, sizeof(local_error), cudaMemcpyDeviceToHost));
  times[ErrorDownload] = elapsed(copy_start);

  double max_error = 0.0;
  const auto mpi_start = Clock::now();
  MPI_Reduce(&local_error, &max_error, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  times[ErrorMpiReduction] = elapsed(mpi_start);
  times[ErrorReduction] += elapsed(start);
  return max_error;
}

void print_results(const Grid& grid, bool compute_error, double max_error,
                   const double (&times)[PhaseCount], double compute_time,
                   double initialization_time, double finalization_time, double program_time) {
  std::cout << "MPI processes: " << size << '\n'
            << "Nitems: " << grid.sizes[0] << '\n'
            << "L: " << L << '\n'
            << "Check error: " << (compute_error ? "True" : "False") << '\n'
            << "Precision: Double\n"
            << "Max error: " << std::scientific << max_error << '\n';
  std::cout.unsetf(std::ios_base::floatfield);
  std::cout << "Total time: " << compute_time << "s\n"
            << "Initialization time: " << initialization_time << "s\n"
            << "Finalization time: " << finalization_time << "s\n"
            << "Total program time: " << program_time << "s\n"
            << "STAGES TIMES:\n";
  for (int phase = 0; phase < PhaseCount; ++phase) {
    std::cout << "* " << PhaseStr[phase] << ": " << times[phase] * 1000.0 << " ms\n";
  }
}

int main(int argc, char* argv[]) {
  const auto program_start = Clock::now();
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  mpi_assert(argc == 4 && "Usage: <executable> <N> <L> <compute_error>");
  const int grid_size = std::atoi(argv[1]);
  L = std::atof(argv[2]);
  const bool compute_error = std::atoi(argv[3]) != 0;
  mpi_assert(size <= 2);
  mpi_assert(grid_size >= 3 * size + 1);
  mpi_assert(L > 0.0 && std::isfinite(L));
  mpi_assert(static_cast<long long>(grid_size) * (grid_size - 1) <= INT_MAX);

  const Grid grid = split_grid(grid_size);
  select_device();

  cudaStream_t stream;
  CUDA_CALL(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  DeviceData data;
  allocate_data(grid, compute_error, data);
  if (size == 2) {
    CUDA_CALL(cudaMallocHost(&data.host_planes, 4 * (size_t)grid.plane_size * sizeof(double)));
    CUDA_CALL(cudaStreamCreateWithFlags(&data.transfer_stream, cudaStreamNonBlocking));
    CUDA_CALL(cudaEventCreate(&data.exchange_begin));
    CUDA_CALL(cudaEventCreate(&data.received_faces_ready));
    CUDA_CALL(cudaEventCreate(&data.iteration_start));
    CUDA_CALL(cudaEventCreate(&data.boundary_download_start));
    CUDA_CALL(cudaEventCreate(&data.boundary_download_end));
    CUDA_CALL(cudaEventCreate(&data.boundary_upload_start));
  }
  CUDA_CALL(cudaEventCreate(&data.internal_start));
  CUDA_CALL(cudaEventCreate(&data.internal_end));
  double times[PhaseCount] = {};

  const auto compute_start = Clock::now();
  upload_components(grid, data, stream, times);
  times[ComponentPreparation] = elapsed(compute_start);
  solve(grid, data, compute_error, stream, times);
  const double max_error = compute_error ? collect_error(grid, data, stream, times) : 0.0;
  const auto compute_end = Clock::now();
  const double local_compute_time = Seconds(compute_end - compute_start).count();

  CUDA_CALL(cudaEventDestroy(data.internal_end));
  CUDA_CALL(cudaEventDestroy(data.internal_start));
  if (size == 2) {
    CUDA_CALL(cudaEventDestroy(data.boundary_upload_start));
    CUDA_CALL(cudaEventDestroy(data.boundary_download_end));
    CUDA_CALL(cudaEventDestroy(data.boundary_download_start));
    CUDA_CALL(cudaEventDestroy(data.iteration_start));
    CUDA_CALL(cudaEventDestroy(data.received_faces_ready));
    CUDA_CALL(cudaEventDestroy(data.exchange_begin));
    CUDA_CALL(cudaStreamDestroy(data.transfer_stream));
    CUDA_CALL(cudaFreeHost(data.host_planes));
  }
  CUDA_CALL(cudaFree(data.storage));
  CUDA_CALL(cudaStreamDestroy(stream));
  double max_times[PhaseCount] = {};
  double compute_time = 0.0;
  MPI_Reduce(times, max_times, PhaseCount, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(&local_compute_time, &compute_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  if (size == 2) {
    constexpr int boundary_phase_count = BoundaryUpload - BoundaryExchange + 1;
    double exchange_sums[boundary_phase_count] = {};
    MPI_Reduce(times + BoundaryExchange, exchange_sums, boundary_phase_count,
               MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0) {
      for (int phase = 0; phase < boundary_phase_count; ++phase) {
        max_times[BoundaryExchange + phase] = exchange_sums[phase] / size;
      }
    }
  }

  MPI_Finalize();
  const auto program_end = Clock::now();
  if (rank == 0) {
    print_results(grid, compute_error, max_error, max_times, compute_time,
                  Seconds(compute_start - program_start).count(),
                  Seconds(program_end - compute_end).count(),
                  Seconds(program_end - program_start).count());
  }
  return EXIT_SUCCESS;
}
