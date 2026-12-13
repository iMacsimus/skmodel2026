#include <cuda_runtime.h>
#include <math_constants.h>
#include <mpi.h>
#include <sys/resource.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "common.h"

int rank = 0;
int size = 0;
double L = 1.0;

constexpr int BLOCK_THREADS = 256;

bool parse_arguments(int argc, char* argv[], int& grid_size, double& length,
                     bool& compute_error) {
  if (argc != 4) {
    return false;
  }

  char* end = nullptr;
  errno = 0;
  const long grid = std::strtol(argv[1], &end, 10);
  if (errno != 0 || *end != '\0' || grid < 2 || grid > INT_MAX) {
    return false;
  }

  errno = 0;
  length = std::strtod(argv[2], &end);
  if (errno != 0 || *end != '\0' || !std::isfinite(length) || length <= 0.0) {
    return false;
  }

  const char* error_flag = argv[3];
  if ((error_flag[0] != '0' && error_flag[0] != '1') || error_flag[1] != '\0') {
    return false;
  }

  grid_size = (int)grid;
  compute_error = error_flag[0] == '1';
  return true;
}

void check_cuda(cudaError_t status, const char* call, int line) {
  if (status != cudaSuccess) {
    std::cerr << "Rank " << rank << ", line " << line << ": " << call
              << ": " << cudaGetErrorString(status) << std::endl;
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
}
#define CUDA_CALL(call) check_cuda((call), #call, __LINE__)

struct Grid {
  int nx, ny, nz;
  int z_offset;
  int plane_size;
  double h;
};

struct DeviceData {
  double* layers[3] = {};
  double* x_comp = nullptr;
  double* y_comp = nullptr;
  double* z_comp = nullptr;
  double* error_a = nullptr;
  double* error_b = nullptr;
  double* storage = nullptr;
  size_t bytes = 0;
  double* host_planes = nullptr;
  cudaStream_t transfer_stream;
  cudaEvent_t internal_start, internal_end;
  cudaEvent_t exchange_begin, halos_ready;
  double exchange_seconds = 0.0;
  double overlap_seconds = 0.0;
  double boundary_wait_seconds = 0.0;
};

using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

size_t groups_for(size_t count, size_t width) {
  return (count + width - 1) / width;
}

Grid split_grid(int n) {
  const int periodic_z = n - 1;
  const int base = periodic_z / size;
  const int remainder = periodic_z % size;
  return {n, n - 1, base + (rank < remainder),
          rank * base + std::min(rank, remainder), n * (n - 1), L / (n - 1)};
}

int select_device() {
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
  // With one visible device, both local test ranks can use GPU 0 in WSL.
  const int device = local_rank % devices;
  CUDA_CALL(cudaSetDevice(device));
  return device;
}

__global__ void initial_layer(Grid grid, double* layer,
                              const double* x, const double* y, const double* z,
                              double time_comp) {
  const unsigned int cell = blockIdx.x * blockDim.x + threadIdx.x;
  if (cell >= (unsigned int)grid.plane_size) {
    return;
  }
  const int i = cell % grid.nx;
  const int j = cell / grid.nx;
  const int k = blockIdx.y + 1;
  const size_t center = (size_t)k * grid.plane_size + cell;
  layer[center] = (i == 0 || i == grid.nx - 1)
      ? 0.0 : x[i] * (z[k - 1] * y[j] * time_comp);
}

__global__ void advance_layer(Grid grid, int iter, int first_plane, int plane_step, bool local_halo,
                              double* next, const double* current, const double* previous) {
  const unsigned int cell = blockIdx.x * blockDim.x + threadIdx.x;
  if (cell >= (unsigned int)grid.plane_size) {
    return;
  }
  const int i = cell % grid.nx;
  const int j = cell / grid.nx;
  const int k = first_plane + blockIdx.y * plane_step;
  const size_t center = (size_t)k * grid.plane_size + cell;
  if (i == 0 || i == grid.nx - 1) {
    next[center] = 0.0;
    return;
  }

  const size_t y_prev = j == 0 ? center + (size_t)(grid.ny - 1) * grid.nx : center - grid.nx;
  const size_t y_next = j == grid.ny - 1 ? center - (size_t)(grid.ny - 1) * grid.nx : center + grid.nx;
  const size_t z_prev = local_halo && k == 1
      ? (size_t)grid.nz * grid.plane_size + cell : center - grid.plane_size;
  const size_t z_next = local_halo && k == grid.nz
      ? grid.plane_size + cell : center + grid.plane_size;
  const double u = current[center];
  const double lap = laplacian(u, current[center - 1], current[center + 1],
                              current[y_prev], current[y_next],
                              current[z_prev], current[z_next],
                              grid.h);
  const double old = iter == 1 ? 0.0 : previous[center];
  next[center] = next_value(iter, u, old, lap);
}

__device__ double block_max(double value, double* scratch) {
  const unsigned int lane = threadIdx.x;
  scratch[lane] = value;
  for (unsigned int stride = BLOCK_THREADS / 2; stride > 0; stride /= 2) {
    __syncthreads();
    if (lane < stride) {
      scratch[lane] = fmax(scratch[lane], scratch[lane + stride]);
    }
  }
  return lane == 0 ? scratch[0] : 0.0;
}

__global__ void error_per_block(Grid grid, size_t owned, const double* layer,
                               const double* x, const double* y, const double* z,
                               double time_comp, double* output) {
  const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  double error = 0;
  if (index < owned) {
    const int cell = index % grid.plane_size;
    const int k = index / grid.plane_size;
    const double analytical = x[cell % grid.nx] * (z[k] * y[cell / grid.nx] * time_comp);
    error = fabs(layer[grid.plane_size + index] - analytical);
    if (isnan(error)) {
      error = CUDART_INF;
    }
  }
  __shared__ double scratch[BLOCK_THREADS];
  const double maximum = block_max(error, scratch);
  if (threadIdx.x == 0) {
    output[blockIdx.x] = fmax(output[blockIdx.x], maximum);
  }
}

__global__ void reduce_max(const double* input, size_t count, double* output) {
  const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ double scratch[BLOCK_THREADS];
  const double maximum = block_max(index < count ? input[index] : 0.0, scratch);
  if (threadIdx.x == 0) {
    output[blockIdx.x] = maximum;
  }
}

enum Phase {
  Setup, Upload, TimeSteps, InitialLayer, ExchangePost, Internal, ExchangeWait, ExchangeWindow,
  Boundary, ErrorAccumulation, ErrorReduction, Download, ErrorMpi, Cleanup, PhaseCount
};

void allocate_data(const Grid& grid, bool compute_error, DeviceData& data) {
  const size_t layer_size = (size_t)grid.plane_size * (grid.nz + 2);
  const size_t owned = (size_t)grid.plane_size * grid.nz;
  const size_t first_pass = compute_error ? groups_for(owned, BLOCK_THREADS) : 0;
  const size_t second_pass = groups_for(first_pass, BLOCK_THREADS);
  const size_t count = 3 * layer_size + grid.nx + grid.ny + grid.nz + first_pass + second_pass;
  data.bytes = count * sizeof(double);
  CUDA_CALL(cudaMalloc(&data.storage, data.bytes));
  data.layers[0] = data.storage;
  data.layers[1] = data.layers[0] + layer_size;
  data.layers[2] = data.layers[1] + layer_size;
  data.x_comp = data.layers[2] + layer_size;
  data.y_comp = data.x_comp + grid.nx;
  data.z_comp = data.y_comp + grid.ny;
  if (compute_error) {
    data.error_a = data.z_comp + grid.nz;
    data.error_b = data.error_a + first_pass;
    CUDA_CALL(cudaMemset(data.error_a, 0, first_pass * sizeof(double)));
    CUDA_CALL(cudaDeviceSynchronize());
  }
}

double upload_components(const Grid& grid, const DeviceData& data, cudaStream_t stream) {
  std::vector<double> components(grid.nx + grid.ny + grid.nz);
  double* x = components.data();
  double* y = x + grid.nx;
  double* z = y + grid.ny;
  for (int i = 0; i < grid.nx; ++i) {
    x[i] = u_analytical_x_comp(i * grid.h);
  }
  for (int j = 0; j < grid.ny; ++j) {
    y[j] = u_analytical_y_comp(j * grid.h);
  }
  for (int k = 0; k < grid.nz; ++k) {
    z[k] = u_analytical_z_comp((grid.z_offset + k) * grid.h);
  }
  const auto start = Clock::now();
  CUDA_CALL(cudaMemcpyAsync(data.x_comp, components.data(), components.size() * sizeof(double),
                            cudaMemcpyHostToDevice, stream));
  CUDA_CALL(cudaStreamSynchronize(stream));
  return elapsed(start);
}

void compute_planes(const Grid& grid, const DeviceData& data, int iter, int first,
                    int count, int step, cudaStream_t stream) {
  const dim3 blocks(groups_for(grid.plane_size, BLOCK_THREADS), count);
  advance_layer<<<blocks, BLOCK_THREADS, 0, stream>>>(
      grid, iter, first, step, size == 1, data.layers[0], data.layers[1], data.layers[2]);
  CUDA_CALL(cudaGetLastError());
}

double event_seconds(cudaEvent_t begin, cudaEvent_t end) {
  float milliseconds = 0.0f;
  CUDA_CALL(cudaEventElapsedTime(&milliseconds, begin, end));
  return milliseconds / 1000.0;
}

void compute_iter(const Grid& grid, DeviceData& data, int iter,
                  cudaStream_t stream, double (&times)[PhaseCount]) {
  if (grid.nz > 2) {
    CUDA_CALL(cudaEventRecord(data.internal_start, stream));
    compute_planes(grid, data, iter, 2, grid.nz - 2, 1, stream);
    CUDA_CALL(cudaEventRecord(data.internal_end, stream));
  }

  if (size == 2) {
    const auto exchange_start = Clock::now();
    if (grid.nz > 2) {
      CUDA_CALL(cudaStreamWaitEvent(data.transfer_stream, data.internal_start, 0));
    }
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
    MPI_Irecv(recv_low, grid.plane_size, MPI_DOUBLE, peer, 1, MPI_COMM_WORLD, &requests[0]);
    MPI_Irecv(recv_high, grid.plane_size, MPI_DOUBLE, peer, 0, MPI_COMM_WORLD, &requests[1]);
    // Both streams read the owned planes. Only the transfer stream writes the halos.
    CUDA_CALL(cudaMemcpyAsync(send_low, current + plane, bytes,
                              cudaMemcpyDeviceToHost, data.transfer_stream));
    CUDA_CALL(cudaMemcpyAsync(send_high, current + grid.nz * plane, bytes,
                              cudaMemcpyDeviceToHost, data.transfer_stream));
    CUDA_CALL(cudaStreamSynchronize(data.transfer_stream));
    MPI_Isend(send_low, grid.plane_size, MPI_DOUBLE, peer, 0, MPI_COMM_WORLD, &requests[2]);
    MPI_Isend(send_high, grid.plane_size, MPI_DOUBLE, peer, 1, MPI_COMM_WORLD, &requests[3]);
    times[ExchangePost] += elapsed(exchange_start);

    const auto wait_start = Clock::now();
    MPI_Waitall(4, requests, MPI_STATUSES_IGNORE);
    times[ExchangeWait] += elapsed(wait_start);
    CUDA_CALL(cudaMemcpyAsync(current, recv_low, bytes,
                              cudaMemcpyHostToDevice, data.transfer_stream));
    CUDA_CALL(cudaMemcpyAsync(current + (grid.nz + 1) * plane, recv_high, bytes,
                              cudaMemcpyHostToDevice, data.transfer_stream));
    CUDA_CALL(cudaEventRecord(data.halos_ready, data.transfer_stream));
    CUDA_CALL(cudaStreamSynchronize(data.transfer_stream));
    times[ExchangeWindow] += elapsed(exchange_start);
  }

  if (grid.nz > 2) {
    CUDA_CALL(cudaEventSynchronize(data.internal_end));
  }
  const auto start = Clock::now();
  compute_planes(grid, data, iter, 1, std::min(2, grid.nz), grid.nz - 1, stream);
  CUDA_CALL(cudaStreamSynchronize(stream));
  times[Boundary] += elapsed(start);

  double internal_seconds = 0.0;
  if (grid.nz > 2) {
    internal_seconds = event_seconds(data.internal_start, data.internal_end);
    times[Internal] += internal_seconds;
  }
  if (size == 2) {
    const double exchange_seconds = event_seconds(data.exchange_begin, data.halos_ready);
    double overlap_seconds = 0.0;
    if (grid.nz > 2) {
      const double exchange_offset = event_seconds(data.internal_start, data.exchange_begin);
      overlap_seconds = std::min(exchange_seconds, std::max(0.0, internal_seconds - exchange_offset));
    }
    data.exchange_seconds += exchange_seconds;
    data.overlap_seconds += overlap_seconds;
    data.boundary_wait_seconds += exchange_seconds - overlap_seconds;
  }
}

void accumulate_error(const Grid& grid, const DeviceData& data, double time_comp,
                      cudaStream_t stream) {
  const size_t owned = (size_t)grid.plane_size * grid.nz;
  error_per_block<<<groups_for(owned, BLOCK_THREADS), BLOCK_THREADS, 0, stream>>>(
      grid, owned, data.layers[0], data.x_comp, data.y_comp, data.z_comp, time_comp, data.error_a);
  CUDA_CALL(cudaGetLastError());
  CUDA_CALL(cudaStreamSynchronize(stream));
}

void solve(const Grid& grid, DeviceData& data, bool compute_error,
           cudaStream_t stream, double (&times)[PhaseCount]) {
  MPI_Barrier(MPI_COMM_WORLD);
  const auto start = Clock::now();
  for (int iter = 0; iter <= K; ++iter) {
    const double time_comp = (iter == 0 || compute_error) ? u_analytical_t_comp(iter * tau) : 0.0;
    if (iter == 0) {
      const auto phase = Clock::now();
      const dim3 blocks(groups_for(grid.plane_size, BLOCK_THREADS), grid.nz);
      initial_layer<<<blocks, BLOCK_THREADS, 0, stream>>>(
          grid, data.layers[0], data.x_comp, data.y_comp, data.z_comp, time_comp);
      CUDA_CALL(cudaGetLastError());
      CUDA_CALL(cudaStreamSynchronize(stream));
      times[InitialLayer] = elapsed(phase);
    } else {
      compute_iter(grid, data, iter, stream, times);
    }

    if (compute_error) {
      const auto phase = Clock::now();
      accumulate_error(grid, data, time_comp, stream);
      times[ErrorAccumulation] += elapsed(phase);
    }

    double* recycled = data.layers[2];
    data.layers[2] = data.layers[1];
    data.layers[1] = data.layers[0];
    data.layers[0] = recycled;
  }
  times[TimeSteps] = elapsed(start);
}

double collect_error(const Grid& grid, const DeviceData& data, cudaStream_t stream,
                     double (&times)[PhaseCount]) {
  auto start = Clock::now();
  double* input = data.error_a;
  double* output = data.error_b;
  for (size_t count = groups_for((size_t)grid.plane_size * grid.nz, BLOCK_THREADS); count > 1;
       count = groups_for(count, BLOCK_THREADS)) {
    reduce_max<<<groups_for(count, BLOCK_THREADS), BLOCK_THREADS, 0, stream>>>(input, count, output);
    CUDA_CALL(cudaGetLastError());
    std::swap(input, output);
  }
  CUDA_CALL(cudaStreamSynchronize(stream));
  times[ErrorReduction] = elapsed(start);

  double local_error = 0.0;
  start = Clock::now();
  CUDA_CALL(cudaMemcpy(&local_error, input, sizeof(local_error), cudaMemcpyDeviceToHost));
  times[Download] = elapsed(start);

  double max_error = 0.0;
  start = Clock::now();
  MPI_Reduce(&local_error, &max_error, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  times[ErrorMpi] = elapsed(start);
  return max_error;
}

void print_results(const Grid& grid, bool compute_error, double max_error,
                   const double (&times)[PhaseCount], const unsigned long long (&memory)[2][3],
                   const double (&exchange)[2][3],
                   double finalize, double program) {
  const char* labels[PhaseCount] = {
      "Setup wall time", "Host to device time", "Total time", "Initial layer time",
      "Halo download and MPI posting time", "Internal compute time", "MPI wait time",
      "Halo exchange window", "Boundary compute time", "Error accumulation time", "Final error reduction GPU time",
      "Device to host time", "Final error reduction MPI time", "Cleanup wall time"};
  std::cout << "MPI processes: " << size << '\n'
            << "Nitems: " << grid.nx << '\n'
            << "L: " << L << '\n'
            << "Check error: " << (compute_error ? "True" : "False") << '\n'
            << "Precision: Double\n"
            << "Max error: " << std::scientific << max_error << '\n';
  std::cout.unsetf(std::ios_base::floatfield);
  for (int phase = 0; phase < PhaseCount; ++phase) {
    std::cout << labels[phase] << ": " << times[phase] << "s\n";
  }
  std::cout << "MPI finalize wall time on rank 0: " << finalize << "s\n"
            << "Program wall time on rank 0: " << program << "s\n";
  unsigned long long peak_device_bytes = 0;
  for (int process = 0; process < size; ++process) {
    peak_device_bytes = std::max(peak_device_bytes, memory[process][0]);
    std::cout << "Rank " << process << ": GPU " << memory[process][2]
              << ", peak GPU allocations " << memory[process][0] << " B"
              << ", peak host RSS " << memory[process][1] << " KiB\n";
    if (size == 2) {
      const double total = exchange[process][0];
      const double hidden = exchange[process][1];
      std::cout << "Rank " << process << ": timed halo exchange " << total << " s"
                << ", overlapped " << hidden << " s (" << (total > 0.0 ? 100.0 * hidden / total : 0.0)
                << "%), halo exchange after internal compute " << exchange[process][2] << " s\n";
    }
  }
  std::cout << "Max GPU allocation per rank: " << peak_device_bytes << " B\n"
            << "MPI host payload sent per rank: "
            << (size == 2 ? 2ULL * K * grid.plane_size * sizeof(double) : 0) << " B\n";
}

int main(int argc, char* argv[]) {
  const auto program_start = Clock::now();
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  int grid_size = 0;
  bool compute_error = false;
  if (!parse_arguments(argc, argv, grid_size, L, compute_error) || size > 2 ||
      grid_size <= size || (long long)grid_size * (grid_size - 1) > INT_MAX) {
    if (rank == 0) {
      std::cerr << "Usage: " << argv[0] << " <N >= ranks + 1> <L > 0> <compute_error: 0|1>\n"
                << "Use one or two MPI ranks and a plane of at most INT_MAX elements.\n";
    }
    MPI_Finalize();
    return EXIT_FAILURE;
  }

  const Grid grid = split_grid(grid_size);
  const int device = select_device();
  cudaDeviceProp properties;
  CUDA_CALL(cudaGetDeviceProperties(&properties, device));
  if (compute_error && groups_for((size_t)grid.plane_size * grid.nz, BLOCK_THREADS) >
      (size_t)properties.maxGridSize[0]) {
    std::cerr << "Rank " << rank << ": grid exceeds CUDA launch limits." << std::endl;
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  cudaStream_t stream;
  CUDA_CALL(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  DeviceData data;
  allocate_data(grid, compute_error, data);
  if (size == 2) {
    CUDA_CALL(cudaMallocHost(&data.host_planes, 4 * (size_t)grid.plane_size * sizeof(double)));
    CUDA_CALL(cudaStreamCreateWithFlags(&data.transfer_stream, cudaStreamNonBlocking));
    CUDA_CALL(cudaEventCreate(&data.exchange_begin));
    CUDA_CALL(cudaEventCreate(&data.halos_ready));
  }
  if (grid.nz > 2) {
    CUDA_CALL(cudaEventCreate(&data.internal_start));
    CUDA_CALL(cudaEventCreate(&data.internal_end));
  }
  double times[PhaseCount] = {};
  times[Upload] = upload_components(grid, data, stream);
  times[Setup] = elapsed(program_start) - times[Upload];

  solve(grid, data, compute_error, stream, times);
  const double max_error = compute_error ? collect_error(grid, data, stream, times) : 0.0;

  const auto cleanup = Clock::now();
  if (grid.nz > 2) {
    CUDA_CALL(cudaEventDestroy(data.internal_end));
    CUDA_CALL(cudaEventDestroy(data.internal_start));
  }
  if (size == 2) {
    CUDA_CALL(cudaEventDestroy(data.halos_ready));
    CUDA_CALL(cudaEventDestroy(data.exchange_begin));
    CUDA_CALL(cudaStreamDestroy(data.transfer_stream));
    CUDA_CALL(cudaFreeHost(data.host_planes));
  }
  CUDA_CALL(cudaFree(data.storage));
  CUDA_CALL(cudaStreamDestroy(stream));
  times[Cleanup] = elapsed(cleanup);
  double max_times[PhaseCount] = {};
  MPI_Reduce(times, max_times, PhaseCount, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

  rusage usage = {};
  getrusage(RUSAGE_SELF, &usage);
  const unsigned long long local_memory[] = {data.bytes, (unsigned long long)usage.ru_maxrss,
                                             (unsigned long long)device};
  unsigned long long memory[2][3] = {};
  MPI_Gather(local_memory, 3, MPI_UNSIGNED_LONG_LONG, memory, 3,
             MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
  const double local_exchange[] = {data.exchange_seconds, data.overlap_seconds,
                                   data.boundary_wait_seconds};
  double exchange[2][3] = {};
  MPI_Gather(local_exchange, 3, MPI_DOUBLE, exchange, 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  const auto finalize = Clock::now();
  MPI_Finalize();
  if (rank == 0) {
    print_results(grid, compute_error, max_error, max_times, memory, exchange,
                  elapsed(finalize), elapsed(program_start));
  }
  return EXIT_SUCCESS;
}
