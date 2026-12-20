#include <iostream>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <sstream>
#include <vector>

#include <mpi.h>

#include "common.h"

using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;

int NItems = 256;
double* layers[3] = {nullptr, nullptr, nullptr};
double L = 1.0;
double h = 0.0;

std::vector<double> u_x_comp, u_y_comp, u_z_comp;
int rank = 0;
int size = 0;
MPI_Comm cart = MPI_COMM_NULL;
int offsets[3] = {};
int sizes[3] = {};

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

struct Face {
  int neighbor;
  MPI_Datatype type;
  size_t offset_to_send;
  size_t offset_to_recv;
};

void setup_processes_grid() {
  int dims[3] = {};
  const int periods[3] = {0, 1, 1};
  const int axis_sizes[3] = {NItems, NItems - 1, NItems - 1};
  MPI_Dims_create(size, 3, dims);
  for (int axis = 0; axis < 3; ++axis) {
    mpi_assert(dims[axis] <= axis_sizes[axis]);
  }

  MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &cart);
  int coords[3];
  MPI_Cart_coords(cart, rank, 3, coords);
  for (int axis = 0; axis < 3; ++axis) {
    const int base = axis_sizes[axis] / dims[axis];
    const int remainder = axis_sizes[axis] % dims[axis];
    offsets[axis] = coords[axis] * base + std::min(coords[axis], remainder);
    sizes[axis] = base + (coords[axis] < remainder);
  }

#ifdef DEBUG_INFO
  if (rank == 0) {
    std::cout << "Process grid: " << dims[0] << 'x' << dims[1] << 'x'
              << dims[2] << std::endl;
  }
  std::ostringstream block_info;
  block_info << "Rank " << rank << ": block "
             << sizes[0] << 'x' << sizes[1] << 'x' << sizes[2]
             << ", index ranges: [" << offsets[0] << ", "
             << offsets[0] + sizes[0] - 1 << "]x[" << offsets[1] << ", "
             << offsets[1] + sizes[1] - 1 << "]x[" << offsets[2] << ", "
             << offsets[2] + sizes[2] - 1 << "]\n";
  std::cout << block_info.str() << std::flush;
#endif
}

int map_idx(int k, int j, int i) {
  const int local_i = i - offsets[0] + 1;
  const int local_j = j - offsets[1] + 1;
  const int local_k = k - offsets[2] + 1;
  return (local_k * (sizes[1] + 2) + local_j) * (sizes[0] + 2) + local_i;
}

MPI_Datatype create_face_mpi_subarray(int axis) {
  const int shape[3] = {sizes[2] + 2, sizes[1] + 2, sizes[0] + 2};
  int face_shape[3] = {sizes[2], sizes[1], sizes[0]};
  const int start[3] = {0, 0, 0};
  face_shape[2 - axis] = 1;

  MPI_Datatype subarray;
  MPI_Type_create_subarray(3, shape, face_shape, start,
                           MPI_ORDER_C, MPI_DOUBLE, &subarray);
  MPI_Type_commit(&subarray);
  return subarray;
}

void setup_faces(Face (&faces)[6]) {
  for (int axis = 0; axis < 3; ++axis) {
    Face& lower = faces[2 * axis];
    Face& upper = faces[2 * axis + 1];
    MPI_Cart_shift(cart, axis, 1, &lower.neighbor, &upper.neighbor);
    lower.type = create_face_mpi_subarray(axis);
    upper.type = create_face_mpi_subarray(axis);

    int first[3] = {offsets[0], offsets[1], offsets[2]};
    lower.offset_to_send = map_idx(first[2], first[1], first[0]);
    --first[axis];
    lower.offset_to_recv = map_idx(first[2], first[1], first[0]);

    first[axis] = offsets[axis] + sizes[axis] - 1;
    upper.offset_to_send = map_idx(first[2], first[1], first[0]);
    ++first[axis];
    upper.offset_to_recv = map_idx(first[2], first[1], first[0]);
  }
}

void exhange_data_async(const Face (&faces)[6], MPI_Request (&requests)[12]) {
  double* current = layers[1];
  for (int side = 0; side < 6; ++side) {
    const Face& face = faces[side];
    MPI_Irecv(current + face.offset_to_recv, 1, face.type, face.neighbor,
              side ^ 1, cart, &requests[side]);
  }
  for (int side = 0; side < 6; ++side) {
    const Face& face = faces[side];
    MPI_Isend(current + face.offset_to_send, 1, face.type, face.neighbor,
              side, cart, &requests[6 + side]);
  }
}

void free_faces(Face (&faces)[6]) {
  for (Face& face : faces) {
    MPI_Type_free(&face.type);
  }
}

void precompute_u_components() {
  u_x_comp.resize(NItems);
  u_y_comp.resize(NItems - 1);
  u_z_comp.resize(NItems - 1);

  for (int i = offsets[0]; i < offsets[0] + sizes[0]; ++i) {
    u_x_comp[i] = u_analytical_x_comp(i * h);
  }
  for (int j = offsets[1]; j < offsets[1] + sizes[1]; ++j) {
    u_y_comp[j] = u_analytical_y_comp(j * h);
  }
  for (int k = offsets[2]; k < offsets[2] + sizes[2]; ++k) {
    u_z_comp[k] = u_analytical_z_comp(k * h);
  }
}

double compute_element(int k, int j, int i, size_t center, int iter, double analytical) {
  if (i == 0 || i == NItems - 1) {
    return 0.0;
  }
  if (iter == 0) {
    return analytical;
  }

  const double* current = layers[1];
  const double lap = laplacian(current[center],
                               current[map_idx(k, j, i - 1)], current[map_idx(k, j, i + 1)],
                               current[map_idx(k, j - 1, i)], current[map_idx(k, j + 1, i)],
                               current[map_idx(k - 1, j, i)], current[map_idx(k + 1, j, i)], h);
  return next_value(iter, current[center], layers[2][center], lap);
}

double compute_box(const int (&begin)[3], const int (&end)[3], int iter,
                   int threads_count, bool compute_error, double time_component) {
  double max_error = 0.0;

#ifdef MPI_USE_OPENMP
#pragma omp parallel for collapse(3) schedule(static) reduction(max : max_error) num_threads(threads_count)
#endif
  for (int k = begin[2]; k < end[2]; ++k) {
    for (int j = begin[1]; j < end[1]; ++j) {
      for (int i = begin[0]; i < end[0]; ++i) {
        const double yzt = u_z_comp[k] * u_y_comp[j] * time_component;
        const size_t center = map_idx(k, j, i);
        const double analytical = u_x_comp[i] * yzt;
        const double value = compute_element(k, j, i, center, iter, analytical);
        layers[0][center] = value;
        if (compute_error) {
          max_error = std::max(max_error, std::abs(value - analytical));
        }
      }
    }
  }

  return max_error;
}

double compute_internal(int iter, int threads_count, bool compute_error,
                        double time_component) {
  const int begin[3] = {offsets[0] + 1, offsets[1] + 1, offsets[2] + 1};
  const int end[3] = {offsets[0] + sizes[0] - 1, offsets[1] + sizes[1] - 1,
                      offsets[2] + sizes[2] - 1};
  return compute_box(begin, end, iter, threads_count, compute_error, time_component);
}

double compute_face(int face, int iter, int threads_count, bool compute_error,
                    double time_component) {
  const int axis = face / 2;
  const bool upper = face % 2 != 0;

  int begin[3] = {offsets[0], offsets[1], offsets[2]};
  int end[3] = {offsets[0] + sizes[0], offsets[1] + sizes[1], offsets[2] + sizes[2]};
  const int plane = upper ? end[axis] - 1 : begin[axis];
  begin[axis] = plane;
  end[axis] = plane + 1;
  return compute_box(begin, end, iter, threads_count, compute_error, time_component);
}

enum Phase {
  TotalComputation,
  ComponentPrecompute,
  InitialLayerComputation,
  InteriorComputation,
  BoundaryComputation,
  BoundaryExchange,
  BoundaryExchangePosting,
  BoundaryExchangeWait,
  FinalMpiReduction,
  PhaseCount
};

const char* const phase_names[PhaseCount] = {"Total time",
                                           "Component precompute",
                                           "Initial layer computation",
                                           "Interior computation",
                                           "Boundary computation",
                                           "Boundary exchange",
                                           "Boundary exchange posting",
                                           "Boundary exchange wait",
                                           "Final MPI reduction"};

double compute_iter(int iter, int threads_count, bool compute_error,
                    const Face (&faces)[6], double (&times)[PhaseCount]) {
  const double time_component = u_analytical_t_comp(iter * tau);
  MPI_Request requests[12];
  const auto exchange_start = Clock::now();
  if (iter > 0) {
    exhange_data_async(faces, requests);
  }

  const auto interior_start = Clock::now();
  double max_error = compute_internal(iter, threads_count, compute_error, time_component);
  const auto interior_end = Clock::now();
  if (iter > 0) {
    MPI_Waitall(12, requests, MPI_STATUSES_IGNORE);
  }

  const auto boundary_start = Clock::now();
  for (int face = 0; face < 6; ++face) {
    max_error = std::max(max_error, compute_face(face, iter, threads_count,
                                                compute_error, time_component));
  }
  const double boundary_time = Seconds(Clock::now() - boundary_start).count();
  const double interior_time = Seconds(interior_end - interior_start).count();
  if (iter == 0) {
    times[InitialLayerComputation] += interior_time + boundary_time;
  } else {
    times[InteriorComputation] += interior_time;
    times[BoundaryComputation] += boundary_time;
    times[BoundaryExchange] += Seconds(boundary_start - exchange_start).count();
    times[BoundaryExchangePosting] += Seconds(interior_start - exchange_start).count();
    times[BoundaryExchangeWait] += Seconds(boundary_start - interior_end).count();
  }
  return max_error;
}

double solve(int threads_count, bool compute_error, const Face (&faces)[6],
             double (&times)[PhaseCount]) {
  const auto precompute_start = Clock::now();
  precompute_u_components();
  times[ComponentPrecompute] = Seconds(Clock::now() - precompute_start).count();
  double local_error = 0.0;
  for (int iter = 0; iter <= K; ++iter) {
    local_error = std::max(local_error, compute_iter(iter, threads_count, compute_error, faces, times));
    double* recycled = layers[2];
    layers[2] = layers[1];
    layers[1] = layers[0];
    layers[0] = recycled;
  }
  double max_error = 0.0;
  const auto reduction_start = Clock::now();
  MPI_Reduce(&local_error, &max_error, 1, MPI_DOUBLE, MPI_MAX, 0, cart);
  times[FinalMpiReduction] = Seconds(Clock::now() - reduction_start).count();
  return max_error;
}

int main(int argc, char* argv[]) {
  const auto program_start = Clock::now();
#ifdef MPI_USE_OPENMP
  int provided = MPI_THREAD_SINGLE;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
#else
  MPI_Init(&argc, &argv);
#endif
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

#ifdef MPI_USE_OPENMP
  mpi_assert(provided >= MPI_THREAD_FUNNELED);
#endif
  mpi_assert(argc == 5 && "Usage: <executable> <N> <L> <compute_error> <threads>");
  NItems = std::atoi(argv[1]);
  L = std::atof(argv[2]);
  const bool compute_error = std::atoi(argv[3]) != 0;
  const int threads_count = std::atoi(argv[4]);
  mpi_assert(NItems >= 2);
  mpi_assert(L > 0.0 && std::isfinite(L));
#ifdef MPI_USE_OPENMP
  mpi_assert(threads_count > 0);
#else
  mpi_assert(threads_count == 1);
#endif
  h = L / (NItems - 1);

  setup_processes_grid();
  Face faces[6];
  setup_faces(faces);

  double max_error = 0.0;
  double max_times[PhaseCount] = {};
  Clock::time_point compute_start, compute_end;
  {
    const size_t buffer_size = static_cast<size_t>(sizes[0] + 2) *
                               (sizes[1] + 2) * (sizes[2] + 2);
    std::vector<double> buffers[3];
    for (int layer = 0; layer < 3; ++layer) {
      buffers[layer].resize(buffer_size);
      layers[layer] = buffers[layer].data();
    }
    MPI_Barrier(cart);
    double times[PhaseCount] = {};
    compute_start = Clock::now();
    max_error = solve(threads_count, compute_error, faces, times);
    compute_end = Clock::now();
    times[TotalComputation] = Seconds(compute_end - compute_start).count();
    MPI_Reduce(times, max_times, PhaseCount, MPI_DOUBLE, MPI_MAX, 0, cart);
  }
  u_x_comp.clear();
  u_x_comp.shrink_to_fit();
  u_y_comp.clear();
  u_y_comp.shrink_to_fit();
  u_z_comp.clear();
  u_z_comp.shrink_to_fit();
  free_faces(faces);
  MPI_Comm_free(&cart);
  MPI_Finalize();
  const auto program_end = Clock::now();

  if (rank == 0) {
    std::cout << "MPI processes: " << size << '\n'
              << "Nitems: " << NItems << '\n'
              << "L: " << L << '\n'
              << "Check error: " << (compute_error ? "True" : "False") << '\n'
              << "Threads: " << threads_count << '\n'
              << "Precision: Double" << '\n'
              << "Max error: " << std::scientific << max_error << '\n'
              << phase_names[TotalComputation] << ": " << std::defaultfloat
              << max_times[TotalComputation] << "s\n"
              << "Initialization time: " << Seconds(compute_start - program_start).count() << "s\n"
              << "Finalization time: " << Seconds(program_end - compute_end).count() << "s\n"
              << "Total program time: " << Seconds(program_end - program_start).count() << "s\n"
              << "CPU STAGES TIMES (rank max):\n";
    for (int phase = ComponentPrecompute; phase < PhaseCount; ++phase) {
      std::cout << "* " << phase_names[phase] << ": " << max_times[phase] * 1000.0 << " ms\n";
    }
  }
  return 0;
}
