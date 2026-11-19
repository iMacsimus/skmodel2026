#include <iostream>
#include <type_traits>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <vector>

#include <omp.h>
#include <mpi.h>



#ifdef USE_DOUBLE
typedef double Real;
#else
typedef float Real;
#endif

constexpr int K = 20;
constexpr Real tau = (Real)(0.0005);
constexpr Real pi = (Real)(3.14159265358979323846);
constexpr Real tau2 = tau * tau;

int NItems = 256;
Real* layers[3] = {nullptr, nullptr, nullptr};
Real L = (Real)(1.0);
Real h = (Real)(0.0);

std::vector<Real> u_x_comp, u_y_comp, u_z_comp;
Real u_comp_t;
int rank = 0;
int size = 0;
MPI_Comm cart = MPI_COMM_NULL;
int range_x[2] = { 0, -1};
int range_y[2] = { 0, -1};
int range_z[2] = { 0, -1};

void mpi_call_impl(int result, int line) {
  if (result == MPI_SUCCESS) {
    return;
  }

  int initialized = 0;
  int finalized = 0;
  const bool can_use_mpi = MPI_Initialized(&initialized) == MPI_SUCCESS &&
                           initialized &&
                           MPI_Finalized(&finalized) == MPI_SUCCESS && !finalized;

  std::cerr << "[Rank: " << rank << "] MPI error at line #" << line
            << " (code " << result << ")";
  if (can_use_mpi) {
    char buf[MPI_MAX_ERROR_STRING] = {};
    int len = 0;
    if (MPI_Error_string(result, buf, &len) == MPI_SUCCESS) {
      std::cerr << ": " << buf;
    }
  }
  std::cerr << std::endl;

  if (can_use_mpi) {
    MPI_Abort(MPI_COMM_WORLD, result);
  }
  std::exit(EXIT_FAILURE);
}
#define MPI_CALL(expr) do { mpi_call_impl((expr), __LINE__); } while (0)

void mpi_assert_impl(bool condition, const char* expression,
                     const char* file, int line) {
  if (condition) {
    return;
  }

  std::cerr << "mpi assertion failed: " << expression << " ("
            << file << ':' << line << ", rank " << rank << ')' << std::endl;
  MPI_CALL(MPI_Finalize());
  std::exit(EXIT_FAILURE);
}
#define mpi_assert(condition) mpi_assert_impl((condition), #condition, __FILE__, __LINE__)

int map_idx(int k, int j, int i) {
  return k * NItems * NItems + j * NItems + i;
}

Real a_t() {
  return pi * std::sqrt(9 / (L * L) + 4 / (L * L) + 4 / (L * L));
}

Real u_analytical(Real x, Real y, Real z, Real t) {
  return std::sin(3 * pi / L * x) * std::sin(2 * pi / L * y) *
         std::sin(2 * pi / L * z) * std::cos(a_t() * t + 4 * pi);
}

Real u_analytical_x_comp(Real x) {
  return std::sin(3 * pi / L * x);
}

Real u_analytical_y_comp(Real y) {
  return std::sin(2 * pi / L * y);
}

Real u_analytical_z_comp(Real z) {
  return std::sin(2 * pi / L * z);
}

Real u_analytical_t_comp(Real t) {
  return std::cos(a_t() * t + 4 * pi);
}

Real phi(Real x, Real y, Real z) {
  return u_analytical(x, y, z, (Real)(0.0));
}

Real u_yzt_coeff(int j, int k, int iter) {
  const Real t = tau * iter;
  return std::sin(2 * pi / L * (j * h)) *
         std::sin(2 * pi / L * (k * h)) *
         std::cos(a_t() * t + 4 * pi);
}

Real compute_error_element(int j, int k, int i, Real yzt_coeff) {
  const Real *u_new = layers[0];
  Real analytical = u_x_comp[i] * yzt_coeff;
  return std::abs(u_new[map_idx(k, j, i)] - analytical);
}

Real laplacian_closed(const Real *u_cur,
                                   int j, int k,
                                   int i) {
  const int last = NItems - 1;
  j = (j == last) ? 0 : j;
  k = (k == last) ? 0 : k;

  int j_prev = (j == 0) ? last - 1 : j - 1;
  int j_next = j + 1;
  int k_prev = (k == 0) ? last - 1 : k - 1;
  int k_next = k + 1;

  int i_prev = i - 1;
  int i_next = i + 1;

  Real u_x_prev = u_cur[map_idx(k, j, i_prev)];
  Real u_center = u_cur[map_idx(k, j, i)];
  Real u_x_next = u_cur[map_idx(k, j, i_next)];
  Real u_y_prev = u_cur[map_idx(k, j_prev, i)];
  Real u_y_next = u_cur[map_idx(k, j_next, i)];
  Real u_z_prev = u_cur[map_idx(k_prev, j, i)];
  Real u_z_next = u_cur[map_idx(k_next, j, i)];

  return (u_x_prev - (Real)(2.0) * u_center + u_x_next) / (h * h)
       + (u_y_prev - (Real)(2.0) * u_center + u_y_next) / (h * h)
       + (u_z_prev - (Real)(2.0) * u_center + u_z_next) / (h * h);
}

void update_u(Real *u_new,
                            const Real *u_old,
                            int iter,
                            int center,
                            int i,
                            Real u_center,
                            Real laplacian_value,
                            Real yzt_coeff) {
  if (iter == 0) {
    u_new[center] = u_x_comp[i] * yzt_coeff;
  } else if (iter == 1) {
    u_new[center] = u_center + tau2 / (Real)(2) * laplacian_value;
  } else {
    Real u_old_at_center = u_old[center];
    u_new[center] = (Real)(2.0) * u_center - u_old_at_center
                      + tau2 * laplacian_value;
  }
}

void compute_element(int j, int k, int i, int iter, Real yzt_coeff) {
  int center = map_idx(k, j, i);

  Real *u_new = layers[0];
  Real *u_cur = layers[1];
  Real *u_old = layers[2];

  if (iter == 0) {
    u_new[center] = u_x_comp[i] * yzt_coeff;
  } else if (i == 0 || i == NItems - 1) {
    u_new[center] = (Real)(0.0);
  } else {
    Real laplacian_value = laplacian_closed(u_cur, j, k, i);
    Real u_center = u_cur[center];
    update_u(u_new, u_old, iter, center, i,
             u_center, laplacian_value, yzt_coeff);
  }
}

void precompute_u_components(int iter, int threads_count) {
  u_comp_t = u_analytical_t_comp(iter * tau);
#pragma omp parallel for schedule(static) num_threads(threads_count)
  for (int i = 0; i < NItems; ++i) {
    u_x_comp[i] = u_analytical_x_comp(i * h);
    u_y_comp[i] = u_analytical_y_comp(i * h);
    u_z_comp[i] = u_analytical_z_comp(i * h);
  }
}

Real compute_iter(int iter, int threads_count, bool compute_error) {
  if (compute_error || iter <= 1) {
    precompute_u_components(iter, threads_count);
  }

  Real maxError = (Real)(0.0);
#pragma omp parallel for schedule(static) reduction(max : maxError) num_threads(threads_count)
  for (int k = 0; k < NItems; ++k) {
    Real uz = u_z_comp[k];
    for (int j = 0; j < NItems; ++j) {
      Real uy = u_y_comp[j];
      Real yzt_coeff = uz * uy * u_comp_t;
      for (int i = 0; i < NItems; ++i) {
        compute_element(j, k, i, iter, yzt_coeff);
        if (compute_error) {
          maxError =
              std::max(maxError, compute_error_element(j, k, i, yzt_coeff));
        }
      }
    }
  }

  return maxError;
}

int main(int argc, char *argv[]) {
  MPI_CALL(MPI_Init(&argc, &argv));
  MPI_CALL(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));

  MPI_CALL(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
  MPI_CALL(MPI_Comm_size(MPI_COMM_WORLD, &size));

  mpi_assert(argc == 5 && "Usage: main-mpi <N> <L> <compute_error> <threads>");

  NItems = std::atoi(argv[1]);
  L = (Real)std::atof(argv[2]);
  bool compute_error = std::atoi(argv[3]) != 0;
  int threads_count = std::atoi(argv[4]);

  mpi_assert(NItems >= 2);
  mpi_assert(L > (Real)(0.0));

  int dims[3] = {0, 0, 0};
  const int periods[3] = {0, 1, 1};
  const int axis_sizes[3] = {NItems, NItems - 1, NItems - 1};
  MPI_CALL(MPI_Dims_create(size, 3, dims));
  for (int axis = 0; axis < 3; ++axis) {
    mpi_assert(dims[axis] <= axis_sizes[axis]);
  }
  MPI_CALL(MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &cart));
  int coords[3];
  MPI_CALL(MPI_Cart_coords(cart, rank, 3, coords));

  int* ranges[3] = {range_x, range_y, range_z};
  for (int axis = 0; axis < 3; ++axis) {
    const int base = axis_sizes[axis] / dims[axis];
    const int remainder = axis_sizes[axis] % dims[axis];
    const int coord = coords[axis];
    const int start = coord * base + std::min(coord, remainder);
    const int count = base + (coord < remainder);
    ranges[axis][0] = start;
    ranges[axis][1] = start + count - 1;
  }

  h = L / (NItems - 1);

  size_t bufSz = (size_t)NItems * NItems * NItems;
  std::vector<Real> layer0(bufSz);
  std::vector<Real> layer1(bufSz);
  std::vector<Real> layer2(bufSz);
  u_x_comp.resize(NItems);
  u_y_comp.resize(NItems);
  u_z_comp.resize(NItems);
  layers[0] = layer0.data();
  layers[1] = layer1.data();
  layers[2] = layer2.data();

  Real maxError = (Real)(0.0);
  auto start = std::chrono::high_resolution_clock::now();
  for (int iter = 0; iter <= K; ++iter) {
    maxError = std::max(maxError, compute_iter(iter, threads_count, compute_error));

    Real *recycled = layers[2];
    layers[2] = layers[1];
    layers[1] = layers[0];
    layers[0] = recycled;
  }
  auto end = std::chrono::high_resolution_clock::now();
  double duration = std::chrono::duration<double>(end - start).count();
  std::cout << "Nitems: " << NItems << std::endl;
  std::cout << "L: " << L << std::endl;
  std::cout << "Check error: " << (compute_error ? "True" : "False")
            << std::endl;
  std::cout << "Threads: " << threads_count << std::endl;
  std::cout << "Precision: " << (std::is_same<Real, double>::value ? "Double" : "Single") << std::endl;
  std::cout << "Max error: "
            << std::scientific << maxError << "\n";
  std::cout.unsetf(std::ios_base::floatfield);
  std::cout << "Total time: " << duration << "s" << std::endl;
  MPI_CALL(MPI_Comm_free(&cart));
  MPI_CALL(MPI_Finalize());
  return 0;
}
