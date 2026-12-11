#include <mpi.h>

#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <iostream>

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

int main(int argc, char* argv[]) {
  MPI_Init(&argc, &argv);

  int rank = 0;
  int ranks = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);

  int grid_size = 0;
  double length = 0.0;
  bool compute_error = false;
  const bool valid = parse_arguments(argc, argv, grid_size, length, compute_error);

  if (rank == 0) {
    if (valid) {
      std::cout << "MPI processes: " << ranks << '\n'
                << "Nitems: " << grid_size << '\n'
                << "L: " << length << '\n'
                << "Check error: " << (compute_error ? "True" : "False") << '\n';
    } else {
      std::cerr << "Usage: " << argv[0] << " <N >= 2> <L > 0> <compute_error: 0|1>\n";
    }
  }

  MPI_Finalize();
  return valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
