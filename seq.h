#ifndef SEQ_H
#define SEQ_H

#include "define.h"

namespace seq {

void compute_block_internal(Real* grid[3], int j, int k, int ibase, int iter);
void compute_block_bound(Real* grid[3], int j, int k, int ibase, int iter);
Real compute_error_block(Real* grid[3], int j, int k, int ibase, int iter);

Real a_t(Real t);
Real u_analytical(Real x, Real y, Real z, Real t);
Real phi(Real x, Real y, Real z);

}  // namespace seq

#endif // SEQ_H
