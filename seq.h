#ifndef SEQ_H
#define SEQ_H

#include "define.h"

namespace seq {

void compute_block(int ibase, int j, int k,
                   int iter, Real yzt_coeff);
Real compute_error_block(int ibase, int j, int k, Real yzt_coeff);

Real u_analytical(Real x, Real y, Real z, Real t);
Real u_analytical_x_comp(Real x);
Real u_analytical_y_comp(Real y);
Real u_analytical_z_comp(Real z);
Real u_analytical_t_comp(Real t);
Real phi(Real x, Real y, Real z);
Real u_yzt_coeff(int j, int k, int iter);

}  // namespace seq

#endif // SEQ_H
