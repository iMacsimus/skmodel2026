#ifndef SEQ_H
#define SEQ_H

namespace seq {

void compute_block_internal(float* grid[3], int j, int k, int ibase, int iter);
void compute_block_bound(float* grid[3], int j, int k, int ibase, int iter);

float a_t(float t);
float u_analytical(float x, float y, float z, float t);
float phi(float x, float y, float z);

}  // namespace seq

#endif // SEQ_H
