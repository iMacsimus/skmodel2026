#ifndef SEQ_H
#define SEQ_H

void compute16_internal(float* grid[3], int j, int k, int ibase, int iter);
void compute16_bound(float* grid[3], int j, int k, int ibase, int iter);

#endif // SEQ_H
