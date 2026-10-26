#ifndef DEFINE_H
#define DEFINE_H

#ifdef USE_DOUBLE
typedef double Real;
#else
typedef float Real;
#endif

#ifdef ISPC
extern uniform int NItems;
#else
extern "C" {
extern int NItems;
}
#endif

#define N (NItems-1)
#define K 20
#define BLOCK_SIZE 16
#define L (Real)(1.0)
#define TAU (Real)(0.0005)

#define pi (Real)(3.14159265358979323846)
#define h (L / N)
#define tau2 (TAU * TAU)
#define T (TAU * K)

#endif
