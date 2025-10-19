/*
 * de_common.h: Header file with utilities and macro definitions for
 * the optimization of the Hodgkin-Huxley and Circadian scientific models
 * through Differential Evolution (see de_cpu.cpp and de_gpu.cu).
 * Copyright (C) 2024-2025  Manuel de Castro <manuel@infor.uva.es>
 *                          Roberto R. Osorio <roberto.osorio@udc.es>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program. If not, see <https://www.gnu.org/licenses/>.
 */
#ifndef _CIRCADIAN_REF_H_
#define _CIRCADIAN_REF_H_

#define IS_NAN(x) ((x) != (x))

/*
 * SIMPLE FUNCTIONS:
 */
#define MAX(A, B) ((A) > (B) ? (A) : (B))
#define MIN(A, B) ((A) < (B) ? (A) : (B))
#define IABS(A) ((A) < 0 ? -(A) : (A))

#ifdef __CUDACC__
__host__ __device__
#endif // __CUDACC__
inline bool equal_doubles(double a, double b)
{
	// Assert the 2 data types are of same size:
	static_assert(sizeof(long long int) == sizeof(double));

	long long int i_a, i_b;

	memcpy(&i_a, &a, sizeof(double));
	memcpy(&i_b, &b, sizeof(double));

	return IABS(i_a - i_b) <= 1;
}

#ifndef HH_MODEL
#ifndef __CUDACC__
#ifndef EXPANDED_CIRCADIAN_MODEL
#define n1 vars[0]
#define n2 vars[1]
#define g1 vars[2]
#define g2 vars[3]
#define m1 vars[4]
#define m2 vars[5]
#define m3 vars[6]
#define m4 vars[7]
#define m5 vars[8]
#define m6 vars[9]
#define m7 vars[10]
#define k1 vars[11]
#define k2 vars[12]
#define k3 vars[13]
#define k4 vars[14]
#define k5 vars[15]
#define k6 vars[16]
#define k7 vars[17]
#define p1 vars[18]
#define p2 vars[19]
#define p3 vars[20]
#define r1 vars[21]
#define r2 vars[22]
#define r3 vars[23]
#define r4 vars[24]
#define q1 vars[25]
#define q2 vars[26]
#else // EXPANDED_CIRCADIAN_MODEL
#define n1 vars[0]
#define n2 vars[1]
#define n3 vars[2]
#define n4 vars[3]
#define n5 vars[4]
#define g1 vars[5]
#define g2 vars[6]
#define g3 vars[7]
#define g4 vars[8]
#define g5 vars[9]
#define g6 vars[10]
#define m1 vars[11]
#define m2 vars[12]
#define m3 vars[13]
#define m4 vars[14]
#define m5 vars[15]
#define m6 vars[16]
#define m7 vars[17]
#define m8 vars[18]
#define m9 vars[19]
#define m10 vars[20]
#define m11 vars[21]
#define m12 vars[22]
#define m13 vars[23]
#define m14 vars[24]
#define m15 vars[25]
#define k1 vars[26]
#define k2 vars[27]
#define k3 vars[28]
#define k4 vars[29]
#define k5 vars[30]
#define k6 vars[31]
#define k7 vars[32]
#define k8 vars[33]
#define k9 vars[34]
#define k10 vars[35]
#define k11 vars[36]
#define k12 vars[37]
#define k13 vars[38]
#define p1 vars[39]
#define p2 vars[40]
#define p3 vars[41]
#define p4 vars[42]
#define p5 vars[43]
#define r1 vars[44]
#define r2 vars[45]
#define r3 vars[46]
#define r4 vars[47]
#define r5 vars[48]
#define r6 vars[49]
#define r7 vars[50]
#define r8 vars[51]
#define q1 vars[52]
#define q2 vars[53]
#define q3 vars[54]
#define exp_a vars[55]
#define exp_b vars[56]
#define exp_c vars[57]
#define exp_d vars[58]
#define exp_e vars[59]
#define exp_f vars[60]
#endif // EXPANDED_CIRCADIAN_MODEL
#else // __CUDACC__
#ifndef EXPANDED_CIRCADIAN_MODEL
#define n1 sols[0][tid]
#define n2 sols[1][tid]
#define g1 sols[2][tid]
#define g2 sols[3][tid]
#define m1 sols[4][tid]
#define m2 sols[5][tid]
#define m3 sols[6][tid]
#define m4 sols[7][tid]
#define m5 sols[8][tid]
#define m6 sols[9][tid]
#define m7 sols[10][tid]
#define k1 sols[11][tid]
#define k2 sols[12][tid]
#define k3 sols[13][tid]
#define k4 sols[14][tid]
#define k5 sols[15][tid]
#define k6 sols[16][tid]
#define k7 sols[17][tid]
#define p1 sols[18][tid]
#define p2 sols[19][tid]
#define p3 sols[20][tid]
#define r1 sols[21][tid]
#define r2 sols[22][tid]
#define r3 sols[23][tid]
#define r4 sols[24][tid]
#define q1 sols[25][tid]
#define q2 sols[26][tid]
#else // EXPANDED_CIRCADIAN_MODEL
#define n1 vars[0][tid]
#define n2 vars[1][tid]
#define n3 vars[2][tid]
#define n4 vars[3][tid]
#define n5 vars[4][tid]
#define g1 vars[5][tid]
#define g2 vars[6][tid]
#define g3 vars[7][tid]
#define g4 vars[8][tid]
#define g5 vars[9][tid]
#define g6 vars[10][tid]
#define m1 vars[11][tid]
#define m2 vars[12][tid]
#define m3 vars[13][tid]
#define m4 vars[14][tid]
#define m5 vars[15][tid]
#define m6 vars[16][tid]
#define m7 vars[17][tid]
#define m8 vars[18][tid]
#define m9 vars[19][tid]
#define m10 vars[20][tid]
#define m11 vars[21][tid]
#define m12 vars[22][tid]
#define m13 vars[23][tid]
#define m14 vars[24][tid]
#define m15 vars[25][tid]
#define k1 vars[26][tid]
#define k2 vars[27][tid]
#define k3 vars[28][tid]
#define k4 vars[29][tid]
#define k5 vars[30][tid]
#define k6 vars[31][tid]
#define k7 vars[32][tid]
#define k8 vars[33][tid]
#define k9 vars[34][tid]
#define k10 vars[35][tid]
#define k11 vars[36][tid]
#define k12 vars[37][tid]
#define k13 vars[38][tid]
#define p1 vars[39][tid]
#define p2 vars[40][tid]
#define p3 vars[41][tid]
#define p4 vars[42][tid]
#define p5 vars[43][tid]
#define r1 vars[44][tid]
#define r2 vars[45][tid]
#define r3 vars[46][tid]
#define r4 vars[47][tid]
#define r5 vars[48][tid]
#define r6 vars[49][tid]
#define r7 vars[50][tid]
#define r8 vars[51][tid]
#define q1 vars[52][tid]
#define q2 vars[53][tid]
#define q3 vars[54][tid]
#define exp_a vars[55][tid]
#define exp_b vars[56][tid]
#define exp_c vars[57][tid]
#define exp_d vars[58][tid]
#define exp_e vars[59][tid]
#define exp_f vars[60][tid]
#endif // EXPANDED_CIRCADIAN_MODEL
#endif // !__CUDACC__
#endif // !HH_MODEL

#ifndef EXPANDED_CIRCADIAN_MODEL
#define N_VARS_CIRCADIAN 27 // Number of optimizable variables (Circadian).
#define N_DEP_VARS_CIRCADIAN 7 // Number of dependent variables.
#else // EXPANDED_CIRCADIAN_MODEL
#define N_VARS_CIRCADIAN 61 // Number of optimizable variables.
#define N_DEP_VARS_CIRCADIAN 13 // Number of dependent variables.
#endif // !EXPANDED_CIRCADIAN_MODEL

#define N_VARS_HH 11
#define N_DEP_VARS_HH 4

#ifdef HH_MODEL
#define N_VARS N_VARS_HH
#define N_DEP_VARS N_DEP_VARS_HH
#else // !HH_MODEL
#define N_VARS N_VARS_CIRCADIAN
#define N_DEP_VARS N_DEP_VARS_CIRCADIAN
#endif // HH_MODEL

// CIRCADIAN --
// Dependent variables a.k.a. function results
// These macros take into account the increment incurred
// by the Runge-Kutta-4-5 method, for simplicity reasons:
#define CL_m_idx 0
#define CL_c_idx 1
#define CL_n_idx 2
#define CT_m_idx 3
#define CT_c_idx 4
#define CT_n_idx 5
#define CL_m (y0[CL_m_idx] + dy[CL_m_idx])
#define CL_c (y0[CL_c_idx] + dy[CL_c_idx])
#define CL_n (y0[CL_n_idx] + dy[CL_n_idx])
#define CT_m (y0[CT_m_idx] + dy[CT_m_idx])
#define CT_c (y0[CT_c_idx] + dy[CT_c_idx])
#define CT_n (y0[CT_n_idx] + dy[CT_n_idx])
#ifdef EXPANDED_CIRCADIAN_MODEL
#define CX_m_idx 6
#define CX_c_idx 7
#define CX_n_idx 8
#define CY_m_idx 9
#define CY_c_idx 10
#define CY_n_idx 11
#define CP_n_idx 12
#define CX_m (y0[CX_m_idx] + dy[CX_m_idx])
#define CX_c (y0[CX_c_idx] + dy[CX_c_idx])
#define CX_n (y0[CX_n_idx] + dy[CX_n_idx])
#define CY_m (y0[CY_m_idx] + dy[CY_m_idx])
#define CY_c (y0[CY_c_idx] + dy[CY_c_idx])
#define CY_n (y0[CY_n_idx] + dy[CY_n_idx])
#else // !EXPANDED_CIRCADIAN_MODEL
#define CP_n_idx 6
#endif // EXPANDED_CIRCADIAN_MODEL
#define CP_n (y0[CP_n_idx] + dy[CP_n_idx])

#ifdef _DEBUG_PRINTS_
static const char *HH_param_names[] = { "V", "n", "m", "h" };
#ifdef EXPANDED_CIRCADIAN_MODEL
static const char *circadian_param_names[] = { "clm", "clc", "cln", "ctm", "ctc", "ctn", "cxm", "cxc", "cxn", "cym", "cyc", "cyn", "cpn" };
#else // !EXPANDED_CIRCADIAN_MODEL
static const char *circadian_param_names[] = { "clm", "clc", "cln", "ctm", "ctc", "ctn", "cpn" };
#endif // EXPANDED_CIRCADIAN_MODEL
#endif //  _DEBUG_PRINTS_

#define URAND ((double)rand() / ((double)RAND_MAX + 1.0))

/*
 * RUNGE-KUTTA CONSTANTS:
 */
// Runge-Kutta-Fehlber 4-5 (Circadian):
#define RK45_A2 ( 1.0 / 4.0)
#define RK45_A3 ( 3.0 / 8.0)
#define RK45_A4 (12.0 / 13.0)
#define RK45_A5 ( 1.0 / 1.0)
#define RK45_A6 ( 1.0 / 2.0)
#define RK45_K2_1 (1.0 / 4.0)
#define RK45_K3_1 (3.0 / 32.0)
#define RK45_K3_2 (9.0 / 32.0)
#define RK45_K4_1 ( 1932.0 / 2197.0)
#define RK45_K4_2 (-7200.0 / 2197.0)
#define RK45_K4_3 ( 7296.0 / 2197.0)
#define RK45_K5_1 (  8341.0 / 4104.0)
#define RK45_K5_2 (-32832.0 / 4104.0)
#define RK45_K5_3 ( 29440.0 / 4104.0)
#define RK45_K5_4 (  -845.0 / 4104.0)
#define RK45_K6_1 ( -6080.0 / 20520.0)
#define RK45_K6_2 ( 41040.0 / 20520.0)
#define RK45_K6_3 (-28352.0 / 20520.0)
#define RK45_K6_4 (  9295.0 / 20520.0)
#define RK45_K6_5 ( -5643.0 / 20520.0)
// 5th order solution coefficients:
#define RK45_B1 ( 33440.0 / 282150.0)
#define RK45_B2 (     0.0 / 282150.0)
#define RK45_B3 (146432.0 / 282150.0)
#define RK45_B4 (142805.0 / 282150.0)
#define RK45_B5 (-50787.0 / 282150.0)
#define RK45_B6 ( 10260.0 / 282150.0)
// 4th order solution coefficients:
#define RK45_C1 (  25.0 / 216.0)
#define RK45_C2 (   0.0 / 1.0)
#define RK45_C3 (1408.0 / 2565.0)
#define RK45_C4 (2197.0 / 4104.0)
#define RK45_C5 (  -1.0 / 5.0)
#define RK45_C6 (   0.0 / 5.0)

// Runge-Kutta 4 (HH):
#define RK4_A2 (1.0 / 2.0)
#define RK4_A3 (1.0 / 2.0)
#define RK4_A4 (2.0 / 2.0)
#define RK4_K2_1 (1.0 / 2.0)
#define RK4_K3_1 (0.0 / 2.0)
#define RK4_K3_2 (1.0 / 2.0)
#define RK4_K4_1 (0.0 / 2.0)
#define RK4_K4_2 (0.0 / 2.0)
#define RK4_K4_3 (2.0 / 2.0)
#define RK4_B1 (1.0 / 6.0)
#define RK4_B2 (2.0 / 6.0)
#define RK4_B3 (2.0 / 6.0)
#define RK4_B4 (1.0 / 6.0)

/*
 * CIRCADIAN MODEL FUNCTIONS / EQUATIONS
 */
//#define L(t) (ceil(sin(M_PI * (t) / 12.0 + 0.001) / 2.0))
#define L(t) ((int)(t) % 24 < 12)
#define dCL_m(t) (q1 * CP_n * L(t) + n1 * CT_n / (g1 + CT_n) - m1 * CL_m / (k1 + CL_m))
#define dCL_c(t) (p1 * CL_m - r1 * CL_c + r2 * CL_n - m2 * CL_c / (k2 + CL_c))
#define dCL_n(t) (r1 * CL_c - r2 * CL_n - m3 * CL_n / (k3 + CL_n))
#define dCT_m(t) (n2 * (g2 * g2) / ((g2 * g2) + (CL_n * CL_n)) - m4 * CT_m / (k4 + CT_m))
#define dCT_c(t) (p2 * CT_m - r3 * CT_c + r4 * CT_n - m5 * CT_c / (k5 + CT_c))
#define dCT_n(t) (r3 * CT_c - r4 * CT_n - m6 * CT_n / (k6 + CT_n))
#define dCP_n(t) ((1 - L(t)) * p3 - m7 * CP_n / (k7 + CP_n) - q2 * L(t) * CP_n)

// RK45 Method control constants:
#define ERR_MIN 1e-10
#define ERR_MAX 1e-7
//#define DT_MIN 1e-9
#ifdef HH_MODEL
#define DT_MIN 0.04
#define DT_MAX 0.04
#else // !HH_MODEL
#define DT_MIN 1e-3
#define DT_MAX 1e-1
#endif // HH_MODEL
#define T_IDX(t) ((int)((t) / DT_MIN))
#define VALID_DT(dt) (DT_MIN * T_IDX(dt))

// Differential evolution constants:
#define HYBRIDIZATION_FACTOR 0.9
#define HYBRIDIZATION_THRESHOLD 0.9
#ifndef N_SOLS
#define N_SOLS 50
#endif // N_SOLS
// For memory alignment: smallest "power of 2-like" greater than N_SOLS.
#define N_SOLS_ALIGNMENT \
    (N_SOLS < 64 ? 64 \
    : N_SOLS < 128 ? 128 \
    : N_SOLS < 192 ? 192 \
	: N_SOLS < 224 ? 224 \
	: N_SOLS)
#ifndef N_ISLANDS
#define N_ISLANDS 4
#endif // N_ISLANDS
#ifndef N_GENERATIONS
#define N_GENERATIONS 100000
#endif // N_GENERATIONS
#ifndef N_RK_ITERS
#define N_RK_ITERS 100
#endif // N_RK_ITERS
#ifndef MIN_SOLS
#define MIN_SOLS (N_RK_ITERS / 2)
#endif // !MIN_SOLS

#ifdef __CUDACC__
#define init_thread_ids()                                                             \
	__attribute__((unused)) int tid = threadIdx.x;                                    \
	__attribute__((unused)) int bid = blockIdx.x;                                     \
	__attribute__((unused)) int id = bid * blockDim.x + tid;
#define CUDA_CHECK(op)                                                                \
    {                                                                                 \
        cudaError_t error = op;                                                       \
        if (error != cudaSuccess) {                                                   \
            fprintf(stderr, "\tCUDA Error at: %s::%d\n %s: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorName(error), cudaGetErrorString(error));              \
            fflush(stderr);                                                           \
            exit(EXIT_FAILURE);                                                       \
        }                                                                             \
    }
#define CUDA_CHECK_KERNEL()                                                           \
    {                                                                                 \
        cudaError_t error = cudaGetLastError();                                       \
        if (error != cudaSuccess) {                                                   \
            fprintf(stderr, "\tCUDA Error at: %s::%d\n %s: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorName(error), cudaGetErrorString(error));              \
            fflush(stderr);                                                           \
            exit(EXIT_FAILURE);                                                       \
        }                                                                             \
    }
#else // !__CUDACC__
#define init_thread_ids() __attribute__((unused)) int id = (bid * N_SOLS + tid);
#endif // __CUDACC__
#endif // _CIRCADIAN_REF_H_
