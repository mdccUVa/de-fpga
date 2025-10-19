/*
 * de_gpu.cu: CUDA implementation of the optimization of the Hodgkin-Huxley
 * and Circadian scientific models through Differential Evolution.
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
#include <iostream>
#include <cfloat>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstring>
#include <math.h>

#include <curand_kernel.h>

#include "de_common.h"

int print_gpu_info(int gpu_idx)
{
    cudaDeviceProp prop;
    CUDA_CHECK( cudaGetDeviceProperties(&prop, gpu_idx) );

    std::cout << "=== Properties for NVIDIA GPU device #" << gpu_idx << " ===" << std::endl;
    std::cout << "Name: " << prop.name << std::endl;
    std::cout << "Total global memory: " << prop.totalGlobalMem << " bytes; " << float(prop.totalGlobalMem) / (1 << 30) << " GiB" << std::endl;
    std::cout << "L2 cache size: " << prop.l2CacheSize << " bytes; " << float(prop.l2CacheSize) / (1 << 20) << " MiB" << std::endl;
    std::cout << "Total constant memory: " << prop.totalConstMem << " bytes; " << float(prop.totalConstMem) / (1 << 10) << " KiB" << std::endl;
    std::cout << "Shared memory per block: " << prop.sharedMemPerBlock << " bytes; " << float(prop.sharedMemPerBlock) / (1 << 10) << " KiB" << std::endl;
    std::cout << "Registers per block: " << prop.regsPerBlock << std::endl;
    std::cout << "Warp size: " <<  prop.warpSize << std::endl;
    std::cout << "Max threads per block: " << prop.maxThreadsPerBlock << std::endl;
    std::cout << "Max block dimensions: " << prop.maxThreadsDim[0] << ", " << prop.maxThreadsDim[1] << ", " << prop.maxThreadsDim[2] << std::endl;
    std::cout << "Max grid dimensions: " << prop.maxGridSize[0] << ", " << prop.maxGridSize[1] << ", " << prop.maxGridSize[2] << std::endl;
    std::cout << "Clock frequency: " << prop.clockRate << " KHz; " << float(prop.clockRate) / (1000) << " MHz" << std::endl;
    std::cout << "Memory frequency: " << prop.memoryClockRate << " KHz; " << float(prop.memoryClockRate) / (1000) << " MHz" << std::endl;
    std::cout << "Memory bus width (bits): " << prop.memoryBusWidth << std::endl;
    std::cout << "CUDA compute capability: " << prop.major << "." << prop.minor << std::endl;
    std::cout << "Multiprocessor count: " << prop.multiProcessorCount << std::endl;
    std::cout << "Max threads per multiprocessor: " << prop.maxThreadsPerMultiProcessor << std::endl;
    std::cout << "Unified addressing: " << (prop.unifiedAddressing ? "YES" : "NO") << std::endl;  
    std::cout << "Can map host memory: " << (prop.canMapHostMemory ? "YES" : "NO") << std::endl;
    std::cout << std::endl;

    return prop.major * 10 + prop.minor;
}

__device__
double max_limits_circadian[N_VARS_CIRCADIAN] = {
    7.45131712776779, // n1
    7.45131712776779, // n2
    1.63888934569085, // g1
    1.63888934569085, // g2
    25.7484103572225, // m1
    25.7484103572225, // m2
    25.7484103572225, // m3
    25.7484103572225, // m4
    25.7484103572225, // m5
    25.7484103572225, // m6
    25.7484103572225, // m7
    21.5638522873571, // k1
    21.5638522873571, // k2
    21.5638522873571, // k3
    21.5638522873571, // k4
    21.5638522873571, // k5
    21.5638522873571, // k6
    21.5638522873571, // k7
    6.00842329151553, // p1
    6.00842329151553, // p2
    6.00842329151553, // p3
    22.4318948497616, // r1
    22.4318948497616, // r2
    22.4318948497616, // r3
    22.4318948497616, // r4
    3.27541570300571, // q1
    3.27541570300571, // q2
};

__device__
double min_limits_circadian[N_VARS_CIRCADIAN] = {
    0,                 // n1
    0,                 // n2
    0,                 // g1
    0,                 // g2
    0,                 // m1
    0,                 // m2
    0,                 // m3
    0,                 // m4
    0,                 // m5
    0,                 // m6
    0,                 // m7
    0,                 // k1
    0,                 // k2
    0,                 // k3
    0,                 // k4
    0,                 // k5
    0,                 // k6
    0,                 // k7
    0,                 // p1
    0,                 // p2
    0,                 // p3
    0,                 // r1
    0,                 // r2
    0,                 // r3
    0,                 // r4
    0.303028593988573, // q1
    0.303028593988573, // q2
};

__device__
double min_limits_HH[N_VARS_HH] = {
	0.007053266,
	7.023366832,
	0.070273491,
	0.07045321,
	0.05005937,
	-0.064285303,
	0.088456068,
	0.008926812,
	2.82406736,
	-0.072009501,
	-0.129722194
};

__device__
double max_limits_HH[N_VARS_HH] = {
	0.012937529,
	12.98093645,
	0.129556221,
	0.12955225,
	0.089741609,
	-0.036230578,
	0.161909409,
	0.016063047,
	5.184195704,
	-0.039165663,
	-0.070504456
};

#ifndef HH_MODEL
__device__
inline void circadian(double t,
                      double &dcl_m, double &dcl_c, double &dcl_n,
                      double &dct_m, double &dct_c, double &dct_n,
#ifdef EXPANDED_CIRCADIAN_MODEL
                      double &dcx_m, double &dcx_c, double &dcx_n,
                      double &dcy_m, double &dcy_c, double &dcy_n,
#endif // EXPANDED_CIRCADIAN_MODEL
                      double &dcp_n,
                      double sols[N_VARS][N_SOLS_ALIGNMENT],
					  double * __restrict__ y0, double * __restrict__ dy)
{
	init_thread_ids();

	dcl_m = dCL_m(t);
	dcl_c = dCL_c(t);
	dcl_n = dCL_n(t);
	dct_m = dCT_m(t);
	dct_c = dCT_c(t);
	dct_n = dCT_n(t);
#ifdef EXPANDED_CIRCADIAN_MODEL
	dcx_m = dCX_m(t);
	dcx_c = dCX_c(t);
	dcx_n = dCX_n(t);
	dcy_m = dCY_m(t);
	dcy_c = dCY_c(t);
	dcy_n = dCY_n(t);
#endif // EXPANDED_CIRCADIAN_MODEL
	dcp_n = dCP_n(t);
}

__device__
double circadian_rk45_step(double t, double h, double y0[N_DEP_VARS_CIRCADIAN], double y_out5[N_DEP_VARS_CIRCADIAN],
                  double sols[N_VARS][N_SOLS_ALIGNMENT])
{
	double dcl_m1, dcl_m2, dcl_m3, dcl_m4, dcl_m5, dcl_m6;
	double dcl_c1, dcl_c2, dcl_c3, dcl_c4, dcl_c5, dcl_c6;
	double dcl_n1, dcl_n2, dcl_n3, dcl_n4, dcl_n5, dcl_n6;
	double dct_m1, dct_m2, dct_m3, dct_m4, dct_m5, dct_m6;
	double dct_c1, dct_c2, dct_c3, dct_c4, dct_c5, dct_c6;
	double dct_n1, dct_n2, dct_n3, dct_n4, dct_n5, dct_n6;
#ifdef EXPANDED_CIRCADIAN_MODEL
	double dcx_m1, dcx_m2, dcx_m3, dcx_m4, dcx_m5, dcx_m6;
	double dcx_c1, dcx_c2, dcx_c3, dcx_c4, dcx_c5, dcx_c6;
	double dcx_n1, dcx_n2, dcx_n3, dcx_n4, dcx_n5, dcx_n6;
	double dcy_m1, dcy_m2, dcy_m3, dcy_m4, dcy_m5, dcy_m6;
	double dcy_c1, dcy_c2, dcy_c3, dcy_c4, dcy_c5, dcy_c6;
	double dcy_n1, dcy_n2, dcy_n3, dcy_n4, dcy_n5, dcy_n6;
#endif // EXPANDED_CIRCADIAN_MODEL
	double dcp_n1, dcp_n2, dcp_n3, dcp_n4, dcp_n5, dcp_n6;

	// Array to store the increments to y0 in each step:
	double y0_increments[N_DEP_VARS];

	// Array to store the 4th order solutions to compute the error:
	double y4[N_DEP_VARS];

	int i = 0;
	for (i = 0; i < N_DEP_VARS; ++i)
		y0_increments[i] = 0.0;
#ifdef _DEBUG_PRINTS_
	for (i = 0; i < N_DEP_VARS - 1; ++i)
		fprintf(stdout, "%s: %lf + %lf; ", circadian_param_names[i], y0[i], y0_increments[i]);
	fprintf(stdout, "%s: %lf + %lf\n", circadian_param_names[i], y0[i], y0_increments[i]);
#endif // _DEBUG_PRINTS_
	circadian(t, dcl_m1, dcl_c1, dcl_n1, dct_m1, dct_c1, dct_n1,
#ifdef EXPANDED_CIRCADIAN_MODEL
	          dcx_m1, dcx_c1, dcx_n1, dcy_m1, dcy_c1, dcy_n1,
#endif // EXPANDED_CIRCADIAN_MODEL
	          dcp_n1, sols, y0, y0_increments);
	y0_increments[CL_m_idx] = RK45_K2_1 * dcl_m1 * h;
	y0_increments[CL_c_idx] = RK45_K2_1 * dcl_c1 * h;
	y0_increments[CL_n_idx] = RK45_K2_1 * dcl_n1 * h;
	y0_increments[CT_m_idx] = RK45_K2_1 * dct_m1 * h;
	y0_increments[CT_c_idx] = RK45_K2_1 * dct_c1 * h;
	y0_increments[CT_n_idx] = RK45_K2_1 * dct_n1 * h;
#ifdef EXPANDED_CIRCADIAN_MODEL
	y0_increments[CX_m_idx] = RK45_K2_1 * dcx_m1 * h;
	y0_increments[CX_c_idx] = RK45_K2_1 * dcx_c1 * h;
	y0_increments[CX_n_idx] = RK45_K2_1 * dcx_n1 * h;
	y0_increments[CY_m_idx] = RK45_K2_1 * dcy_m1 * h;
	y0_increments[CY_c_idx] = RK45_K2_1 * dcy_c1 * h;
	y0_increments[CY_n_idx] = RK45_K2_1 * dcy_n1 * h;
#endif // EXPANDED_CIRCADIAN_MODEL
	y0_increments[CP_n_idx] = RK45_K2_1 * dcp_n1 * h;
#ifdef _DEBUG_PRINTS_
	for (i = 0; i < N_DEP_VARS - 1; ++i)
		fprintf(stdout, "%s: %lf + %lf; ", circadian_param_names[i], y0[i], y0_increments[i]);
	fprintf(stdout, "%s: %lf + %lf\n", circadian_param_names[i], y0[i], y0_increments[i]);
#endif // _DEBUG_PRINTS_
	circadian(t + RK45_A2 * h, dcl_m2, dcl_c2, dcl_n2, dct_m2, dct_c2, dct_n2,
#ifdef EXPANDED_CIRCADIAN_MODEL
	          dcx_m2, dcx_c2, dcx_n2, dcy_m2, dcy_c2, dcy_n2,
#endif // EXPANDED_CIRCADIAN_MODEL
	          dcp_n2, sols, y0, y0_increments);

	y0_increments[CL_m_idx] = (RK45_K3_1 * dcl_m1 + RK45_K3_2 * dcl_m2) * h;
	y0_increments[CL_c_idx] = (RK45_K3_1 * dcl_c1 + RK45_K3_2 * dcl_c2) * h;
	y0_increments[CL_n_idx] = (RK45_K3_1 * dcl_n1 + RK45_K3_2 * dcl_n2) * h;
	y0_increments[CT_m_idx] = (RK45_K3_1 * dct_m1 + RK45_K3_2 * dct_m2) * h;
	y0_increments[CT_c_idx] = (RK45_K3_1 * dct_c1 + RK45_K3_2 * dct_c2) * h;
	y0_increments[CT_n_idx] = (RK45_K3_1 * dct_n1 + RK45_K3_2 * dct_n2) * h;
#ifdef EXPANDED_CIRCADIAN_MODEL
	y0_increments[CX_m_idx] = (RK45_K3_1 * dcx_m1 + RK45_K3_2 * dcx_m2) * h;
	y0_increments[CX_c_idx] = (RK45_K3_1 * dcx_c1 + RK45_K3_2 * dcx_c2) * h;
	y0_increments[CX_n_idx] = (RK45_K3_1 * dcx_n1 + RK45_K3_2 * dcx_n2) * h;
	y0_increments[CY_m_idx] = (RK45_K3_1 * dcy_m1 + RK45_K3_2 * dcy_m2) * h;
	y0_increments[CY_c_idx] = (RK45_K3_1 * dcy_c1 + RK45_K3_2 * dcy_c2) * h;
	y0_increments[CY_n_idx] = (RK45_K3_1 * dcy_n1 + RK45_K3_2 * dcy_n2) * h;
#endif // EXPANDED_CIRCADIAN_MODEL
	y0_increments[CP_n_idx] = (RK45_K3_1 * dcp_n1 + RK45_K3_2 * dcp_n2) * h;
#ifdef _DEBUG_PRINTS_
	for (i = 0; i < N_DEP_VARS - 1; ++i)
		fprintf(stdout, "%s: %lf + %lf; ", circadian_param_names[i], y0[i], y0_increments[i]);
	fprintf(stdout, "%s: %lf + %lf\n", circadian_param_names[i], y0[i], y0_increments[i]);
#endif // _DEBUG_PRINTS_
	circadian(t + RK45_A3 * h, dcl_m3, dcl_c3, dcl_n3, dct_m3, dct_c3, dct_n3,
#ifdef EXPANDED_CIRCADIAN_MODEL
	          dcx_m3, dcx_c3, dcx_n3, dcy_m3, dcy_c3, dcy_n3,
#endif // EXPANDED_CIRCADIAN_MODEL
	          dcp_n3, sols, y0, y0_increments);

	y0_increments[CL_m_idx] = (RK45_K4_1 * dcl_m1 + RK45_K4_2 * dcl_m2 + RK45_K4_3 * dcl_m3) * h;
	y0_increments[CL_c_idx] = (RK45_K4_1 * dcl_c1 + RK45_K4_2 * dcl_c2 + RK45_K4_3 * dcl_c3) * h;
	y0_increments[CL_n_idx] = (RK45_K4_1 * dcl_n1 + RK45_K4_2 * dcl_n2 + RK45_K4_3 * dcl_n3) * h;
	y0_increments[CT_m_idx] = (RK45_K4_1 * dct_m1 + RK45_K4_2 * dct_m2 + RK45_K4_3 * dct_m3) * h;
	y0_increments[CT_c_idx] = (RK45_K4_1 * dct_c1 + RK45_K4_2 * dct_c2 + RK45_K4_3 * dct_c3) * h;
	y0_increments[CT_n_idx] = (RK45_K4_1 * dct_n1 + RK45_K4_2 * dct_n2 + RK45_K4_3 * dct_n3) * h;
#ifdef EXPANDED_CIRCADIAN_MODEL
	y0_increments[CX_m_idx] = (RK45_K4_1 * dcx_m1 + RK45_K4_2 * dcx_m2 + RK45_K4_3 * dcx_m3) * h;
	y0_increments[CX_c_idx] = (RK45_K4_1 * dcx_c1 + RK45_K4_2 * dcx_c2 + RK45_K4_3 * dcx_c3) * h;
	y0_increments[CX_n_idx] = (RK45_K4_1 * dcx_n1 + RK45_K4_2 * dcx_n2 + RK45_K4_3 * dcx_n3) * h;
	y0_increments[CY_m_idx] = (RK45_K4_1 * dcy_m1 + RK45_K4_2 * dcy_m2 + RK45_K4_3 * dcy_m3) * h;
	y0_increments[CY_c_idx] = (RK45_K4_1 * dcy_c1 + RK45_K4_2 * dcy_c2 + RK45_K4_3 * dcy_c3) * h;
	y0_increments[CY_n_idx] = (RK45_K4_1 * dcy_n1 + RK45_K4_2 * dcy_n2 + RK45_K4_3 * dcy_n3) * h;
#endif // EXPANDED_CIRCADIAN_MODEL
	y0_increments[CP_n_idx] = (RK45_K4_1 * dcp_n1 + RK45_K4_2 * dcp_n2 + RK45_K4_3 * dcp_n3) * h;
#ifdef _DEBUG_PRINTS_
	for (i = 0; i < N_DEP_VARS - 1; ++i)
		fprintf(stdout, "%s: %lf + %lf; ", circadian_param_names[i], y0[i], y0_increments[i]);
	fprintf(stdout, "%s: %lf + %lf\n", circadian_param_names[i], y0[i], y0_increments[i]);
#endif // _DEBUG_PRINTS_
	circadian(t + RK45_A4 * h, dcl_m4, dcl_c4, dcl_n4, dct_m4, dct_c4, dct_n4,
#ifdef EXPANDED_CIRCADIAN_MODEL
	          dcx_m4, dcx_c4, dcx_n4, dcy_m4, dcy_c4, dcy_n4,
#endif // EXPANDED_CIRCADIAN_MODEL
	          dcp_n4, sols, y0, y0_increments);

	y0_increments[CL_m_idx] = (RK45_K5_1 * dcl_m1 + RK45_K5_2 * dcl_m2 + RK45_K5_3 * dcl_m3 + RK45_K5_4 * dcl_m4) * h;
	y0_increments[CL_c_idx] = (RK45_K5_1 * dcl_c1 + RK45_K5_2 * dcl_c2 + RK45_K5_3 * dcl_c3 + RK45_K5_4 * dcl_c4) * h;
	y0_increments[CL_n_idx] = (RK45_K5_1 * dcl_n1 + RK45_K5_2 * dcl_n2 + RK45_K5_3 * dcl_n3 + RK45_K5_4 * dcl_n4) * h;
	y0_increments[CT_m_idx] = (RK45_K5_1 * dct_m1 + RK45_K5_2 * dct_m2 + RK45_K5_3 * dct_m3 + RK45_K5_4 * dct_m4) * h;
	y0_increments[CT_c_idx] = (RK45_K5_1 * dct_c1 + RK45_K5_2 * dct_c2 + RK45_K5_3 * dct_c3 + RK45_K5_4 * dct_c4) * h;
	y0_increments[CT_n_idx] = (RK45_K5_1 * dct_n1 + RK45_K5_2 * dct_n2 + RK45_K5_3 * dct_n3 + RK45_K5_4 * dct_n4) * h;
#ifdef EXPANDED_CIRCADIAN_MODEL
	y0_increments[CX_m_idx] = (RK45_K5_1 * dcx_m1 + RK45_K5_2 * dcx_m2 + RK45_K5_3 * dcx_m3 + RK45_K5_4 * dcx_m4) * h;
	y0_increments[CX_c_idx] = (RK45_K5_1 * dcx_c1 + RK45_K5_2 * dcx_c2 + RK45_K5_3 * dcx_c3 + RK45_K5_4 * dcx_c4) * h;
	y0_increments[CX_n_idx] = (RK45_K5_1 * dcx_n1 + RK45_K5_2 * dcx_n2 + RK45_K5_3 * dcx_n3 + RK45_K5_4 * dcx_n4) * h;
	y0_increments[CY_m_idx] = (RK45_K5_1 * dcy_m1 + RK45_K5_2 * dcy_m2 + RK45_K5_3 * dcy_m3 + RK45_K5_4 * dcy_m4) * h;
	y0_increments[CY_c_idx] = (RK45_K5_1 * dcy_c1 + RK45_K5_2 * dcy_c2 + RK45_K5_3 * dcy_c3 + RK45_K5_4 * dcy_c4) * h;
	y0_increments[CY_n_idx] = (RK45_K5_1 * dcy_n1 + RK45_K5_2 * dcy_n2 + RK45_K5_3 * dcy_n3 + RK45_K5_4 * dcy_n4) * h;
#endif // EXPANDED_CIRCADIAN_MODEL
	y0_increments[CP_n_idx] = (RK45_K5_1 * dcp_n1 + RK45_K5_2 * dcp_n2 + RK45_K5_3 * dcp_n3 + RK45_K5_4 * dcp_n4) * h;
#ifdef _DEBUG_PRINTS_
	for (i = 0; i < N_DEP_VARS - 1; ++i)
		fprintf(stdout, "%s: %lf + %lf; ", circadian_param_names[i], y0[i], y0_increments[i]);
	fprintf(stdout, "%s: %lf + %lf\n", circadian_param_names[i], y0[i], y0_increments[i]);
#endif // _DEBUG_PRINTS_
	circadian(t + RK45_A5 * h, dcl_m5, dcl_c5, dcl_n5, dct_m5, dct_c5, dct_n5,
#ifdef EXPANDED_CIRCADIAN_MODEL
	          dcx_m5, dcx_c5, dcx_n5, dcy_m5, dcy_c5, dcy_n5,
#endif // EXPANDED_CIRCADIAN_MODEL
	          dcp_n5, sols, y0, y0_increments);

	y0_increments[CL_m_idx] = (RK45_K6_1 * dcl_m1 + RK45_K6_2 * dcl_m2 + RK45_K6_3 * dcl_m3 + RK45_K6_4 * dcl_m4 + RK45_K6_5 * dcl_m5) * h;
	y0_increments[CL_c_idx] = (RK45_K6_1 * dcl_c1 + RK45_K6_2 * dcl_c2 + RK45_K6_3 * dcl_c3 + RK45_K6_4 * dcl_c4 + RK45_K6_5 * dcl_c5) * h;
	y0_increments[CL_n_idx] = (RK45_K6_1 * dcl_n1 + RK45_K6_2 * dcl_n2 + RK45_K6_3 * dcl_n3 + RK45_K6_4 * dcl_n4 + RK45_K6_5 * dcl_n5) * h;
	y0_increments[CT_m_idx] = (RK45_K6_1 * dct_m1 + RK45_K6_2 * dct_m2 + RK45_K6_3 * dct_m3 + RK45_K6_4 * dct_m4 + RK45_K6_5 * dct_m5) * h;
	y0_increments[CT_c_idx] = (RK45_K6_1 * dct_c1 + RK45_K6_2 * dct_c2 + RK45_K6_3 * dct_c3 + RK45_K6_4 * dct_c4 + RK45_K6_5 * dct_c5) * h;
	y0_increments[CT_n_idx] = (RK45_K6_1 * dct_n1 + RK45_K6_2 * dct_n2 + RK45_K6_3 * dct_n3 + RK45_K6_4 * dct_n4 + RK45_K6_5 * dct_n5) * h;
#ifdef EXPANDED_CIRCADIAN_MODEL
	y0_increments[CX_m_idx] = (RK45_K6_1 * dcx_m1 + RK45_K6_2 * dcx_m2 + RK45_K6_3 * dcx_m3 + RK45_K6_4 * dcx_m4 + RK45_K6_5 * dcx_m5) * h;
	y0_increments[CX_c_idx] = (RK45_K6_1 * dcx_c1 + RK45_K6_2 * dcx_c2 + RK45_K6_3 * dcx_c3 + RK45_K6_4 * dcx_c4 + RK45_K6_5 * dcx_c5) * h;
	y0_increments[CX_n_idx] = (RK45_K6_1 * dcx_n1 + RK45_K6_2 * dcx_n2 + RK45_K6_3 * dcx_n3 + RK45_K6_4 * dcx_n4 + RK45_K6_5 * dcx_n5) * h;
	y0_increments[CY_m_idx] = (RK45_K6_1 * dcy_m1 + RK45_K6_2 * dcy_m2 + RK45_K6_3 * dcy_m3 + RK45_K6_4 * dcy_m4 + RK45_K6_5 * dcy_m5) * h;
	y0_increments[CY_c_idx] = (RK45_K6_1 * dcy_c1 + RK45_K6_2 * dcy_c2 + RK45_K6_3 * dcy_c3 + RK45_K6_4 * dcy_c4 + RK45_K6_5 * dcy_c5) * h;
	y0_increments[CY_n_idx] = (RK45_K6_1 * dcy_n1 + RK45_K6_2 * dcy_n2 + RK45_K6_3 * dcy_n3 + RK45_K6_4 * dcy_n4 + RK45_K6_5 * dcy_n5) * h;
#endif // EXPANDED_CIRCADIAN_MODEL
	y0_increments[CP_n_idx] = (RK45_K6_1 * dcp_n1 + RK45_K6_2 * dcp_n2 + RK45_K6_3 * dcp_n3 + RK45_K6_4 * dcp_n4 + RK45_K6_5 * dcp_n5) * h;
#ifdef _DEBUG_PRINTS_
	for (i = 0; i < N_DEP_VARS - 1; ++i)
		fprintf(stdout, "%s: %lf + %lf; ", circadian_param_names[i], y0[i], y0_increments[i]);
	fprintf(stdout, "%s: %lf + %lf\n", circadian_param_names[i], y0[i], y0_increments[i]);
#endif // _DEBUG_PRINTS_
	circadian(t + RK45_A6 * h, dcl_m6, dcl_c6, dcl_n6, dct_m6, dct_c6, dct_n6,
#ifdef EXPANDED_CIRCADIAN_MODEL
	          dcx_m6, dcx_c6, dcx_n6, dcy_m6, dcy_c6, dcy_n6,
#endif // EXPANDED_CIRCADIAN_MODEL
	          dcp_n6, sols, y0, y0_increments);

	y0_increments[CL_m_idx] = (RK45_B1 * dcl_m1 + RK45_B2 * dcl_m2 + RK45_B3 * dcl_m3 + RK45_B4 * dcl_m4 + RK45_B5 * dcl_m5 + RK45_B6 * dcl_m6) * h;
	y0_increments[CL_c_idx] = (RK45_B1 * dcl_c1 + RK45_B2 * dcl_c2 + RK45_B3 * dcl_c3 + RK45_B4 * dcl_c4 + RK45_B5 * dcl_c5 + RK45_B6 * dcl_c6) * h;
	y0_increments[CL_n_idx] = (RK45_B1 * dcl_n1 + RK45_B2 * dcl_n2 + RK45_B3 * dcl_n3 + RK45_B4 * dcl_n4 + RK45_B5 * dcl_n5 + RK45_B6 * dcl_n6) * h;
	y0_increments[CT_m_idx] = (RK45_B1 * dct_m1 + RK45_B2 * dct_m2 + RK45_B3 * dct_m3 + RK45_B4 * dct_m4 + RK45_B5 * dct_m5 + RK45_B6 * dct_m6) * h;
	y0_increments[CT_c_idx] = (RK45_B1 * dct_c1 + RK45_B2 * dct_c2 + RK45_B3 * dct_c3 + RK45_B4 * dct_c4 + RK45_B5 * dct_c5 + RK45_B6 * dct_c6) * h;
	y0_increments[CT_n_idx] = (RK45_B1 * dct_n1 + RK45_B2 * dct_n2 + RK45_B3 * dct_n3 + RK45_B4 * dct_n4 + RK45_B5 * dct_n5 + RK45_B6 * dct_n6) * h;
#ifdef EXPANDED_CIRCADIAN_MODEL
	y0_increments[CX_m_idx] = (RK45_B1 * dcx_m1 + RK45_B2 * dcx_m2 + RK45_B3 * dcx_m3 + RK45_B4 * dcx_m4 + RK45_B5 * dcx_m5 + RK45_B6 * dcx_m6) * h;
	y0_increments[CX_c_idx] = (RK45_B1 * dcx_c1 + RK45_B2 * dcx_c2 + RK45_B3 * dcx_c3 + RK45_B4 * dcx_c4 + RK45_B5 * dcx_c5 + RK45_B6 * dcx_c6) * h;
	y0_increments[CX_n_idx] = (RK45_B1 * dcx_n1 + RK45_B2 * dcx_n2 + RK45_B3 * dcx_n3 + RK45_B4 * dcx_n4 + RK45_B5 * dcx_n5 + RK45_B6 * dcx_n6) * h;
	y0_increments[CY_m_idx] = (RK45_B1 * dcy_m1 + RK45_B2 * dcy_m2 + RK45_B3 * dcy_m3 + RK45_B4 * dcy_m4 + RK45_B5 * dcy_m5 + RK45_B6 * dcy_m6) * h;
	y0_increments[CY_c_idx] = (RK45_B1 * dcy_c1 + RK45_B2 * dcy_c2 + RK45_B3 * dcy_c3 + RK45_B4 * dcy_c4 + RK45_B5 * dcy_c5 + RK45_B6 * dcy_c6) * h;
	y0_increments[CY_n_idx] = (RK45_B1 * dcy_n1 + RK45_B2 * dcy_n2 + RK45_B3 * dcy_n3 + RK45_B4 * dcy_n4 + RK45_B5 * dcy_n5 + RK45_B6 * dcy_n6) * h;
#endif // EXPANDED_CIRCADIAN_MODEL
	y0_increments[CP_n_idx] = (RK45_B1 * dcp_n1 + RK45_B2 * dcp_n2 + RK45_B3 * dcp_n3 + RK45_B4 * dcp_n4 + RK45_B5 * dcp_n5 + RK45_B6 * dcp_n6) * h;
#ifdef _DEBUG_PRINTS_
	for (i = 0; i < N_DEP_VARS - 1; ++i)
		fprintf(stdout, "%s: %lf + %lf; ", circadian_param_names[i], y0[i], y0_increments[i]);
	fprintf(stdout, "%s: %lf + %lf\n", circadian_param_names[i], y0[i], y0_increments[i]);
#endif // _DEBUG_PRINTS_

	for (i = 0; i < N_DEP_VARS; ++i)
		y_out5[i] = y0[i] + y0_increments[i];

	y0_increments[CL_m_idx] = (RK45_C1 * dcl_m1 + RK45_C2 * dcl_m2 + RK45_C3 * dcl_m3 + RK45_C4 * dcl_m4 + RK45_C5 * dcl_m5 + RK45_C6 * dcl_m6) * h;
	y0_increments[CL_c_idx] = (RK45_C1 * dcl_c1 + RK45_C2 * dcl_c2 + RK45_C3 * dcl_c3 + RK45_C4 * dcl_c4 + RK45_C5 * dcl_c5 + RK45_C6 * dcl_c6) * h;
	y0_increments[CL_n_idx] = (RK45_C1 * dcl_n1 + RK45_C2 * dcl_n2 + RK45_C3 * dcl_n3 + RK45_C4 * dcl_n4 + RK45_C5 * dcl_n5 + RK45_C6 * dcl_n6) * h;
	y0_increments[CT_m_idx] = (RK45_C1 * dct_m1 + RK45_C2 * dct_m2 + RK45_C3 * dct_m3 + RK45_C4 * dct_m4 + RK45_C5 * dct_m5 + RK45_C6 * dct_m6) * h;
	y0_increments[CT_c_idx] = (RK45_C1 * dct_c1 + RK45_C2 * dct_c2 + RK45_C3 * dct_c3 + RK45_C4 * dct_c4 + RK45_C5 * dct_c5 + RK45_C6 * dct_c6) * h;
	y0_increments[CT_n_idx] = (RK45_C1 * dct_n1 + RK45_C2 * dct_n2 + RK45_C3 * dct_n3 + RK45_C4 * dct_n4 + RK45_C5 * dct_n5 + RK45_C6 * dct_n6) * h;
#ifdef EXPANDED_CIRCADIAN_MODEL
	y0_increments[CX_m_idx] = (RK45_C1 * dcx_m1 + RK45_C2 * dcx_m2 + RK45_C3 * dcx_m3 + RK45_C4 * dcx_m4 + RK45_C5 * dcx_m5 + RK45_C6 * dcx_m6) * h;
	y0_increments[CX_c_idx] = (RK45_C1 * dcx_c1 + RK45_C2 * dcx_c2 + RK45_C3 * dcx_c3 + RK45_C4 * dcx_c4 + RK45_C5 * dcx_c5 + RK45_C6 * dcx_c6) * h;
	y0_increments[CX_n_idx] = (RK45_C1 * dcx_n1 + RK45_C2 * dcx_n2 + RK45_C3 * dcx_n3 + RK45_C4 * dcx_n4 + RK45_C5 * dcx_n5 + RK45_C6 * dcx_n6) * h;
	y0_increments[CY_m_idx] = (RK45_C1 * dcy_m1 + RK45_C2 * dcy_m2 + RK45_C3 * dcy_m3 + RK45_C4 * dcy_m4 + RK45_C5 * dcy_m5 + RK45_C6 * dcy_m6) * h;
	y0_increments[CY_c_idx] = (RK45_C1 * dcy_c1 + RK45_C2 * dcy_c2 + RK45_C3 * dcy_c3 + RK45_C4 * dcy_c4 + RK45_C5 * dcy_c5 + RK45_C6 * dcy_c6) * h;
	y0_increments[CY_n_idx] = (RK45_C1 * dcy_n1 + RK45_C2 * dcy_n2 + RK45_C3 * dcy_n3 + RK45_C4 * dcy_n4 + RK45_C5 * dcy_n5 + RK45_C6 * dcy_n6) * h;
#endif // EXPANDED_CIRCADIAN_MODEL
	y0_increments[CP_n_idx] = (RK45_C1 * dcp_n1 + RK45_C2 * dcp_n2 + RK45_C3 * dcp_n3 + RK45_C4 * dcp_n4 + RK45_C5 * dcp_n5 + RK45_C6 * dcp_n6) * h;

	for (i = 0; i < N_DEP_VARS; ++i)
		y4[i] = y0[i] + y0_increments[i];

	double error = 0;
	for (i = 0; i < N_DEP_VARS; ++i)
	{
		// NaNs cannot be tolerated, maximum error:
		if (IS_NAN(y_out5[i]) || IS_NAN(y4[i]))
			error = DBL_MAX;
		else
			error = fmax(error, fabs(y_out5[i] - y4[i]));
	}

	return error;
}

#else // HH_MODEL

__device__
inline double HH(double V, double *dn, double *dm, double *dh, double n, double m, double h,
                 double an1, double an3I, double am1, double am3I, double ah1, double ah3N,
                 double bn1, double bn3I, double bm1, double bm3N, double bh3N)
{
	const double ENa = 55.17;    // mv Na reversal potential.
	const double EK = -72.14;    // mv K reversal potential.
	const double El = -49.42;    // mv Leakage reversal potential.
	const double gbarNa = 1.2;   // mS / cm^2 Na conductance.
	const double gbarK = 0.36;   // mS / cm^2 K conductance.
	const double gbarl = 0.003;  // mS / cm^2 Leakage conductance.
	const double I = 0.1;        // Applied Current.
	const double CmI = 1.0/0.01; // Membrane Capacitance.

	const double an2 = 50.0;
	const double am2 = 35.0;
	const double ah2 = 60.0;
	const double bn2 = 50.0;
	const double bm2 = 50.0;
	const double bh2 = 50.0;
	const double bh1 = 1.0;

	double dydt, gNa, gK, gl, INa, IK, Il;

	gNa = gbarNa * (m * m * m) * h;
	gK = gbarK * (n * n * n * n);
	gl = gbarl;
	INa = gNa * (V - ENa);
	IK = gK * (V - EK);
	Il = gl * (V - El);

	dydt = CmI * (I - (INa + IK + Il));

	double an = (an1 * (V + an2) / (1 - exp( - (V + an2) * an3I)));
	double am = (am1 * (V + am2) / (1 - exp( - (V + am2) * am3I)));
	double ah = (ah1 * exp(ah3N * (V + ah2)));

	double bn = (bn1 * exp(-(V + bn2) * bn3I));
	double bm = (bm1 * exp(bm3N * (V + bm2)));
	double bh = (1.0 /(bh1 + exp(bh3N * (V + bh2))));

	*dn = an * (1.0 - n) - bn * n;
	*dm = am * (1.0 - m) - bm * m;
	*dh = ah * (1.0 - h) - bh * h;


	return dydt;
}

__device__
double HH_rk4_step(double V, double dt, double &n, double &m, double &h,
                   double an1, double an3I, double am1, double am3I, double ah1, double ah3N,
	               double bn1, double bn3I, double bm1, double bm3N, double bh3N)
{
	double k1, k2, k3, k4;
	double n1, m1, h1;
	double n2, m2, h2;
	double n3, m3, h3;
	double n4, m4, h4;

	double pn1, pm1, ph1;
	double pn2, pm2, ph2;
	double pn3, pm3, ph3;
	double pn4, pm4, ph4;

	k1 = dt * HH(V,
			&pn1, &pm1, &ph1, n, m, h,
			an1, an3I, am1, am3I, ah1, ah3N,
			bn1, bn3I, bm1, bm3N, bh3N);
	n1 = pn1 * dt; 	
	m1 = pm1 * dt;		
	h1 = ph1 * dt;

	k2 = dt * HH(V + RK4_A2 * k1,
			&pn2, &pm2, &ph2,
			n + (RK4_K2_1 * n1),
			m + (RK4_K2_1 * m1),
			h + (RK4_K2_1 * h1),
			an1, an3I, am1, am3I, ah1, ah3N,
			bn1, bn3I, bm1, bm3N, bh3N);
	n2 = pn2 * dt; 		
	m2 = pm2 * dt;		
	h2 = ph2 * dt;

	k3 = dt * HH(V + RK4_A3 * k2,
			&pn3, &pm3, &ph3,
			n + (RK4_K3_1 * n1 + RK4_K3_2 * n2),
			m + (RK4_K3_1 * m1 + RK4_K3_2 * m2),
			h + (RK4_K3_1 * h1 + RK4_K3_2 * h2),
			an1, an3I, am1, am3I, ah1, ah3N,
			bn1, bn3I, bm1, bm3N, bh3N);
	n3 = pn3 * dt; 		
	m3 = pm3 * dt;		
	h3 = ph3 * dt;

	k4 = dt * HH(V + RK4_A4 * k3,
			&pn4, &pm4, &ph4,
			n + (RK4_K4_1 * n1 + RK4_K4_2 * n2 + RK4_K4_2 * n2),
			m + (RK4_K4_1 * m1 + RK4_K4_2 * m2 + RK4_K4_2 * m2),
			h + (RK4_K4_1 * h1 + RK4_K4_2 * h2 + RK4_K4_2 * h2),
			an1, an3I, am1, am3I, ah1, ah3N,
			bn1, bn3I, bm1, bm3N, bh3N);
	n4 = pn4 * dt; 		
	m4 = pm4 * dt;		
	h4 = ph4 * dt;

	n += (RK4_B1 * n1 + RK4_B2 * n2 + RK4_B3 * n3 + RK4_B4 * n4);
	m += (RK4_B1 * m1 + RK4_B2 * m2 + RK4_B3 * m3 + RK4_B4 * m4);
	h += (RK4_B1 * h1 + RK4_B2 * h2 + RK4_B3 * h3 + RK4_B4 * h4);

	return V + (RK4_B1 * k1 + RK4_B2 * k2 + RK4_B3 * k3 + RK4_B4 * k4);
	// Arbitraruly return V from the function, and n, m, h by reference.
}

#endif // !HH_MODEL

#define SQR(x) ((x) * (x))

// Include observed data for all the possible time points (up to a time).
// (It is included from a different file, because the array is too big.)
#include "observed_array.h" // Defined as gObserved_circadian and gObserved_HH.

__device__
#ifdef HH_MODEL
double error_ssd(int timePoint, double estimation)
{
	return SQR(estimation - gObserved_HH[T_IDX(timePoint)]);
}
#else // !HH_MODEL
double error_ssd(int timePoint, double estimations[N_DEP_VARS])
{
	double ssd = 0.0;
	for (int i = 0; i < N_DEP_VARS;  ++i)
		ssd += SQR(estimations[i] - gObserved_circadian[T_IDX(timePoint)][i]);

	return ssd;
}
#endif // HH_MODEL

__device__
double compute_points(double island[N_VARS][N_SOLS_ALIGNMENT])
{
	double t = 0.0, dt = DT_MAX;
	double cost = 0;
	int valid_points = 0;

#ifdef HH_MODEL
	init_thread_ids();
	int sol_idx = tid;

	// Observed values of the function(s) at t = 0
	double dp[N_DEP_VARS] = {-59.607383, 4.082304318339435e-41, 0.03979541381062854, 0.19699155305763208};
	double V = dp[0], m = dp[1], n = dp[2], h = dp[3];
	/*
     * Initial values for n, m, h where computed from the initial value of V
	 * using the following formulas (substituting the corresponding variable
	 * values at t=0):
   (double an1, double an3I, double am1, double am3I, double ah1, double ah3N,
	double bn1, double bn3I, double bm1, double bm3N, double bh3N)

	// From HH function:
	double an = (0.009541551 * (V + 50.0) / (1 - exp( - (V + 50.0) * 9.633681487 )));
	double am = (0.103753895 * (V + 35.0) / (1 - exp( - (V + 35.0) * 0.095688662 )));
	double ah = (0.073075995 * exp(-0.052410748 * (V + 60.0)));
	double bn = (0.125726634 * exp(-(V + 50.0) * 0.013420657 ));
	double bm = (3.885183983 * exp(-0.052941511 * (V + 50.0)));
	double bh = (1.0 /(1.0 + exp(-0.09228065 * (V + 50.0))));
	
	// From HH_DE.c:
    #define an(v) (0.01*(v+50.0)/(1-exp(-(v+50.0)/10.0)))
    #define am(v) (0.1*(v+35.0)/(1-exp(-(v+35.0)/10.0)))
    #define ah(v) (0.07*exp(-0.05*(v+60.0)))
    #define bn(v) (0.125*exp(-(v+60.0)/80.0))
    #define bm(v) (4.0*exp(-0.0556*(v+60.0)))
    #define bh(v) (1.0/(1.0+exp(-(0.1)*(v+30.0))))

	// From HH_DE.c:
	n = an(V)/(an(V)+bn(V));
	m = am(V)/(am(V)+bm(V));
	h = ah(V)/(ah(V)+bh(V));
	 */
#else // !HH_MODEL
	// Observed values of the function(s) at t = 0
	double dp[N_DEP_VARS] = {0.539, 0.015, 0.0855, 0.456, 8.7, 0.4, 0.835};

	double timestep = DT_MAX;
	double target_time = t + timestep;
	double res[N_DEP_VARS];
#endif // HH_MODEL
	// Estimated values of the function(s) at next t.
#pragma unroll
	for (int _ = 0; _ < N_RK_ITERS; ++_)
	{
#ifdef HH_MODEL
		t += dt;

		V = HH_rk4_step(V, dt, n, m, h,
				island[ 0][sol_idx],
				island[ 1][sol_idx],
				island[ 2][sol_idx],
				island[ 3][sol_idx],
				island[ 4][sol_idx],
				island[ 5][sol_idx],
				island[ 6][sol_idx],
				island[ 7][sol_idx],
				island[ 8][sol_idx],
				island[ 9][sol_idx],
				island[10][sol_idx]
			);

		valid_points++;
		cost += error_ssd(t, V);
#else // !HH_MODEL
		//dt = MIN(DT_MAX, MIN(dt, target_time - t));
		dt = fmin(dt, target_time - t);

		// LATER: standarize param order between the two step functions:
		double error = circadian_rk45_step(t, dt, dp, res, island);

		if (error <= ERR_MAX)
		{
			dt = error < ERR_MIN ? fmin(2.0 * dt, DT_MAX) : dt;
			// VALID_DT unnecessary in the previous line.

			valid_points++;
			cost += error_ssd(t, res);
			t += dt;

			// Pass results to arguments of next execution:
#pragma unroll
			for (int i = 0; i < N_DEP_VARS; ++i)
				dp[i] = res[i];

			// In case the target time has been reached,
			// increase target time to compute next point:
			// LATER: Check target_time is multiple of DT_MIN.
			target_time += equal_doubles(t,  target_time) ? timestep : 0;
		}
		else
			dt = fmax(VALID_DT(dt / 2.0), DT_MIN);
#endif // HH_MODEL
	}

	//printf("Cumulative cost: %lf, valid computed points: %d\n", cost, valid_points);
	// Arbitrary cutoff:
	// Never substitute previous solution if a minimum throughtput is not reached.
	return valid_points < MIN_SOLS ? DBL_MAX : cost / valid_points;
}

#ifndef HH_MODEL
__global__
void init_costs(double sols[N_ISLANDS * N_VARS * N_SOLS_ALIGNMENT], double costs[N_ISLANDS * N_SOLS_ALIGNMENT])
{
	init_thread_ids();
	int sol_idx = tid;
	int island_idx = bid;

	__shared__ double island[N_VARS][N_SOLS_ALIGNMENT];
#pragma unroll
	for (int i = 0; i < N_VARS; ++i)
		island[i][sol_idx] = sols[(island_idx * N_VARS + i) * N_SOLS_ALIGNMENT + sol_idx];

	costs[island_idx * N_SOLS_ALIGNMENT + sol_idx] = compute_points(island);
}
#endif // !HH_MODEL

__global__
void differential_evolution_step(double sols[N_ISLANDS * N_VARS * N_SOLS_ALIGNMENT],
		double next[N_ISLANDS * N_VARS * N_SOLS_ALIGNMENT], double costs[N_ISLANDS * N_SOLS_ALIGNMENT])
{
	init_thread_ids();
	int sol_idx = tid;
	int island_idx = bid;

	// Store solutions in local memory for faste access.
	//__shared__ double CUR[N_VARS][N_SOLS_ALIGNMENT];
	// CUR cannot be made shared because it exceeds the limits of shared data.
	double *CUR = &sols[island_idx * N_VARS * N_SOLS_ALIGNMENT];
	
	__shared__ double RES[N_VARS][N_SOLS_ALIGNMENT];
	double *NEXT = &next[island_idx * N_VARS * N_SOLS_ALIGNMENT];

	/* Init random state: */
	curandState rngState;
	curand_init(id, id, 0, &rngState);

	/* Select random indeces for hybridization: */
	int rand1, rand2, rand3;
	do { rand1 = (int)(N_SOLS * curand_uniform_double(&rngState)); } while (rand1 == sol_idx);
	do { rand2 = (int)(N_SOLS * curand_uniform_double(&rngState)); } while (rand2 == sol_idx || rand2 == rand1);
	do { rand3 = (int)(N_SOLS * curand_uniform_double(&rngState)); } while (rand3 == sol_idx || rand3 == rand2 || rand3 == rand1);
	int jrand = (int)(N_VARS * curand_uniform_double(&rngState));

	/* Hybridization: */
	__syncthreads(); // So CUR[rand] is properly up to date.
#pragma unroll
	for (int j = 0; j < N_VARS; ++j)
	{
		bool cond = curand_uniform_double(&rngState) < HYBRIDIZATION_THRESHOLD || j == jrand;
		RES[j][sol_idx] = CUR[j * N_SOLS_ALIGNMENT + rand3];
		RES[j][sol_idx] += cond ? HYBRIDIZATION_FACTOR * (CUR[j * N_SOLS_ALIGNMENT + rand1] - CUR[j * N_SOLS_ALIGNMENT + rand2]) : 0;

#ifdef HH_MODEL
#define max_limits max_limits_HH
#define min_limits min_limits_HH
#else // !HH_MODEL
#define max_limits max_limits_circadian
#define min_limits min_limits_circadian
#endif // HH_MODEL
		/* Limitation: */
		if (RES[j][sol_idx] > max_limits[j])
			RES[j][sol_idx] = 2 * max_limits[j] - RES[j][sol_idx];
		else if (RES[j][sol_idx] < min_limits[j])
			RES[j][sol_idx] = 2 * min_limits[j] - RES[j][sol_idx];
	}

	// LATER: re-think cost function?
	double new_cost = compute_points(RES);
	/* Compare results and select the better one: */
	if (new_cost <= costs[island_idx * N_SOLS_ALIGNMENT + sol_idx])
#pragma unroll
		for (int j = 0; j < N_VARS; ++j)
			NEXT[j * N_SOLS_ALIGNMENT + sol_idx] = RES[j][sol_idx];
		
	else
#pragma unroll
		for (int j = 0; j < N_VARS; ++j)
			NEXT[j * N_SOLS_ALIGNMENT + sol_idx] = CUR[j * N_SOLS_ALIGNMENT + sol_idx];

	costs[island_idx * N_SOLS_ALIGNMENT + sol_idx] = fmin(new_cost, costs[island_idx * N_SOLS_ALIGNMENT + sol_idx]);

	// CUR <- NEXT is done as a pointer swap from host.
}

int main(void)
{
#ifdef HH_MODEL
	printf("\n>>> DIFFERENTIAL EVOLUTION (GPU) FOR HODGKIN-HUXLEY MODEL <<<\n\n");
#else // !HH_MODEL
	printf("\n>>> DIFFERENTIAL EVOLUTION (GPU) FOR CIRCADIAN MODEL <<<\n\n");
#endif // HH_MODEL

	// Declare and init buffers:
	// (It is included from a different file, because the array is too big.)
#include "sols_array.h" // Defined as initial_sols_circadian and initial_sols_HH.

	// GPU initialization:
	CUDA_CHECK( cudaSetDevice(GPU_IDX) );
	print_gpu_info(GPU_IDX);

	// Declare and init buffers:
	size_t buf_size = N_ISLANDS * N_VARS * N_SOLS_ALIGNMENT * sizeof(double);
	double *d_ISLANDS;
	double *d_costs;
	CUDA_CHECK( cudaMalloc((void **)&d_ISLANDS, buf_size) );

#ifdef HH_MODEL
#define initial_sols initial_sols_HH
#else // !HH_MODEL
#define initial_sols initial_sols_circadian
#endif // HH_MODEL
	for (int i = 0; i < N_ISLANDS; ++i)
		for (int j = 0; j < N_VARS; ++j)
			CUDA_CHECK( cudaMemcpy(&d_ISLANDS[(i * N_VARS + j) * N_SOLS_ALIGNMENT], initial_sols[j], N_SOLS * sizeof(double), cudaMemcpyHostToDevice) );
	CUDA_CHECK( cudaMalloc((void **)&d_costs, N_ISLANDS * N_SOLS_ALIGNMENT * sizeof(double)) );

	double *d_ISLANDS_next;
	CUDA_CHECK( cudaMalloc((void **)&d_ISLANDS_next, buf_size) );

	// Declare and init buffers for final reduction:
	double *costs;
	CUDA_CHECK( cudaMallocHost((void **)&costs, N_ISLANDS * N_SOLS_ALIGNMENT * sizeof(double)) );

	// Compute initial cost:
#ifdef HH_MODEL
	for (int i = 0; i < N_ISLANDS; ++i)
		CUDA_CHECK( cudaMemcpy(&d_costs[i * N_SOLS_ALIGNMENT], &initial_costs_HH[i * N_SOLS], N_SOLS * sizeof(double), cudaMemcpyHostToDevice) );
#else // !HH_MODEL
	init_costs<<<N_ISLANDS, N_SOLS>>>(d_ISLANDS, d_costs);
	CUDA_CHECK_KERNEL();
#endif // HH_MODEL

	CUDA_CHECK( cudaDeviceSynchronize() );
	auto begin = std::chrono::steady_clock::now();
	auto last_clock = begin;

	for (int i = 0; i < N_GENERATIONS; ++i)
	{
		std::chrono::steady_clock::time_point update_clock;

		differential_evolution_step<<<N_ISLANDS, N_SOLS>>>(d_ISLANDS, d_ISLANDS_next, d_costs);
		CUDA_CHECK_KERNEL();
		// Pointer swap:
		double *tmp = d_ISLANDS;
		d_ISLANDS = d_ISLANDS_next;
		d_ISLANDS_next = tmp;

		if (i % 1000 == 0)
		{
			// Reduction:
			CUDA_CHECK( cudaMemcpy(costs, d_costs, N_ISLANDS * N_SOLS_ALIGNMENT * sizeof(double), cudaMemcpyDeviceToHost) );

			double min_cost = DBL_MAX;
			int min_cost_gidx = -1;
			int sol_idx = -1;
			for (int j = 0; j < N_ISLANDS * N_SOLS_ALIGNMENT; ++j)
			{
				if (j % N_SOLS_ALIGNMENT >= N_SOLS) continue;
				sol_idx++;

				if (costs[j] < min_cost)
				{
					min_cost = costs[j];
					min_cost_gidx = sol_idx;
				}
			}
			int min_cost_island_idx = min_cost_gidx / N_SOLS;
			int min_cost_idx = min_cost_gidx % N_SOLS;

			update_clock = std::chrono::steady_clock::now();
			printf("Generation %d - Best solution so far: %d (cost: %g, island %d) - Time: %g ms\n",
					i, min_cost_idx, min_cost, min_cost_island_idx,
					std::chrono::duration_cast<std::chrono::microseconds>(update_clock - last_clock).count() / 1000.0);
			fflush(stdout);
			last_clock = update_clock;
		}
	}
	CUDA_CHECK( cudaDeviceSynchronize() );
	last_clock = std::chrono::steady_clock::now();

	auto exec_time = std::chrono::duration_cast<std::chrono::microseconds>(last_clock - begin).count() / 1e6;
	printf("\n");
	printf("Number of used solutions per island: %d\nNumber of islands: %d\n"
			"Max RK45 iterations per point: %d\nNumber of generations: %d\nTotal execution time: %g s\n"
			"Solutions per second: #%g\n",
			N_SOLS, N_ISLANDS, N_RK_ITERS, N_GENERATIONS, exec_time,
			N_SOLS * N_ISLANDS * N_GENERATIONS / exec_time
	);

	CUDA_CHECK( cudaFree(d_ISLANDS) );
	CUDA_CHECK( cudaFree(d_costs) );
	CUDA_CHECK( cudaFree(d_ISLANDS_next) );
	CUDA_CHECK( cudaFreeHost(costs) );

	return 0;
}
