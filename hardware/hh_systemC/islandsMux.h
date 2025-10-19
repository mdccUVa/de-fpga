/*
 * SystemC-based hardware architecture for the Differential Evolution
 * optimization of the Hodgking-Huxley model
 * Copyright (C) 2024-2025  Roberto R. Osorio <roberto.osorio@udc.es>
 *                          Manuel de Castro <manuel@infor.uva.es>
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
#ifndef ISLANDSMUX_H
#define ISLANDSMUX_H

#include "common.h"
#include "systemc.h"

// this multiplexer implements a round-robin scheduling for different islands,
// sending independent variables to the cross-over stages, calculations
// and cost assessment

SC_MODULE(islandsMux)
{
  public:
	sc_in<double> A[nISLAS][NVARS];
	sc_in<double> B[nISLAS][NVARS];
	sc_in<double> C[nISLAS][NVARS];

	sc_in<bool> validInAB[nISLAS], validInC[nISLAS];

	sc_out<double> Aout[NVARS];
	sc_out<double> Bout[NVARS];
	sc_out<double> Cout[NVARS];

	sc_out<bool> validOutAB, validOutC;

	void muxAB()
	{
		int i, j;

		validOutAB.write(false);

		for (i = 0; i < nISLAS; ++i)
		{
			if (validInAB[i].read())
			{
				validOutAB.write(true);
				for (j = 0; j < NVARS; ++j)
				{
					Aout[j].write(A[i][j].read());
					Bout[j].write(B[i][j].read());
				}
			}
		}
	}

	void muxC()
	{
		int i, j;

		validOutC.write(false);

		for (i = 0; i < nISLAS; ++i)
		{
			if (validInC[i].read())
			{
				validOutC.write(true);
				for (j = 0; j < NVARS; ++j)
					Cout[j].write(C[i][j].read());
			}
		}
	}

	SC_CTOR(islandsMux)
	{
		cout << "islandsMux: " << name() << endl;

		SC_METHOD(muxAB);
		for (int i = 0; i < nISLAS; ++i)
		{
			sensitive << validInAB[i];
			for (int j = 0; j < NVARS; ++j)
				sensitive << A[i][j] << B[i][j];
		}

		SC_METHOD(muxC);
		for (int i = 0; i < nISLAS; ++i)
		{
			sensitive << validInC[i];
			for (int j = 0; j < NVARS; ++j)
				sensitive << C[i][j];
		}
	}
};

#endif
