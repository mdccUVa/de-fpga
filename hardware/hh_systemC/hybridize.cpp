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
#include "hybridize.h"

void hybridize1::calculos()
{

	if (rst.read())
	{
		ptR = 1;
		ptW = 0;
		for (int j = 0; j < LAT_HIB_1; ++j)
		{
			validez[j] = false;
			for (int i = 0; i < NVARS; ++i)
				resultados[i][j] = 0.0;
		}
	}
	else
	{
		validOut.write(validez[ptR]);
		for (int i = 0; i < NVARS; ++i)
			RES[i].write(resultados[i][ptR]);

		ptR = (ptR + 1) % LAT_HIB_1;

		validez[ptW] = validIn.read();

		if (validIn.read())
		{
			for (int i = 0; i < NVARS; ++i)
				resultados[i][ptW] = (A[i].read() - B[i].read()) * FACTOR;
		}
		ptW = (ptW + 1) % LAT_HIB_1;
	}
}

void hybridize2::calculos()
{

	if (rst.read())
	{
		ptR = 1;
		ptW = 0;
		for (int j = 0; j < LAT_HIB_2; ++j)
		{
			validez[j] = false;
			for (int i = 0; i < NVARS; ++i)
				resultados[i][j] = 0.0;
		}
	}
	else
	{
		validOut.write(validez[ptR]);
		for (int i = 0; i < NVARS; ++i)
			RES[i].write(resultados[i][ptR]);

		ptR = (ptR + 1) % LAT_HIB_2;

		// these lines detect if there is a mismatch between the estimated latency and the scheduling when issuing addrC
		if (validIn1.read() != validIn2.read())
			cerr << "DATA HAS NOT ARRIVED AT THE RIGHT TIME FOR HIBRIDACION_2" << endl;

		validez[ptW] = validIn1.read();

		if (validIn1.read())
		{
			for (int i = 0; i < NVARS; ++i)
				resultados[i][ptW] = A[i].read() + B[i].read();
		}
		ptW = (ptW + 1) % LAT_HIB_2;
	}
}
