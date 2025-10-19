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
#ifndef HYBRIDIZE_H
#define HYBRIDIZE_H

#include "common.h"
#include "systemc.h"

// hybridization in 2 steps

SC_MODULE(hybridize1)
{
  public:
	sc_in_clk clk;
	sc_in<bool> rst;

	sc_in<double> A[NVARS], B[NVARS];

	sc_in<bool> validIn;

	sc_out<double> RES[NVARS];
	sc_out<bool> validOut;

	void calculos();

	SC_CTOR(hybridize1)
	{
		cout << "hybridize1: " << name() << endl;

		SC_METHOD(calculos);
		sensitive << clk.pos();
	}

  private:
	// latency is emulated using the following delays
	int ptR, ptW;
	bool validez[LAT_HIB_1];
	double resultados[NVARS][LAT_HIB_1];
	bool estado;
};

SC_MODULE(hybridize2)
{
  public:
	sc_in_clk clk;
	sc_in<bool> rst;

	sc_in<double> A[NVARS], B[NVARS];

	sc_in<bool> validIn1, validIn2; // para detectar errores

	sc_out<double> RES[NVARS];
	sc_out<bool> validOut;

	void calculos();

	SC_CTOR(hybridize2)
	{
		cout << "hybridize2: " << name() << endl;

		SC_METHOD(calculos);
		sensitive << clk.pos();
	}

  private:
	// latency is emulated using the following delays
	int ptR, ptW;
	bool validez[LAT_HIB_2];
	double resultados[NVARS][LAT_HIB_2];
	bool estado;
};

#endif
