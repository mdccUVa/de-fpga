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
#ifndef LOOPER_h
#define LOOPER_h

#include "common.h"
#include "systemc.h"

// looper basically cancels validRecirc during the last iteration

SC_MODULE(looper)
{
  public:
	sc_in_clk clk;
	sc_in<bool> rst;

	sc_in<bool> validIn;
	sc_out<bool> validRecirc;

	void regs()
	{

		if (rst.read())
		{
			contador = 0;
		}
		else
		{
			if (validIn.read())
				if (contador == ((nPOINTS * NSOL * nISLAS) - 1))
					contador = 0;
				else
					contador = contador + 1;
		}
		fire.write(!fire.read());
	}

	void comb()
	{

		if (contador >= ((nPOINTS + 1) * NSOL * nISLAS))
			validRecirc.write(false);
		else
			validRecirc.write(validIn.read());
	}

	SC_CTOR(looper)
	{
		cout << "looper: " << name() << endl;

		fire.write(0);

		SC_METHOD(regs);
		sensitive << clk.pos();

		SC_METHOD(comb);
		sensitive << validIn << fire;
	}

  private:
	int contador;
	sc_signal<bool> fire;
};

#endif
