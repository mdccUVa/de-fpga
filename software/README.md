# Software references for Differential Evolution optimization of the Hodgkin-Huxley model and Circadian models

This folder contains the code required to compile CPU and GPU software references for Differential Evolution to optimize the choice of parameters of the Hodgkin-Huxley and Circadian scientific models.

The CPU code is intended to be used single-threaded. The GPU code computes one candidate solution per thread.

**Note:** The Makefile is tailored for compilation on a system with an NVIDIA RTX 4500 GPU on CUDA device index 0, and an NVIDIA A100 GPU on CUDA device index 2. Minor changes to the Makefile may be required for proper compilation on other systems. 
