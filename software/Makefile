CXX=g++
NVCC=nvcc -dlto
RTXFLAGS=-DGPU_IDX=0 -arch=sm_89
A100FLAGS=-DGPU_IDX=2 -arch=sm_80
CPPFLAGS=
CFLAGS=-Wall -O3 -g -flto
CDEBUGFLAGS=-Wall -O0 -g
NVCCFLAGS=-Xcompiler -Wall -O3 -g
NVCCDEBUGFLAGS=-Xcompiler -Wall -O0 -g
#CPUFLAGS=-fopenmp -DOPENMP
CPUFLAGS=

all: de_circadian_gpu_a de_circadian_gpu_r de_hh_gpu_a de_hh_gpu_r de_circadian_cpu de_hh_cpu

gpu: de_circadian_gpu_a de_circadian_gpu_r de_hh_gpu_a de_hh_gpu_r

cpu: de_circadian_cpu de_hh_cpu

debug: de_circadian_cpu_dbg de_circadian_gpu_a_dbg de_circadian_gpu_r_dbg de_hh_cpu_dbg de_hh_gpu_a_dbg de_hh_gpu_r_dbg

debug_cpu: de_circadian_cpu_dbg de_hh_cpu_dbg

debug_gpu: de_circadian_gpu_a_dbg de_circadian_gpu_r_dbg de_hh_gpu_a_dbg de_hh_gpu_r_dbg

de_circadian_cpu: de_cpu.cpp de_common.h sols_array.h observed_array.h
	$(CXX) $(CPPFLAGS) $(CFLAGS) $(CPUFLAGS) $< -o $@

de_circadian_gpu_a: de_gpu.cu de_common.h sols_array.h observed_array.h
	$(NVCC) $(CPPFLAGS) $(A100FLAGS) $(NVCCFLAGS) $< -o $@

de_circadian_gpu_r: de_gpu.cu de_common.h sols_array.h observed_array.h
	$(NVCC) $(CPPFLAGS) $(RTXFLAGS) $(NVCCFLAGS) $< -o $@

de_circadian_cpu_dbg: de_cpu.cpp de_common.h sols_array.h observed_array.h
	$(CXX) $(CPPFLAGS) $(CDEBUGFLAGS) $(CPUFLAGS) $< -o $@

de_circadian_gpu_a_dbg: de_gpu.cu de_common.h sols_array.h observed_array.h
	$(NVCC) $(CPPFLAGS) $(A100FLAGS) $(NVCCDEBUGFLAGS) $< -o $@

de_circadian_gpu_r_dbg: de_gpu.cu de_common.h sols_array.h observed_array.h
	$(NVCC) $(CPPFLAGS) $(RTXFLAGS) $(NVCCDEBUGFLAGS) $< -o $@

de_hh_cpu: de_cpu.cpp de_common.h sols_array.h observed_array.h
	$(CXX) $(CPPFLAGS) -DHH_MODEL $(CFLAGS) $(CPUFLAGS) $< -o $@

de_hh_gpu_a: de_gpu.cu de_common.h sols_array.h observed_array.h
	$(NVCC) $(CPPFLAGS) -DHH_MODEL $(A100FLAGS) $(NVCCFLAGS) $< -o $@

de_hh_gpu_r: de_gpu.cu de_common.h sols_array.h observed_array.h
	$(NVCC) $(CPPFLAGS) -DHH_MODEL $(RTXFLAGS) $(NVCCFLAGS) $< -o $@

de_hh_cpu_dbg: de_cpu.cpp de_common.h sols_array.h observed_array.h
	$(CXX) $(CPPFLAGS) -DHH_MODEL $(CDEBUGFLAGS) $(CPUFLAGS) $< -o $@

de_hh_gpu_a_dbg: de_gpu.cu de_common.h sols_array.h observed_array.h
	$(NVCC) $(CPPFLAGS) -DHH_MODEL $(A100FLAGS) $(NVCCDEBUGFLAGS) $< -o $@

de_hh_gpu_r_dbg: de_gpu.cu de_common.h sols_array.h observed_array.h
	$(NVCC) $(CPPFLAGS) -DHH_MODEL $(RTXFLAGS) $(NVCCDEBUGFLAGS) $< -o $@

clean:
	rm -f de_circadian_cpu de_circadian_gpu_a de_circadian_gpu_r de_circadian_cpu_dbg de_circadian_gpu_a_dbg de_circadian_gpu_a_dbg
	rm -f de_hh_cpu de_hh_gpu_a de_hh_gpu_r de_hh_cpu_dbg de_hh_gpu_a_dbg de_hh_gpu_a_dbg
