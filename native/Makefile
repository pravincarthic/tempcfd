# pse_native: one source, two libraries.
#   make cpu     g++ / OpenMP build (verification and CPU runs)
#   make cuda    nvcc build for A100 SXM (sm_80); CUDA 11.x or 12.x
#   make check   device-code compile check with clang + ptxas (no nvcc)
SRC      = pse_native.cu
CXX     ?= g++
NVCC    ?= nvcc
ARCH    ?= sm_80
CUDA_PATH ?= /usr/local/cuda

all: cpu

cpu: libpse_native_cpu.so
libpse_native_cpu.so: $(SRC)
	$(CXX) -O3 -fopenmp -x c++ -std=c++17 -shared -fPIC $(SRC) -o $@

cuda: libpse_native_cuda.so
libpse_native_cuda.so: $(SRC)
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Xptxas -v \
	    -shared -Xcompiler -fPIC $(SRC) -o $@

check:
	clang++ -x cuda --cuda-path=$(CUDA_PATH) --cuda-gpu-arch=$(ARCH) \
	    -Wno-unknown-cuda-version -O3 -std=c++17 --cuda-device-only \
	    -c $(SRC) -o /dev/null
	clang++ -x cuda --cuda-path=$(CUDA_PATH) --cuda-gpu-arch=$(ARCH) \
	    -Wno-unknown-cuda-version -O3 -std=c++17 --cuda-host-only -fPIC \
	    -c $(SRC) -o /dev/null

clean:
	rm -f libpse_native_cpu.so libpse_native_cuda.so
.PHONY: all cpu cuda check clean
