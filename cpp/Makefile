# pse-nemo C++ / CUDA build
#   make            CPU build (OpenMP):          build/pse-nemo, build/libpse.so
#   make mpi        CPU + MPI:                   build/pse-nemo-mpi
#   make cuda       A100 (sm_80) + MPI:          build/pse-nemo-cuda
#   make cuda MPI=0 A100 without MPI
#   make check-cuda device and host passes with clang (no nvcc needed)
CXX      ?= g++
MPICXX   ?= mpicxx
NVCC     ?= nvcc
ARCH     ?= sm_80
MPI      ?= 1
CXXFLAGS ?= -O3 -march=native
FLAGS     = -std=c++17 -fopenmp -fPIC -Iinclude $(CXXFLAGS)
NVFLAGS   = -std=c++17 -O3 -arch=$(ARCH) -Iinclude -Xcompiler -fopenmp,-fPIC --expt-relaxed-constexpr
B         = build

HOST = gas numerics baseflow solver npse su2 io
DEV  = kernels jacstore

HOST_O = $(HOST:%=$(B)/%.o)
DEV_O  = $(DEV:%=$(B)/%.o)

all: $(B)/pse-nemo $(B)/libpse.so

$(B):
	mkdir -p $(B)

$(B)/%.o: src/%.cpp include/pse/*.hpp | $(B)
	$(CXX) $(FLAGS) -c $< -o $@

$(B)/%.o: src/%.cu include/pse/*.hpp | $(B)
	$(CXX) $(FLAGS) -x c++ -c $< -o $@

$(B)/driver.o: src/driver.cpp include/pse/*.hpp | $(B)
	$(CXX) $(FLAGS) -c $< -o $@

$(B)/pse-nemo: $(HOST_O) $(DEV_O) $(B)/driver.o
	$(CXX) -fopenmp $^ -o $@

$(B)/libpse.so: $(HOST_O) $(DEV_O) $(B)/capi.o
	$(CXX) -shared -fopenmp $^ -o $@

$(B)/capi.o: src/capi.cpp include/pse/*.hpp | $(B)
	$(CXX) $(FLAGS) -c $< -o $@

# --------------------------------------------------------------- MPI
$(B)/driver_mpi.o: src/driver.cpp include/pse/*.hpp | $(B)
	$(MPICXX) $(FLAGS) -DPSE_MPI -c $< -o $@

mpi: $(B)/pse-nemo-mpi
$(B)/pse-nemo-mpi: $(HOST_O) $(DEV_O) $(B)/driver_mpi.o
	$(MPICXX) -fopenmp $^ -o $@

# -------------------------------------------------------------- CUDA
CU_DIR = $(B)/cuda
$(CU_DIR):
	mkdir -p $(CU_DIR)
$(CU_DIR)/%.o: src/%.cu include/pse/*.hpp | $(CU_DIR)
	$(NVCC) $(NVFLAGS) -c $< -o $@
ifeq ($(MPI),1)
CU_DRIVER = $(B)/driver_mpi.o
CU_LINK   = $(MPICXX)
else
CU_DRIVER = $(B)/driver.o
CU_LINK   = $(CXX)
endif
CUDA_LIB ?= $(dir $(shell which $(NVCC) 2>/dev/null))../lib64
cuda: $(B)/pse-nemo-cuda $(B)/libpse_cuda.so
$(B)/pse-nemo-cuda: $(HOST_O) $(DEV:%=$(CU_DIR)/%.o) $(CU_DRIVER)
	$(CU_LINK) -fopenmp $^ -L$(CUDA_LIB) -lcudart -o $@
$(B)/libpse_cuda.so: $(HOST_O) $(DEV:%=$(CU_DIR)/%.o) $(B)/capi.o
	$(CXX) -shared -fopenmp $^ -L$(CUDA_LIB) -lcudart -o $@

# compile-only check of the CUDA sources with clang (needs CUDA headers)
CUDA_PATH ?= /usr/local/cuda
check-cuda:
	for f in $(DEV); do \
	  clang++ -std=c++17 -x cuda --cuda-path=$(CUDA_PATH) --cuda-gpu-arch=$(ARCH) -Iinclude \
	    --cuda-device-only -fsyntax-only src/$$f.cu && \
	  clang++ -std=c++17 -x cuda --cuda-path=$(CUDA_PATH) --cuda-gpu-arch=$(ARCH) -Iinclude \
	    --cuda-host-only -fopenmp -fsyntax-only src/$$f.cu || exit 1; done

clean:
	rm -rf $(B)

.PHONY: all mpi cuda check-cuda clean
