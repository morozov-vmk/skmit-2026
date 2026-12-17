ARCH = sm_60
HOST_COMP = mpicc
NVCC = nvcc
export OMPI_CC = gcc
export MPICH_CC = gcc

.PHONY: all clean cuda_solver
all: cuda_solver

cuda_solver: cuda_solver.cu
	$(NVCC) -arch=$(ARCH) -ccbin=$(HOST_COMP) -std=c++11 -O3 \
	    -DOMPI_SKIP_MPICXX=1 -DMPICH_SKIP_MPICXX=1 -Xcompiler=-fno-fast-math,-ffp-contract=off \
	    $< -o $@ -lstdc++ -lm

clean:
	rm -f cuda_solver
