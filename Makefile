CXX = g++
CXXFLAGS ?= -O3 -std=c++11
OMPFLAGS ?= -fopenmp
LDFLAGS ?=

all: serial openmp

serial: solver.cpp
	$(CXX) $(CXXFLAGS) solver.cpp -o $@ $(LDFLAGS)

openmp: solver.cpp
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) solver.cpp -o $@ $(LDFLAGS)

clean:
	rm -f serial openmp

.PHONY: all clean
