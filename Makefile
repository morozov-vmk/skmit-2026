CXX = g++

serial: solver.cpp
	$(CXX) -O3 -std=c++11 solver.cpp -o serial
