#include <cuda_runtime.h>
#include <mpi.h>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

int read_size(const char* text) {
    char* end = nullptr;
    errno = 0;
    long value = std::strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || value < 2 ||
        value > std::numeric_limits<int>::max() - 1) {
        throw std::runtime_error("M and N must be integers greater than or equal to 2");
    }
    return static_cast<int>(value);
}

double read_delta(const char* text) {
    char* end = nullptr;
    errno = 0;
    double value = std::strtod(text, &end);
    if (errno != 0 || end == text || *end != '\0' ||
        !std::isfinite(value) || value <= 0.0) {
        throw std::runtime_error("delta must be a finite positive number");
    }
    return value;
}

long double ellipse_primitive(long double x, long double y) {
    long double a = std::min(std::fabs(x), 1.0L);
    long double b = std::min(std::fabs(y), 0.5L);
    long double t = std::sqrt(std::max(0.0L, 1.0L - 4.0L * b * b));
    long double area;
    if (a <= t) {
        area = a * b;
    } else {
        long double fa = a * std::sqrt(std::max(0.0L, 1.0L - a * a))
            + std::asin(a);
        long double ft = t * std::sqrt(std::max(0.0L, 1.0L - t * t))
            + std::asin(t);
        area = t * b + 0.25L * (fa - ft);
    }
    if (x < 0.0L) {
        area = -area;
    }
    if (y < 0.0L) {
        area = -area;
    }
    return area;
}

double ellipse_fraction(double x, double y, double hx, double hy) {
    long double x0 = static_cast<long double>(x) - 0.5L * hx;
    long double x1 = static_cast<long double>(x) + 0.5L * hx;
    long double y0 = static_cast<long double>(y) - 0.5L * hy;
    long double y1 = static_cast<long double>(y) + 0.5L * hy;
    long double xmax = std::max(std::fabs(x0), std::fabs(x1));
    long double ymax = std::max(std::fabs(y0), std::fabs(y1));
    if (xmax * xmax + 4.0L * ymax * ymax <= 1.0L) {
        return 1.0;
    }
    long double xmin = x0 > 0.0L ? x0 : (x1 < 0.0L ? -x1 : 0.0L);
    long double ymin = y0 > 0.0L ? y0 : (y1 < 0.0L ? -y1 : 0.0L);
    if (xmin * xmin + 4.0L * ymin * ymin >= 1.0L) {
        return 0.0;
    }
    long double area = ellipse_primitive(x1, y1) - ellipse_primitive(x0, y1)
        - ellipse_primitive(x1, y0) + ellipse_primitive(x0, y0);
    long double fraction = area / (static_cast<long double>(hx) * hy);
    return static_cast<double>(std::max(0.0L, std::min(1.0L, fraction)));
}

void gpu(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

enum Timer {
    Init, Setup, Coeff, StartLoop, Apply, Update, Direction, Check, Restart, Local,
    Halo, Reduce, Solve, Final, Total, H2D, D2H, Warp, Summary, Write,
    Cuts, Scatter, CoeffGrid, CoeffReduce, Count
};
double seconds[Count] = {};

void finish_kernel(Timer type, double start) {
    gpu(cudaGetLastError());
    gpu(cudaDeviceSynchronize());
    seconds[type] += now() - start;
}

void copy_data(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) {
    const double start = now();
    gpu(cudaMemcpy(dst, src, bytes, kind));
    seconds[kind == cudaMemcpyHostToDevice ? H2D : D2H] += now() - start;
}

struct Grid {
    int M, N, offset, rows, stride, count;
    double hx, hy, ax, ay, area, penalty;
};

struct Cut {
    int k;
    double fraction;
};

std::vector<Cut> cut_cells(const Grid& g) {
    std::vector<Cut> cuts;
    for (int j = 1; j <= g.rows; ++j) {
        const double y = -0.6 + (j + g.offset) * g.hy;
        const double a = std::max(0.0, std::abs(y) - 0.5 * g.hy);
        const double b = std::abs(y) + 0.5 * g.hy;
        if (a >= 0.5) continue;
        const double xmin = std::sqrt(std::max(0.0, 1.0 - 4.0 * b * b));
        const double xmax = std::sqrt(1.0 - 4.0 * a * a);
        const int lo = std::max((g.M + 1) / 2, int((xmin + 1.1) / g.hx) - 1);
        const int hi = std::min(g.M - 1, int((xmax + 1.1) / g.hx) + 2);
        for (int i = lo; i <= hi; ++i) {
            for (int side = 0; side < 2; ++side) {
                if (side && i == g.M - i) continue;
                const int ix = side ? g.M - i : i;
                const double x = -1.1 + ix * g.hx;
                const double f = ellipse_fraction(x, y, g.hx, g.hy);
                if (f > 0.0 && f < 1.0) cuts.push_back(Cut{j * g.stride + ix, f});
            }
        }
    }
    return cuts;
}

struct Arrays {
    double *u, *trial, *p, *rhs, *diag, *inv, *r, *z, *ap;
};

struct Sums {
    double a, b, c;
};

struct Sum {
    double value, correction;
    __device__ void add(double v) {
        const double x = __dsub_rn(v, correction);
        const double next = __dadd_rn(value, x);
        correction = __dsub_rn(__dsub_rn(next, value), x);
        value = next;
    }
};

const int threads = 256;

__device__ void warp_sum(Sums v, Sums* out, bool maximum = false) {
    for (int d = 16; d > 0; d >>= 1) {
        v.a += __shfl_down_sync(0xffffffffu, v.a, d);
        v.b += __shfl_down_sync(0xffffffffu, v.b, d);
        const double c = __shfl_down_sync(0xffffffffu, v.c, d);
        v.c = maximum ? fmax(v.c, c) : v.c + c;
    }
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid % 32 == 0) out[tid / 32] = v;
}

__global__ void finish_sum(Sums* partial, int n, bool maximum) {
    Sum a = {}, b = {}, c = {};
    for (int k = threadIdx.x; k < n; k += 32) {
        const Sums v = partial[k];
        a.add(v.a);
        b.add(v.b);
        if (maximum) c.value = fmax(c.value, v.c);
        else c.add(v.c);
    }
    warp_sum(Sums{a.value, b.value, c.value}, partial, maximum);
}

__global__ void set_cuts(double* rhs, const Cut* cells, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) rhs[cells[idx].k] = cells[idx].fraction;
}

__global__ void coefficients(Grid g, Arrays v, Sums* partial) {
    Sums sums = {};
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < g.count; idx += blockDim.x * gridDim.x) {
        const int k = idx + g.stride;
        const int i = idx % g.stride, j = 1 + g.offset + idx / g.stride;
        if (i == 0 || i == g.M) {
            v.diag[k] = v.inv[k] = 0.0;
            continue;
        }
        const double x = -1.1 + i * g.hx, y = -0.6 + j * g.hy;
        const double f = v.rhs[k] > 0.0 ? v.rhs[k] : double(x * x + 4.0 * y * y < 1.0);
        const double q = (1.0 - f) * g.penalty;
        const double diag = 2.0 * g.ax + 2.0 * g.ay + q;
        double rhs = f + q * sin(x + y);
        if (i == 1) rhs += g.ax * sin(-1.1 + y);
        if (i == g.M - 1) rhs += g.ax * sin(1.1 + y);
        if (j == 1) rhs += g.ay * sin(x - 0.6);
        if (j == g.N - 1) rhs += g.ay * sin(x + 0.6);
        v.rhs[k] = rhs;
        v.diag[k] = diag;
        v.inv[k] = 1.0 / diag;
        sums.a += rhs * rhs;
        sums.b += f;
    }
    warp_sum(sums, partial);
}

__device__ double apply(Grid g, const double* u, double diagonal, int k) {
    if (diagonal == 0.0) return 0.0;
    return diagonal * u[k] - g.ax * (u[k - 1] + u[k + 1])
        - g.ay * (u[k - g.stride] + u[k + g.stride]);
}

__global__ void start_pcg(Grid g, Arrays v, Sums* partial, bool restart) {
    double rho = 0.0;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < g.count; idx += blockDim.x * gridDim.x) {
        const int k = idx + g.stride;
        double r = v.rhs[k];
        if (restart) r -= apply(g, v.u, v.diag[k], k);
        const double z = r * v.inv[k];
        v.r[k] = r;
        v.p[k] = z;
        rho += r * z;
    }
    warp_sum(Sums{rho, 0, 0}, partial);
}

__global__ void multiply(Grid g, Arrays v, Sums* partial) {
    double pap = 0.0;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < g.count; idx += blockDim.x * gridDim.x) {
        const int k = idx + g.stride;
        const double ap = apply(g, v.p, v.diag[k], k);
        v.ap[k] = ap;
        pap += v.p[k] * ap;
    }
    warp_sum(Sums{pap, 0, 0}, partial);
}

__global__ void update(Grid g, Arrays v, double alpha, Sums* partial) {
    Sum energy = {};
    double rho = 0.0, step = 0.0;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < g.count; idx += blockDim.x * gridDim.x) {
        const int k = idx + g.stride;
        const double u = v.u[k] + alpha * v.p[k];
        const double change = u - v.u[k];
        const double r = v.r[k] - alpha * v.ap[k];
        const double z = r * v.inv[k];
        v.trial[k] = u;
        v.r[k] = r;
        v.z[k] = z;
        rho += r * z;
        step += change * change;
        energy.add(-0.5 * u * (v.rhs[k] + r));
    }
    warp_sum(Sums{rho, step, energy.value}, partial);
}

__global__ void direction(Grid g, Arrays v, double beta) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < g.count; idx += blockDim.x * gridDim.x) {
        const int k = idx + g.stride;
        v.p[k] = v.z[k] + beta * v.p[k];
    }
}

__global__ void inspect(Grid g, Arrays v, const double* u, Sums* partial) {
    Sum energy = {};
    double norm = 0.0, scaled = 0.0;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < g.count; idx += blockDim.x * gridDim.x) {
        const int k = idx + g.stride;
        const double r = v.rhs[k] - apply(g, u, v.diag[k], k);
        const double z = r * v.inv[k];
        norm += r * r;
        scaled += z * z;
        energy.add(-0.5 * u[k] * (v.rhs[k] + r));
    }
    warp_sum(Sums{norm, scaled, energy.value}, partial);
}

__global__ void field_stats(Grid g, const double* u, Sums* partial) {
    double norm = 0.0, maximum = 0.0;
    Sum mean = {};
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < g.count; idx += blockDim.x * gridDim.x) {
        const double value = u[idx + g.stride];
        norm += value * value;
        mean.add(value);
        maximum = fmax(maximum, fabs(value));
    }
    warp_sum(Sums{norm, mean.value, maximum}, partial, true);
}

struct Device {
    int rank, size, id;
    unsigned long long bytes, free_bytes, total_bytes;
    void select(int local_rank) {
        int count = 0;
        gpu(cudaGetDeviceCount(&count));
        if (count < 1) throw std::runtime_error("No visible GPU");
        id = local_rank % count;
        gpu(cudaSetDevice(id));
    }

    void check() {
        if (size > 2) throw std::runtime_error("Use one or two MPI ranks");
        gpu(cudaSetDevice(id));
        gpu(cudaFree(0));
        cudaDeviceProp prop;
        gpu(cudaGetDeviceProperties(&prop, id));
        char bus[32] = {}, buses[2][32];
        gpu(cudaDeviceGetPCIBusId(bus, sizeof(bus), id));
        MPI_Allgather(bus, 32, MPI_CHAR, buses, 32, MPI_CHAR, MPI_COMM_WORLD);
        if (size == 2 && !std::strcmp(buses[0], buses[1]))
            throw std::runtime_error("The same GPU is assigned to two ranks");
        size_t available, capacity;
        gpu(cudaMemGetInfo(&available, &capacity));
        char host[MPI_MAX_PROCESSOR_NAME];
        int length;
        MPI_Get_processor_name(host, &length);
        std::fprintf(stderr, "rank=%d host=%s device=%d pci=%s name=%s cc=%d.%d free=%zu total=%zu\n",
                     rank, host, id, bus, prop.name, prop.major, prop.minor, available, capacity);
        unsigned long long memory[2] = {available, capacity};
        MPI_Allreduce(MPI_IN_PLACE, memory, 2, MPI_UNSIGNED_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
        free_bytes = memory[0];
        total_bytes = memory[1];
    }
};

struct Work {
    int blocks, warps;
    Sums* partial;
    double* buffer;

    Sums reduce(Timer type, bool maximum = false) const {
        double start = now();
        finish_sum<<<1, 32>>>(partial, warps, maximum);
        finish_kernel(type, start);
        Sums s;
        copy_data(&s, partial, sizeof(s), cudaMemcpyDeviceToHost);
        if (buffer) {
            start = now();
            MPI_Allreduce(MPI_IN_PLACE, &s.a, maximum ? 2 : 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            if (maximum) MPI_Allreduce(MPI_IN_PLACE, &s.c, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            seconds[Reduce] += now() - start;
        }
        return s;
    }

    void exchange(const Grid& g, double* v) const {
        if (!buffer) return;
        const int other = g.offset ? 0 : 1;
        const int send = g.offset ? 1 : g.rows, recv = g.offset ? 0 : g.rows + 1;
        const int s = g.stride;
        copy_data(buffer, v + send * s, s * sizeof(double), cudaMemcpyDeviceToHost);
        const double start = now();
        MPI_Sendrecv(buffer, s, MPI_DOUBLE, other, 0, buffer + s, s, MPI_DOUBLE, other, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        seconds[Halo] += now() - start;
        copy_data(v + recv * s, buffer + s, s * sizeof(double), cudaMemcpyHostToDevice);
    }

    Sums check(const Grid& g, Arrays v, double* u) const {
        exchange(g, u);
        const double start = now();
        inspect<<<blocks, threads>>>(g, v, u, partial);
        finish_kernel(Check, start);
        const Sums s = reduce(Warp);
        if (!std::isfinite(s.a) || !std::isfinite(s.b) || !std::isfinite(s.c))
            throw std::runtime_error("Non-finite residual or functional");
        return Sums{std::sqrt(g.area * s.a), std::sqrt(g.area * s.b), g.area * s.c};
    }
};

void write_field(const char* filename, const Grid& g, const Device& d, const double* u) {
    const int s = g.stride;
    std::vector<double> local(g.count), field;
    if (!d.rank) field.resize(s * (g.N + 1));
    copy_data(local.data(), u + s, g.count * sizeof(double), cudaMemcpyDeviceToHost);
    int counts[2] = {}, offsets[2] = {};
    for (int i = 0; i < d.size; ++i) {
        const int start = i * (g.N - 1) / d.size;
        offsets[i] = (start + 1) * s;
        counts[i] = ((i + 1) * (g.N - 1) / d.size - start) * s;
    }
    MPI_Gatherv(local.data(), g.count, MPI_DOUBLE, field.data(), counts, offsets, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (d.rank) return;
    std::ofstream out(filename);
    out << "x,y,u,inside\n" << std::scientific << std::setprecision(17);
    for (int i = 0; i <= g.M; ++i) {
        for (int j = 0; j <= g.N; ++j) {
            const double x = -1.1 + i * g.hx, y = -0.6 + j * g.hy;
            const bool boundary = i == 0 || i == g.M || j == 0 || j == g.N;
            const double value = boundary ? std::sin(x + y) : field[j * s + i];
            out << x << ',' << y << ',' << value << ',' << (x * x + 4.0 * y * y < 1.0) << '\n';
        }
    }
    out.close();
    if (!out) throw std::runtime_error("Cannot write solution file");
}

bool increased(double next, double last) {
    const double scale = std::max(1.0, std::max(std::abs(next), std::abs(last)));
    return next - last > 64 * std::numeric_limits<double>::epsilon() * scale;
}

struct Result {
    int iterations, increases, checks, restarts, fixed;
    double rhs_norm, surface, step;
    bool converged, zero;
    Sums last, stats;
};

Result solve(Device& d, int M, int N, double delta, const char* filename, double begin) {
    if ((M + 1LL) * (N + 1LL) > 2000000000 || d.size >= N)
        throw std::runtime_error("Invalid grid for this process count");
    Result result = {};
    const int limit = (M - 1) * (N - 1);
    const char* steps = std::getenv("PCG_STEPS");
    if (steps) {
        char* end = nullptr;
        const long fixed = std::strtol(steps, &end, 10);
        if (*end || end == steps || fixed < 0 || fixed > limit)
            throw std::runtime_error("Invalid PCG_STEPS");
        result.fixed = int(fixed);
    }
    const double setup = now();
    const int offset = d.rank * (N - 1) / d.size;
    const int rows = (d.rank + 1) * (N - 1) / d.size - offset;
    const double hx = 2.2 / M, hy = 1.2 / N, h = std::max(hx, hy), eps = h * h;
    const Grid g = {M, N, offset, rows, M + 1, rows * (M + 1),
                    hx, hy, 1.0 / (hx * hx), 1.0 / (hy * hy), hx * hy, 1.0 / (eps * eps)};
    Work w = {};
    w.blocks = std::min(4096, (g.count + threads - 1) / threads);
    w.warps = w.blocks * threads / 32;
    const size_t length = (rows + 2) * g.stride;
    const size_t bytes = 9 * length * sizeof(double);
    double* mem;
    gpu(cudaMalloc(&mem, bytes));
    gpu(cudaMalloc(&w.partial, w.warps * sizeof(Sums)));
    if (d.size == 2) gpu(cudaMallocHost(&w.buffer, 2 * g.stride * sizeof(double)));
    gpu(cudaMemset(mem, 0, 4 * length * sizeof(double)));
    gpu(cudaDeviceSynchronize());
    Arrays v = {mem, mem + length, mem + 2 * length, mem + 3 * length, mem + 4 * length,
                mem + 5 * length, mem + 6 * length, mem + 7 * length, mem + 8 * length};
    double start = now();
    const std::vector<Cut> cuts = cut_cells(g);
    seconds[Cuts] = now() - start;
    const size_t cut_bytes = cuts.size() * sizeof(Cut);
    d.bytes = bytes + w.warps * sizeof(Sums) + cut_bytes;
    std::fprintf(stderr, "rank=%d rows=%d y_start=%d persistent_bytes=%zu device_bytes=%llu\n",
                 d.rank, rows, offset + 1, bytes + w.warps * sizeof(Sums), d.bytes);
    if (!cuts.empty()) {
        Cut* cells;
        gpu(cudaMalloc(&cells, cut_bytes));
        copy_data(cells, cuts.data(), cut_bytes, cudaMemcpyHostToDevice);
        start = now();
        set_cuts<<<(cuts.size() + threads - 1) / threads, threads>>>(v.rhs, cells, int(cuts.size()));
        finish_kernel(Scatter, start);
        gpu(cudaFree(cells));
    }
    start = now();
    coefficients<<<w.blocks, threads>>>(g, v, w.partial);
    finish_kernel(CoeffGrid, start);
    const Sums initial = w.reduce(CoeffReduce);
    seconds[Coeff] = seconds[Cuts] + seconds[Scatter] + seconds[CoeffGrid] + seconds[CoeffReduce];
    result.rhs_norm = std::sqrt(g.area * initial.a);
    result.surface = g.area * initial.b;
    const long double expected = 4 * ellipse_primitive(1.1 - hx / 2, 0.6 - hy / 2);
    if (!std::isfinite(result.rhs_norm) || !std::isfinite(result.surface) ||
        std::abs(result.surface - expected) > 1e-10)
        throw std::runtime_error("Coefficient or cell-area check failed");
    MPI_Barrier(MPI_COMM_WORLD);
    const double solve_start = now();
    seconds[Setup] = solve_start - setup;
    seconds[Init] = solve_start - begin;
    start_pcg<<<w.blocks, threads>>>(g, v, w.partial, false);
    finish_kernel(StartLoop, solve_start);
    double rho = g.area * w.reduce(Warp).a;
    result.zero = result.converged = rho == 0.0;
    bool checked = false;
    int rejects = 0;
    double energy = 0.0;
    while (!result.converged && result.iterations < (result.fixed ? result.fixed : limit)) {
        if (!(rho > 0) || !std::isfinite(rho)) throw std::runtime_error("Invalid rho");
        w.exchange(g, v.p);
        start = now();
        multiply<<<w.blocks, threads>>>(g, v, w.partial);
        finish_kernel(Apply, start);
        const double pap = g.area * w.reduce(Warp).a;
        if (!(pap > 0) || !std::isfinite(pap)) throw std::runtime_error("Invalid (Ap,p)");
        start = now();
        update<<<w.blocks, threads>>>(g, v, rho / pap, w.partial);
        finish_kernel(Update, start);
        const Sums sums = w.reduce(Warp);
        const double next_rho = g.area * sums.a;
        result.step = std::sqrt(g.area * sums.b);
        double candidate = g.area * sums.c;
        ++result.iterations;
        if (!std::isfinite(result.step) || !std::isfinite(candidate) || !std::isfinite(next_rho) || next_rho < 0)
            throw std::runtime_error("Invalid PCG update");
        const bool may_finish = (!result.fixed && result.step < delta) || next_rho == 0;
        checked = may_finish || increased(candidate, energy) || result.iterations % 64 == 0;
        bool reject = false;
        if (checked) {
            const Sums last = w.check(g, v, v.u);
            result.last = w.check(g, v, v.trial);
            ++result.checks;
            candidate = result.last.c;
            reject = increased(candidate, last.c);
            if (reject) {
                ++result.increases;
                if (++rejects >= 3) throw std::runtime_error("Repeated growth of functional");
                result.last = last;
                energy = last.c;
            }
        }
        if (!reject) {
            std::swap(v.u, v.trial);
            energy = candidate;
            rejects = 0;
            if (may_finish && result.last.b < delta) {
                result.zero = next_rho == 0 && result.step >= delta;
                result.converged = true;
                break;
            }
        }
        if (may_finish || reject) {
            ++result.restarts;
            start = now();
            start_pcg<<<w.blocks, threads>>>(g, v, w.partial, true);
            finish_kernel(Restart, start);
            rho = g.area * w.reduce(Warp).a;
        } else {
            start = now();
            direction<<<w.blocks, threads>>>(g, v, next_rho / rho);
            finish_kernel(Direction, start);
            rho = next_rho;
        }
    }
    if (!checked) {
        result.last = w.check(g, v, v.u);
        ++result.checks;
    }
    seconds[Solve] = now() - solve_start;
    seconds[Local] = seconds[StartLoop] + seconds[Apply] + seconds[Update] + seconds[Direction]
        + seconds[Check] + seconds[Restart] + seconds[Warp];
    if ((!result.fixed && !result.converged) ||
        (result.fixed && (result.iterations != result.fixed || result.increases)))
        throw std::runtime_error("PCG did not finish");
    start = now();
    field_stats<<<w.blocks, threads>>>(g, v.u, w.partial);
    finish_kernel(Summary, start);
    result.stats = w.reduce(Summary, true);
    result.stats.a = std::sqrt(g.area * result.stats.a);
    result.stats.b *= g.area;
    if (filename) {
        start = now();
        write_field(filename, g, d, v.u);
        seconds[Write] = now() - start;
    }
    if (w.buffer) gpu(cudaFreeHost(w.buffer));
    gpu(cudaFree(w.partial));
    gpu(cudaFree(mem));
    return result;
}

int main(int argc, char** argv) {
    const double begin = now();
    Device d = {};
    const char* local_rank = std::getenv("OMPI_COMM_WORLD_LOCAL_RANK");
    bool initialized = false;
    try {
        if (local_rank) d.select(std::atoi(local_rank));
        MPI_Init(&argc, &argv);
        initialized = true;
        MPI_Comm_rank(MPI_COMM_WORLD, &d.rank);
        MPI_Comm_size(MPI_COMM_WORLD, &d.size);
        if (!local_rank) d.select(d.rank);
        d.check();
        if (argc == 2 && !std::strcmp(argv[1], "--capacity")) {
            if (!d.rank) std::cout << "CAPACITY " << d.free_bytes << ' ' << d.total_bytes << '\n';
            MPI_Finalize();
            return 0;
        }
        if (argc != 4 && argc != 5) throw std::runtime_error("Usage: cuda_solver M N delta [field.csv]");
        const int M = read_size(argv[1]), N = read_size(argv[2]);
        const double delta = read_delta(argv[3]);
        const Result r = solve(d, M, N, delta, argc == 5 ? argv[4] : nullptr, begin);
        unsigned long long bytes;
        double times[Count];
        MPI_Reduce(&d.bytes, &bytes, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(seconds, times, Count, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Finalize();
        if (d.rank) return 0;
        times[Total] = now() - begin;
        times[Final] = times[Total] - seconds[Init] - seconds[Solve];
        std::cout << "mode,M,N,processes,threads,delta,iterations,step_norm,residual_norm,relative_residual,"
                     "converged,zero_recursive_residual,energy,functional_increases,restarts,residual_checks,"
                     "scaled_residual_norm,ellipse_area,px,py,fixed_steps,u_norm,u_max,u_mean,"
                     "init_seconds,setup_seconds,coeff_seconds,init_loop_seconds,ap_seconds,update_seconds,"
                     "direction_seconds,check_seconds,restart_seconds,local_seconds,halo_seconds,reduce_seconds,"
                     "solve_seconds,final_seconds,total_seconds,h2d_seconds,d2h_seconds,warp_seconds,"
                     "stats_seconds,write_seconds,cut_seconds,scatter_seconds,grid_seconds,"
                     "coeff_reduce_seconds,device_bytes,free_bytes,total_bytes\n"
                  << std::scientific << std::setprecision(17)
                  << "cuda," << M << ',' << N << ',' << d.size << ",1," << delta << ',' << r.iterations << ','
                  << r.step << ',' << r.last.a << ',' << (r.rhs_norm ? r.last.a / r.rhs_norm : r.last.a) << ','
                  << r.converged << ',' << r.zero << ',' << r.last.c << ',' << r.increases << ',' << r.restarts
                  << ',' << r.checks << ',' << r.last.b << ',' << r.surface << ",1," << d.size << ',' << r.fixed
                  << ',' << r.stats.a << ',' << r.stats.c << ',' << r.stats.b;
        for (int i = 0; i < Count; ++i) std::cout << ',' << times[i];
        std::cout << ',' << bytes << ',' << d.free_bytes << ',' << d.total_bytes << '\n';
    } catch (const std::exception& e) {
        std::cerr << "Rank " << d.rank << ": " << e.what() << '\n';
        if (initialized) MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    return 0;
}
