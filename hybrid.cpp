#include <mpi.h>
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
#include <chrono>
#include <cstdio>
#include <map>
#include <sstream>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __linux__
#include <sched.h>
#endif

using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

#ifdef __linux__
std::string topology(int cpu, const char* attribute) {
    std::ostringstream path;
    path << "/sys/devices/system/cpu/cpu" << cpu << "/topology/" << attribute;
    std::ifstream input(path.str());
    std::string value;
    if (!(input >> value)) return "?";
    return value;
}

std::vector<int> thread_cpus(int rank, int size, int threads) {
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed)) throw std::runtime_error("Cannot read CPU affinity");
    std::vector<std::vector<int> > cores;
    std::map<std::string, int> indices;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed)) continue;
        const std::string id = topology(cpu, "thread_siblings_list");
        if (id == "?") throw std::runtime_error("Missing CPU topology");
        if (!indices.count(id)) {
            indices[id] = int(cores.size());
            cores.push_back(std::vector<int>());
        }
        cores[indices[id]].push_back(cpu);
    }
    if (int(cores.size()) < size) throw std::runtime_error("Fewer physical cores than MPI ranks");
    const int first = int(cores.size()) * rank / size;
    const int last = int(cores.size()) * (rank + 1) / size;
    std::vector<int> target;
    for (int sibling = 0; int(target.size()) < threads; ++sibling) {
        const int before = int(target.size());
        for (int c = first; c < last && int(target.size()) < threads; ++c) {
            if (sibling < int(cores[c].size())) target.push_back(cores[c][sibling]);
        }
        if (before == int(target.size())) {
            if (before == 0 || threads % before != 0)
                throw std::runtime_error("Insufficient CPUs per rank, check MPI binding");
            for (int i = before; i < threads; ++i) target.push_back(target[i % before]);
        }
    }
    return target;
}
#endif

int placement(int rank, bool start) {
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    int local_rank, local_size, length;
    MPI_Comm_rank(local, &local_rank);
    MPI_Comm_size(local, &local_size);
    MPI_Comm_free(&local);
    char host[MPI_MAX_PROCESSOR_NAME + 1] = {};
    MPI_Get_processor_name(host, &length);
    int threads = 1;
#ifdef _OPENMP
    omp_set_dynamic(0);
    threads = omp_get_max_threads();
#endif
    const bool pin = std::getenv("PCG_PIN") && std::string(std::getenv("PCG_PIN")) == "1";
    int failures = 0;
#ifdef __linux__
    std::vector<int> target;
    if (pin && start) target = thread_cpus(local_rank, local_size, threads);
#else
    if (pin) throw std::runtime_error("CPU binding requires Linux");
#endif
    #pragma omp parallel reduction(+:failures)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        if (omp_get_num_threads() != threads) ++failures;
#endif
        int cpu = -1, available = -1;
        std::string socket = "?", core = "?", siblings = "?";
#ifdef __linux__
        cpu_set_t mask;
        if (pin && start) {
            CPU_ZERO(&mask);
            CPU_SET(target[tid], &mask);
            if (sched_setaffinity(0, sizeof(mask), &mask)) ++failures;
        }
        cpu = sched_getcpu();
        if (!sched_getaffinity(0, sizeof(mask), &mask)) available = CPU_COUNT(&mask);
        if (cpu < 0 || available < 1 || (pin && available != 1)) ++failures;
        socket = topology(cpu, "physical_package_id");
        core = topology(cpu, "core_id");
        siblings = topology(cpu, "thread_siblings_list");
#endif
        std::fprintf(stderr, "PLACEMENT phase=%s rank=%d host=%s local_rank=%d local_size=%d thread=%d pinned=%d cpu=%d socket=%s core=%s siblings=%s affinity=%d\n",
                     start ? "start" : "end", rank, host, local_rank, local_size, tid,
                     int(pin), cpu, socket.c_str(), core.c_str(), siblings.c_str(), available);
    }
    if (failures) throw std::runtime_error("CPU placement failed");
    return threads;
}

int read_size(const char* text, int minimum = 2) {
    char* end = nullptr;
    errno = 0;
    long value = std::strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || value < minimum ||
        value > std::numeric_limits<int>::max() - 1) {
        throw std::runtime_error("Invalid grid size or PCG_STEPS");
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

struct Sum {
    double value = 0;
    double correction = 0;

    void add(double term) {
        const double adjusted = term - correction;
        const double next = value + adjusted;
        correction = (next - value) - adjusted;
        value = next;
    }
};

using Vector = std::vector<double>;

double sum_rows(const Vector& rows) {
    Sum sum;
    for (double value : rows) sum.add(value);
    return sum.value;
}

enum Timer { Setup, Coeff, InitLoop, Apply, Update, Direction, Check, Restart, Local, Halo, Reduce, Solve, Init, Stats, Timers };

struct Result {
    double seconds[Timers];
    double energy, residual, scaled, relative, step, ellipse_area, u_norm, u_max, u_mean;
    int px, py, iterations, restarts, increases, checks;
    bool converged, zero;
};

struct Block {
    int x, y, nx, ny;
};

struct Grid {
    double* seconds;
    MPI_Comm comm;
    MPI_Datatype column;
    int M, N, dims[2], rank, size, left, right, down, up, stride;
    Block local;

    Block block(int process) const {
        int c[2];
        MPI_Cart_coords(comm, process, 2, c);
        const int x = static_cast<long long>(M) * c[0] / dims[0];
        const int y = static_cast<long long>(N) * c[1] / dims[1];
        const int xend = static_cast<long long>(M) * (c[0] + 1) / dims[0];
        const int yend = static_cast<long long>(N) * (c[1] + 1) / dims[1];
        return Block{x, y, std::min(xend, M - 1) - x, std::min(yend, N - 1) - y};
    }

    Grid(int m, int n, double* times) : seconds(times), M(m), N(n) {
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        double best = std::numeric_limits<double>::infinity();
        for (int px = 1; px <= size; ++px) {
            if (size % px) continue;
            const int py = size / px;
            if (px >= M || py >= N) continue;
            const double xmin = 1.0 + M / px, xmax = 1.0 + std::ceil(double(M) / px);
            const double ymin = 1.0 + N / py, ymax = 1.0 + std::ceil(double(N) / py);
            const double ratio = std::max(xmax / ymin, ymax / xmin);
            if (ratio <= 2.0 && ratio < best) {
                best = ratio;
                dims[0] = px;
                dims[1] = py;
            }
        }
        if (!std::isfinite(best)) throw std::runtime_error("No balanced rectangular decomposition for this grid and process count");
        int periods[2] = {0, 0};
        MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &comm);
        MPI_Comm_rank(comm, &rank);
        MPI_Cart_shift(comm, 0, 1, &left, &right);
        MPI_Cart_shift(comm, 1, 1, &down, &up);
        local = block(rank);
        stride = local.ny + 2;
        MPI_Type_vector(local.nx, 1, stride, MPI_DOUBLE, &column);
        MPI_Type_commit(&column);
    }

    ~Grid() {
        MPI_Type_free(&column);
        MPI_Comm_free(&comm);
    }

    void exchange(Vector& v) const {
        const double start = MPI_Wtime();
        const int nx = local.nx, ny = local.ny, s = stride;
        MPI_Sendrecv(&v[s + 1], ny, MPI_DOUBLE, left, 0, &v[(nx + 1) * s + 1], ny, MPI_DOUBLE, right, 0, comm, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&v[nx * s + 1], ny, MPI_DOUBLE, right, 1, &v[1], ny, MPI_DOUBLE, left, 1, comm, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&v[s + 1], 1, column, down, 2, &v[s + ny + 1], 1, column, up, 2, comm, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&v[s + ny], 1, column, up, 3, &v[s], 1, column, down, 3, comm, MPI_STATUS_IGNORE);
        seconds[Halo] += MPI_Wtime() - start;
    }

    void sum(double* values, int count) const {
        const double start = MPI_Wtime();
        MPI_Allreduce(MPI_IN_PLACE, values, count, MPI_DOUBLE, MPI_SUM, comm);
        seconds[Reduce] += MPI_Wtime() - start;
    }

    void write_field(const char* filename, const Vector& u, double hx, double hy) const {
        Vector packed;
        packed.reserve(local.nx * local.ny);
        for (int i = 1; i <= local.nx; ++i)
            packed.insert(packed.end(), u.begin() + i * stride + 1, u.begin() + i * stride + 1 + local.ny);
        if (rank != 0) {
            MPI_Send(packed.data(), int(packed.size()), MPI_DOUBLE, 0, 4, comm);
            return;
        }
        Vector field((M + 1) * (N + 1));
        for (int source = 0; source < size; ++source) {
            const Block b = block(source);
            packed.resize(b.nx * b.ny);
            if (source != 0) MPI_Recv(packed.data(), int(packed.size()), MPI_DOUBLE, source, 4, comm, MPI_STATUS_IGNORE);
            for (int i = 1; i <= b.nx; ++i)
                std::copy_n(packed.begin() + (i - 1) * b.ny, b.ny, field.begin() + (b.x + i) * (N + 1) + b.y + 1);
        }
        std::ofstream out(filename);
        out << "x,y,u,inside\n" << std::scientific << std::setprecision(17);
        for (int i = 0; i <= M; ++i) {
            for (int j = 0; j <= N; ++j) {
                const double x = -1.1 + i * hx, y = -0.6 + j * hy;
                const bool boundary = i == 0 || i == M || j == 0 || j == N;
                const double value = boundary ? std::sin(x + y) : field[i * (N + 1) + j];
                out << x << ',' << y << ',' << value << ',' << (x * x + 4.0 * y * y < 1.0) << '\n';
            }
        }
        out.close();
        if (!out) throw std::runtime_error("Cannot write solution file");
    }
};

struct Diagnostics {
    double energy, norm, scaled;
};

bool increased(double next, double last) {
    const double scale = std::max(1.0, std::max(std::abs(next), std::abs(last)));
    return next - last > 64 * std::numeric_limits<double>::epsilon() * scale;
}

Result solve(int M, int N, double delta, int fixed, const char* filename, Clock::time_point begin) {
    if ((M + 1LL) * (N + 1LL) > std::numeric_limits<int>::max()) throw std::runtime_error("Grid is too large");
    const double setup_start = MPI_Wtime();
    Result result = {};
    double* seconds = result.seconds;
    Grid g(M, N, seconds);
    const int nx = g.local.nx, ny = g.local.ny, s = g.stride, length = (nx + 2) * s;
    const double hx = 2.2 / M, hy = 1.2 / N, area = hx * hy;
    const double ax = 1.0 / (hx * hx), ay = 1.0 / (hy * hy);
    const double h = std::max(hx, hy), eps = h * h, penalty = 1.0 / (eps * eps);
    Vector u(length), trial(length), rhs(length), diag(length), inv(length);
    Vector r(length), z(length), p(length), ap(length);
    Vector rows(nx + 1);
    double rhs_squared = 0.0;
    double start = MPI_Wtime();
    #pragma omp parallel for reduction(+:rhs_squared) schedule(static)
    for (int i = 1; i <= nx; ++i) {
        Sum surface;
        for (int j = 1; j <= ny; ++j) {
            const int k = i * s + j, gi = g.local.x + i, gj = g.local.y + j;
            const double x = -1.1 + gi * hx, y = -0.6 + gj * hy;
            const double f = ellipse_fraction(x, y, hx, hy), q = (1.0 - f) * penalty;
            diag[k] = 2.0 * ax + 2.0 * ay + q;
            inv[k] = 1.0 / diag[k];
            rhs[k] = f + q * std::sin(x + y);
            if (gi == 1) rhs[k] += ax * std::sin(-1.1 + y);
            if (gi == M - 1) rhs[k] += ax * std::sin(1.1 + y);
            if (gj == 1) rhs[k] += ay * std::sin(x - 0.6);
            if (gj == N - 1) rhs[k] += ay * std::sin(x + 0.6);
            rhs_squared += rhs[k] * rhs[k];
            surface.add(f * area);
        }
        rows[i] = surface.value;
    }
    double initial[2] = {rhs_squared, sum_rows(rows)};
    seconds[Coeff] = MPI_Wtime() - start;
    g.sum(initial, 2);
    const long double expected_area = 4 * ellipse_primitive(1.1 - hx / 2, 0.6 - hy / 2);
    if (!std::isfinite(initial[0]) || !std::isfinite(initial[1]) || std::abs(initial[1] - expected_area) > 1e-10)
        throw std::runtime_error("Coefficient or cell-area check failed");
    const double rhs_norm = std::sqrt(area * initial[0]);
    const auto apply = [&](const Vector& v, int k) -> double {
        return diag[k] * v[k] - ax * (v[k - s] + v[k + s]) - ay * (v[k - 1] + v[k + 1]);
    };
    const auto inspect = [&](Vector& v) -> Diagnostics {
        g.exchange(v);
        const double check_start = MPI_Wtime();
        double rr = 0.0, zz = 0.0;
        #pragma omp parallel for reduction(+:rr,zz) schedule(static)
        for (int i = 1; i <= nx; ++i) {
            Sum energy;
            for (int j = 1; j <= ny; ++j) {
                const int k = i * s + j;
                const double residual = rhs[k] - apply(v, k), scaled = inv[k] * residual;
                energy.add(-0.5 * v[k] * (rhs[k] + residual));
                rr += residual * residual;
                zz += scaled * scaled;
            }
            rows[i] = energy.value;
        }
        double sums[3] = {sum_rows(rows), rr, zz};
        seconds[Check] += MPI_Wtime() - check_start;
        g.sum(sums, 3);
        return Diagnostics{area * sums[0], std::sqrt(area * sums[1]), std::sqrt(area * sums[2])};
    };
    MPI_Barrier(g.comm);
    seconds[Setup] = MPI_Wtime() - setup_start;
    seconds[Init] = elapsed(begin);
    seconds[Reduce] = 0.0;
    const double solve_start = MPI_Wtime();
    double rho = 0.0;
    start = MPI_Wtime();
    #pragma omp parallel for reduction(+:rho) schedule(static)
    for (int i = 1; i <= nx; ++i) {
        for (int j = 1; j <= ny; ++j) {
            const int k = i * s + j;
            r[k] = rhs[k];
            p[k] = inv[k] * r[k];
            rho += r[k] * p[k];
        }
    }
    seconds[InitLoop] = MPI_Wtime() - start;
    g.sum(&rho, 1);
    rho *= area;
    double energy = 0.0, step = 0.0;
    bool zero = (rho == 0.0), converged = zero, checked = false;
    int iterations = 0, restarts = 0, increases = 0, rejects = 0, checks = 0;
    Diagnostics diag_u{};
    std::vector<int> samples;
    int completed = 0;
    const int limit = (M - 1) * (N - 1);
    if (fixed > limit) throw std::runtime_error("PCG_STEPS exceeds the number of unknowns");
    while (!converged && iterations < (fixed ? fixed : limit)) {
        if (!(rho > 0.0) || !std::isfinite(rho)) break;
#if defined(__linux__) && !defined(_OPENMP)
        if (iterations % 64 == 0) samples.push_back(sched_getcpu());
#endif
        g.exchange(p);
        double pap = 0.0;
        start = MPI_Wtime();
        #pragma omp parallel for reduction(+:pap) schedule(static)
        for (int i = 1; i <= nx; ++i) {
            for (int j = 1; j <= ny; ++j) {
                const int k = i * s + j;
                ap[k] = apply(p, k);
                pap += p[k] * ap[k];
            }
        }
        seconds[Apply] += MPI_Wtime() - start;
        g.sum(&pap, 1);
        if (!(pap > 0.0) || !std::isfinite(pap)) break;
        const double alpha = rho / (pap * area);
        double rz = 0.0, step_squared = 0.0;
        start = MPI_Wtime();
        #pragma omp parallel for reduction(+:rz,step_squared) schedule(static)
        for (int i = 1; i <= nx; ++i) {
            Sum local_energy;
            for (int j = 1; j <= ny; ++j) {
                const int k = i * s + j;
                trial[k] = u[k] + alpha * p[k];
                const double dw = trial[k] - u[k];
                r[k] -= alpha * ap[k];
                z[k] = inv[k] * r[k];
                rz += r[k] * z[k];
                step_squared += dw * dw;
                local_energy.add(-0.5 * trial[k] * (rhs[k] + r[k]));
            }
            rows[i] = local_energy.value;
        }
        double sums[3] = {rz, step_squared, sum_rows(rows)};
        seconds[Update] += MPI_Wtime() - start;
        g.sum(sums, 3);
        const double next_rho = area * sums[0];
        step = std::sqrt(area * sums[1]);
        double candidate = area * sums[2];
        ++iterations;
        if (!std::isfinite(step) || !std::isfinite(candidate) || !std::isfinite(next_rho) || next_rho < 0.0) break;
        const bool may_finish = !fixed && (step < delta || next_rho == 0.0);
        checked = may_finish || increased(candidate, energy) || iterations % 64 == 0;
        bool reject = false;
        if (checked) {
            const Diagnostics last = inspect(u);
            diag_u = inspect(trial);
            ++checks;
            if (!std::isfinite(last.energy) || !std::isfinite(diag_u.energy) || !std::isfinite(diag_u.scaled)) {
                checked = false;
                break;
            }
            candidate = diag_u.energy;
            reject = increased(candidate, last.energy);
            if (reject) {
                ++increases;
                ++rejects;
                diag_u = last;
                energy = last.energy;
            }
        }
        if (!reject) {
            u.swap(trial);
            energy = candidate;
            rejects = 0;
            if (may_finish && diag_u.scaled < delta) {
                zero = next_rho == 0.0 && step >= delta;
                converged = true;
                break;
            }
        }
        if (may_finish || reject) {
            ++restarts;
            if (rejects == 3) break;
            rho = 0.0;
            g.exchange(u);
            start = MPI_Wtime();
            #pragma omp parallel for reduction(+:rho) schedule(static)
            for (int i = 1; i <= nx; ++i) {
                for (int j = 1; j <= ny; ++j) {
                    const int k = i * s + j;
                    r[k] = rhs[k] - apply(u, k);
                    p[k] = inv[k] * r[k];
                    rho += r[k] * p[k];
                }
            }
            seconds[Restart] += MPI_Wtime() - start;
            g.sum(&rho, 1);
            rho *= area;
        } else {
            const double beta = next_rho / rho;
            rho = next_rho;
            start = MPI_Wtime();
            #pragma omp parallel for schedule(static)
            for (int i = 1; i <= nx; ++i)
                for (int j = 1; j <= ny; ++j) {
                    const int k = i * s + j;
                    p[k] = z[k] + beta * p[k];
                }
            seconds[Direction] += MPI_Wtime() - start;
            completed = iterations;
        }
    }
    if (!checked) { diag_u = inspect(u); ++checks; }
    seconds[Solve] = MPI_Wtime() - solve_start;
    seconds[Local] = seconds[InitLoop] + seconds[Apply] + seconds[Update] + seconds[Direction]
                   + seconds[Check] + seconds[Restart];
    std::fprintf(stderr, "RANK_TIME rank=%d local_seconds=%.9f halo_seconds=%.9f reduce_seconds=%.9f solve_seconds=%.9f\n",
                 g.rank, seconds[Local], seconds[Halo], seconds[Reduce], seconds[Solve]);
    for (std::size_t i = 0; i < samples.size(); ++i)
        std::fprintf(stderr, "SAMPLE rank=%d before_step=%zu cpu=%d\n", g.rank, i * 64 + 1, samples[i]);
    if ((!converged && !fixed) || (fixed && (completed != fixed || increases)) ||
        !std::isfinite(diag_u.norm) || !std::isfinite(diag_u.energy) || !std::isfinite(diag_u.scaled))
        throw std::runtime_error("PCG stopped before a valid result");

    start = MPI_Wtime();
    double norm = 0.0, mean = 0.0, max_u = 0.0;
    #pragma omp parallel for reduction(+:norm,mean) reduction(max:max_u) schedule(static)
    for (int i = 1; i <= nx; ++i) {
        for (int j = 1; j <= ny; ++j) {
            const double value = u[i * s + j];
            norm += value * value;
            mean += value;
            max_u = std::max(max_u, std::abs(value));
        }
    }
    seconds[Stats] = MPI_Wtime() - start;
    double sums[2] = {norm, mean};
    MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, g.comm);
    MPI_Allreduce(MPI_IN_PLACE, &max_u, 1, MPI_DOUBLE, MPI_MAX, g.comm);
    result.u_norm = std::sqrt(area * sums[0]);
    result.u_mean = area * sums[1];
    result.u_max = max_u;
    result.energy = diag_u.energy;
    result.residual = diag_u.norm;
    result.scaled = diag_u.scaled;
    result.relative = rhs_norm ? diag_u.norm / rhs_norm : diag_u.norm;
    result.ellipse_area = initial[1];
    result.step = step;
    result.px = g.dims[0];
    result.py = g.dims[1];
    result.iterations = iterations;
    result.restarts = restarts;
    result.increases = increases;
    result.checks = checks;
    result.zero = zero;
    result.converged = converged;
    if (filename) g.write_field(filename, u, hx, hy);
    return result;
}

int main(int argc, char** argv) {
    const auto begin = Clock::now();
    int provided, rank, size;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    try {
        if (provided < MPI_THREAD_FUNNELED) throw std::runtime_error("MPI_THREAD_FUNNELED unavailable");
        if (argc != 4 && argc != 5) throw std::runtime_error("Usage: solver M N delta [solution.csv]");
        const int M = read_size(argv[1]), N = read_size(argv[2]);
        const double delta = read_delta(argv[3]);
        const char* steps = std::getenv("PCG_STEPS");
        const int fixed = steps ? read_size(steps, 0) : 0;
        const int threads = placement(rank, true);
        const Result r = solve(M, N, delta, fixed, argc == 5 ? argv[4] : nullptr, begin);
        placement(rank, false);
        double times[Timers];
        MPI_Reduce(r.seconds, times, Timers, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Finalize();
        const double total = elapsed(begin);
        if (rank != 0) return 0;
#ifdef _OPENMP
        const char* mode = "hybrid";
#else
        const char* mode = "mpi";
#endif
        std::cout << "mode,M,N,processes,threads,delta,iterations,step_norm,residual_norm,relative_residual,"
                     "converged,zero_recursive_residual,energy,functional_increases,restarts,residual_checks,"
                     "scaled_residual_norm,ellipse_area,px,py,fixed_steps,u_norm,u_max,u_mean,"
                     "setup_seconds,coeff_seconds,init_loop_seconds,ap_seconds,update_seconds,direction_seconds,"
                     "check_seconds,restart_seconds,local_seconds,halo_seconds,reduce_seconds,solve_seconds,"
                     "init_seconds,stats_seconds,final_seconds,total_seconds\n"
                  << std::scientific << std::setprecision(17)
                  << mode << ',' << M << ',' << N << ',' << size << ',' << threads << ',' << delta << ','
                  << r.iterations << ',' << r.step << ',' << r.residual << ',' << r.relative << ','
                  << r.converged << ',' << r.zero << ',' << r.energy << ',' << r.increases << ','
                  << r.restarts << ',' << r.checks << ',' << r.scaled << ',' << r.ellipse_area << ','
                  << r.px << ',' << r.py << ',' << fixed << ',' << r.u_norm << ',' << r.u_max << ',' << r.u_mean;
        for (double t : times) std::cout << ',' << t;
        std::cout << ',' << total - r.seconds[Init] - r.seconds[Solve] << ',' << total << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Rank " << rank << ": " << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return 0;
}
