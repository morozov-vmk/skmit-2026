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

struct Block {
    int x, y, nx, ny;
};

struct Grid {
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

    Grid(int m, int n) : M(m), N(n) {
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
        const int nx = local.nx, ny = local.ny, s = stride;
        MPI_Sendrecv(&v[s + 1], ny, MPI_DOUBLE, left, 0, &v[(nx + 1) * s + 1], ny, MPI_DOUBLE, right, 0, comm, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&v[nx * s + 1], ny, MPI_DOUBLE, right, 1, &v[1], ny, MPI_DOUBLE, left, 1, comm, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&v[s + 1], 1, column, down, 2, &v[s + ny + 1], 1, column, up, 2, comm, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&v[s + ny], 1, column, up, 3, &v[s], 1, column, down, 3, comm, MPI_STATUS_IGNORE);
    }

    void sum(double* values, int count) const {
        MPI_Allreduce(MPI_IN_PLACE, values, count, MPI_DOUBLE, MPI_SUM, comm);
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

int solve(int M, int N, double delta, const char* filename) {
    if ((M + 1LL) * (N + 1LL) > std::numeric_limits<int>::max()) throw std::runtime_error("Grid is too large");
    const double setup_start = MPI_Wtime();
    Grid g(M, N);
    const int nx = g.local.nx, ny = g.local.ny, s = g.stride, length = (nx + 2) * s;
    const double hx = 2.2 / M, hy = 1.2 / N, area = hx * hy;
    const double ax = 1.0 / (hx * hx), ay = 1.0 / (hy * hy);
    const double h = std::max(hx, hy), eps = h * h, penalty = 1.0 / (eps * eps);
    Vector u(length), trial(length), rhs(length), diag(length), inv(length);
    Vector r(length), z(length), p(length), ap(length);
    Sum surface;
    double initial[2] = {};
    for (int i = 1; i <= nx; ++i) {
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
            initial[0] += rhs[k] * rhs[k];
            surface.add(f * area);
        }
    }
    initial[1] = surface.value;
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
        Sum energy;
        double sums[3] = {};
        for (int i = 1; i <= nx; ++i) {
            for (int j = 1; j <= ny; ++j) {
                const int k = i * s + j;
                const double residual = rhs[k] - apply(v, k), scaled = inv[k] * residual;
                energy.add(-0.5 * v[k] * (rhs[k] + residual));
                sums[1] += residual * residual;
                sums[2] += scaled * scaled;
            }
        }
        sums[0] = energy.value;
        g.sum(sums, 3);
        return Diagnostics{area * sums[0], std::sqrt(area * sums[1]), std::sqrt(area * sums[2])};
    };
    MPI_Barrier(g.comm);
    double times[2] = {MPI_Wtime() - setup_start, 0.0};
    const double solve_start = MPI_Wtime();
    double rho = 0.0;
    for (int i = 1; i <= nx; ++i) {
        for (int j = 1; j <= ny; ++j) {
            const int k = i * s + j;
            r[k] = rhs[k];
            p[k] = inv[k] * r[k];
            rho += r[k] * p[k];
        }
    }
    g.sum(&rho, 1);
    rho *= area;
    double energy = 0.0, step = 0.0;
    bool zero = (rho == 0.0), converged = zero, checked = false;
    int iterations = 0, restarts = 0, increases = 0, rejects = 0, checks = 0;
    Diagnostics diag_u{};
    while (!converged && iterations < (M - 1) * (N - 1)) {
        if (!(rho > 0.0) || !std::isfinite(rho)) break;
        g.exchange(p);
        double pap = 0.0;
        for (int i = 1; i <= nx; ++i) {
            for (int j = 1; j <= ny; ++j) {
                const int k = i * s + j;
                ap[k] = apply(p, k);
                pap += p[k] * ap[k];
            }
        }
        g.sum(&pap, 1);
        if (!(pap > 0.0) || !std::isfinite(pap)) break;
        const double alpha = rho / (pap * area);
        double sums[3] = {};
        Sum local_energy;
        for (int i = 1; i <= nx; ++i) {
            for (int j = 1; j <= ny; ++j) {
                const int k = i * s + j;
                trial[k] = u[k] + alpha * p[k];
                const double dw = trial[k] - u[k];
                r[k] -= alpha * ap[k];
                z[k] = inv[k] * r[k];
                sums[0] += r[k] * z[k];
                sums[1] += dw * dw;
                local_energy.add(-0.5 * trial[k] * (rhs[k] + r[k]));
            }
        }
        sums[2] = local_energy.value;
        g.sum(sums, 3);
        const double next_rho = area * sums[0];
        step = std::sqrt(area * sums[1]);
        double candidate = area * sums[2];
        ++iterations;
        if (!std::isfinite(step) || !std::isfinite(candidate) || !std::isfinite(next_rho) || next_rho < 0.0) break;
        const bool may_finish = step < delta || next_rho == 0.0;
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
            for (int i = 1; i <= nx; ++i) {
                for (int j = 1; j <= ny; ++j) {
                    const int k = i * s + j;
                    r[k] = rhs[k] - apply(u, k);
                    p[k] = inv[k] * r[k];
                    rho += r[k] * p[k];
                }
            }
            g.sum(&rho, 1);
            rho *= area;
        } else {
            const double beta = next_rho / rho;
            rho = next_rho;
            for (int i = 1; i <= nx; ++i)
                for (int j = 1; j <= ny; ++j) {
                    const int k = i * s + j;
                    p[k] = z[k] + beta * p[k];
                }
        }
    }
    if (!checked) { diag_u = inspect(u); ++checks; }
    times[1] = MPI_Wtime() - solve_start;
    double max_times[2];
    MPI_Reduce(times, max_times, 2, MPI_DOUBLE, MPI_MAX, 0, g.comm);
    converged = converged && std::isfinite(diag_u.norm) && diag_u.scaled < delta;
    if (g.rank == 0) {
        std::cout << "mode,M,N,processes,delta,iterations,solve_seconds,setup_seconds,step_norm,residual_norm,relative_residual,converged,zero_recursive_residual,energy,functional_increases,restarts,residual_checks,scaled_residual_norm,ellipse_area,px,py\n"
                  << std::scientific << std::setprecision(17) << "mpi," << M << ',' << N << ',' << g.size << ',' << delta << ',' << iterations << ',' << max_times[1] << ',' << max_times[0] << ',' << step << ',' << diag_u.norm << ',' << (rhs_norm ? diag_u.norm / rhs_norm : diag_u.norm) << ',' << converged << ',' << zero << ',' << diag_u.energy << ',' << increases << ',' << restarts << ',' << checks << ',' << diag_u.scaled << ',' << initial[1] << ',' << g.dims[0] << ',' << g.dims[1] << '\n';
        if (!converged) std::cerr << "PCG did not converge\n";
    }
    if (filename && converged) g.write_field(filename, u, hx, hy);
    return converged ? 0 : 2;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int status = 1, rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    try {
        if (argc != 4 && argc != 5) throw std::runtime_error("Usage: mpi_solver M N delta [solution.csv]");
        status = solve(read_size(argv[1]), read_size(argv[2]), read_delta(argv[3]), argc == 5 ? argv[4] : nullptr);
    } catch (const std::exception& error) {
        if (rank == 0) std::cerr << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
    return status;
}
