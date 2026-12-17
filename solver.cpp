#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

double wall_time() {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}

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

long double apply_at(const std::vector<double>& u, const std::vector<double>& diagonal,
                     std::size_t k, std::size_t stride, double ax, double ay) {
    return static_cast<long double>(diagonal[k]) * u[k]
        - static_cast<long double>(ax) * (static_cast<long double>(u[k - stride]) + u[k + stride])
        - static_cast<long double>(ay) * (static_cast<long double>(u[k - 1]) + u[k + 1]);
}

void compensated_add(long double value, long double& sum, long double& correction) {
    const long double adjusted = value - correction;
    const long double next = sum + adjusted;
    correction = (next - sum) - adjusted;
    sum = next;
}

int main(int argc, char** argv) {
    try {
        if (argc != 4 && argc != 5) {
            std::cerr << "Usage: " << argv[0] << " M N delta [solution.csv]\n";
            return 1;
        }

        const int M = read_size(argv[1]);
        const int N = read_size(argv[2]);
        const double delta = read_delta(argv[3]);
        const double x_left = -1.1;
        const double x_right = 1.1;
        const double y_bottom = -0.6;
        const double y_top = 0.6;
        const double hx = (x_right - x_left) / M;
        const double hy = (y_top - y_bottom) / N;
        const double cell_area = hx * hy;
        const double h = std::max(hx, hy);
        const double epsilon = h * h;
        const double inverse_epsilon_squared = 1.0 / (epsilon * epsilon);
        const double ax = 1.0 / (hx * hx);
        const double ay = 1.0 / (hy * hy);
        const std::size_t stride = static_cast<std::size_t>(N) + 1;
        const std::size_t rows = static_cast<std::size_t>(M) + 1;
        if (rows > std::numeric_limits<std::size_t>::max() / stride) {
            throw std::runtime_error("Grid size overflow");
        }
        const std::size_t size = rows * stride;
        const std::size_t max_iterations = static_cast<std::size_t>(M - 1) * (N - 1);

        const double setup_start = wall_time();
        std::vector<double> u(size, 0.0);
        std::vector<double> rhs(size, 0.0);
        std::vector<double> diagonal(size, 0.0);
        std::vector<double> r(size, 0.0);
        std::vector<double> z(size, 0.0);
        std::vector<double> p(size, 0.0);
        std::vector<double> ap(size, 0.0);
        std::vector<double> previous_u(size, 0.0);
        std::vector<long double> row_energy(rows, 0.0L);
        std::vector<long double> row_scale(rows, 0.0L);
        std::vector<long double> row_residual(rows, 0.0L);
        long double ellipse_area = 0.0L;
        int invalid_coefficients = 0;

        #pragma omp parallel for reduction(+:ellipse_area,invalid_coefficients) schedule(static)
        for (int i = 1; i < M; ++i) {
            for (int j = 1; j < N; ++j) {
                const std::size_t k = static_cast<std::size_t>(i) * stride + j;
                const double x = x_left + i * hx;
                const double y = y_bottom + j * hy;
                const double fraction = ellipse_fraction(x, y, hx, hy);
                ellipse_area += static_cast<long double>(fraction) * cell_area;
                const double q = (1.0 - fraction) * inverse_epsilon_squared;
                diagonal[k] = 2.0 * ax + 2.0 * ay + q;
                rhs[k] = fraction + q * std::sin(x + y);
                if (i == 1) {
                    rhs[k] += ax * std::sin(x_left + y);
                }
                if (i == M - 1) {
                    rhs[k] += ax * std::sin(x_right + y);
                }
                if (j == 1) {
                    rhs[k] += ay * std::sin(x + y_bottom);
                }
                if (j == N - 1) {
                    rhs[k] += ay * std::sin(x + y_top);
                }
                if (!std::isfinite(diagonal[k]) || !std::isfinite(rhs[k]) ||
                    !(diagonal[k] > 0.0)) {
                    ++invalid_coefficients;
                }
            }
        }
        const long double expected_area =
            ellipse_primitive(x_right - hx / 2, y_top - hy / 2)
            - ellipse_primitive(x_left + hx / 2, y_top - hy / 2)
            - ellipse_primitive(x_right - hx / 2, y_bottom + hy / 2)
            + ellipse_primitive(x_left + hx / 2, y_bottom + hy / 2);
        if (invalid_coefficients || !std::isfinite(ellipse_area) ||
            std::fabs(ellipse_area - expected_area) > 1e-10L) {
            throw std::runtime_error("Coefficient or cell-area check failed");
        }
        const double setup_seconds = wall_time() - setup_start;

        int threads = 1;
        std::size_t iterations = 0;
        bool stop = false;
        bool converged = false;
        bool breakdown = false;
        bool zero_recursive_residual = false;
        double rho = 0.0;
        double next_rho = 0.0;
        double pap = 0.0;
        double step_squared = 0.0;
        double step_norm = std::numeric_limits<double>::infinity();
        double alpha = 0.0;
        double beta = 0.0;
        long double energy = 0.0L;
        long double energy_scale = 0.0L;
        long double candidate_energy = 0.0L;
        long double candidate_scale = 0.0L;
        long double checked_residual_squared = 0.0L;
        double scaled_residual_norm = std::numeric_limits<double>::infinity();
        std::size_t functional_increases = 0;
        std::size_t restarts = 0;
        std::size_t residual_checks = 0;
        int consecutive_rejections = 0;
        bool reject_step = false;
        bool restart = false;
        const double solve_start = wall_time();

        #pragma omp parallel
        {
            #ifdef _OPENMP
            #pragma omp single
            {
                threads = omp_get_num_threads();
            }
            #endif

            #pragma omp for reduction(+:rho) schedule(static)
            for (int i = 1; i < M; ++i) {
                for (int j = 1; j < N; ++j) {
                    const std::size_t k = static_cast<std::size_t>(i) * stride + j;
                    r[k] = rhs[k];
                    z[k] = r[k] / diagonal[k];
                    p[k] = z[k];
                    rho += r[k] * z[k];
                }
            }

            #pragma omp single
            {
                rho *= cell_area;
                if (rho == 0.0) {
                    step_norm = 0.0;
                    scaled_residual_norm = 0.0;
                    ++residual_checks;
                    zero_recursive_residual = true;
                    converged = true;
                    stop = true;
                } else if (!std::isfinite(rho) || rho < 0.0) {
                    breakdown = true;
                    stop = true;
                }
            }

            for (std::size_t iteration = 0; iteration < max_iterations; ++iteration) {
                if (stop) {
                    break;
                }

                #pragma omp single
                {
                    pap = 0.0;
                    next_rho = 0.0;
                    step_squared = 0.0;
                    candidate_energy = 0.0L;
                    candidate_scale = 0.0L;
                    checked_residual_squared = 0.0L;
                    reject_step = false;
                    restart = false;
                }

                #pragma omp for reduction(+:pap) schedule(static)
                for (int i = 1; i < M; ++i) {
                    for (int j = 1; j < N; ++j) {
                        const std::size_t k = static_cast<std::size_t>(i) * stride + j;
                        ap[k] = diagonal[k] * p[k]
                            - ax * (p[k - stride] + p[k + stride])
                            - ay * (p[k - 1] + p[k + 1]);
                        pap += p[k] * ap[k];
                    }
                }

                #pragma omp single
                {
                    pap *= cell_area;
                    if (!(pap > 0.0) || !std::isfinite(pap)) {
                        breakdown = true;
                        stop = true;
                    } else {
                        alpha = rho / pap;
                    }
                }
                if (stop) {
                    break;
                }

                #pragma omp for reduction(+:step_squared,next_rho) schedule(static)
                for (int i = 1; i < M; ++i) {
                    for (int j = 1; j < N; ++j) {
                        const std::size_t k = static_cast<std::size_t>(i) * stride + j;
                        const double step = alpha * p[k];
                        previous_u[k] = u[k];
                        u[k] += step;
                        r[k] -= alpha * ap[k];
                        z[k] = r[k] / diagonal[k];
                        step_squared += step * step;
                        next_rho += r[k] * z[k];
                    }
                }

                #pragma omp for schedule(static)
                for (int i = 1; i < M; ++i) {
                    long double sum = 0.0L;
                    long double correction = 0.0L;
                    long double scale = 0.0L;
                    long double residual_sum = 0.0L;
                    for (int j = 1; j < N; ++j) {
                        const std::size_t k = static_cast<std::size_t>(i) * stride + j;
                        const long double au = apply_at(u, diagonal, k, stride, ax, ay);
                        const long double value = u[k];
                        const long double residual = static_cast<long double>(rhs[k]) - au;
                        const long double scaled = residual / diagonal[k];
                        compensated_add(value * (0.5L * au - rhs[k]), sum, correction);
                        scale += std::fabs(value) * (
                            0.5L * diagonal[k] * std::fabs(value) + std::fabs(rhs[k])
                            + 0.5L * ax * (std::fabs(static_cast<long double>(u[k - stride]))
                                + std::fabs(static_cast<long double>(u[k + stride])))
                            + 0.5L * ay * (std::fabs(static_cast<long double>(u[k - 1]))
                                + std::fabs(static_cast<long double>(u[k + 1]))));
                        residual_sum += scaled * scaled;
                    }
                    row_energy[i] = sum;
                    row_scale[i] = scale;
                    row_residual[i] = residual_sum;
                }

                #pragma omp single
                {
                    ++iterations;
                    step_norm = std::sqrt(cell_area * step_squared);
                    next_rho *= cell_area;
                    long double correction = 0.0L;
                    for (int i = 1; i < M; ++i) {
                        compensated_add(row_energy[i], candidate_energy, correction);
                        candidate_scale += row_scale[i];
                        checked_residual_squared += row_residual[i];
                    }
                    candidate_energy *= cell_area;
                    candidate_scale *= cell_area;
                    scaled_residual_norm = std::sqrt(static_cast<double>(cell_area * checked_residual_squared));
                    const long double allowance = 64.0L * std::numeric_limits<double>::epsilon()
                        * std::max(1.0L, std::max(energy_scale, candidate_scale));
                    if (!std::isfinite(step_norm) || !std::isfinite(next_rho)
                        || next_rho < 0.0 || !std::isfinite(candidate_energy)
                        || !std::isfinite(candidate_scale) || !std::isfinite(scaled_residual_norm)) {
                        breakdown = true;
                        stop = true;
                    } else if (candidate_energy > energy + allowance) {
                        reject_step = true;
                        restart = true;
                        ++functional_increases;
                        ++consecutive_rejections;
                        if (consecutive_rejections >= 3) {
                            breakdown = true;
                        }
                    } else {
                        consecutive_rejections = 0;
                        energy = candidate_energy;
                        energy_scale = candidate_scale;
                        if (step_norm < delta || next_rho == 0.0) {
                            ++residual_checks;
                            if (scaled_residual_norm < delta) {
                                zero_recursive_residual = next_rho == 0.0 && step_norm >= delta;
                                converged = true;
                                stop = true;
                            } else {
                                restart = true;
                            }
                        }
                    }
                }
                if (stop) {
                    break;
                }

                if (restart) {
                    if (reject_step) {
                        #pragma omp for schedule(static)
                        for (int i = 1; i < M; ++i) {
                            for (int j = 1; j < N; ++j) {
                                const std::size_t k = static_cast<std::size_t>(i) * stride + j;
                                u[k] = previous_u[k];
                            }
                        }
                    }
                    #pragma omp single
                    {
                        next_rho = 0.0;
                        ++restarts;
                    }
                    #pragma omp for reduction(+:next_rho) schedule(static)
                    for (int i = 1; i < M; ++i) {
                        for (int j = 1; j < N; ++j) {
                            const std::size_t k = static_cast<std::size_t>(i) * stride + j;
                            r[k] = static_cast<double>(static_cast<long double>(rhs[k])
                                - apply_at(u, diagonal, k, stride, ax, ay));
                            z[k] = r[k] / diagonal[k];
                            p[k] = z[k];
                            next_rho += r[k] * z[k];
                        }
                    }
                    #pragma omp single
                    {
                        rho = next_rho * cell_area;
                        if (breakdown || !(rho > 0.0) || !std::isfinite(rho)) {
                            breakdown = true;
                            stop = true;
                        }
                    }
                    continue;
                }

                #pragma omp single
                {
                    beta = next_rho / rho;
                    rho = next_rho;
                }

                #pragma omp for schedule(static)
                for (int i = 1; i < M; ++i) {
                    for (int j = 1; j < N; ++j) {
                        const std::size_t k = static_cast<std::size_t>(i) * stride + j;
                        p[k] = z[k] + beta * p[k];
                    }
                }

            }
        }
        const double solve_seconds = wall_time() - solve_start;

        double residual_squared = 0.0;
        double rhs_squared = 0.0;
        checked_residual_squared = 0.0L;
        #pragma omp parallel for reduction(+:residual_squared,rhs_squared,checked_residual_squared) schedule(static)
        for (int i = 1; i < M; ++i) {
            for (int j = 1; j < N; ++j) {
                const std::size_t k = static_cast<std::size_t>(i) * stride + j;
                const long double au = apply_at(u, diagonal, k, stride, ax, ay);
                const double residual = static_cast<double>(static_cast<long double>(rhs[k]) - au);
                residual_squared += residual * residual;
                rhs_squared += rhs[k] * rhs[k];
                const long double scaled = static_cast<long double>(residual) / diagonal[k];
                checked_residual_squared += scaled * scaled;
            }
        }
        const double residual_norm = std::sqrt(cell_area * residual_squared);
        const double rhs_norm = std::sqrt(cell_area * rhs_squared);
        const double relative_residual = rhs_norm > 0.0 ? residual_norm / rhs_norm
            : residual_norm;
        scaled_residual_norm = std::sqrt(static_cast<double>(cell_area * checked_residual_squared));
        if (!std::isfinite(residual_norm) || !std::isfinite(relative_residual)
            || !(scaled_residual_norm < delta)) {
            converged = false;
            breakdown = true;
        }

        #ifdef _OPENMP
        const char* mode = "openmp";
        #else
        const char* mode = "serial";
        #endif
        std::cout << "mode,M,N,threads,delta,iterations,solve_seconds,setup_seconds,"
            "step_norm,residual_norm,relative_residual,converged,zero_recursive_residual,"
            "energy,functional_increases,restarts,residual_checks,scaled_residual_norm,ellipse_area\n";
        std::cout << std::scientific << std::setprecision(17)
            << mode << ',' << M << ',' << N << ',' << threads << ',' << delta << ','
            << iterations << ',' << solve_seconds << ',' << setup_seconds << ','
            << step_norm << ',' << residual_norm << ',' << relative_residual << ','
            << (converged ? 1 : 0) << ',' << (zero_recursive_residual ? 1 : 0) << ','
            << energy << ',' << functional_increases << ',' << restarts << ','
            << residual_checks << ',' << scaled_residual_norm << ',' << ellipse_area << '\n';

        if (argc == 5) {
            std::ofstream output(argv[4]);
            if (!output) {
                throw std::runtime_error("Cannot open solution output file");
            }
            output << "x,y,u,inside\n" << std::scientific << std::setprecision(17);
            for (int i = 0; i <= M; ++i) {
                for (int j = 0; j <= N; ++j) {
                    const double x = x_left + i * hx;
                    const double y = y_bottom + j * hy;
                    const std::size_t k = static_cast<std::size_t>(i) * stride + j;
                    const bool boundary = i == 0 || i == M || j == 0 || j == N;
                    const double value = boundary ? std::sin(x + y) : u[k];
                    const bool inside = x * x + 4.0 * y * y < 1.0;
                    output << x << ',' << y << ',' << value << ',' << (inside ? 1 : 0)
                        << '\n';
                }
            }
            output.close();
            if (!output) {
                throw std::runtime_error("Cannot write solution output file");
            }
        }

        if (!converged) {
            std::cerr << (breakdown ? "PCG numerical breakdown\n"
                : "PCG reached the iteration limit\n");
            return 2;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
