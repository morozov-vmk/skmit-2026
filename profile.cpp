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

#ifdef ENERGY_LONG_DOUBLE
using Energy = long double;
#else
using Energy = double;
#endif

struct Sum {
    Energy value = 0;
    Energy correction = 0;

    void add(Energy term) {
        const Energy adjusted = term - correction;
        const Energy next = value + adjusted;
        correction = (next - value) - adjusted;
        value = next;
    }
};

Energy total(const std::vector<Energy>& rows, double area) {
    Sum sum;
    for (Energy value : rows) sum.add(value);
    return area * sum.value;
}

struct Diagnostics {
    Energy energy;
    double residual_norm, scaled_norm;
};

std::size_t requested_steps(std::size_t limit) {
    const char* text = std::getenv("PCG_STEPS");
    if (!text) return 0;
    char* end = nullptr;
    errno = 0;
    long steps = std::strtol(text, &end, 10);
    if (errno || end == text || *end != '\0' || steps < 0 || static_cast<std::size_t>(steps) > limit)
        throw std::runtime_error("Invalid PCG_STEPS");
    return static_cast<std::size_t>(steps);
}

int main(int argc, char** argv) {
    const double start = wall_time();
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
        const std::size_t unknowns = static_cast<std::size_t>(M - 1) * (N - 1);
        const std::size_t fixed_steps = requested_steps(unknowns);
        const std::size_t max_iterations = fixed_steps ? fixed_steps : unknowns;

        const double setup_start = wall_time();
        std::vector<double> u(size), trial(size), rhs(size), diagonal(size), inv_diag(size);
        std::vector<double> r(size), z(size), p(size), ap(size);
        std::vector<Energy> row_energy(rows);
        double rhs_squared = 0.0;
        long double ellipse_area = 0.0L;
        int invalid_coefficients = 0;

        const double coeff_start = wall_time();
        #pragma omp parallel for reduction(+:ellipse_area,invalid_coefficients,rhs_squared) schedule(static)
        for (int i = 1; i < M; ++i) {
            long double row_area = 0.0L;
            for (int j = 1; j < N; ++j) {
                const std::size_t k = static_cast<std::size_t>(i) * stride + j;
                const double x = x_left + i * hx;
                const double y = y_bottom + j * hy;
                const double fraction = ellipse_fraction(x, y, hx, hy);
                row_area += static_cast<long double>(fraction) * cell_area;
                const double q = (1.0 - fraction) * inverse_epsilon_squared;
                diagonal[k] = 2.0 * ax + 2.0 * ay + q;
                inv_diag[k] = 1.0 / diagonal[k];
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
                rhs_squared += rhs[k] * rhs[k];
                if (!std::isfinite(diagonal[k]) || !std::isfinite(rhs[k]) ||
                    !(diagonal[k] > 0.0)) {
                    ++invalid_coefficients;
                }
            }
            ellipse_area += row_area;
        }
        const double coeff_seconds = wall_time() - coeff_start;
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

        double ap_seconds = 0.0, update_seconds = 0.0, direction_seconds = 0.0;
        double check_seconds = 0.0, restart_seconds = 0.0;
        auto apply = [&](const std::vector<double>& v, std::size_t k) {
            return diagonal[k] * v[k] - ax * (v[k - stride] + v[k + stride])
                                      - ay * (v[k - 1] + v[k + 1]);
        };
        auto inspect = [&](const std::vector<double>& v) -> Diagnostics {
            const double check_start = wall_time();
            double rr = 0.0, zz = 0.0;
            #pragma omp parallel for reduction(+:rr,zz) schedule(static)
            for (int i = 1; i < M; ++i) {
                Sum sum;
                for (int j = 1; j < N; ++j) {
                    const std::size_t k = static_cast<std::size_t>(i) * stride + j;
                    const double residual = rhs[k] - apply(v, k);
                    const double scaled = residual * inv_diag[k];
                    rr += residual * residual;
                    zz += scaled * scaled;
                    sum.add(Energy(-0.5) * v[k] * (Energy(rhs[k]) + residual));
                }
                row_energy[i] = sum.value;
            }
            const Diagnostics result{total(row_energy, cell_area), std::sqrt(cell_area * rr),
                                     std::sqrt(cell_area * zz)};
            check_seconds += wall_time() - check_start;
            return result;
        };
        auto increased = [](Energy next, Energy last) -> bool {
            const Energy scale = std::max(Energy(1), std::max(std::fabs(last), std::fabs(next)));
            return next - last > 64 * std::numeric_limits<double>::epsilon() * scale;
        };

        const double solve_start = wall_time();
        int threads = 1;
        double rho = 0.0;
        #pragma omp parallel for reduction(+:rho) schedule(static)
        for (int i = 1; i < M; ++i) {
            #ifdef _OPENMP
            if (i == 1) threads = omp_get_num_threads();
            #endif
            for (int j = 1; j < N; ++j) {
                const std::size_t k = static_cast<std::size_t>(i) * stride + j;
                r[k] = rhs[k];
                p[k] = r[k] * inv_diag[k];
                rho += r[k] * p[k];
            }
        }
        rho *= cell_area;
        const double init_loop_seconds = wall_time() - solve_start;
        bool zero_recursive_residual = (rho == 0.0);
        bool converged = zero_recursive_residual;
        bool breakdown = !std::isfinite(rho) || rho < 0.0;
        double step_norm = converged ? 0.0 : std::numeric_limits<double>::infinity();
        Energy energy = 0;
        std::size_t iterations = 0, functional_increases = 0, restarts = 0, residual_checks = 0;
        int consecutive_rejections = 0;
        Diagnostics diagnostics{};
        bool have_diagnostics = false;

        while (!converged && !breakdown && iterations < max_iterations) {
            const double ap_start = wall_time();
            double pap = 0.0;
            #pragma omp parallel for reduction(+:pap) schedule(static)
            for (int i = 1; i < M; ++i) {
                for (int j = 1; j < N; ++j) {
                    const std::size_t k = static_cast<std::size_t>(i) * stride + j;
                    ap[k] = apply(p, k);
                    pap += p[k] * ap[k];
                }
            }
            pap *= cell_area;
            ap_seconds += wall_time() - ap_start;
            if (!(pap > 0.0) || !std::isfinite(pap)) {
                breakdown = true;
                break;
            }
            const double alpha = rho / pap;
            const double update_start = wall_time();
            double next_rho = 0.0, step_squared = 0.0;
            #pragma omp parallel for reduction(+:next_rho,step_squared) schedule(static)
            for (int i = 1; i < M; ++i) {
                Sum sum;
                for (int j = 1; j < N; ++j) {
                    const std::size_t k = static_cast<std::size_t>(i) * stride + j;
                    trial[k] = u[k] + alpha * p[k];
                    const double step = trial[k] - u[k];
                    step_squared += step * step;
                    r[k] -= alpha * ap[k];
                    z[k] = r[k] * inv_diag[k];
                    next_rho += r[k] * z[k];
                    sum.add(Energy(-0.5) * trial[k] * (Energy(rhs[k]) + r[k]));
                }
                row_energy[i] = sum.value;
            }
            ++iterations;
            next_rho *= cell_area;
            step_norm = std::sqrt(cell_area * step_squared);
            Energy candidate = total(row_energy, cell_area);
            update_seconds += wall_time() - update_start;
            if (!std::isfinite(candidate) || !std::isfinite(step_norm)
                || !std::isfinite(next_rho) || next_rho < 0.0) {
                breakdown = true;
                break;
            }

            const bool may_finish = (!fixed_steps && step_norm < delta) || next_rho == 0.0;
            const bool audit = may_finish || increased(candidate, energy) || iterations % 64 == 0;
            bool reject = false;
            if (audit) {
                const Diagnostics last = inspect(u);
                diagnostics = inspect(trial);
                ++residual_checks;
                candidate = diagnostics.energy;
                if (!std::isfinite(last.energy) || !std::isfinite(candidate)
                    || !std::isfinite(diagnostics.scaled_norm)) {
                    breakdown = true;
                    have_diagnostics = false;
                    break;
                }
                reject = increased(candidate, last.energy);
                if (reject) {
                    diagnostics = last;
                    energy = last.energy;
                    ++functional_increases;
                    ++consecutive_rejections;
                }
            }
            have_diagnostics = audit;
            if (!reject) {
                u.swap(trial);
                energy = candidate;
                consecutive_rejections = 0;
                if (may_finish && diagnostics.scaled_norm < delta) {
                    zero_recursive_residual = next_rho == 0.0 && step_norm >= delta;
                    converged = true;
                    break;
                }
            }
            if (reject || may_finish) {
                const double restart_start = wall_time();
                ++restarts;
                rho = 0.0;
                #pragma omp parallel for reduction(+:rho) schedule(static)
                for (int i = 1; i < M; ++i) {
                    for (int j = 1; j < N; ++j) {
                        const std::size_t k = static_cast<std::size_t>(i) * stride + j;
                        r[k] = rhs[k] - apply(u, k);
                        p[k] = r[k] * inv_diag[k];
                        rho += r[k] * p[k];
                    }
                }
                rho *= cell_area;
                restart_seconds += wall_time() - restart_start;
                breakdown = consecutive_rejections >= 3 || !(rho > 0.0) || !std::isfinite(rho);
            } else {
                const double direction_start = wall_time();
                const double beta = next_rho / rho;
                rho = next_rho;
                #pragma omp parallel for schedule(static)
                for (int i = 1; i < M; ++i) {
                    for (int j = 1; j < N; ++j) {
                        const std::size_t k = static_cast<std::size_t>(i) * stride + j;
                        p[k] = z[k] + beta * p[k];
                    }
                }
                direction_seconds += wall_time() - direction_start;
            }
        }
        if (!have_diagnostics) {
            diagnostics = inspect(u);
            ++residual_checks;
        }
        const double solve_end = wall_time();
        const double solve_seconds = solve_end - solve_start;
        const double local_seconds = init_loop_seconds + ap_seconds + update_seconds
                                   + direction_seconds + check_seconds + restart_seconds;
        energy = diagnostics.energy;
        const double residual_norm = diagnostics.residual_norm;
        const double scaled_residual_norm = diagnostics.scaled_norm;
        const double rhs_norm = std::sqrt(cell_area * rhs_squared);
        const double relative_residual = rhs_norm > 0.0 ? residual_norm / rhs_norm : residual_norm;
        if (!std::isfinite(residual_norm) || !std::isfinite(relative_residual)
            || !std::isfinite(scaled_residual_norm) || !std::isfinite(energy)) {
            breakdown = true;
        }
        converged = !fixed_steps && !breakdown && scaled_residual_norm < delta
                    && (step_norm < delta || zero_recursive_residual);
        const bool completed = !breakdown && (fixed_steps
            ? iterations == fixed_steps && functional_increases == 0 : converged);

        double norm_sq = 0.0, u_max = 0.0, sum_u = 0.0;
        const double stats_start = wall_time();
        #pragma omp parallel for reduction(+:norm_sq,sum_u) reduction(max:u_max) schedule(static)
        for (int i = 1; i < M; ++i) {
            for (int j = 1; j < N; ++j) {
                const double value = u[static_cast<std::size_t>(i) * stride + j];
                norm_sq += value * value;
                u_max = std::max(u_max, std::fabs(value));
                sum_u += value;
            }
        }
        const double u_norm = std::sqrt(cell_area * norm_sq);
        const double u_mean = cell_area * sum_u;
        const double stats_seconds = wall_time() - stats_start;
        if (!std::isfinite(u_norm) || !std::isfinite(u_mean))
            throw std::runtime_error("Non-finite solution");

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

        for (auto v : {&u, &trial, &rhs, &diagonal, &inv_diag, &r, &z, &p, &ap})
            std::vector<double>().swap(*v);
        std::vector<Energy>().swap(row_energy);
        const double end = wall_time();

        #ifdef _OPENMP
        const char* mode = "openmp";
        #else
        const char* mode = "serial";
        #endif
        std::cout << "mode,M,N,threads,delta,iterations,solve_seconds,setup_seconds,"
            "step_norm,residual_norm,relative_residual,converged,zero_recursive_residual,"
            "energy,functional_increases,restarts,residual_checks,scaled_residual_norm,ellipse_area,"
            "fixed_steps,u_norm,u_max,u_mean,init_seconds,coeff_seconds,init_loop_seconds,"
            "ap_seconds,update_seconds,direction_seconds,check_seconds,restart_seconds,"
            "local_seconds,stats_seconds,final_seconds,total_seconds\n";
        std::cout << std::scientific << std::setprecision(17)
            << mode << ',' << M << ',' << N << ',' << threads << ',' << delta << ','
            << iterations << ',' << solve_seconds << ',' << setup_seconds << ','
            << step_norm << ',' << residual_norm << ',' << relative_residual << ','
            << (converged ? 1 : 0) << ',' << (zero_recursive_residual ? 1 : 0) << ','
            << energy << ',' << functional_increases << ',' << restarts << ','
            << residual_checks << ',' << scaled_residual_norm << ',' << ellipse_area << ','
            << fixed_steps << ',' << u_norm << ',' << u_max << ',' << u_mean << ','
            << solve_start - start << ',' << coeff_seconds << ',' << init_loop_seconds << ','
            << ap_seconds << ',' << update_seconds << ',' << direction_seconds << ','
            << check_seconds << ',' << restart_seconds << ',' << local_seconds << ','
            << stats_seconds << ',' << end - solve_end << ',' << end - start << '\n';

        if (!completed) {
            std::cerr << (breakdown ? "PCG numerical breakdown\n"
                : "PCG stopped before completing the requested calculation\n");
            return 2;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
