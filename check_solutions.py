#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import socket
import subprocess
import sys


M = 60
N = 90
COORDINATE_LIMIT = 2e-13
BOUNDARY_LIMIT = 1e-12
AREA_LIMIT = 1e-9
DIFFERENCE_LIMIT = 1e-6


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_metrics(path, mode, threads, delta):
    with open(path, newline="") as stream:
        rows = list(csv.DictReader(stream))
    check(len(rows) == 1, "Expected exactly one result in " + path)
    row = rows[0]
    check(row["mode"] == mode, "Unexpected implementation in " + path)
    check(int(row["M"]) == M and int(row["N"]) == N,
          "Unexpected grid in " + path)
    check(int(row["threads"]) == threads, "Unexpected thread count in " + path)
    check(int(row["converged"]) == 1, "The solver did not converge: " + path)
    numbers = {}
    for name in ("delta", "solve_seconds", "setup_seconds", "step_norm",
                 "residual_norm", "relative_residual", "scaled_residual_norm",
                 "energy", "ellipse_area"):
        value = float(row[name])
        check(math.isfinite(value), "Nonfinite " + name + " in " + path)
        if name != "energy":
            check(value >= 0.0, "Negative " + name + " in " + path)
        numbers[name] = value
    check(abs(numbers["delta"] - delta) <= delta * 1e-12,
          "Unexpected tolerance in " + path)
    check(numbers["step_norm"] < delta or
          int(row.get("zero_recursive_residual", "0")) == 1,
          "The stopping criterion was not satisfied: " + path)
    check(numbers["scaled_residual_norm"] < delta,
          "The recomputed residual check failed: " + path)
    for name in ("iterations", "restarts", "residual_checks", "functional_increases"):
        numbers[name] = int(row[name])
        check(numbers[name] >= 0, "Negative " + name + " in " + path)
    check(numbers["iterations"] <= (M - 1) * (N - 1),
          "The iteration limit was exceeded: " + path)
    numbers["area_error"] = abs(numbers["ellipse_area"] - math.pi / 2.0)
    check(numbers["area_error"] <= AREA_LIMIT,
          "The ellipse area differs from pi/2: " + path)
    return numbers


def read_solution(path):
    values = []
    coordinate_error = 0.0
    boundary_error = 0.0
    boundary_nodes = 0
    near_ellipse_nodes = 0
    hx = 2.2 / M
    hy = 1.2 / N
    with open(path, newline="") as stream:
        reader = csv.DictReader(stream)
        check(reader.fieldnames == ["x", "y", "u", "inside"],
              "Unexpected field columns in " + path)
        for index, row in enumerate(reader):
            check(index < (M + 1) * (N + 1), "Too many grid nodes in " + path)
            i, j = divmod(index, N + 1)
            x = float(row["x"])
            y = float(row["y"])
            value = float(row["u"])
            check(all(math.isfinite(v) for v in (x, y, value)),
                  "Nonfinite field value in " + path)
            expected_x = -1.1 + i * hx
            expected_y = -0.6 + j * hy
            coordinate_error = max(coordinate_error, abs(x - expected_x),
                                   abs(y - expected_y))
            inside = int(row["inside"])
            check(inside in (0, 1), "Invalid inside flag in " + path)
            ellipse_value = x * x + 4.0 * y * y
            if abs(ellipse_value - 1.0) > 5e-13:
                check(inside == int(ellipse_value < 1.0),
                      "The inside flag disagrees with the ellipse: " + path)
            else:
                near_ellipse_nodes += 1
            if i in (0, M) or j in (0, N):
                boundary_error = max(boundary_error, abs(value - math.sin(x + y)))
                boundary_nodes += 1
            values.append(value)
    check(len(values) == (M + 1) * (N + 1), "Wrong grid size in " + path)
    check(coordinate_error <= COORDINATE_LIMIT, "Grid coordinates differ: " + path)
    check(boundary_error <= BOUNDARY_LIMIT, "Boundary values differ: " + path)
    return values, {
        "nodes": len(values), "boundary_nodes": boundary_nodes,
        "coordinate_max_error": coordinate_error,
        "boundary_max_error": boundary_error,
        "near_ellipse_nodes": near_ellipse_nodes
    }


def compare_fields(first, second):
    check(len(first) == len(second), "The field sizes differ")
    differences = [a - b for a, b in zip(first, second)]
    maximum = max(abs(value) for value in differences)
    rms = math.sqrt(math.fsum(value * value for value in differences) / len(differences))
    check(maximum <= DIFFERENCE_LIMIT,
          "Maximum field difference exceeds 1e-6: {0:.9e}".format(maximum))
    return {"max_difference": maximum, "rms_difference": rms}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--backend", choices=("local", "polus"), required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    binary_directory = os.path.abspath(args.bin_dir)
    output_directory = os.path.abspath(args.out_dir)
    os.makedirs(output_directory)
    os.mkdir(os.path.join(output_directory, "fields"))
    os.mkdir(os.path.join(output_directory, "runs"))
    report = {
        "backend": args.backend, "run_id": args.run_id,
        "hostname": socket.gethostname(), "M": M, "N": N,
        "expected_area": math.pi / 2.0,
        "limits": {"coordinate": COORDINATE_LIMIT, "boundary": BOUNDARY_LIMIT,
                   "area": AREA_LIMIT, "field_difference": DIFFERENCE_LIMIT},
        "cases": [], "comparisons": [], "status": "running"
    }
    cases = [("serial", 1, "1e-8"), ("openmp", 1, "1e-8"),
             ("openmp", 3, "1e-8"), ("openmp", 6, "1e-8"),
             ("serial", 1, "1e-10")]
    baseline = None
    exit_code = 0
    try:
        for mode, threads, delta_text in cases:
            tag = "{0}_p{1}_d{2}".format(mode, threads, delta_text)
            field_path = os.path.join(output_directory, "fields", tag + ".csv")
            result_path = os.path.join(output_directory, "runs", tag + ".csv")
            error_path = os.path.join(output_directory, "runs", tag + ".err")
            command = [os.path.join(binary_directory, mode), str(M), str(N),
                       delta_text, field_path]
            environment = os.environ.copy()
            environment["OMP_NUM_THREADS"] = str(threads)
            environment["OMP_DYNAMIC"] = "FALSE"
            with open(result_path, "w") as result_stream, open(error_path, "w") as error_stream:
                process = subprocess.Popen(command, stdout=result_stream,
                                           stderr=error_stream, env=environment)
                try:
                    result = process.wait(timeout=300)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    raise RuntimeError("The check exceeded 300 seconds: " + tag)
            check(result == 0, "Solver failed: " + tag + "; see " + error_path)
            metrics = read_metrics(result_path, mode, threads, float(delta_text))
            field, field_checks = read_solution(field_path)
            report["cases"].append({"name": tag, "mode": mode, "threads": threads,
                                    "metrics": metrics, "field": field_checks})
            if baseline is None:
                baseline = field
            else:
                comparison = compare_fields(baseline, field)
                comparison["name"] = tag
                comparison["reference"] = "serial_p1_d1e-8"
                report["comparisons"].append(comparison)
            print("{0}: area error={1:.3e}, boundary error={2:.3e}".format(
                tag, metrics["area_error"], field_checks["boundary_max_error"]), flush=True)
        report["status"] = "passed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        print(str(error), file=sys.stderr)
        exit_code = 1
    with open(os.path.join(output_directory, "checks.json"), "w") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    if exit_code == 0:
        for comparison in report["comparisons"]:
            print("{0}: max difference={1:.3e}, RMS={2:.3e}".format(
                comparison["name"], comparison["max_difference"],
                comparison["rms_difference"]))
        print("All five checks passed.")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
