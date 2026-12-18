import os
import csv
import math
import sys
from itertools import zip_longest
from pathlib import Path


def check(ok, label):
    if not ok:
        raise ValueError(label)


def cpus():
    groups = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        path = Path("/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list" % cpu)
        groups.setdefault(path.read_text().strip(), []).append(cpu)
    cores = sorted(groups.values(), key=lambda g: (-len(g), g[0]))[:20]
    check(len(cores) == 20, "Fewer than 20 cores")
    for group in zip(*cores):
        for cpu in group:
            print(cpu)


def plan(part):
    cpu = part == "cpu"
    for m, n in [(80, 80), (400, 600)]:
        if cpu:
            yield "serial_%d" % m, "serial", m, n, 1, 1, 0
        else:
            for p in (1, 2):
                yield "cuda_%d_p%d" % (m, p), "cuda", m, n, p, 1, 0
    for g, m, n, steps in [(1, 12120, 18180, 16), (2, 17160, 25740, 8)]:
        if cpu:
            yield "mpi_g%d" % g, "mpi", m, n, 20, 1, steps
            yield "hybrid_g%d" % g, "hybrid", m, n, 20, 8, steps
            for t in (20, 160):
                yield "openmp_g%d_t%d" % (g, t), "openmp", m, n, 1, t, steps
            yield "serial_g%d" % g, "serial", m, n, 1, 1, steps
        else:
            for p in range(g, 3):
                yield "cuda_g%d_p%d" % (g, p), "cuda", m, n, p, 1, steps


def read(path, mode, m, n, p, t, steps):
    with path.open() as f:
        r, = csv.DictReader(f)
    check(all(math.isfinite(float(x)) for key, x in r.items() if key != "mode"), path)
    params = (r["mode"], int(r["M"]), int(r["N"]), int(r.get("processes", 1)),
              int(r["threads"]), int(r["fixed_steps"]))
    check(params == (mode, m, n, p, t, steps), path)
    check(float(r["delta"]) == 1e-8 and int(r["residual_checks"]) > 0, path)
    check(abs(float(r["ellipse_area"]) - math.pi / 2) < 1e-10, path)
    check(float(r["total_seconds"]) > 0 and float(r["solve_seconds"]) > 0, path)
    if steps:
        check(int(r["iterations"]) == steps and int(r["functional_increases"]) == 0, path)
    else:
        check(int(r["converged"]) == 1 and float(r["scaled_residual_norm"]) < 1e-8
              and (float(r["step_norm"]) < 1e-8 or int(r["zero_recursive_residual"])), path)
    return r


def compare(a, b, count):
    error = 0.0
    seen = 0
    with a.open() as fa, b.open() as fb:
        for u, v in zip_longest(csv.DictReader(fa), csv.DictReader(fb)):
            check(u and v and u["inside"] == v["inside"] and
                  all(abs(float(u[k]) - float(v[k])) < 1e-13 for k in ("x", "y")), a)
            diff = abs(float(u["u"]) - float(v["u"]))
            check(math.isfinite(diff), a)
            error = max(error, diff)
            seen += 1
    check(seen == count, a)
    return error


def verify():
    results = Path("results")
    rows = {}
    for part in ("cpu", "gpu"):
        for name, mode, m, n, p, t, steps in plan(part):
            rows[name] = read(results / part / "raw" / (name + ".csv"), mode, m, n, p, t, steps)
    failed = []
    path = results / "verification.csv"
    with path.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "norm_diff", "max_diff", "mean_diff", "energy_rel", "field_max"])
        for name, r in sorted(rows.items()):
            if r["mode"] == "serial":
                continue
            ref = "serial_" + name.split("_")[1]
            s = rows[ref]
            diff = [abs(float(r[k]) - float(s[k])) for k in ("u_norm", "u_max", "u_mean")]
            rel = abs(float(r["energy"]) / float(s["energy"]) - 1)
            err = None
            if int(r["fixed_steps"]) == 0:
                err = compare(results / "gpu/fields" / (name + ".csv"),
                              results / "cpu/fields" / (ref + ".csv"),
                              (int(s["M"]) + 1) * (int(s["N"]) + 1))
            writer.writerow([name] + diff + [rel, err])
            if max(diff) > 1e-7 or rel > 1e-8 or (err is not None and err > 1e-6):
                failed.append(name)
    check(not failed, ", ".join(failed))
    print(path)


if len(sys.argv) == 1:
    verify()
elif sys.argv[1] == "plan":
    for row in plan(sys.argv[2]):
        print(*row)
elif sys.argv[1] == "cpus":
    cpus()
else:
    sys.exit(2)
