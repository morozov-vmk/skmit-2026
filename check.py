import csv
import math
import os
import sys
from itertools import zip_longest
from pathlib import Path

root = Path("results")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def short(host):
    host = host.split(".")[0]
    return host[:-3] if host.endswith("-ib") else host


def hosts():
    meta = dict(line.split("=", 1) for line in (root / "metadata.txt").read_text().splitlines())
    worker = short(meta["worker"])
    login = short((root / "login-host").read_text().strip())
    require(worker != login and worker != "polus", "Login node")
    slots = meta["allocation"].split()
    if slots:
        require(len(slots) == 2 and short(slots[0]) == worker and int(slots[1]) == 20,
                "Unexpected allocation")
    else:
        require(list(map(short, meta["hosts"].split())) == [worker] * 20, "Unexpected hosts")
    ranks = (root / "hosts.txt").read_text().split()
    require(list(map(short, ranks)) == [worker] * 20, "MPI outside allocation")


def cpus():
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        path = "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list" % cpu
        cores.setdefault(Path(path).read_text().strip(), []).append(cpu)
    groups = sorted(cores.values())
    require(len(groups) >= 20, "Fewer than 20 cores")
    for group in zip_longest(*groups):
        for cpu in group:
            if cpu is not None:
                print(cpu)


def sizes():
    lines = (root / "capacity.txt").read_text().splitlines()
    line, = [s for s in lines if s.startswith("CAPACITY ")]
    free, total = map(int, line.split()[1:])
    require(0 < free <= total, "Invalid GPU capacity")
    budget = free * 95 // 100 - 16 * 1024**2
    for p, steps in [(1, 16), (2, 8)]:
        k = int(math.sqrt(budget * p / 432)) // 20 * 20
        while 72 * (2*k + 1) * (3*k // p + 2) > budget:
            k -= 20
        require(k >= 200 and (2*k + 1) * (3*k + 1) < 2000000000, "Invalid grid")
        print(p, 2*k, 3*k, steps)


def read(path):
    with path.open() as stream:
        r, = csv.DictReader(stream)
    require(all(math.isfinite(float(v)) for k, v in r.items() if k != "mode"), str(path))
    return r


def row(path, mode, m, n, p, t, steps):
    r = read(Path(path))
    require((r["mode"], r["M"], r["N"], r.get("processes", "1"), r["threads"], r["fixed_steps"])
            == (mode, m, n, p, t, steps), "Incorrect parameters in " + path)
    require(float(r["delta"]) == 1e-8 and int(r["residual_checks"]) > 0, "Missing check")
    require(abs(float(r["ellipse_area"]) - math.pi/2) < 1e-10, "Area mismatch")
    require(float(r["total_seconds"]) > 0 and float(r["solve_seconds"]) > 0, "Invalid time")
    if int(steps):
        require(r["iterations"] == steps and r["functional_increases"] == "0", "Incomplete run")
    else:
        require(r["converged"] == "1" and float(r["scaled_residual_norm"]) < 1e-8
                and (float(r["step_norm"]) < 1e-8 or int(r["zero_recursive_residual"])),
                "Convergence test failed")


def compare(a, b, count):
    error = 0.0
    seen = 0
    with a.open() as fa, b.open() as fb:
        for u, v in zip_longest(csv.DictReader(fa), csv.DictReader(fb)):
            require(u and v and u["inside"] == v["inside"] and
                    all(abs(float(u[k])-float(v[k])) < 1e-13 for k in ("x", "y")), "Grid mismatch")
            diff = abs(float(u["u"]) - float(v["u"]))
            require(math.isfinite(diff), "Invalid solution")
            error = max(error, diff)
            seen += 1
    require(seen == count, "Incomplete field")
    return error


def verify(stage):
    raw = {f.stem: read(f) for f in (root / "raw").glob("*.csv")}
    require(len(raw) == (51 if stage == "stage3" else 19), "Incomplete series")
    suffix = "_r1" if stage == "stage3" else ""
    fields = root / "fields"
    failed = []
    with (root / "verification.csv").open("w") as out:
        writer = csv.writer(out)
        writer.writerow(["label", "norm_diff", "max_diff", "mean_diff", "energy_rel", "field_max"])
        for label, r in sorted(raw.items()):
            if r["mode"] == "serial":
                continue
            ref = "serial_" + (label.split("_")[1] if int(r["fixed_steps"]) else r["M"]) + suffix
            s = raw[ref]
            require(all(r[k] == s[k] for k in ("M", "N", "fixed_steps")), "Different grid or length")
            diff = [abs(float(r[k])-float(s[k])) for k in ("u_norm", "u_max", "u_mean")]
            rel = abs(float(r["energy"])/float(s["energy"]) - 1)
            err = None
            if (fields / (ref + ".csv")).exists() and (stage == "cuda" or label.endswith("_r1")):
                err = compare(fields / (label + ".csv"), fields / (ref + ".csv"),
                              (int(s["M"])+1) * (int(s["N"])+1))
            writer.writerow([label] + diff + [rel, err])
            if max(diff) > 1e-7 or rel > 1e-8 or (err is not None and err > 1e-6):
                failed.append(label)
    require(not failed, "Check differences: " + ", ".join(failed))


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "row":
        row(*sys.argv[2:])
    elif command in ("stage3", "cuda"):
        verify(command)
    else:
        {"hosts": hosts, "cpus": cpus, "sizes": sizes}[command]()
