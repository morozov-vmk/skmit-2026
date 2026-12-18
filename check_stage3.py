import csv
import math
import os
import sys
from itertools import zip_longest
from pathlib import Path

root = Path("results/stage3")


def text(path):
    with path.open() as stream:
        return stream.read()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def short(host):
    host = host.split(".")[0]
    return host[:-3] if host.endswith("-ib") else host


def hosts():
    meta = dict(line.split("=", 1) for line in text(root / "metadata.txt").splitlines())
    worker = short(meta["worker"])
    login = short(text(root / "login-host").strip())
    require(worker != login and worker != "polus", "Login node")
    count = 4
    require(meta["queue"] == "normal" and meta["job"].isdigit(), "Unexpected LSF job")
    slots = meta["allocation"].split()
    if slots:
        require(len(slots) == 2 and short(slots[0]) == worker and int(slots[1]) == count,
                "Unexpected allocation")
    else:
        require(list(map(short, meta["hosts"].split())) == [worker] * count, "Unexpected hosts")
    ranks = text(root / "hosts.txt").split()
    require(list(map(short, ranks)) == [worker] * count, "MPI outside allocation")


def cpus():
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        path = "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list" % cpu
        cores.setdefault(text(Path(path)).strip(), []).append(cpu)
    count = 4
    groups = sorted((g for g in cores.values() if len(g) in (2, 4, 8)), key=lambda g: (-len(g), g[0]))[:count]
    require(len(groups) == count, "Insufficient physical cores")
    smt = min(map(len, groups))
    print(",".join(str(cpu) for g in groups for cpu in g[:smt]))


def read(path):
    with path.open() as stream:
        r, = csv.DictReader(stream)
    require(all(math.isfinite(float(v)) for k, v in r.items() if k != "mode"), str(path))
    return r


def row(path, mode, m, n, p, t):
    r = read(Path(path))
    require((r["mode"], r["M"], r["N"], r.get("processes", "1"), r["threads"], r["fixed_steps"])
            == (mode, m, n, p, t, "0"), "Incorrect parameters in " + str(path))
    require(float(r["delta"]) == 1e-8 and int(r["residual_checks"]) > 0, "Missing check")
    require(abs(float(r["ellipse_area"]) - math.pi/2) < 1e-10, "Area mismatch")
    require(float(r["total_seconds"]) > 0 and float(r["solve_seconds"]) > 0, "Invalid time")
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


def verify():
    raw = {f.stem: read(f) for f in (root/"raw").glob("*.csv")}
    require(len(raw) == 51, "Incomplete series")
    fields = root / "fields"
    require((fields/"hybrid_800_p4_t8_r1.csv").is_file(), "Missing large field")
    failed = []
    with (root / "verification.csv").open("w") as out:
        writer = csv.writer(out)
        writer.writerow(["label", "norm_diff", "max_diff", "mean_diff", "energy_rel", "field_max"])
        for label, r in sorted(raw.items()):
            if r["mode"] == "serial":
                continue
            ref = "serial_" + r["M"] + "_r1"
            s = raw[ref]
            require(all(r[k] == s[k] for k in ("M", "N", "fixed_steps")), "Different grid or length")
            diff = [abs(float(r[k])-float(s[k])) for k in ("u_norm", "u_max", "u_mean")]
            rel = abs(float(r["energy"])/float(s["energy"]) - 1)
            err = None
            if r["M"] == "80" and label.endswith("_r1"):
                err = compare(fields/(label+".csv"), fields/(ref+".csv"), 81*81)
            writer.writerow([label] + diff + [rel, err])
            if max(diff) > 1e-7 or rel > 1e-8 or (err is not None and err > 1e-6):
                failed.append(label)
    require(not failed, "Check differences: " + ", ".join(failed))


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "row":
        row(*sys.argv[2:])
    elif command == "cpus":
        hosts()
        cpus()
    elif command == "verify":
        verify()
    else:
        sys.exit(2)
