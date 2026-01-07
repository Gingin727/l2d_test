def parse_ints(line):
    return [int(x) for x in line.strip().split() if x.strip()]

def load_taillard(path):
    with open(path, "r", encoding="utf-8") as f:
        content = [parse_ints(l) for l in f.readlines() if l.strip()]
    head = content[0]
    n_jobs, n_m = head[0], head[1]
    jobs = []
    idx = 1
    for j in range(n_jobs):
        row = content[idx]
        idx += 1
        ops = []
        for k in range(0, 2 * n_m, 2):
            m = row[k]
            p = row[k + 1]
            ops.append((m, p))
        jobs.append(ops)
    return jobs
