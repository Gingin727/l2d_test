import random

def generate_jssp(n_jobs, n_machines, p_low=1, p_high=10, seed=None):
    rng = random.Random(seed)
    jobs = []
    for _ in range(n_jobs):
        order = list(range(n_machines))
        rng.shuffle(order)
        ops = []
        for m in order:
            p = rng.randint(p_low, p_high)
            ops.append((m, p))
        jobs.append(ops)
    return jobs
