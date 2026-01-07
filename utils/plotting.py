import os
import math

def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)

def text_heatmap(values):
    chars = " .:-=+*#%@"
    m = min(values)
    M = max(values)
    rng = M - m if M > m else 1e-6
    line = ""
    for v in values:
        t = (v - m) / rng
        idx = int(t * (len(chars) - 1))
        line += chars[idx]
    return line

def text_gantt(timeline, n_ops):
    makespan = 0.0
    for _, _, _, f in timeline:
        makespan = max(makespan, f)
    width = 50
    scale = width / makespan if makespan > 0 else 1.0
    lines = []
    for i in range(n_ops):
        segs = [s for s in timeline if s[0] == i]
        if not segs:
            lines.append("Op{} |".format(i))
            continue
        _, m, s, f = segs[0]
        a = int(math.floor(s * scale))
        b = int(math.ceil(f * scale))
        bar = " " * a + "#" * max(1, b - a)
        lines.append("Op{} M{} |{}".format(i, m, bar))
    return "\n".join(lines)
