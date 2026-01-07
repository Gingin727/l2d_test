import os
import sys
ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

def read_alpha(path):
    with open(path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]
    vals = [float(x) for x in lines[1].split(",")]
    heat = lines[2]
    return vals, heat

def read_gantt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def bar(values, width=40):
    m = min(values)
    M = max(values)
    rng = M - m if M > m else 1e-6
    lines = []
    for i, v in enumerate(values):
        t = (v - m) / rng
        k = max(1, int(t * width))
        lines.append("Op{} |{}".format(i, "#" * k))
    return "\n".join(lines)

def main():
    logdir = os.path.join(ROOT, "logs")
    alpha_path = os.path.join(logdir, "alpha_ep_0.txt")
    gantt_path = os.path.join(logdir, "gantt_ep_0.txt")
    timeline_path = os.path.join(logdir, "timeline_ep_0.csv")
    if not os.path.isfile(alpha_path) or not os.path.isfile(gantt_path):
        print("logs not found")
        return
    vals, heat = read_alpha(alpha_path)
    gantt = read_gantt(gantt_path)
    crit = []
    if os.path.isfile(timeline_path):
        rows = []
        with open(timeline_path, "r", encoding="utf-8") as f:
            for i, l in enumerate(f.readlines()):
                if i == 0:
                    continue
                parts = l.strip().split(",")
                if len(parts) == 4:
                    rows.append((int(parts[0]), float(parts[3])))
        mk = max([r[1] for r in rows]) if rows else 0.0
        for op, finish in rows:
            if abs(finish - mk) < 1e-6:
                crit.append(op)
    print("Gantt")
    print(gantt)
    print("Alpha Heat")
    print(heat)
    print("Alpha Bars")
    print(bar(vals))
    if crit:
        print("Critical Ops")
        print(",".join([str(i) for i in crit]))

if __name__ == "__main__":
    main()
