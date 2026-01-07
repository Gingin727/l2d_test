import os
import sys
import glob
import torch
ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from env.bench_loader import load_taillard
from env.jsp_env_taillard import JssEnvTaillard
from models.policy import ActorCritic
from algorithm.ppo import PPOAgent
from utils.plotting import ensure_dir, text_gantt

def main():
    data_dir = os.path.join(ROOT, "data", "raw")
    files = sorted(glob.glob(os.path.join(data_dir, "*")))
    # build one env to get feature dim
    if files:
        try:
            sj = load_taillard(files[0])
            se = JssEnvTaillard(sj)
            x0, _, _, _ = se.reset()
            in_dim = x0.size(1)
            num_machines = len(se.machines)
        except Exception:
            in_dim = 4
            num_machines = 1
    else:
        in_dim = 4
        num_machines = 1
    policy = ActorCritic(in_channels=in_dim, hidden_channels=32, out_channels=32, layers=3, num_machines=num_machines, emb_dim=8)
    agent = PPOAgent(policy, lr=3e-4, gamma=1.0)
    results = []
    for path in files:
        try:
            jobs = load_taillard(path)
        except Exception:
            continue
        env = JssEnvTaillard(jobs)
        traj, info = agent.rollout(env)
        results.append((os.path.basename(path), info["makespan"]))
        logdir = os.path.join(ROOT, "logs", "batch")
        ensure_dir(logdir)
        gantt = text_gantt(env.timeline, env.n_ops)
        with open(os.path.join(logdir, os.path.basename(path) + ".txt"), "w", encoding="utf-8") as f:
            f.write(gantt + "\n")
    for name, mk in results:
        print(name, mk)

if __name__ == "__main__":
    main()
