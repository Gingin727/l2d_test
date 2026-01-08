import os
import sys
import torch
ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from env.bench_loader import load_taillard
from env.jsp_env_taillard import JssEnvTaillard
from models.policy import ActorCritic
from utils.plotting import text_gantt
from env.gen_jssp import generate_jssp

def main():
    if len(sys.argv) < 2:
        print("usage: python scripts/infer.py <path_to_instance>|gen:<jobs>x<machines>")
        return
    arg = sys.argv[1]
    if arg.startswith("gen:"):
        parts = arg[4:].split("x")
        n_jobs = int(parts[0])
        n_m = int(parts[1])
        jobs = generate_jssp(n_jobs, n_m, p_low=1, p_high=10)
        ck_suffix = f"{n_jobs}x{n_m}.pt"
    else:
        jobs = load_taillard(arg)
        ck_suffix = None
    env = JssEnvTaillard(jobs)
    x0, _, _, _, _ = env.reset()
    in_dim = x0.size(1)
    num_machines = len(env.machines)
    from models.policy import HeteroActorCritic
    policy = HeteroActorCritic(in_channels=in_dim, hidden_channels=64, out_channels=64, layers=3, num_machines=num_machines, emb_dim=8)
    ckpt_path = os.path.join(ROOT, "checkpoints", "spectral_policy.pt")
    if ck_suffix:
        ckpt_alt = os.path.join(ROOT, "checkpoints", f"spectral_policy_{ck_suffix}")
        if os.path.isfile(ckpt_alt):
            ckpt_path = ckpt_alt
    if os.path.isfile(ckpt_path):
        state = torch.load(ckpt_path, map_location="cpu")
        policy.load_state_dict(state)
        print("loaded", ckpt_path)
    else:
        print("no checkpoint found, using random-initialized policy")
    x, ej, em, mask, mid = env.reset()
    done = False
    while not done:
        probs, value, _ = policy(x, ej, em, mask, mid)
        action = torch.argmax(probs).item()
        (x, ej, em, mask, mid), r, done, info = env.step(action)
    print("makespan", info["makespan"])
    print(text_gantt(env.timeline, env.n_ops))

if __name__ == "__main__":
    main()
