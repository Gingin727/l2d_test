import os
import sys
import glob
import random
import torch
ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from env.bench_loader import load_taillard
from env.jsp_env_taillard import JssEnvTaillard
from models.policy import ActorCritic
from utils.config import emb_dim
from algorithm.ppo import PPOAgent

def main():
    data_dir = os.path.join(ROOT, "data", "raw")
    files = sorted(glob.glob(os.path.join(data_dir, "*")))
    if not files:
        print("no dataset files found in data/raw")
        return
    sample_path = files[0]
    try:
        sample_jobs = load_taillard(sample_path)
        sample_env = JssEnvTaillard(sample_jobs)
        x0, _, _, _, _ = sample_env.reset()
        in_dim = x0.size(1)
        num_machines = len(sample_env.machines)
    except Exception:
        in_dim = 4
        num_machines = 1
    from models.policy import HeteroActorCritic
    policy = HeteroActorCritic(in_channels=in_dim, hidden_channels=64, out_channels=64, layers=3, num_machines=num_machines, emb_dim=emb_dim)
    agent = PPOAgent(policy, lr=3e-4, gamma=1.0, clip=0.2, vf_coef=0.5, ent_coef=0.0)
    epochs = 10
    for ep in range(epochs):
        path = random.choice(files)
        try:
            jobs = load_taillard(path)
        except Exception:
            continue
        env = JssEnvTaillard(jobs)
        traj, info = agent.rollout(env)
        stats = agent.update(traj, epochs=4)
        print("ep", ep, os.path.basename(path), info["makespan"], stats["policy_loss"], stats["value_loss"])
    ckpt_dir = os.path.join(ROOT, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, "spectral_policy.pt")
    torch.save(policy.state_dict(), ckpt_path)
    print("saved", ckpt_path)

if __name__ == "__main__":
    main()
