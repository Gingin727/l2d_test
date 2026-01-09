import os
import sys
import torch
ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from env.gen_jssp import generate_jssp
from env.jsp_env_taillard import JssEnvTaillard
from models.policy import ActorCritic
from utils.config import emb_dim
from algorithm.ppo import PPOAgent

def main():
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    n_m = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    episodes = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    # build a sample env to get feature dim
    sample_jobs = generate_jssp(n_jobs, n_m, p_low=1, p_high=10, seed=0)
    sample_env = JssEnvTaillard(sample_jobs)
    x0, _, _, _, _ = sample_env.reset()
    in_dim = x0.size(1)
    num_machines = len(sample_env.machines)
    from models.policy import HeteroActorCritic
    policy = HeteroActorCritic(in_channels=in_dim, hidden_channels=64, out_channels=64, layers=3, num_machines=num_machines, emb_dim=emb_dim)
    agent = PPOAgent(policy, lr=3e-4, gamma=1.0, clip=0.2, vf_coef=0.5, ent_coef=0.0)
    for ep in range(episodes):
        jobs = generate_jssp(n_jobs, n_m, p_low=1, p_high=10, seed=ep)
        env = JssEnvTaillard(jobs)
        traj, info = agent.rollout(env)
        stats = agent.update(traj, epochs=4)
        print(ep, info["makespan"], stats["policy_loss"], stats["value_loss"], flush=True)
        if n_jobs == 15 and n_m == 15 and (ep + 1) % 1000 == 0:
            ckpt_dir = os.path.join(ROOT, "checkpoints")
            os.makedirs(ckpt_dir, exist_ok=True)
            alt_path = os.path.join(ckpt_dir, "ours_15x15.pt")
            torch.save(policy.state_dict(), alt_path)
            print("checkpoint saved", alt_path, flush=True)
    ckpt_dir = os.path.join(ROOT, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"spectral_policy_{n_jobs}x{n_m}.pt")
    torch.save(policy.state_dict(), ckpt_path)
    print("saved", ckpt_path)
    if n_jobs == 15 and n_m == 15 and episodes >= 10000:
        alt_path = os.path.join(ckpt_dir, "ours_15x15.pt")
        torch.save(policy.state_dict(), alt_path)
        print("saved", alt_path)

if __name__ == "__main__":
    main()
