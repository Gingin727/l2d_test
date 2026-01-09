import os
import sys
import torch
ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from env.gen_jssp import generate_jssp
from env.jsp_env_taillard import JssEnvTaillard
from models.policy import ActorCritic
from algorithm.ppo import PPOAgent

def main():
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    n_m = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    episodes = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    batch_envs = int(sys.argv[4]) if len(sys.argv) > 4 else 32
    # build a sample env to get feature dim
    sample_jobs = generate_jssp(n_jobs, n_m, p_low=1, p_high=10, seed=0)
    sample_env = JssEnvTaillard(sample_jobs)
    x0, _, _, _ = sample_env.reset()
    in_dim = x0.size(1)
    num_machines = len(sample_env.machines)
    policy = ActorCritic(in_channels=in_dim, hidden_channels=64, out_channels=64, layers=3, num_machines=num_machines, emb_dim=8)
    agent = PPOAgent(policy, lr=3e-4, gamma=1.0, clip=0.2, vf_coef=0.5, ent_coef=0.0)
    for ep in range(episodes):
        envs = []
        for b in range(batch_envs):
            jobs = generate_jssp(n_jobs, n_m, p_low=1, p_high=10, seed=ep * batch_envs + b)
            envs.append(JssEnvTaillard(jobs))
        traj, info = agent.rollout_vec(envs)
        stats = agent.update(traj, epochs=4)
        mks = info.get("makespans", [])
        avg_mk = sum(mks) / len(mks) if mks else float("nan")
        print(ep, avg_mk, stats["policy_loss"], stats["value_loss"])
    ckpt_dir = os.path.join(ROOT, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"spectral_policy_{n_jobs}x{n_m}.pt")
    torch.save(policy.state_dict(), ckpt_path)
    print("saved", ckpt_path)

if __name__ == "__main__":
    main()
