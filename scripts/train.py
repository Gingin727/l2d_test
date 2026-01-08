import os
import sys
import torch
ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.plotting import ensure_dir, text_heatmap, text_gantt
from utils.config import emb_dim
from env.jsp_env import JssEnv
from models.policy import ActorCritic
from algorithm.ppo import PPOAgent

def main():
    env = JssEnv()
    x0, ej0, em0, _, _ = env.reset()
    in_dim = x0.size(1)
    num_machines = len(env.machines)
    from models.policy import HeteroActorCritic
    policy = HeteroActorCritic(in_channels=in_dim, hidden_channels=32, out_channels=32, layers=3, num_machines=num_machines, emb_dim=emb_dim)
    agent = PPOAgent(policy, lr=3e-4, gamma=1.0, clip=0.2, vf_coef=0.5, ent_coef=0.0)
    for ep in range(5):
        traj, info = agent.rollout(env)
        stats = agent.update(traj, epochs=4)
        print(ep, info["makespan"], stats["policy_loss"], stats["value_loss"])
        logdir = os.path.join(ROOT, "logs")
        ensure_dir(logdir)
        last_alphas = traj.get("alphas_last", None)
        if last_alphas is not None:
            a0 = last_alphas[0]
            if a0.dim() == 2 and a0.size(1) >= 3:
                wh = a0[:, 2].tolist()
                line = text_heatmap(wh)
                with open(os.path.join(logdir, f"alpha_ep_{ep}.txt"), "w", encoding="utf-8") as f:
                    f.write("w_high\n")
                    f.write(",".join([str(round(v, 4)) for v in wh]) + "\n")
                    f.write(line + "\n")
                with open(os.path.join(logdir, f"alpha_layers_ep_{ep}.csv"), "w", encoding="utf-8") as f:
                    f.write("layer,index,w_job,w_low,w_high\n")
                    for li, layer_w in enumerate(last_alphas):
                        vals = layer_w.detach().cpu().tolist()
                        for idx, trip in enumerate(vals):
                            wj, wl, whv = trip[0], trip[1], trip[2]
                            f.write(f"{li},{idx},{round(float(wj),4)},{round(float(wl),4)},{round(float(whv),4)}\n")
                with open(os.path.join(logdir, f"alpha_layers_stats_ep_{ep}.csv"), "w", encoding="utf-8") as f:
                    f.write("layer,mean_w_job,mean_w_low,mean_w_high\n")
                    for li, layer_w in enumerate(last_alphas):
                        m = layer_w.mean(dim=0)
                        f.write(f"{li},{round(float(m[0]),4)},{round(float(m[1]),4)},{round(float(m[2]),4)}\n")
            else:
                a0_list = a0.squeeze().tolist()
                line = text_heatmap(a0_list if isinstance(a0_list, list) else [a0_list])
                with open(os.path.join(logdir, f"alpha_ep_{ep}.txt"), "w", encoding="utf-8") as f:
                    f.write("alpha\n")
                    if isinstance(a0_list, list):
                        f.write(",".join([str(round(v, 4)) for v in a0_list]) + "\n")
                    else:
                        f.write(str(round(float(a0_list),4)) + "\n")
                    f.write(line + "\n")
        with open(os.path.join(logdir, f"timeline_ep_{ep}.csv"), "w", encoding="utf-8") as f:
            f.write("op,machine,start,finish\n")
            for op, m, s, fin in env.timeline:
                f.write(f"{op},{m},{round(s,4)},{round(fin,4)}\n")
        gantt = text_gantt(env.timeline, env.n_ops)
        with open(os.path.join(logdir, f"gantt_ep_{ep}.txt"), "w", encoding="utf-8") as f:
            f.write(gantt + "\n")

if __name__ == "__main__":
    main()
