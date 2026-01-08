import torch
import torch.nn as nn

class PPOAgent:
    def __init__(self, policy, lr=3e-4, gamma=1.0, clip=0.2, vf_coef=0.5, ent_coef=0.0):
        self.policy = policy
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.gamma = gamma
        self.clip = clip
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef

    def rollout(self, env, steps=1):
        traj = {"obs": [], "adj_job": [], "adj_machine": [], "mask": [], "mid": [], "act": [], "logp": [], "val": [], "ret": [], "alphas_last": None}
        x, ei_job, ei_machine, mask, mid = env.reset()
        done = False
        rewards = []
        while True:
            if hasattr(self.policy, "encoder") and hasattr(self.policy.encoder, "layers") and self.policy.encoder.layers and isinstance(self.policy.encoder.layers[0], __import__('models.spectral_layer', fromlist=['HeteroSpectralLayer']).HeteroSpectralLayer):
                probs, value, alphas = self.policy(x, ei_job, ei_machine, mask, mid)
            else:
                probs, value, alphas = self.policy(x, ei_job, mask, mid)  # fallback
            dist = torch.distributions.Categorical(probs=probs)
            action = dist.sample()
            logp = dist.log_prob(action)
            (x_next, ej_next, em_next, mask_next, mid_next), r, done, info = env.step(int(action.item()))
            traj["obs"].append(x)
            traj["adj_job"].append(ei_job)
            traj["adj_machine"].append(ei_machine)
            traj["mask"].append(mask)
            traj["mid"].append(mid)
            traj["act"].append(action)
            traj["logp"].append(logp)
            traj["val"].append(value.detach())
            traj["alphas_last"] = [a.detach().cpu() for a in alphas]
            rewards.append(torch.tensor(r, dtype=torch.float32))
            x, ei_job, ei_machine, mask, mid = x_next, ej_next, em_next, mask_next, mid_next
            if done:
                break
        ret = torch.zeros(len(rewards), dtype=torch.float32)
        g = 0.0
        for t in reversed(range(len(rewards))):
            g = rewards[t].item() + self.gamma * g
            ret[t] = g
        traj["ret"] = ret
        return traj, info

    def update(self, traj, epochs=4):
        obs = traj["obs"]
        mask = traj["mask"]
        act = torch.stack(traj["act"])
        old_logp = torch.stack(traj["logp"]).detach()
        ret = traj["ret"]
        val = torch.stack(traj["val"]).detach().squeeze(-1)
        adv = ret - val
        for _ in range(epochs):
            self.opt.zero_grad()
            policy_loss = 0.0
            value_loss = 0.0
            entropy = 0.0
            for t in range(len(obs)):
                if hasattr(self.policy, "encoder") and hasattr(self.policy.encoder, "layers") and self.policy.encoder.layers and isinstance(self.policy.encoder.layers[0], __import__('models.spectral_layer', fromlist=['HeteroSpectralLayer']).HeteroSpectralLayer):
                    probs, v, _ = self.policy(obs[t], traj["adj_job"][t], traj["adj_machine"][t], mask[t], traj["mid"][t])
                else:
                    probs, v, _ = self.policy(obs[t], traj["adj_job"][t], mask[t], traj["mid"][t])
                dist = torch.distributions.Categorical(probs=probs)
                logp = dist.log_prob(act[t])
                ratio = torch.exp(logp - old_logp[t])
                s1 = ratio * adv[t]
                s2 = torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip) * adv[t]
                policy_loss = policy_loss - torch.min(s1, s2)
                value_loss = value_loss + (v - ret[t])**2
                entropy = entropy + dist.entropy()
            loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy
            loss.backward()
            self.opt.step()
        return {"policy_loss": float(policy_loss.item()), "value_loss": float(value_loss.item())}
