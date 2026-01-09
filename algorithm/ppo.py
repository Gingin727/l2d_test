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
        traj = {"obs": [], "adj": [], "mask": [], "mid": [], "act": [], "logp": [], "val": [], "ret": [], "alphas_last": None}
        x, edge_index, mask, mid = env.reset()
        done = False
        rewards = []
        while True:
            probs, value, alphas = self.policy(x, edge_index, mask, mid)
            dist = torch.distributions.Categorical(probs=probs)
            action = dist.sample()
            logp = dist.log_prob(action)
            (x_next, edge_index_next, mask_next, mid_next), r, done, info = env.step(int(action.item()))
            traj["obs"].append(x)
            traj["adj"].append(edge_index)
            traj["mask"].append(mask)
            traj["mid"].append(mid)
            traj["act"].append(action)
            traj["logp"].append(logp)
            traj["val"].append(value.detach())
            traj["alphas_last"] = [a.detach().cpu() for a in alphas]
            rewards.append(torch.tensor(r, dtype=torch.float32))
            x, edge_index, mask, mid = x_next, edge_index_next, mask_next, mid_next
            if done:
                break
        ret = torch.zeros(len(rewards), dtype=torch.float32)
        g = 0.0
        for t in reversed(range(len(rewards))):
            g = rewards[t].item() + self.gamma * g
            ret[t] = g
        traj["ret"] = ret
        return traj, info

    def rollout_vec(self, envs):
        traj = {"obs": [], "adj": [], "mask": [], "mid": [], "act": [], "logp": [], "val": [], "ret": []}
        states = []
        dones = []
        rewards_all = []
        makespans = [None] * len(envs)
        for env in envs:
            x, edge_index, mask, mid = env.reset()
            states.append((x, edge_index, mask, mid))
            dones.append(False)
            rewards_all.append([])
        while True:
            xs = []
            eis = []
            masks = []
            mids = []
            ptr = [0]
            for i, (x, ei, msk, mid) in enumerate(states):
                if dones[i]:
                    continue
                xs.append(x)
                eis.append(ei)
                masks.append(msk)
                mids.append(mid)
                ptr.append(ptr[-1] + x.size(0))
            if len(xs) == 0:
                break
            batch_x = torch.cat(xs, dim=0)
            batch_ei_parts = []
            offset = 0
            for x, ei in zip(xs, eis):
                batch_ei_parts.append(ei + offset)
                offset += x.size(0)
            batch_ei = torch.cat(batch_ei_parts, dim=1)
            batch_mask = torch.cat(masks, dim=0)
            batch_mid = torch.cat(mids, dim=0)
            probs, values, _ = self.policy(batch_x, batch_ei, batch_mask, batch_mid, batch_ptr=torch.tensor(ptr, dtype=torch.long))
            acts = []
            logps = []
            idx_env = 0
            for i in range(len(states)):
                if dones[i]:
                    continue
                s = ptr[idx_env]
                e = ptr[idx_env + 1]
                dist = torch.distributions.Categorical(probs=probs[s:e])
                a = dist.sample()
                lp = dist.log_prob(a)
                acts.append((i, a))
                logps.append((i, lp))
                idx_env += 1
            val_map = {}
            idx_env = 0
            for i in range(len(states)):
                if dones[i]:
                    continue
                val_map[i] = values[idx_env].detach()
                idx_env += 1
            for (i, a) in acts:
                env = envs[i]
                (x_next, ei_next, msk_next, mid_next), r, done, info = env.step(int(a.item()))
                traj["obs"].append(states[i][0])
                traj["adj"].append(states[i][1])
                traj["mask"].append(states[i][2])
                traj["mid"].append(states[i][3])
                traj["act"].append(a)
                lp = [lp for (j, lp) in logps if j == i][0]
                traj["logp"].append(lp)
                traj["val"].append(val_map[i])
                rewards_all[i].append(torch.tensor(r, dtype=torch.float32))
                states[i] = (x_next, ei_next, msk_next, mid_next)
                dones[i] = done
                if done:
                    makespans[i] = info.get("makespan", None)
            if all(dones):
                break
        rets = []
        for rlist in rewards_all:
            ret = torch.zeros(len(rlist), dtype=torch.float32)
            g = 0.0
            for t in reversed(range(len(rlist))):
                g = rlist[t].item() + self.gamma * g
                ret[t] = g
            rets.append(ret)
        if len(rets) > 0:
            traj["ret"] = torch.cat(rets, dim=0)
        else:
            traj["ret"] = torch.tensor([])
        return traj, {"makespans": [mk for mk in makespans if mk is not None]}

    def update(self, traj, epochs=4):
        obs = traj["obs"]
        adj = traj["adj"]
        mask = traj["mask"]
        mid = traj["mid"]
        if len(obs) == 0:
            return {"policy_loss": 0.0, "value_loss": 0.0}
        act = torch.stack(traj["act"])
        old_logp = torch.stack(traj["logp"]).detach()
        ret = traj["ret"]
        val = torch.stack(traj["val"]).detach().squeeze(-1)
        adv = ret - val
        if adv.numel() > 0:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        # build disjoint union batch for all time steps
        ptr = [0]
        for x in obs:
            ptr.append(ptr[-1] + x.size(0))
        batch_x = torch.cat(obs, dim=0)
        batch_mask = torch.cat(mask, dim=0)
        batch_mid = torch.cat(mid, dim=0)
        offset = 0
        batch_ei_parts = []
        for ei, x in zip(adj, obs):
            batch_ei_parts.append(ei + offset)
            offset += x.size(0)
        batch_ei = torch.cat(batch_ei_parts, dim=1)
        batch_ptr = torch.tensor(ptr, dtype=torch.long, device=batch_x.device if batch_x.is_cuda else None)
        for _ in range(epochs):
            self.opt.zero_grad()
            policy_loss = 0.0
            value_loss = 0.0
            entropy = 0.0
            probs, values, _ = self.policy(batch_x, batch_ei, batch_mask, batch_mid, batch_ptr=batch_ptr)
            # compute per-step losses without re-forward
            for t in range(len(obs)):
                s = ptr[t]
                e = ptr[t + 1]
                dist = torch.distributions.Categorical(probs=probs[s:e])
                logp = dist.log_prob(act[t])
                ratio = torch.exp(logp - old_logp[t])
                s1 = ratio * adv[t]
                s2 = torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip) * adv[t]
                policy_loss = policy_loss - torch.min(s1, s2)
                value_loss = value_loss + (values[t] - ret[t])**2
                entropy = entropy + dist.entropy()
            loss = policy_loss / max(1, len(obs)) + self.vf_coef * (value_loss / max(1, len(obs))) - self.ent_coef * (entropy / max(1, len(obs)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
            self.opt.step()
        return {"policy_loss": float((policy_loss / max(1, len(obs))).item()), "value_loss": float((value_loss / max(1, len(obs))).item())}
