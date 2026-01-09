import math
import torch
from utils.config import step_penalty, pos_enc_dim

class JssEnvTaillard:
    def __init__(self, jobs, machines=None):
        self.jobs = jobs
        self.n_ops = sum(len(j) for j in self.jobs)
        if machines is None:
            ms = set()
            for j in self.jobs:
                for m, _ in j:
                    ms.add(m)
            self.machines = sorted(list(ms))
        else:
            self.machines = machines
        self.machine_index = {m: i for i, m in enumerate(self.machines)}
        self.proc_times = []
        self.op_machine = []
        self.job_of_op = []
        self.prev_of_op = []
        self.op_step = []
        self.job_len = []
        idx = 0
        for j_id, job in enumerate(self.jobs):
            for k, (m, p) in enumerate(job):
                self.op_machine.append(m)
                self.proc_times.append(p)
                self.job_of_op.append(j_id)
                self.prev_of_op.append(idx - 1 if k > 0 else -1)
                self.op_step.append(k)
                self.job_len.append(len(job))
                idx += 1
        self.proc_times = torch.tensor(self.proc_times, dtype=torch.float32)
        self.op_machine = torch.tensor(self.op_machine, dtype=torch.float32)
        self.op_step = torch.tensor(self.op_step, dtype=torch.float32)
        self.job_len = torch.tensor(self.job_len, dtype=torch.float32)
        self.reset()

    def build_hetero_edges(self):
        n = self.n_ops
        ej = []
        em = []
        for i in range(n):
            if self.prev_of_op[i] >= 0:
                p = self.prev_of_op[i]
                ej.append((p, i))
                ej.append((i, p))
        for i in range(n):
            for j in range(i + 1, n):
                if int(self.op_machine[i].item()) == int(self.op_machine[j].item()):
                    em.append((i, j))
                    em.append((j, i))
        ei_job = torch.tensor(ej, dtype=torch.long).t().contiguous() if len(ej) > 0 else torch.empty(2, 0, dtype=torch.long)
        ei_machine = torch.tensor(em, dtype=torch.long).t().contiguous() if len(em) > 0 else torch.empty(2, 0, dtype=torch.long)
        return ei_job, ei_machine

    def features(self):
        rem = torch.zeros(self.n_ops, dtype=torch.float32)
        for i in range(self.n_ops):
            j = self.job_of_op[i]
            total = sum(1 for _ in self.jobs[j])
            done = sum(1 for k in range(self.n_ops) if self.job_of_op[k] == j and self.done[k])
            rem[i] = total - done
        comp = self.done.float()
        current_time = torch.max(self.machine_time.max(), self.job_time.max())
        m_idx = self.op_machine.long()
        m_avail = self.machine_time[m_idx] - current_time
        j_idx = torch.tensor(self.job_of_op, dtype=torch.long)
        job_avail = self.job_time[j_idx] - current_time
        feat_wait = torch.relu(m_avail - job_avail)
        pos = self.op_step
        d = pos_enc_dim
        proc_norm = torch.log1p(self.proc_times)
        rem_norm = torch.log1p(rem)
        wait_norm = torch.log1p(feat_wait)
        scalars = torch.stack([proc_norm, rem_norm, comp, wait_norm], dim=1)
        if d > 0:
            div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
            sin = torch.sin(pos.unsqueeze(1) * div)
            cos = torch.cos(pos.unsqueeze(1) * div)
            pe = torch.zeros(self.n_ops, d, dtype=torch.float32)
            pe[:, 0::2] = sin
            pe[:, 1::2] = cos
            x = torch.cat([scalars, pe], dim=1)
        else:
            x = scalars
        return x

    def machine_ids(self):
        ids = torch.zeros(self.n_ops, dtype=torch.long)
        for i in range(self.n_ops):
            mid = int(self.op_machine[i].item())
            ids[i] = self.machine_index.get(mid, 0)
        return ids

    def available_mask(self):
        mask = torch.zeros(self.n_ops, dtype=torch.bool)
        for i in range(self.n_ops):
            if self.done[i]:
                continue
            p = self.prev_of_op[i]
            if p == -1 or self.done[p]:
                mask[i] = True
        return mask

    def reset(self):
        self.time = 0.0
        self.done = torch.zeros(self.n_ops, dtype=torch.bool)
        self.machine_time = torch.zeros(len(self.machines), dtype=torch.float32)
        self.job_time = torch.zeros(len(self.jobs), dtype=torch.float32)
        self.timeline = []
        return self.observe()

    def observe(self):
        ei_job, ei_machine = self.build_hetero_edges()
        x = self.features()
        mask = self.available_mask()
        mids = self.machine_ids()
        return x, ei_job, ei_machine, mask, mids

    def step(self, action):
        i = int(action)
        m = int(self.op_machine[i].item())
        p = self.proc_times[i].item()
        j = self.job_of_op[i]
        prev_mk = float(self.machine_time.max().item())
        start = max(self.machine_time[m].item(), self.job_time[j].item())
        finish = start + p
        self.machine_time[m] = finish
        self.job_time[j] = finish
        self.done[i] = True
        self.timeline.append((i, m, start, finish))
        done = self.done.all().item()
        new_mk = float(self.machine_time.max().item())
        reward = (prev_mk - new_mk) - step_penalty
        return self.observe(), reward, done, {"makespan": new_mk}
