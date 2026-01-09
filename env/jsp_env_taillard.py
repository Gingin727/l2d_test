import torch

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
        idx = 0
        for j_id, job in enumerate(self.jobs):
            for k, (m, p) in enumerate(job):
                self.op_machine.append(m)
                self.proc_times.append(p)
                self.job_of_op.append(j_id)
                self.prev_of_op.append(idx - 1 if k > 0 else -1)
                idx += 1
        self.proc_times = torch.tensor(self.proc_times, dtype=torch.float32)
        self.op_machine = torch.tensor(self.op_machine, dtype=torch.float32)
        self.cached_ei = self._precompute_edge_index()
        self.reset()

    def _precompute_edge_index(self):
        n = self.n_ops
        edges = []
        for i in range(n):
            if self.prev_of_op[i] >= 0:
                p = self.prev_of_op[i]
                edges.append((p, i))
                edges.append((i, p))
        for i in range(n):
            for j in range(i + 1, n):
                if int(self.op_machine[i].item()) == int(self.op_machine[j].item()):
                    edges.append((i, j))
                    edges.append((j, i))
        if len(edges) == 0:
            return torch.empty(2, 0, dtype=torch.long)
        ei = torch.tensor(edges, dtype=torch.long).t().contiguous()
        return ei

    def build_edge_index(self):
        n = self.n_ops
        edges = []
        for i in range(n):
            if self.prev_of_op[i] >= 0:
                p = self.prev_of_op[i]
                edges.append((p, i))
                edges.append((i, p))
        for i in range(n):
            for j in range(i + 1, n):
                if int(self.op_machine[i].item()) == int(self.op_machine[j].item()):
                    edges.append((i, j))
                    edges.append((j, i))
        if len(edges) == 0:
            return torch.empty(2, 0, dtype=torch.long)
        ei = torch.tensor(edges, dtype=torch.long).t().contiguous()
        return ei

    def features(self):
        rem = torch.zeros(self.n_ops, dtype=torch.float32)
        for i in range(self.n_ops):
            j = self.job_of_op[i]
            total = sum(1 for _ in self.jobs[j])
            done = sum(1 for k in range(self.n_ops) if self.job_of_op[k] == j and self.done[k])
            rem[i] = total - done
        comp = self.done.float()
        x = torch.stack([self.proc_times, rem, comp], dim=1)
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
        edge_index = self.cached_ei
        x = self.features()
        mask = self.available_mask()
        mids = self.machine_ids()
        return x, edge_index, mask, mids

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
        reward = (prev_mk - new_mk) - 0.01
        return self.observe(), reward, done, {"makespan": new_mk}
