# utils/icarl_memory.py
import torch, math
from torch.utils.data import Dataset, DataLoader

class ExemplarDataset(Dataset):
    def __init__(self, exemplars):
        self.exemplars = exemplars
    def __len__(self):               return len(self.exemplars)
    def __getitem__(self, idx):      return self.exemplars[idx]

class ExemplarMemory:
    """
    Budget‑K iCaRL memory (herding + per‑class balance).
    Stores list[dict] where each dict already has "input_ids", etc.
    After build_exemplars() each exemplar dict is augmented with
        - "feat"   : ℓ2‑normalised last‑layer embedding (cpu tensor)
    """
    def __init__(self, tokenizer, K):
        self.K          = K
        self.tokenizer  = tokenizer
        self.memory     = {}               # class → list[dict]

    # ------------- public API -------------
    def n_classes(self):           return len(self.memory)
    def m_per_class(self):         return max(self.K // max(1, self.n_classes()), 1)

    @torch.no_grad()
    def build_exemplars(self, cls_id, task_ds, model, m, batch_size=64, device="cuda"):
        # 1) encode all samples of class `cls_id`
        feats, idxs = [], []
        loader = DataLoader(task_ds, batch_size=batch_size, shuffle=False)
        for i,b in enumerate(loader):
            if b['labels'][0].item() != cls_id:      # assumes single‑label batches
                continue
            b = {k:v.to(device, non_blocking=True) for k,v in b.items()}
            out = model(**b, output_hidden_states=True, use_cache=False)
            emb = torch.nn.functional.normalize(out.hidden_states[-1][:,0], dim=-1)
            feats.append(emb.cpu())
            idxs.extend(range(i*batch_size, i*batch_size+emb.size(0)))
        feats = torch.cat(feats,0)                   # (N,d)
        mu    = feats.mean(0, keepdim=True)

        # 2) herding: greedy L2 / cosine
        selected, selected_idx, s = [], [], torch.zeros_like(mu)
        for k in range(m):
            dist = ((mu - (s + feats) / (k+1))**2).sum(dim=-1)
            dist[selected_idx] = math.inf
            j = torch.argmin(dist).item()
            sample = task_ds[j]
            sample['feat'] = feats[j]                # cache embedding
            selected.append(sample)
            selected_idx.append(j)
            s += feats[j]
        self.memory[cls_id] = selected

    def shrink(self, m):
        for y in self.memory:
            self.memory[y] = self.memory[y][:m]

    def dataset(self):
        flat = [ex for P in self.memory.values() for ex in P]
        return ExemplarDataset(flat)
