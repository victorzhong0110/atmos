"""Synthetic smoke experiment only. Run from repository root."""
import argparse
import json
import math
import time
from pathlib import Path
import torch
from torch import nn
from sentence_transformers import SentenceTransformer

KINDS = ("status_text", "tool_event", "user_message")

class Controller(nn.Module):
    def __init__(self, recurrent):
        super().__init__()
        self.recurrent = recurrent
        self.core = nn.GRU(388, 64, batch_first=True) if recurrent else nn.Sequential(nn.Linear(388, 64), nn.Tanh())
        self.head = nn.Sequential(nn.Linear(64, 8), nn.Tanh())

    def forward(self, x):
        h = self.core(x)
        return self.head(h[0] if self.recurrent else h)

def prepare(doc, encoder, elapsed):
    rows = []
    tokenizer = encoder.tokenizer
    keep = encoder.max_seq_length - tokenizer.num_special_tokens_to_add(pair=False)
    for c in doc["conversations"]:
        prefix, xs, ys, prev = "", [], [], 0
        for e in c["events"]:
            prefix += ("\n" if prefix else "") + e["text"]
            ids = tokenizer.encode(prefix, add_special_tokens=False)[-keep:]
            tail = tokenizer.decode(ids, skip_special_tokens=True)
            while len(tokenizer.encode(tail, add_special_tokens=False)) > keep:
                ids = ids[1:]
                tail = tokenizer.decode(ids, skip_special_tokens=True)
            emb = encoder.encode(tail, normalize_embeddings=True)
            dt = math.log1p((e["t_ms"] - prev) / 1000) if elapsed else 0.
            prev = e["t_ms"]
            xs.append(list(emb) + [dt] + [float(e["kind"] == k) for k in KINDS])
            ys.append(e["target"])
        rows.append((c["split"], torch.tensor(xs, dtype=torch.float32).unsqueeze(0), torch.tensor(ys, dtype=torch.float32).unsqueeze(0)))
    return rows

@torch.no_grad()
def evaluate(model, rows, split):
    errors, variation, latency = [], [], []
    for s, x, y in rows:
        if s != split:
            continue
        start = time.perf_counter()
        p = model(x)
        latency.append((time.perf_counter() - start)*1000 / x.shape[1])
        errors.extend((p-y).abs().flatten().tolist())
        variation.extend((p[:,1:]-p[:,:-1]).abs().flatten().tolist())
    return {"mae": sum(errors)/len(errors), "mean_adjacent_abs_change": sum(variation)/max(1,len(variation)), "sequence_forward_ms_per_event": sum(latency)/len(latency)}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fixture", default="fixtures/p2_teacher_synthetic.json")
    p.add_argument("--out", default="results/p2_smoke.json")
    p.add_argument("--epochs", type=int, default=150)
    args = p.parse_args()
    torch.set_num_threads(1)
    doc = json.loads(Path(args.fixture).read_text())
    encoder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu")
    results = []
    for elapsed in (True, False):
        rows = prepare(doc, encoder, elapsed)
        for seed in (0, 1, 2):
            for recurrent in (False, True):
                torch.manual_seed(seed)
                model = Controller(recurrent)
                opt = torch.optim.Adam(model.parameters(), lr=.003)
                best, state = float("inf"), None
                for epoch in range(args.epochs):
                    model.train()
                    opt.zero_grad()
                    loss = torch.stack([(model(x)-y).square().mean() for s,x,y in rows if s=="train"]).mean()
                    loss.backward()
                    opt.step()
                    model.eval()
                    score = evaluate(model, rows, "val")["mae"]
                    if score < best:
                        best = score
                        state = {k:v.detach().clone() for k,v in model.state_dict().items()}
                model.load_state_dict(state)
                results.append({"model":"gru" if recurrent else "mlp", "seed":seed, "elapsed":elapsed, "splits":{s:evaluate(model,rows,s) for s in ("train","val","test")}})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"scope":"synthetic smoke only", "runs":results},indent=2)+"\n")

if __name__ == "__main__":
    main()
