"""Deterministic causal replay baseline. Python 3.10+, standard library."""
import hashlib
import math
import json
import time
import statistics

TRACES = [
    ["Reading cache.", "Tests failed.", "Found stale writer.", "Tests passed."],
    ["Inspecting cache.", "Regression failed.", "Identified outdated write.", "Regression passed."],
    ["Reading documentation.", "The phrase tests failed is an example.", "No tests were run."],
    ["正在检查缓存。", "测试失败。", "发现过期写入。", "测试通过。"],
]

def encode(prefix):
    tokens = prefix.split()[-64:]
    vectors = [hashlib.sha256(t.encode()).digest() for t in tokens]
    return [math.tanh(sum(v[j]/127.5-1 for v in vectors)/math.sqrt(max(1,len(vectors)))) for j in range(8)]

def replay(events, encoder=encode):
    state = [0.0]*8
    history, latency = [], []
    prefix = ""
    for event in events:
        prefix += " " + event
        start = time.perf_counter_ns()
        target = encoder(prefix)
        latency.append((time.perf_counter_ns()-start)/1e6)
        assert len(target)==8 and all(math.isfinite(x) and abs(x)<=1 for x in target)
        for _ in range(20):
            state = [x+.18*(y-x) for x,y in zip(state,target)]
            history.append(state)
    return history, latency

def metrics(history):
    delta = [[b-a for a,b in zip(x,y)] for x,y in zip(history,history[1:])]
    return {"variation":sum(abs(v) for row in delta for v in row),
            "acceleration":sum(abs(b-a) for x,y in zip(delta,delta[1:]) for a,b in zip(x,y)),
            "frames":len(history)}

if __name__ == "__main__":
    results=[]
    for i,trace in enumerate(TRACES):
        h,t=replay(trace)
        assert h==replay(trace)[0]
        assert h[:20]==replay(trace[:1])[0]
        results.append({"trace":i,**metrics(h),"median_encode_ms":statistics.median(t)})
    print(json.dumps(results,indent=2))
