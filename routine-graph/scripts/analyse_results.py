import json, statistics, itertools
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("data/egomemreason/ablation_snap")
ABL = ["activity", "next", "habit", "routine", "full"]

runs = {}
for d in sorted(p for p in ROOT.iterdir() if p.is_dir()):
    s = d / "run_summary.json"
    if s.is_file():
        runs[d.name] = json.loads(s.read_text(encoding="utf-8"))

def answers(name):
    p = ROOT / name / "answers.jsonl"
    if not p.is_file():
        return {}
    out = {}
    for line in p.open(encoding="utf-8"):
        line = line.strip()
        if line:
            r = json.loads(line)
            out[r["example_id"]] = r
    return out

report = {"runs": {}, "determinism": {}, "steps": {}, "storage": {}, "labels": {}}

for name, s in runs.items():
    c, m = s["configuration"], s["metrics"]
    report["runs"][name] = {
        "ablation": c["ablation"], "channels": c["channels"], "follow": c["follow_edges"],
        "max_steps": c["max_steps"], "repeat": c["repeat"],
        "questions": m["questions"], "answered": m["answered"], "answer_rate": m["answer_rate"],
        "limit_reached": m["limit_reached"], "forced": m["forced_answers"],
        "unparsed": m.get("unparsed_fallbacks"),
        "lat_mean": m["latency_mean_s"], "lat_median": m["latency_median_s"], "lat_max": m["latency_max_s"],
        "tools": m["tool_calls_mean"], "nodes": m["retrieved_nodes_mean"],
        "in_tok_q": m["input_tokens_per_question"], "out_tok_q": m["output_tokens_per_question"],
        "in_tok": m["input_tokens"], "out_tok": m["output_tokens"],
        "cached": m.get("cached_input_tokens", 0), "total_tok": m["total_tokens"],
        "wall": m["wall_seconds"], "cpu": m["cpu_seconds"], "rss": m["peak_rss_mb"],
        "first_tool": s.get("first_tool", {}),
    }

# answer distribution + null rate
for name in list(runs):
    a = answers(name)
    dist = Counter(r.get("predicted_answer") for r in a.values())
    errs = sum(1 for r in a.values() if (r.get("raw_response") or "").startswith("ERROR"))
    report["runs"][name]["answer_dist"] = {str(k): v for k, v in sorted(dist.items(), key=lambda kv: str(kv[0]))}
    report["runs"][name]["null_answers"] = dist.get(None, 0)
    report["runs"][name]["error_answers"] = errs
    report["runs"][name]["has_gold"] = any(r.get("correct_answer") is not None for r in a.values())

# determinism: the two limit-20 replicates of the same configuration
for ab in ABL:
    a1, a2 = answers(f"{ab}_steps20_rep1"), answers(f"{ab}_steps20_rep2")
    shared = sorted(set(a1) & set(a2))
    if not shared:
        continue
    flips = [e for e in shared if a1[e].get("predicted_answer") != a2[e].get("predicted_answer")]
    same_ev, same_ev_flip = 0, 0
    for e in shared:
        n1 = tuple(sorted(a1[e].get("retrieved_node_ids") or []))
        n2 = tuple(sorted(a2[e].get("retrieved_node_ids") or []))
        if n1 == n2 and n1:
            same_ev += 1
            if a1[e].get("predicted_answer") != a2[e].get("predicted_answer"):
                same_ev_flip += 1
    d1 = Counter(a1[e].get("predicted_answer") for e in shared)
    d2 = Counter(a2[e].get("predicted_answer") for e in shared)
    tvd = sum(abs(d1[k] - d2[k]) for k in set(d1) | set(d2)) / (2 * len(shared))
    report["determinism"][ab] = {
        "n": len(shared), "flips": len(flips), "flip_rate": round(len(flips) / len(shared), 4),
        "identical_evidence": same_ev,
        "flip_given_identical_evidence": same_ev_flip,
        "flip_rate_given_identical_evidence": round(same_ev_flip / same_ev, 4) if same_ev else None,
        "distribution_tvd": round(tvd, 4),
    }

# step-limit curve
for ab in ABL:
    entry = {}
    for name, info in report["runs"].items():
        if info["ablation"] == ab:
            entry.setdefault(info["max_steps"], []).append({
                "run": name, "limit_reached": info["limit_reached"], "forced": info["forced"],
                "tools": info["tools"], "nodes": info["nodes"],
                "in_tok_q": info["in_tok_q"], "out_tok_q": info["out_tok_q"],
                "lat_median": info["lat_median"], "total_tok": info["total_tok"],
                "null": info["null_answers"],
            })
    report["steps"][ab] = {str(k): v for k, v in sorted(entry.items())}

# cross-ablation answer agreement at limit 20 (does the channel change the answer?)
pairs = {}
base = answers("full_steps20_rep1")
for ab in ABL:
    if ab == "full":
        continue
    a = answers(f"{ab}_steps20_rep1")
    shared = sorted(set(a) & set(base))
    if shared:
        diff = sum(1 for e in shared if a[e].get("predicted_answer") != base[e].get("predicted_answer"))
        pairs[ab] = {"n": len(shared), "differs_from_full": diff, "rate": round(diff / len(shared), 4)}
report["vs_full"] = pairs

# storage / construction cost
any_run = next(iter(runs.values()))
report["storage"] = any_run.get("memory_construction_storage", {})
report["by_snapshot"] = any_run.get("by_snapshot", {})
report["by_query_type"] = any_run.get("by_query_type", {})

# per query type behaviour, full at limit 20 replicate 1
qt = defaultdict(lambda: {"n": 0, "tools": [], "lat": [], "nodes": []})
for r in base.values():
    k = r["query_type"]
    qt[k]["n"] += 1
    qt[k]["tools"].append(r.get("tool_call_count") or 0)
    qt[k]["lat"].append(r.get("seconds") or 0)
    qt[k]["nodes"].append(len(r.get("retrieved_node_ids") or []))
report["by_query_type_detail"] = {
    k: {"n": v["n"], "tools_mean": round(statistics.mean(v["tools"]), 2),
        "lat_median": round(statistics.median(v["lat"]), 1),
        "nodes_mean": round(statistics.mean(v["nodes"]), 1)}
    for k, v in sorted(qt.items())
}

totals = {
    "runs_complete": len(runs),
    "questions_total": sum(i["answered"] for i in report["runs"].values()),
    "input_tokens": sum(i["in_tok"] for i in report["runs"].values()),
    "output_tokens": sum(i["out_tok"] for i in report["runs"].values()),
    "cached_tokens": sum(i["cached"] for i in report["runs"].values()),
    "total_tokens": sum(i["total_tok"] for i in report["runs"].values()),
    "wall_hours": round(sum(i["wall"] for i in report["runs"].values()) / 3600, 2),
    "cpu_hours": round(sum(i["cpu"] for i in report["runs"].values()) / 3600, 2),
    "peak_rss_mb": max(i["rss"] for i in report["runs"].values()),
}
report["totals"] = totals

# construction cost, straight from the snapshot build metadata
snaps = json.loads(Path("data/snapshots/snapshots.json").read_text(encoding="utf-8"))
report["construction"] = snaps
report["construction_totals"] = {
    k: sum(v[k] for v in snaps.values())
    for k in ["wall_seconds", "cpu_seconds", "input_tokens", "output_tokens",
              "total_tokens", "embedding_documents", "embedding_characters"]
}
report["construction_totals"]["peak_rss_mb"] = max(v["peak_rss_mb"] for v in snaps.values())

# leakage audit results, refreshed by running scripts/audit/*.py
leak_path = Path("reports/leakage.json")
if leak_path.is_file():
    report["leakage"] = {k: v for k, v in
                         json.loads(leak_path.read_text(encoding="utf-8")).items()
                         if not k.startswith("_")}

out = Path("reports/report_data.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=2), encoding="utf-8")
print("wrote", out)
print(json.dumps(totals, indent=2))
print("gold labels present in any run:", any(i["has_gold"] for i in report["runs"].values()))
print()
print("determinism:", json.dumps(report["determinism"], indent=2))
