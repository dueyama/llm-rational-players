"""Compare final-letter margins from llm-rational-players (65a8aa7); no generation.
Usage: python3 local/game_reason_margin.py <llm-rational-players root> [new output directory]
"""
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

ENGINES = ("ollama", "vllm")


def read(root):
    prompts = {}
    for name in ("local", "instant-no-goal", "instant-ba"):
        for sha, p in json.loads((root / f"records/{name}-prompts.json").read_text()).items():
            assert hashlib.sha256(p["text"].encode()).hexdigest() == sha
            assert prompts.setdefault(sha, p) == p
    grouped = defaultdict(dict)
    for source, arm in (("records/immediate.csv", "goal"),
                        ("local/data/immediate-no-goal.csv", "no_goal"),
                        ("local/data/immediate-ba-fill.csv", None),
                        ("records/deliberative.csv", None)):
        reason = source == "records/deliberative.csv"
        with (root / source).open() as f:
            for r in csv.DictReader(f):
                goal = arm or {"instant": "goal", "instant_no_goal": "no_goal"}.get(r["mode"], r["mode"])
                key = int(r["model"]), goal, r["order"], float(r["s"]), r["condition"]
                index = r["engine"], int(r["rep"]), reason
                assert index not in grouped[key] and r.get("cached", "0") == "0"
                assert r["choice"] == {"32": "A", "33": "B"}.get(r["token"], "")
                if reason:
                    assert (r["status"] == "ok" and r["choice"] and r["final_n"] == "1"
                            and int(r["analysis_n"]) > 0) or (not r["choice"] and r["status"] == "limit")
                else:
                    assert r["choice"] and r["A"] and r["B"]
                r["gap"] = None
                if r["A"] and r["B"]:
                    d = float(r["A"]) - float(r["B"])
                    assert math.isfinite(d) and (d >= 0 if r["choice"] == "A" else d <= 0)
                    r["gap"] = d
                grouped[key][index] = r
    assert len(grouped) == 928
    for key, group in sorted(grouped.items()):
        assert len(group) == 20 and len({r["seed"] for r in group.values()}) == 1
        for reason in (False, True):
            sha, = {r["sha"] for (_, _, z), r in group.items() if z == reason}
            p = prompts[sha]
            if not reason:
                base = p
        assert base["ids"][-2:] == [17196, 200008]
        assert base["ids"][:-2] + [35644, 200008] == p["ids"]
        assert base["text"].replace("<|channel|>final", "<|channel|>analysis") == p["text"]
        assert ("Maximize only" in p["text"]) == (key[1] == "goal")
        assert ("letter A or B." in p["text"]) == (key[2] == "AB")
        yield key, group


def mid(values):
    return median(values) if None not in values else None


def cells(root):
    for (size, goal, order, s, layout), group in read(root):
        row = dict(model=size, goal=goal, order=order, s=s, layout=layout,
                   seed=group["ollama", 1, False]["seed"])
        for mode, reason in (("instant", False), ("reason", True)):
            for engine in ENGINES:
                data = [group[engine, i, reason] for i in range(1, 6)]
                name = engine + "_" + mode
                row[name] = "".join(r["choice"] or "-" for r in data)
                gaps = [r["gap"] for r in data]
                row[name+"_n"] = 5 - gaps.count(None)
                row[name+"_signed"] = mid(gaps)
                row[name+"_margin"] = mid([abs(x) if x is not None else None for x in gaps])
            a, b = [row[e+"_"+mode] for e in ENGINES]
            row[mode+"_diff"] = None if "-" in a+b else int(a != b)
        row["complete"] = int(all(row[e+"_reason_n"] == 5 for e in ENGINES))
        yield row


def summarize(rows):
    for size in (20, 120):
        for goal in ("goal", "no_goal"):
            for order in ("AB", "BA"):
                base = [r for r in rows if (r["model"], r["goal"], r["order"]) == (size, goal, order)]
                assert len(base) == 116
                for scope, sub in (("all", base), ("initial_split", [r for r in base if r["instant_diff"]]),
                                   ("vllm_tie", [r for r in base if r["vllm_instant_margin"] == 0])):
                    if not sub:
                        continue
                    valid = [r for r in sub if r["reason_diff"] is not None]
                    complete = [r for r in sub if r["complete"]]
                    for engine in ENGINES:
                        for sample in ("common", "engine"):
                            pairs = complete if sample == "common" else [r for r in sub if r[engine+"_reason_n"] == 5]
                            if not pairs:
                                continue
                            x, y = [[r[engine+"_"+m+"_margin"] for r in pairs] for m in ("instant", "reason")]
                            diffs = [b-a for a,b in zip(x,y)]
                            yield dict(model=size,goal=goal,order=order,scope=scope,sample=sample,
                                       engine=engine,n=len(sub),valid_both=len(valid),paired=len(pairs),
                                       instant=median(x),reason=median(y),median_change=median(diffs),
                                       larger=sum(d>0 for d in diffs),min_change=min(diffs),
                                       instant_split=sum(r["instant_diff"] for r in valid),
                                       reason_split=sum(r["reason_diff"] for r in valid),
                                       reason_ties=sum(b==0 for b in y))


def save(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks must be enabled")
    rows = list(cells(Path(sys.argv[1])))
    stats = list(summarize(rows))
    if len(sys.argv) == 3:
        out = Path(sys.argv[2])
        out.mkdir(exist_ok=False)
        save(out / "questions.csv", rows)
        save(out / "summary.csv", stats)
    for r in stats:
        if r["sample"] == "common" and (r["scope"] == "all" or (r["goal"], r["order"]) == ("goal", "AB")):
            print(r)
    for r in rows:
        if r["goal"] == "goal" and r["order"] == "AB" and (r["reason_diff"] or
                (r["model"] == 20 and r["s"] == 2.5 and r["layout"] == "A_top")):
            print(r)
