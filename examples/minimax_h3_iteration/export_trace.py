"""Build the compact H3 evidence projection from trusted run directories.

Never copy raw Codex streams, prompts, paths, full profiler traces or environment
variables. Review the retained candidate files and hypotheses before publication.
"""

import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def snapshot(folder, study, visit, mode, label, elapsed):
    events = records(folder / "trace.jsonl")
    for e in events:
        e.pop("binding", None)
    digest = hashlib.sha256((folder / "candidate.py").read_bytes()).hexdigest()
    if digest != events[0]["candidate_sha256"]:
        raise ValueError("retained candidate changed")
    end = events[-1]
    report = read(folder / "report.json") if (folder / "report.json").is_file() else None
    if report is None:
        rejection = read(folder / "rejection.json")
        if rejection != {"candidate_sha256": digest, "reason": end["reason"]}:
            raise ValueError("changed rejection")
    return {
        "study": study,
        "visit": visit,
        "mode": mode,
        "label": label,
        "candidate_sha256": digest,
        "elapsed_s": elapsed,
        "score": report["score"] if report else None,
        "reason": end["reason"],
        "events": events,
        "report": report,
    }


def collect_panel(root, rows, profiles):
    visits = []
    for index in (1, 2):
        group = {"visit": index}
        for mode in ("cold", "resident"):
            folder = root / f"visit-{index}" / mode
            panel = read(folder / "panel.json")
            selected = read(folder / "selected.json")
            group[mode + "_wall_s"] = panel["wall_s"]
            group[mode] = {
                "devices": panel["gpus"],
                "started_at": panel["start"],
                "startup_s": panel["ready"] - panel["start"],
                "finished_at": panel["end"],
                "selected": selected["selected"],
                "final_score": selected["final"]["score"],
            }
            if mode == "resident":
                profiles[f"panel-{index}"] = read(folder / "queue/startup.json")["ranks"]
            for entry in [*panel["attempts"], selected["final"]]:
                label = entry["label"]
                row = snapshot(folder / label, "panel", index, mode, label, entry["elapsed_s"])
                if (row["candidate_sha256"], row["score"], row["reason"]) != (
                    entry["sha256"],
                    entry["score"],
                    entry["rejection"],
                ):
                    raise ValueError("trial and panel disagree")
                row.update(started_at=entry["start"], finished_at=entry["end"])
                rows.append(row)
        group["ratio"] = group["cold_wall_s"] / group["resident_wall_s"]
        visits.append(group)
    return visits


def collect_search(root, rows, profiles):
    arms = {}
    for mode in ("cold", "resident"):
        folder = root / mode
        session = folder / "session"
        state = read(session / "state.json")
        timeline = records(folder / "timeline.jsonl")
        if mode == "resident":
            profiles["search"] = read(folder / "queue/startup.json")["ranks"]
        stages = {item["event"]: item for item in timeline}
        result = {
            "state": state["state"],
            "timeline": timeline,
            "winner": state["best"]["sha256"],
            "search_s": stages.get("frozen", {}).get("elapsed_s"),
        }
        arms[mode] = result
        for i, attempt in enumerate(state["rounds"], 1):
            label = f"round-{i}"
            stage = stages[label]
            path = session / attempt["path"] / "measurement"
            row = snapshot(path, "search", 1, mode, label, stage["time"] - stage["started"])
            if row["score"] != attempt["assessment"]["score"]:
                raise ValueError("native assessment mismatch")
            row.update(
                hypothesis=attempt["hypothesis"],
                started_at=stage["started"],
                finished_at=stage["time"],
                verdict=attempt["assessment"]["verdict"],
                best_after=attempt["best_after"]["score"],
            )
            material = folder / f"read-{i}.json"
            if material.is_file():
                receipt = read(material)
                row["knowledge"] = {
                    "id": receipt["id"],
                    "revision": receipt["revision"],
                    "cited": receipt["reference"]["path"] in (attempt["knowledge_refs"] or []),
                }
            rows.append(row)
        if state["final"]:
            final = state["final"]
            stage = stages["final"]
            row = snapshot(
                session / final["path"] / "measurement",
                "search",
                1,
                mode,
                "final",
                stage["time"] - stage["started"],
            )
            row.update(
                started_at=stage["started"],
                finished_at=stage["time"],
                verdict=final["assessment"]["verdict"],
            )
            result["final_score"] = row["score"]
            rows.append(row)
    return arms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--search", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    profiles = {}
    summary = {"panel": collect_panel(args.panel, rows, profiles)}
    if args.search:
        summary["search"] = collect_search(args.search, rows, profiles)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "trials.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f)
    write(args.out / "profile.json", profiles)
    write(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
