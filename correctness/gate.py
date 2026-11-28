"""Validate complete evaluation workloads before comparing their scores."""
import hashlib
import json
import os
import tempfile
from pathlib import Path


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def write_json(path, value, *, overwrite=False):
    """Publish a complete result atomically, preserving previous reports and references by default."""
    tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False)
    try:
        with tmp:
            json.dump(value, tmp, indent=1, allow_nan=False)
            tmp.write("\n")
        if overwrite:
            os.replace(tmp.name, path)
        else:
            os.link(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def report_errors(report):
    errors = []
    tasks = report.get("tasks") or {}
    names = report.get("requested_tasks") or []
    if not names or len(set(names)) != len(names) or set(tasks) != set(names):
        errors.append("missing or duplicate requested tasks")
    if not (report.get("server") or {}).get("model_id"):
        errors.append("server returned no model identity")
    for name, task in tasks.items():
        if not isinstance(task, dict):
            errors.append(f"{name}: malformed task result")
            continue
        items = task.get("items", [])
        if task.get("skipped") or not isinstance(items, list) or not items or len(items) != task.get("n"):
            errors.append(f"{name}: {task.get('skipped') or 'no complete item denominator'}")
            continue
        if not all(isinstance(item, dict) for item in items):
            errors.append(f"{name}: malformed item list")
            continue
        seen = set()
        for item in items:
            item_id = item.get("id")
            if not isinstance(item_id, str) or not item_id or item_id in seen:
                errors.append(f"{name}: missing or duplicate item ID {item_id!r}")
            else:
                seen.add(item_id)
            if item.get("error") or item.get("status") == "infrastructure-error":
                errors.append(f"{name}/{item_id}: {item.get('error') or item['status']}")
            if any(not isinstance(item.get(k), str) or len(item[k]) != 64
                   or any(c not in "0123456789abcdef" for c in item[k]) for k in ("request_sha256", "case_sha256")):
                errors.append(f"{name}/{item_id}: missing request or answer-key evidence")
            if name == "needle" and (item.get("exact") is not True or item.get("length") != item.get("prompt_tokens")
                                     or item.get("length") != item.get("prompt_tokens_local")):
                errors.append(f"{name}/{item_id}: local and server prompt counts must equal the target")
            if name == "determinism":
                local_tokens = item.get("token_ids")
                server_tokens = item.get("server_tokens")
                has_local = (item.get("token_source") == "local-tokenizer" and isinstance(local_tokens, list)
                             and bool(local_tokens) and all(type(t) is int for t in local_tokens))
                has_server = isinstance(server_tokens, list) and bool(server_tokens) and all(isinstance(t, str) for t in server_tokens)
                if not isinstance(item.get("text"), str) or not item["text"].strip() or not (has_local or has_server):
                    errors.append(f"{name}/{item_id}: missing greedy completion or token sequence")
            if name != "determinism" and not isinstance(item.get("correct"), bool):
                errors.append(f"{name}/{item_id}: missing correctness grade")
        if name != "determinism":
            hits = sum(item.get("correct") is True for item in items)
            if task.get("correct") != hits or task.get("accuracy") != hits / len(items):
                errors.append(f"{name}: aggregate disagrees with item grades")
    return errors


def compare(candidate, baseline_path=None):
    """Report matched score deltas after verifying request bodies, expected answers and denominators."""
    errors = report_errors(candidate)
    if errors:
        return {"status": "invalid", "errors": errors}
    if not baseline_path:
        return {"status": "measured", "comparison": "no baseline supplied"}
    try:
        path = Path(baseline_path)
        blob = path.read_bytes()
        base = json.loads(blob)
        if not isinstance(base, dict) or base.get("schema") != candidate["schema"]:
            raise ValueError("baseline report schema is incompatible")
        errors = report_errors(base)
        if base.get("gate", {}).get("status") not in ("measured", "passed"):
            errors.append("baseline must be a complete measured or passing run")
    except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
        return {"status": "incomparable", "baseline": str(baseline_path), "errors": [str(exc)]}
    result = {"baseline": str(path), "baseline_run_id": base.get("run_id"),
              "baseline_sha256": hashlib.sha256(blob).hexdigest()}
    keys = ("dry_run", "reasoning_mode", "chat_template_kwargs", "sampling")
    errors.extend(f"different {key}" for key in keys if candidate.get(key) != base.get(key))
    if candidate["server"]["model_id"] != (base.get("server") or {}).get("model_id"):
        errors.append("served model IDs differ")
    if set(candidate["tasks"]) != set(base.get("tasks", {})):
        errors.append("selected task sets differ")
    if errors:
        return {**result, "status": "incomparable", "errors": errors}
    deltas = {}
    regressions = []
    for name, current in candidate["tasks"].items():
        previous = {i["id"]: i for i in base["tasks"][name]["items"]}
        items = current["items"]
        if {i["id"] for i in items} != set(previous):
            errors.append(f"{name}: item IDs or denominators differ")
            continue
        changed = [i["id"] for i in items if any(i[k] != previous[i["id"]][k]
                   for k in ("case_sha256", "request_sha256"))]
        if changed:
            errors.append(f"{name}: request or answer key changed for {', '.join(changed)}")
            continue
        if name == "determinism":
            changed = []
            for item in items:
                old = previous[item["id"]]
                if item.get("server_tokens") and old.get("server_tokens"):
                    equal_tokens = item["server_tokens"] == old["server_tokens"]
                elif item.get("token_source") == old.get("token_source") == "local-tokenizer":
                    equal_tokens = item["token_ids"] == old["token_ids"]
                else:
                    errors.append(f"{name}/{item['id']}: no common token source")
                    continue
                if item["text"] != old["text"] or not equal_tokens:
                    changed.append(item["id"])
            deltas[name] = {"n": len(items), "changed_completions": changed}
            if changed:
                regressions.append(name)
        else:
            lost = [i["id"] for i in items if previous[i["id"]]["correct"] and not i["correct"]]
            gained = [i["id"] for i in items if not previous[i["id"]]["correct"] and i["correct"]]
            deltas[name] = {"n": len(items), "baseline_correct": base["tasks"][name]["correct"],
                            "candidate_correct": current["correct"], "previous_hits_lost": lost, "new_hits": gained}
            if len(lost) > len(gained):
                regressions.append(name)
    if errors:
        return {**result, "status": "incomparable", "errors": errors}
    return {**result, "status": "regressed" if regressions else "passed", "regressions": regressions, "tasks": deltas}
