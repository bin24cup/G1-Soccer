"""Readable Chinese progress lines alongside the original machine-readable metrics."""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path


def format_iteration(record, total=20000, *, transitions=None):
    parts = [
        f"第 {record['iteration']:,} 轮 / {total:,}",
        f"{record['seconds']:.3f} 秒/轮",
    ]
    if "rollout_seconds" in record:
        parts.append(f"采样 {record['rollout_seconds']:.3f} 秒")
    count = record.get("transitions", transitions)
    if count is not None:
        parts.append(f"真实转移 {count:,}")
    if "stage" in record:
        parts.append(f"阶段 {record['stage'] + 1}")
    for key, label in (
        ("actor_loss", "Actor"),
        ("critic_loss", "Critic"),
        ("reward", "奖励"),
        ("task", "任务"),
        ("style", "风格"),
    ):
        if key in record:
            parts.append(f"{label} {record[key]:.5f}")
    amp = record.get("disc_loss", record.get("discriminator_loss"))
    if amp is not None:
        parts.append(f"AMP {amp:.4f}")
    kl = record.get("kl", record.get("max_kl"))
    if kl is not None:
        parts.append(f"KL {kl:.4f}")
    for key, label in (("shots", "射门"), ("goals", "进球"), ("falls", "摔倒")):
        if key in record:
            parts.append(f"{label} {record[key]:,}")
    return " | ".join(parts)


def format_validation(record):
    parts = [f"第 {record['iteration']:,} 轮", "验证完成"]
    if "stage" in record:
        parts.append(f"阶段 {record['stage'] + 1}")
    if "success" in record and "count" in record:
        parts.append(f"完整成功 {record['success']:,}/{record['count']:,}")
    elif "pass_fraction" in record:
        parts.append(f"成功率 {record['pass_fraction']:.1%}")
    for key, label in (("goals", "进球"), ("shots", "射门"), ("falls", "摔倒")):
        if key in record:
            parts.append(f"{label} {record[key]:,}")
    return " | ".join(parts)


def write_progress(run, line):
    with (run / "progress.log").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def rewind_progress(run, iteration):
    path = run / "progress.log"
    if not path.exists():
        return
    kept = []
    for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
        match = re.match(r"第 ([\d,]+) 轮", line)
        if not match or int(match[1].replace(",", "")) <= iteration:
            kept.append(line)
    temporary = path.with_suffix(".tmp")
    temporary.write_text("".join(kept), encoding="utf-8")
    temporary.replace(path)


def read_appended(path, offset):
    if not path.exists():
        return [], offset
    rows = []
    with path.open("rb") as stream:
        stream.seek(offset)
        for line in stream:
            if not line.endswith(b"\n"):
                break
            rows.append(json.loads(line))
            offset += len(line)
    return rows, offset


def follow_run(run, watch_pid):
    """Mirror an already-running trainer until its original process exits."""
    config = json.loads((run / "config.json").read_text())
    total = config["max_iterations"]
    transitions = config["num_envs"] * config["rollout_steps"]
    offsets = {name: 0 for name in ("metrics", "validation")}

    with (run / "progress.log").open("x", encoding="utf-8", buffering=1) as output:
        while True:
            try:
                os.kill(watch_pid, 0)
                alive = True
            except ProcessLookupError:
                alive = False
            events = []
            for name in offsets:
                records, offsets[name] = read_appended(
                    run / f"{name}.jsonl", offsets[name]
                )
                for record in records:
                    validation = name == "validation"
                    line = (
                        format_validation(record)
                        if validation
                        else format_iteration(record, total, transitions=transitions)
                    )
                    events.append((record["iteration"], validation, line))
            for _, _, line in sorted(events):
                output.write(line + "\n")
            if not alive:
                return
            time.sleep(0.8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total", type=int, default=20000)
    parser.add_argument("--follow-run", type=Path)
    parser.add_argument("--watch-pid", type=int)
    args = parser.parse_args()
    if args.follow_run is not None:
        if args.watch_pid is None or args.watch_pid <= 0:
            parser.error("--follow-run requires the running trainer PID")
        follow_run(args.follow_run, args.watch_pid)
        return
    try:
        for line in sys.stdin:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(line.rstrip("\n"), flush=True)
                continue
            if isinstance(record, dict) and {"iteration", "seconds"} <= record.keys():
                print(format_iteration(record, args.total), flush=True)
            else:
                print(line.rstrip("\n"), flush=True)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
