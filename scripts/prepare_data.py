"""Verify both release packs and assemble CPU training batches."""

import argparse
import json

from download_assets import ROOT, install


def check(task):
    for name in ("play", "train"):
        install(ROOT, json.loads((ROOT / f"configs/{name}_assets.json").read_text()))
    from g1_soccer.data.prepare import prepare

    for job in ["dribble", "shoot"] if task == "all" else [task]:
        prepare(job)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["dribble", "shoot", "all"], default="all")
    check(p.parse_args().task)
