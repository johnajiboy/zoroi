"""Performance: how fast is each part of Zoroi?

Measures, on this machine:
  1. Search: A*, BFS and greedy on the same random outages as compare_search
     (accuracy, average and max hypotheses checked, time per search).
  2. Agent: Q-learning training time, and time per act-or-escalate decision.
  3. LLM: time to read one set of alerts (mock provider, plus the provider set in
     .env if it is not mock, for example a local model behind an OpenAI-compatible API).
  4. Pipeline: time from the first alert to the decision for one incident, with the
     console animation pauses turned off.

Times are wall-clock and vary between machines and runs; the point is the order of
magnitude, and that the AI steps are fast enough to run inside a live incident.

    python -m experiments.performance
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import os
import random
import tempfile
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from app.agent import QAgent
from app.incident import Context, IncidentRunner
from app.lessons import LessonStore
from app.llm import LLMClient
from app.scenarios import SCENARIOS, build_alerts
from app.search import hypothesis_search
from app.simulator import OutageEnv
from experiments.compare_search import random_outage

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments" / "results"


def ms(seconds: float) -> float:
    return seconds * 1000


# -- 1. search ----------------------------------------------------------------------
def search_perf(outages: int, seed: int, p_double: float, p_missing: float) -> list[dict]:
    """Same outage generator and seed as compare_search, so accuracy matches its table."""
    rng = random.Random(seed)
    cases = []
    while len(cases) < outages:
        o = random_outage(rng, p_double, p_missing)
        if o:
            cases.append(o)
    rows = []
    for mode, name in (("astar", "A*"), ("bfs", "BFS"), ("greedy", "Greedy")):
        correct, expanded, times = 0, [], []
        for roots, alerting, sick in cases:
            t0 = time.perf_counter()
            r = hypothesis_search(alerting, sick, mode)
            times.append(time.perf_counter() - t0)
            correct += r.best is not None and set(r.best.services) == roots
            expanded.append(r.expanded)
        rows += [
            {"part": "Search", "item": name, "measure": "accuracy", "value": round(100 * correct / outages, 1),
             "unit": "%"},
            {"part": "Search", "item": name, "measure": "avg hypotheses checked",
             "value": round(float(np.mean(expanded)), 1), "unit": ""},
            {"part": "Search", "item": name, "measure": "max hypotheses checked", "value": int(max(expanded)),
             "unit": ""},
            {"part": "Search", "item": name, "measure": "avg time per search",
             "value": round(ms(float(np.mean(times))), 3), "unit": "ms"},
        ]
    return rows


# -- 2. agent -----------------------------------------------------------------------
def agent_perf(train_episodes: int, decisions_over: int, seed: int) -> tuple[list[dict], QAgent]:
    agent = QAgent()
    t0 = time.perf_counter()
    agent.train(train_episodes)
    train_s = time.perf_counter() - t0

    # time only the decision itself, not the simulator stepping between decisions
    env = OutageEnv()
    env.reset(seed=seed)
    times = []
    for _ in range(decisions_over):
        s, _ = env.reset()
        done = False
        while not done:
            valid = env.valid_actions()
            t0 = time.perf_counter()
            a = agent.greedy(s, valid)
            times.append(time.perf_counter() - t0)
            s, _, done, _, _ = env.step(a)
    rows = [
        {"part": "Agent", "item": "Q-learning", "measure": f"training time ({train_episodes:,} episodes)",
         "value": round(train_s, 2), "unit": "s"},
        {"part": "Agent", "item": "Q-learning",
         "measure": f"avg time per decision ({len(times):,} decisions, {decisions_over:,} outages)",
         "value": round(ms(float(np.mean(times))), 4), "unit": "ms"},
    ]
    return rows, agent


# -- 3. LLM -------------------------------------------------------------------------
def llm_perf(mock_repeats: int, real_repeats: int) -> list[dict]:
    """One alert set per demo scenario; the mock is repeated to get a stable average."""
    alert_sets = [build_alerts(k, seed=i) for i, k in enumerate(SCENARIOS)]
    clients = [(LLMClient("mock"), mock_repeats)]
    provider = os.getenv("LLM_PROVIDER", "mock").lower()
    if provider != "mock":
        clients.append((LLMClient(), real_repeats))
    rows = []
    for client, repeats in clients:
        times = []
        for _ in range(repeats):
            for alerts in alert_sets:
                t0 = time.perf_counter()
                client.parse_alerts(alerts)
                times.append(time.perf_counter() - t0)
        label = client.provider + (f" ({client.model})" if client.model else "")
        rows.append({"part": "LLM", "item": label, "measure": f"avg time per alert set ({len(times)} sets)",
                     "value": round(ms(float(np.mean(times))), 3), "unit": "ms"})
    return rows


# -- 4. pipeline --------------------------------------------------------------------
class NoAnimationRunner(IncidentRunner):
    """The pipeline with the demo pauses removed, so only the real work is timed."""

    async def pause(self, ms_: float) -> None:
        await asyncio.sleep(0)  # still yield to the event loop, as the real runner does


async def time_to_decision(ctx: Context, scenario: str) -> float:
    """Seconds from the first alert (health event) to the first decision event."""
    runner = NoAnimationRunner(scenario, "rl", 1.0, ctx)
    runner.start()
    first_alert = None
    try:
        while True:
            ev = await runner.queue.get()
            if ev["type"] == "health" and first_alert is None:
                first_alert = time.perf_counter()
            elif ev["type"] == "decision":
                return time.perf_counter() - first_alert
            elif ev["type"] in ("error", "end"):
                raise RuntimeError(f"incident ended before a decision: {ev}")
    finally:
        runner.task.cancel()  # stop before any escalation waits for an engineer
        try:
            await runner.task
        except asyncio.CancelledError:
            pass


def pipeline_perf(agent: QAgent, repeats: int) -> list[dict]:
    # an empty lesson store in a temp folder, so the saved lessons are neither used nor changed
    with tempfile.TemporaryDirectory() as tmp:
        ctx = Context(agent=agent, lessons=LessonStore(Path(tmp) / "lessons.json"), llm=LLMClient("mock"))

        async def run_all() -> list[float]:
            return [await time_to_decision(ctx, k) for _ in range(repeats) for k in SCENARIOS]

        times = asyncio.run(run_all())
    return [{"part": "Pipeline", "item": "mock LLM, RL agent",
             "measure": f"avg time from alerts to decision ({len(times)} incidents)",
             "value": round(ms(float(np.mean(times))), 3), "unit": "ms"}]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--outages", type=int, default=200, help="search outages (same as compare_search)")
    p.add_argument("--seed", type=int, default=7, help="search seed (same as compare_search)")
    p.add_argument("--p-double", type=float, default=0.3)
    p.add_argument("--p-missing", type=float, default=0.1)
    p.add_argument("--train-episodes", type=int, default=4000)
    p.add_argument("--decision-outages", type=int, default=1000)
    p.add_argument("--llm-repeats", type=int, default=100, help="passes over the 10 scenarios for the mock LLM")
    p.add_argument("--real-llm-repeats", type=int, default=1, help="passes for a real or local LLM")
    p.add_argument("--pipeline-repeats", type=int, default=10, help="passes over the 10 scenarios")
    args = p.parse_args()
    load_dotenv(ROOT / ".env")
    OUT.mkdir(parents=True, exist_ok=True)

    rows = search_perf(args.outages, args.seed, args.p_double, args.p_missing)
    agent_rows, agent = agent_perf(args.train_episodes, args.decision_outages, seed=777)
    rows += agent_rows
    rows += llm_perf(args.llm_repeats, args.real_llm_repeats)
    rows += pipeline_perf(agent, args.pipeline_repeats)

    path = OUT / "performance.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    width = max(len(r["measure"]) for r in rows)
    print(f"{'Part':<10}{'Item':<22}{'Measure':<{width + 2}}{'Value':>12}")
    for r in rows:
        value = f"{r['value']}{' ' + r['unit'] if r['unit'] and r['unit'] != '%' else r['unit']}"
        print(f"{r['part']:<10}{r['item']:<22}{r['measure']:<{width + 2}}{value:>12}")
    if os.getenv("LLM_PROVIDER", "mock").lower() == "mock":
        print("\nOnly the mock LLM was timed. Set LLM_PROVIDER and LLM_MODEL in .env to also time a real or")
        print("local model (a local model can be used through the openai provider with OPENAI_BASE_URL).")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
