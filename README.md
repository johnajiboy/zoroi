# Zoroi

**Act or Escalate: an AI agent for cloud incident response using LLMs, A\* search and reinforcement learning.**


---

## What it does

When an online service fails, one broken component sets off alerts across many services. Zoroi:

1. **Reads the alerts (LLM).** Turns raw alert text into structured facts: affected services, failure pattern, recent changes.
2. **Finds the root cause (A\* search).** Searches failure hypotheses on the service dependency graph for the explanation that accounts for every alert, and reports how confident it is.
3. **Decides to act or escalate (Q-learning).** Fixes clear, familiar problems itself (restart, roll back, scale up, fail over) and hands uncertain or unfamiliar ones to an engineer.
4. **Learns from engineers.** After an escalation, the engineer's fix is fed back. After three confirmed fixes for the same pattern, Zoroi handles it alone.
5. **Writes the incident report (LLM).**

The console streams every step live, with an animated agent flow, the service map, the agent's reasoning and the results.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # optional: choose an LLM provider
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. On first start the agent trains on 4,000 simulated outages (about a second) and saves `models/qtable.json`.

The default LLM provider is `mock`, a deterministic rule-based reader, so everything runs offline. To use a real model, set `LLM_PROVIDER`, `LLM_MODEL` and the matching API key in `.env`, and `pip install anthropic` or `pip install openai`.

## Experiments

```bash
python -m experiments.train --episodes 4000 --seeds 5   # learning curve (CSV + PNG)
python -m experiments.evaluate --episodes 1000          # RL agent vs baselines
python -m experiments.compare_search --outages 200      # A* vs BFS vs greedy
python -m experiments.sensitivity --seeds 5            # reward sensitivity (CSV + PNG)
python -m experiments.performance                       # speed of each part
pytest                                                  # tests
```

Results are written to `experiments/results/`.

## Results

**Act or escalate (Q-learning)**: 1,000 unseen simulated outages, agent trained on 4,000 (`experiments.evaluate`):

| Responder | Avg recovery | Made it worse | Escalated | Fixed alone |
|---|---|---|---|---|
| Zoroi (RL agent) | 14.2 min | 0.0% | 39.9% | 60.1% |
| Always act | 20.3 min | 19.5% | 9.3% | 71.2% |
| Restart first | 37.7 min | 32.7% | 48.8% | 18.5% |
| Always escalate | 27.0 min | 0.0% | 100.0% | 0.0% |
| Random | 33.8 min | 27.4% | 34.1% | 38.5% |

**Learning curve** (`experiments.train`, 5 seeds): average reward per 100 episodes reaches 13.0 ± 0.6 after 4,000 episodes, with 1.2% of outages made worse in the final 100.

**Root-cause search**: 200 random outages, 30% with two failures and 10% of alerts missing (`experiments.compare_search`):

| Algorithm | Accuracy | Hypotheses expanded |
|---|---|---|
| A\* | 88.5% | 2.6 |
| BFS | 72.0% | 18.1 |
| Greedy | 68.5% | 2.8 |

**Reward sensitivity** (`experiments.sensitivity`): agents trained with a different harm penalty or human cost (5 seeds each, 4,000 episodes), then evaluated on the same 1,000 outages in the standard environment:

| Setting | Avg recovery | Made it worse | Escalated |
|---|---|---|---|
| Harm penalty 10 | 14.2 ± 0.0 min | 0.0 ± 0.0% | 39.9 ± 0.0% |
| Harm penalty 25 (default) | 14.2 ± 0.0 min | 0.0 ± 0.0% | 39.9 ± 0.0% |
| Harm penalty 50 | 14.2 ± 0.0 min | 0.0 ± 0.0% | 39.9 ± 0.0% |
| Human cost 15 min | 14.2 ± 0.0 min | 0.0 ± 0.0% | 39.9 ± 0.0% |
| Human cost 25 min (default) | 14.2 ± 0.0 min | 0.0 ± 0.0% | 39.9 ± 0.0% |
| Human cost 40 min | 14.2 ± 0.0 min | 0.0 ± 0.0% | 39.9 ± 0.0% |

Every setting and seed learns the same act-or-escalate choices, so the results do not depend on the exact reward values in these ranges. The 35 extra minutes of cleanup already make harmful actions costly, so the harm penalty mostly adds to a cost the agent would avoid anyway.

**Performance** (`experiments.performance`): wall-clock times on a laptop (Apple silicon, Python 3.12). Times vary between machines and runs; the order of magnitude is what matters.

| Part | Measure | Result |
|---|---|---|
| Search: A\* | accuracy / avg / max hypotheses checked / time per search | 88.5% / 2.6 / 9 / 0.09 ms |
| Search: BFS | accuracy / avg / max hypotheses checked / time per search | 72.0% / 18.1 / 113 / 0.06 ms |
| Search: Greedy | accuracy / avg / max hypotheses checked / time per search | 68.5% / 2.8 / 22 / 0.07 ms |
| Agent (Q-learning) | training time, 4,000 episodes | 0.03 s |
| Agent (Q-learning) | avg time per decision, 1,000 outages | 0.001 ms |
| LLM (mock) | avg time per alert set | 0.004 ms |
| Pipeline | avg time from alerts to decision, animation off (100 incidents) | 0.7 ms |

Search uses the same 200 outages as the comparison above. A\* checks far fewer hypotheses than BFS (at most 9 against 113), but on a graph this small every search finishes in under a tenth of a millisecond, so the gain shows in accuracy and work done rather than in time. With the mock LLM the whole path from alerts to decision takes under a millisecond; the delays in the console are animation only. A real or local LLM would add its own response time to every alert set, and would then be the slowest step by far; it was not timed here because no model was set up.

**Unseen states.** The agent counts how often it saw each state in training and saves the counts with the Q-table. In a state it never saw, it escalates instead of trusting all-zero Q-values (which would pick the first action, restart, by a tie). Training now also includes unfamiliar outages with low search confidence, so every state is visited and the rule is a safety net, not the normal path.

## Project structure

```
app/
  main.py         FastAPI app: API endpoints, server-sent events, serves the console
  incident.py     Runs one incident through the pipeline and streams each step
  llm.py          LLM layer (mock, Anthropic or OpenAI) with schema validation
  search.py       A*, BFS and greedy search over failure hypotheses
  simulator.py    Gymnasium environment: one episode = one simulated outage
  agent.py        Q-learning agent, baseline policies, evaluation
  lessons.py      Learning from engineers' fixes (3 confirmations to act alone)
  scenarios.py    Ten demo outages modelled on common postmortem failure types, plus random outages
  services.py     Service dependency graph
frontend/         Incident console (HTML, CSS, JavaScript; no build step)
experiments/      Training, evaluation, search comparison, sensitivity and performance scripts
tests/            pytest suite
models/           Saved Q-table and lessons (generated)
```

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/meta` | Scenarios, service graph, settings |
| GET | `/api/results` | Policy comparison on 1,000 simulated outages |
| POST | `/api/incidents` | Start an incident `{scenario, policy, speed}`; scenario `random` makes a new outage each time |
| GET | `/api/incidents/{id}/events` | Live event stream (server-sent events) |
| POST | `/api/incidents/{id}/human` | Engineer's answer to an escalation |
| POST | `/api/incidents/{id}/speed` | Change playback speed |
| GET / DELETE | `/api/lessons` | View or reset what Zoroi learned from engineers |
| POST | `/api/train` | Retrain the agent `{episodes, seed}` |

## Limitations

- Services, outages and action outcomes are simulated. Results show that the method works, not exact real-world performance.
- The reward values were tested only within the ranges above (harm penalty 10 to 50, human cost 15 to 40 minutes). Values far outside these ranges may change the policy.
- The mock LLM uses keyword rules. A real LLM is needed to evaluate extraction accuracy on real alert formats.
- The mock LLM only recognises the 5 patterns by keyword. Alerts worded differently (for example "config change applied" instead of "config deploy ... completed") fall back to "unfamiliar pattern", so Zoroi escalates instead of acting. That is safe but slower. Testing a real LLM on the same alerts is planned.
- In a real deployment, risky actions (rollbacks, failovers) should need human approval, and every action should be logged.
