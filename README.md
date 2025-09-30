# Fog Scheduling with Multi‑Agent Prioritization + DQN (Modular)

This repo refactors your single Python script into a clean, multi‑file package.
It simulates a fog environment with multiple nodes/VMs, assigns task priorities using a simple multi‑agent
heuristic (size/urgency/resource‑demand), and trains a (vanilla) DQN agent to place tasks onto VMs.

> Note: Your original code labeled the RL agent as "Rainbow DQN", but the implementation is a simple DQN.
> I preserved the class name in spirit (`RainbowDQNAgent`) but kept the same simple DQN internals so behavior stays consistent.


fog_sched_rl/
├─ main.py                       # CLI entrypoint to run training
├─ agents/
│  ├─ base.py                    # Base interface for prioritization agents
│  ├─ size_agent.py              # Size-based priority
│  ├─ urgency_agent.py           # Urgency-based priority
│  └─ resource_agent.py          # Resource-demand-based priority
├─ env/
│  ├─ task.py                    # Task class
│  ├─ vm.py                      # VM class
│  ├─ fog_node.py                # Fog node (group of VMs)
│  └─ environment.py             # FogEnvironment (sim + metrics + step function)
├─ rl/
│  └─ rainbow_dqn.py             # "RainbowDQNAgent" (simple DQN, same as original behavior)
├─ utils/
│  ├─ dataset.py                 # Load dataset (task sizes)
│  └─ plotting.py                # Priority and assignment plots
└─ data/
   └─ GoCJ_Dataset_1000.txt      # Put your dataset here (or pass --file_path)

Datasets : https://data.mendeley.com/datasets/b7bp6xhrcd/1

## Install

Python 3.9+ recommended.

```bash
pip install -r requirements.txt
```
If you don’t use `requirements.txt`, manually install:
```
numpy torch matplotlib
```

## Quick Start

```bash
# From the fog_sched_rl/ folder:
python main.py --file_path data/GoCJ_Dataset_1000.txt --num_nodes 6 --num_vms 10 --episodes 100
```

Key flags:
- `--file_path`: Path to the dataset (one integer per line = task size)
- `--num_nodes`: Number of fog nodes
- `--num_vms`: Number of VMs per node
- `--episodes`: Training episodes
- `--batch_size`: Replay batch size (default 32)
- `--epsilon_decay`: Exploration decay (default 0.995)

## Outputs

- Plots:
  - Agents Task Prioritization
  - Tasks Assigned to Each Fog Node (per episode)
- Console prints of metrics each episode:
  - Makespan, Energy Consumption, Reliability, Scalability, Fault Tolerance

## Notes & Differences vs Original

- Fixed a small indexing bug: action → `(node_id = action // num_vms, vm_id = action % num_vms)` (was hard‑coded to 10).
- Kept the DQN update logic close to your original for behavioral parity.
- Modularized code to be easier to extend (e.g., change agents, reward, model).
