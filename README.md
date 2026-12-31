# Adversarial Multi-Agent Reinforcement Learning for Dynamic Fault Tree Analysis

Two reinforcement learning agents play against each other on a model of a technical system. The **Red agent** injects faults to bring the system down, and the **Blue agent** repairs them to keep it running. The faults Red learns to use show where the system is weakest, and those weak points were then redesigned.

**Key result:** after the redesign, the Blue agent's win rate rose from **1.2% to 6.6%** in the simulated fault tree, with equal budgets for both agents.

**Tech stack:** Python, PyTorch, PettingZoo, Gymnasium, NumPy, pandas, NetworkX, Matplotlib

Research project at the University of Stuttgart, Institute of Industrial Automation and Software Engineering (IAS), 2024. Official title: *Analysis of Adversarial Multi-Agent Game Outcomes of Dynamic Fault Tree Games*. [Read the full report (PDF)](docs/dft-marl-research-report.pdf).

## Contents

[Problem](#problem) · [Approach](#approach) · [Project Overview](#project-overview) · [Results](#results) · [Limitations](#limitations) · [Repository structure](#repository-structure) · [How to run](#how-to-run) · [Report](#report) · [Related work](#related-work-and-acknowledgements) · [License](#license)

## Problem

A dynamic fault tree (DFT) describes how failures of single components (basic events) combine and spread until the whole system fails (the top event). In a complex system, it is hard to test by hand which combinations of faults matter most.

This project asks two questions:

1. Can an agent that learns to attack the system reveal its critical components?
2. Does strengthening those components make the system harder to bring down?

## Approach

1. **Model the system.** The fault tree is defined in XML, including AND, OR, cold spare (CSP) and functional dependency (FDEP) gates. Each basic event has a repair time and costs.
2. **Set up the game.** Red and Blue take turns in a custom PettingZoo environment. Each agent sees the state of all events and picks one event or "No Action". Both have a limited budget, invalid actions are masked, and a game has a limit of 40 steps.
3. **Train the agents.** Each agent has its own Double Deep Q-Network with separate value and advantage streams, experience replay, a target network, Huber loss and gradient clipping. Training runs for 100,000 games.
4. **Find the critical events.** The trained agents play evaluation games. The events Red uses most, and the improvement potential of each event, show which components matter.
5. **Redesign and compare.** The critical events are strengthened, both agents are retrained on the new tree, and the outcomes are compared.

The game is framed as zero-sum. In the code the rewards are shaped for each agent: Red gets +10 for a system failure, while Blue gets +100 for keeping the system alive until the step limit and -10 when it is down.

## Project Overview

<img src="docs/images/project-overview.png" width="800" alt="Project overview: train on the original fault tree, analyze the games, redesign the tree, retrain and compare"/>

## Lower Dimensional DFT

The original fault tree with 12 basic events.

<img src="docs/images/original-dft.png" width="800" alt="Original fault tree with 12 basic events"/>

## Higher Dimensional DFT

The redesigned fault tree with 16 basic events. Dashed outlines mark what changed.

<img src="docs/images/redesigned-dft.png" width="800" alt="Redesigned fault tree with redundant events C, E, I and L"/>

| Change | Events |
|---|---|
| Redundancy: two components that must both fail | C, E, I, L |
| Can only fail after another component has failed | F (after I01), K (after L02) |
| Adjusted repair time or costs | D, F, J |

## Simulated Fault Propagation in the Lower Dimensional DFT

Red nodes have failed, blue nodes are under repair, green nodes work.

<img src="results/ld_dft/ld_fault_propagation_animation.gif" width="800" alt="Animation of faults spreading through the original fault tree and being repaired"/>

## Simulated Fault Propagation in the Higher Dimensional (Improved) DFT

<img src="results/hd_dft/hd_fault_propagation_animation.gif" width="800" alt="Animation of faults spreading through the redesigned fault tree and being repaired"/>

## Results

| Blue agent win rate | Original tree | Redesigned tree |
|---|---|---|
| **Evaluation, equal budgets** | **1.2%** | **6.6%** |
| Evaluation, Blue has 20% more budget than Red | 3.0% | 19.0% |
| During training | 5.6% | 22.4% |

- **Critical events:** Red mostly attacked C, D, E, F, I and J. The improvement potential analysis added K and L, which Red used less often but which sit at important points in the tree.
- **Estimated system reliability** rose from 37.2% to 39.2%, and to 44.5% when Blue also had the larger budget. This estimate is calculated from Red's win rate, so it is another view of the same result and not separate evidence.

<img src="results/ld_dft/improvement_potentials_event_usages_500games.png" width="700" alt="Improvement potential and number of Red agent attacks for each basic event"/>

*Original tree, 500 games: how often Red attacked each event (bars) and its improvement potential (dots).*

More plots are in [`results/`](results).

## Limitations

- Red still wins most games. Blue often chooses "No Action", so its policy has clear room for improvement.
- The fault tree is a prototype and not a real system.
- Redundancy, failure conditions and event parameters were changed together, so the gain cannot be assigned to redundancy alone.
- Evaluation is not seeded and dropout stays active, so win rates vary slightly between runs. Re-running the included agents for 5,000 games gives about 1.5% for the original tree and 6% for the redesigned one.

## Repository structure

```text
├── ddqn_improved.py             Train both agents
├── evaluation.py                Play evaluation games with the trained agents
├── ip_reliability_analysis.py   Improvement potential and reliability (original tree only)
├── sample_reliability.py        Analytical reliability check without agents (original tree only)
├── visualization_LD_dft.py      Animation for the original tree
├── visualization_HD_dft.py      Animation for the redesigned tree
├── model.xml                    Fault tree in use (same as model_HD.xml by default)
├── model_LD.xml                 Original tree (LD = lower dimensional)
├── model_HD.xml                 Redesigned tree (HD = higher dimensional)
├── src/                         Fault tree, game logic and PettingZoo environment
├── trained_agents/              Trained agents for both trees
├── results/                     Plots and animations for both trees
└── docs/                        Research report and diagrams
```

## How to run

You need Python 3.11. No GPU is required.

```bash
git clone https://github.com/ananthu3375/DFT-MARL-Analysis.git
cd DFT-MARL-Analysis
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run all scripts from the main folder.

| Task | Command | Notes |
|---|---|---|
| Evaluate | `python evaluation.py` | 5,000 games with the included agents, takes a few minutes. Win counts are printed at the end. |
| Visualize | `python visualization_HD_dft.py` | Saves a GIF in `results/hd_dft/`. Use `visualization_LD_dft.py` for the original tree. |
| Train | `python ddqn_improved.py` | 100,000 games, takes several hours. **Overwrites the `03_100K` agents in `trained_agents/`.** |

### Use the original tree

By default everything runs on the redesigned tree. To switch:

1. Copy `model_LD.xml` over `model.xml`.
2. In `evaluation.py`, change the agent names from `03_100K` to `2_100K`.

These two scripts then work as well:

```bash
python ip_reliability_analysis.py   # plays the evaluation games first
python sample_reliability.py
```

To go back, run `git checkout -- model.xml evaluation.py`.

## Report

The [full report](docs/dft-marl-research-report.pdf) (67 pages, December 2024) covers the theory, the reward design, all event usage plots and the earlier model versions.

## Related work and acknowledgements

This project builds on earlier code by Mayank Jha for the fault tree game and its environment. My work was to improve the agents, train and evaluate them, analyze the games, and redesign the fault tree based on the results.

Supervisor: Joachim Grimstad, M.Sc. Examiner: Jun.-Prof. Dr.-Ing. Andrey Morozov.

Publications from the same research group on this topic:

- J. Grimstad and A. Morozov, "Adversarial Multi-Agent Reinforcement Learning for Fault-Tolerant Design of Complex Systems", ESREL 2023. [doi:10.3850/978-981-18-8071-1_P375-cd](https://doi.org/10.3850/978-981-18-8071-1_P375-cd)
- M. Jha, A. Chulliyat Jose, J. Grimstad and A. Morozov, "Dynamic Fault Tree Games and Reinforcement Learning for System Reliability", IMECE 2024. [doi:10.1115/IMECE2024-145309](https://doi.org/10.1115/IMECE2024-145309)

## License

This repository is shared as a portfolio and research project. It has no open-source license, so please ask before reusing the code or the report.
