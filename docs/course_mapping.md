# Course Mapping — 9 Agents, 9 AI Topics

This project uses **nine firing agents**, one per course topic. Each agent
lives in its own short file, has a clear textbook name, and is selectable in
the GUI, the console demo and the experiment runner.

| # | Agent | Course week | Topic | Algorithm in the project | Main file | Method option |
|---|---|---|---|---|---|---|
| 1 | **SEARCH** | Weeks 2–3 | Search | BFS, DFS, UCS, A* over the board graph | `battleship/search_agent.py` | `bfs`, `dfs`, `ucs`, `astar` (default) |
| 2 | **GAME** | Weeks 4–5 | Game theory | Minimax / expectiminimax / alpha-beta on a depth-2 game tree | `battleship/game_theory_agent.py` | `minimax`, `expectiminimax`, `alphabeta` (default) |
| 3 | **LP** | Weeks 5 & 11 | Linear programming | Zero-sum hide-and-seek game solved with a pure-Python simplex | `battleship/lp_agent.py`, `battleship/simplex.py` | — |
| 4 | **BAYES** | Week 6 | Probability / Bayesian networks | Belief vector over hidden states, Bayes measurement update only | `battleship/bayes_agent.py` | — |
| 5 | **HMM** | Week 7 | Hidden Markov models | Bayes update + forward prediction through the enemy transition model | `battleship/hmm_agent.py` | — |
| 6 | **QL** | Week 8 | MDP / reinforcement learning | Abstract MDP, epsilon-greedy tabular Q-learning over four tactics | `battleship/qlearning_agent.py` | — |
| 7 | **CSP** | Week 10 | Constraint satisfaction | AC-3 arc consistency + backtracking with MRV and LCV | `battleship/csp_agent.py` | — |
| 8 | **LOGIC** | Week 12 | Propositional / FOL logic | CNF knowledge base over ship placements, unit propagation + DPLL entailment queries | `battleship/logic_agent.py` | — |
| 9 | **GA** | Week 14 | Genetic algorithms | Evolving weights for a three-feature cell heuristic | `battleship/ga_agent.py` | — |

Fuzzy logic is intentionally **not** part of the project.

---

## 1. SEARCH — BFS / DFS / UCS / A*

* **Course idea:** treat the board as a graph where each cell is a node and
  up/down/left/right neighbours are edges.
* **In the game:** the agent builds a search order from a start cell (or from
  the last hit/reveal) and fires at the first unshot cells in that order.
* **Methods:**
  * `bfs` — queue, uninformed;
  * `dfs` — stack, uninformed;
  * `ucs` — priority queue by step cost;
  * `astar` — A* with Manhattan distance to the last contact as `h(n)`.
* **Try it:**
  ```bash
  python -m battleship.play --agent SEARCH --agent-method bfs --enemy E1 --seed 3
  python -m battleship.play --agent SEARCH --agent-method astar --enemy E1 --seed 3
  ```

## 2. GAME — Minimax / Expectiminimax / Alpha-Beta

* **Course idea:** two-player adversarial decision making.
* **In the game:** MAX (us) picks a candidate cell; MIN (the enemy) picks one
  of its legal movement actions. Leaves score immediate expected hit
  probability plus a discounted best next-shot probability.
* **Methods:**
  * `minimax` — enemy chooses the worst-case action;
  * `expectiminimax` — enemy actions and reveal are chance nodes weighted by
    probability;
  * `alphabeta` — minimax with alpha-beta pruning (default).
* **Try it:**
  ```bash
  python -m battleship.play --agent GAME --agent-method minimax --enemy E2 --seed 3
  ```

## 3. LP — Mixed Strategy via Simplex

* **Course idea:** linear programming and zero-sum matrix games.
* **In the game:** row player (us) chooses a cell, column player (adversary)
  chooses the most probable ship placements. The payoff is 1 if the cell
  covers the placement. The maximin mixed strategy is solved via a linear
  program and sampled for the salvo.
* **Implementation:** pure-Python simplex in `battleship/simplex.py` (no
  `scipy` dependency).
* **Try it:**
  ```bash
  python -m battleship.play --agent LP --enemy E1 --seed 3
  ```

## 4. BAYES — Bayesian Network Filter

* **Course idea:** probability and Bayesian belief updating.
* **In the game:** one probability per hidden state `(head, heading)`. The
  measurement update removes states covering misses, keeps states covering
  hits, collapses on a reveal, and normalises.
* **Key simplification:** **no prediction step** — the ship is assumed to stay
  where it was. This isolates the Bayes update (compare with HMM, which adds
  motion prediction).

## 5. HMM — Hidden Markov Forward Algorithm

* **Course idea:** hidden Markov models, forward filtering.
* **In the game:** Bayes measurement update **plus** prediction step
  `belief_next[s'] = Σ_s belief[s] Σ_a P(a | s) [next(s,a) = s']`, using the
  same `action_probabilities` rule as the real enemy. Mode B radar is an extra
  likelihood update.
* **Mismatch experiment:** `HMM@E0`, `HMM@E1`, `HMM@E2` assume a different
  enemy model from the real one.
* **Try it:**
  ```bash
  python -m battleship.play --agent HMM --enemy E2 --seed 3
  python -m battleship.play --agent HMM --assumed-enemy E0 --enemy E2 --seed 3
  ```

## 6. QL — MDP and Q-Learning

* **Course idea:** Markov decision processes and reinforcement learning.
* **In the game:**
  * **state:** seen-contact flag, last-salvo-hit flag, entropy bucket, turns
    since last hit;
  * **actions/tactics:** greedy belief cell, fire around contact, parity
    sweep, random exploration;
  * **reward:** `+3` per hit, `-0.2` per miss, `+1` for a reveal;
  * **policy:** epsilon-greedy tabular Q-learning.
* **Training:** `python -m battleship.qlearning_agent --train` writes
  `results/q_table.json`; the agent loads these learned values.

## 7. CSP — AC-3 / MRV / LCV

* **Course idea:** constraint satisfaction problems.
* **In the game:**
  * variables `H` (head) and `T` (tail);
  * domains: cells not observed as misses;
  * constraint: `H` and `T` adjacent and covering every hit cell.
* **Algorithm:** AC-3 removes unsupported domain values; backtracking finds
  all consistent placements using MRV (minimum remaining values) and LCV
  (least constraining value). Cells supported by the most placements are
  fired at.

## 8. LOGIC — Propositional / First-Order Knowledge Base

* **Course idea:** logic, knowledge bases, inference and entailment.
* **In the game:** one propositional variable `P_e` per 2-cell placement `e`
  (in FOL: `Placement(head, tail)` with `Adjacent(head, tail)`). Misses add
  `¬P_e` clauses, hits keep placements covering every hit, and at least one
  placement must be true.
* **Inference:** a small DPLL SAT solver with unit propagation asks
  `possible(cell)` (KB satisfiable with a covering placement) and
  `entailed(cell)` (KB unsatisfiable without one). Entailed cells are fired
  first, then cells in the most remaining placements.

## 9. GA — Genetic Algorithm Heuristic

* **Course idea:** evolutionary algorithms — selection, crossover, mutation.
* **In the game:** the chromosome is a weight vector for three explainable
  cell features: `prior` (uniform placement coverage), `contact` (closeness
  to the last hit/reveal), and `parity` (checkerboard). Fitness is negative
  mean shells over seeded games.
* **Operators:** tournament selection, arithmetic crossover, Gaussian
  mutation, elitism.
* **Training:** `python -m battleship.ga_agent --train` evolves and saves
  weights to `results/ga_genome.json`; the agent loads the saved genome and
  falls back to `(0.55, 0.35, 0.10)` if the file is absent.

---

## Shared game interface

Every agent implements the same two-method protocol in `battleship/agent_base.py`:

```python
class Agent:
    def choose_salvo(self) -> list[int]: ...  # exactly k distinct cells
    def observe(self, obs: Observation) -> None: ...
```

`battleship/agents.py` is a small factory (`make_agent`) that builds the
chosen agent from a `Config`. The GUI, console demo (`play.py`), experiment
runner (`experiments.py`) and failure analysis all use the same factory.

## GUI agent cards

The **Agents** page in the GUI shows all nine agents with their week badge and
topic label; the **Settings / Mission Control** drawer has an agent dropdown,
a method dropdown for SEARCH/GAME, an HMM-only assumed-model dropdown, and a
short "What is this agent doing?" explanation of the live agent status.

## Results mapping

The experiment outputs in `results/` compare all nine agents against the
three enemies (`E0` Drifter, `E1` Dodger, `E2` Cautious) in Mode A and Mode B.
See `README.md` §9 for the tables and §8 for the commands.
