# Battleship AI with an Evading Enemy Ship

A complete, reproducible Python project for hunting a hidden 2-cell ship that
evades after every salvo.  The project is organised around the **nine AI
course topics**, with one clearly named firing agent per topic:

* a **headless game engine** (pure rules, independent RNG streams, no GUI
  coupling),
* **three enemy movement models** (`E0`, `E1`, `E2`) sharing one action
  probability function with the agents' belief filter,
* **nine syllabus agents** — `SEARCH`, `GAME`, `LP`, `BAYES`, `HMM`, `QL`,
  `CSP`, `LOGIC`, `GA` — each in its own small, readable module,
* a **multiprocessing experiment runner** producing CSV tables and figures,
* a **failure-analysis script** (wrong assumed model, HMM movement models,
  belief collapse after repeated misses, value of the rare reveal),
* a **bright high-contrast Tkinter GUI** designed for projectors (large
  readable grid, symbol + label cues, belief heatmap, live entropy chart,
  agent cards with week/topic badges, Settings drawer) and a **console demo**.

See [`docs/course_mapping.md`](docs/course_mapping.md) for the detailed
week-by-week mapping of each agent to the syllabus.

Every tunable parameter lives in the frozen dataclass
`battleship.config.Config`, shared by the CLI, the experiment runner and the
GUI.

---

## 1. Installation

Requirements: Python 3.10+ (developed on 3.13), `numpy`, `matplotlib`,
`pytest`; Tkinter for the GUI only.  Pillow is optional and only used to scale
the ship PNG logo smoothly (Tk falls back to `tk.PhotoImage` when Pillow is
absent).  The LP agent uses its own pure-Python simplex solver — **SciPy is not
required**.

```bash
pip install -r requirements.txt
# Debian/Ubuntu GUI dependency (Tkinter is in the stdlib, the Tk bindings are not):
sudo apt-get install python3-tk
# Optional, sharper ship logo scaling:
pip install pillow
```

The experiments and console demo work without Tkinter and without a display.
`python -m battleship.gui` checks for Tk/display and prints a friendly
message (exit code 0) if no display is available.

---

## 2. Project layout

```
battleship/
  config.py            frozen Config dataclass + shared parsing helpers
  geometry.py          headings, reference slow transition oracle, neighbours
  transitions.py       vectorised O(n^2)-state transition tables (cached, read-only)
  enemies.py           shared action_probabilities(), belief propagation, radar
  game.py              headless Game engine + TurnOutcome / Observation + RNG streams
  agent_base.py        Agent interface + belief helpers + top-k cell selection
  search_agent.py      SEARCH — BFS / DFS / UCS / A*
  game_theory_agent.py GAME   — Minimax / Expectiminimax / Alpha-Beta
  simplex.py           pure-Python simplex solver for zero-sum games
  lp_agent.py          LP     — mixed strategy via simplex
  bayes_agent.py       BAYES  — Bayesian network / Bayes filter (no prediction)
  hmm_agent.py         HMM    — HMM forward filtering (Bayes + prediction)
  qlearning_agent.py   QL     — MDP + tabular Q-learning over four tactics
  csp_agent.py         CSP    — AC-3 + backtracking with MRV and LCV
  logic_agent.py       LOGIC  — propositional CNF KB + DPLL entailment
  ga_agent.py          GA     — genetic algorithm evolving a cell-heuristic
  agents.py            make_agent() factory + parse_agent_spec() + exports
  match.py             Match coordinator (game + agent + timing) and play_game()
  metrics.py           mean/std/95% CI, Wilson interval, entropy, summaries
  experiments.py       multiprocessing runner for Experiments 1 & 2 (CSV/plots)
  failure_analysis.py  focused failure-mode experiments and report
  plots.py             matplotlib/Agg figures from the result CSVs
  play.py              console demo  (python -m battleship.play ...)
  gui.py               Tkinter GUI  (python -m battleship.gui)
tests/                 pytest suite (engine, agents, experiments, GUI, console)
results/               generated CSVs, PNG figures, failure_analysis.txt,
                       ga_genome.json, q_table.json
assets/
  ship_transparent.png background-removed ship artwork (original colours)
  ship_light.png       light/silver ship variant
  source/              original uploaded ship and dashboard reference images
design/
  overview.html        original static dashboard mockup (visual reference)
docs/
  course_mapping.md    9 agents mapped to course weeks/topics/algorithms
  screenshots/
    gui_dashboard.png  live Tkinter dashboard screenshot (bright theme)
requirements.txt
README.md
```

---

## 3. Game rules and model

### 3.1 Board and hidden state

* Board: `n x n` (default `n = 10`), cells indexed `row * n + col`.
* Ship: two adjacent cells, a **head** and a **tail**.  A hidden state is
  `s = head_cell * 4 + heading`, with headings `0=N, 1=E, 2=S, 3=W` and
  vectors `(-1,0), (0,1), (1,0), (0,-1)`.  The tail is `head - direction`.
* There are `4*n^2` states in total (one belief entry per state) and
  `4*n*(n-1)` valid states (both cells on the board).
* Ship HP is `ship_hp` (default 3).  Every turn the agent fires a salvo of
  `k = 3` distinct cells.  Each shell that lands on the head **or** tail deals
  1 damage (so a salvo deals at most 2 damage).  The ship sinks at HP 0.

### 3.2 Turn order

1. Resolve the salvo against the ship's **pre-move** state (damage, HP).
2. The enemy remembers the salvo (most recent first, at most 3 salvos).
3. Reveal coin flip: with probability `reveal_p` (default `1/30`) the
   **pre-move** hidden state is revealed.
4. If the ship sunk, the game ends (`"sunk"`); no enemy move or radar.
5. If `turn >= max_turns` (default 60), the game ends (`"limit"`); no move
   or radar.  A failure is charged `max_turns * k` shells in reports.
6. Otherwise the enemy samples one legal action from the shared
   `action_probabilities` function:
   * **forward**: head moves 2 cells along the current heading (tail follows);
   * **left / right**: pivot around the head then move 2 cells along the new
     heading;
   * **backward**: head moves 1 cell towards the tail (optional, disabled by
     default via `allow_backward=False`).
   An action is illegal if the final two cells leave the board; illegal
   actions get probability 0 and are never sampled.
7. **Mode B** additionally draws a radar report about the post-move head:
   the true head with probability `radar_p` (default 0.7), otherwise a
   uniformly random in-board neighbour of the true head.

### 3.3 Observation modes

* **Mode A**: hit/miss flags for the salvo plus the rare reveal.
* **Mode B**: Mode A plus the noisy radar report after the ship moves.

Among the nine agents, **HMM** explicitly uses the Mode-B radar likelihood in
its forward update.  The other agents keep their course-topic focus and ignore
the radar report, so their Mode-B numbers equal Mode-A numbers; Mode B
therefore highlights the value of adding radar to the HMM filter.  (Mode B is
an engine/CLI/experiment option; the GUI runs Mode A only.)

### 3.4 Seeding and reproducibility

Game `i` (`game_index`) of an experiment with base seed produces five
independent RNG streams from `np.random.SeedSequence([seed, i]).spawn(5)`:

| stream | purpose |
|---|---|
| 0 | initial ship state |
| 1 | enemy movement sampling |
| 2 | radar accuracy / neighbour draw (Mode B) |
| 3 | reveal coin flip (every salvo) |
| 4 | agent randomness (ties, search/random choices, GA/LP sampling) |

The environment streams do not depend on how an agent uses stream 4, so every
agent faces the **same initial ship and the same enemy/radar/reveal
randomness** for a given `game_index`.  This also makes paired comparisons
(for example `reveal_p = 0` vs `1/30`) exact in the game index.

---

## 4. Enemy models (one shared rule)

The function `battleship.enemies.action_probabilities(tables, enemy, memory)`
is the single source of truth.  It is called both by the engine (to sample the
ship's move) and by predictive agents (HMM, GAME, LP) to predict the next
hidden state.

* **E0 Drifter** — uniform over legal actions; no memory.
* **E1 Dodger** — looks at the most recent salvo.  For each state, score =
  `min Manhattan distance(head, salvo cells) + min Manhattan
  distance(tail, salvo cells)`.  It picks (uniformly among ties) the legal
  action whose *resulting* state has the largest score, with probability
  0.75, and a uniformly random legal action with probability 0.25.
* **E2 Cautious** — same greedy rule over the last **3** salvos, with
  exploration probability 0.15.
* If memory is empty (no salvo yet), all enemies move uniformly.

For speed, the full `(S, 4)` probability table is cached per
`(tables, enemy, memory)` and marked read-only; a small scalar path computes
the environment's single row and reuses the cached table when a predictive
agent has already computed it.

---

## 5. Agents (one per course topic)

All agents implement `choose_salvo() -> list[int]` (exactly `k` distinct
legal cells) and `observe(obs)`, and are created through
`battleship.agents.make_agent(config, tables, rng)`.  `HMM@Ex` notation selects
an assumed model for mismatch experiments.

### SEARCH — BFS / DFS / UCS / A*

The board is a graph: cells are nodes, up/down/left/right neighbours are
edges.  The agent builds a search order from its start cell (or last contact)
and fires at the first unshot cells in that order.  Selectable methods via
`Config.agent_method`:

* `bfs` — queue (uninformed);
* `dfs` — stack (uninformed);
* `ucs` — priority queue by step cost (uninformed);
* `astar` — A* with Manhattan distance to the last hit/reveal as `h(n)`
  (default, informed).

### GAME — Minimax / Expectiminimax / Alpha-Beta

Keeps a probability distribution over hidden states and evaluates candidate
shots with a small depth-2 game tree: **MAX** (us) chooses a cell, **MIN**
(the enemy) chooses a legal movement action to minimise the value of our next
shot.  Leaf value = immediate expected hit probability + discount × best next
expected hit probability.  Selectable methods:

* `minimax` — enemy chooses the worst action, no pruning;
* `expectiminimax` — enemy actions and reveal are chance nodes weighted by
  probability;
* `alphabeta` — minimax with alpha-beta pruning of MIN branches (default).

### LP — Mixed Strategy via Simplex

Solves a small zero-sum hide-and-seek game every turn: row player (us) picks a
cell, column player (adversary) picks the actual ship placement among the most
probable states; payoff is 1 when the cell covers the placement and 0
otherwise.  The maximin mixed strategy is transformed into a linear program
and solved with the pure-Python simplex in `battleship/simplex.py`; the agent
samples `k` cells from that strategy.

### BAYES — Bayesian Network Filter

Stores one probability per hidden state `(head cell, heading)` (uniform over
valid states initially).  Every turn it fires the `k` cells with the highest
marginal probability, then applies Bayes' rule:

* a miss zeroes every state covering a missed cell;
* a hit keeps only states covering every hit cell;
* a reveal collapses the belief onto the single revealed state;
* the result is normalised, resetting to uniform if nothing remains.

There is **no prediction step** — the ship is assumed to stay where it was.
This isolates the Bayes measurement update as a clean Week-6 demonstration.

### HMM — Hidden Markov Forward

The full forward filter: the same Bayes measurement update **plus** a
prediction step pushing the belief through the assumed enemy movement model
`new[s'] = Σ_s belief[s] Σ_a P(a | s) [next(s,a) = s']`.  The environment and
the agent share the same `action_probabilities` rule, so the matched model is
exact.  Mode-B radar adds a likelihood update.  An assumed model
`assumed_enemy` / `HMM@Ex` lets the user test a wrong model, with the label
suffix shown only when assumed differs from real.

### QL — MDP and Q-Learning

Views the game as a small Markov Decision Process:

* **state (abstracted):** seen-contact flag, last-salvo-hit flag, entropy
  bucket, turns since last hit;
* **actions/tactics:** 0 = fire most probable cells, 1 = fire around last
  contact, 2 = parity sweep, 3 = random exploration;
* **reward:** `+3` per hit, `-0.2` per miss, `+1` for a reveal;
* **policy:** epsilon-greedy tabular Q-learning.

A small Bayesian filter supplies cell probabilities for the greedy tactic.
Each match copies its starting Q-table for determinism; `train()` merges
learned values into the shared table and saves `results/q_table.json`
(`python -m battleship.qlearning_agent --train --games 300 --enemy E1
--n 10 --k 3`).  The agent loads the saved table if present.

### CSP — AC-3 / MRV / LCV

Models the ship placement as a constraint satisfaction problem:

* variables `H` (head cell) and `T` (tail cell);
* domains: all board cells minus observed misses;
* binary constraint: `H` and `T` adjacent and covering every cell observed as
  a hit in the latest salvo.

AC-3 REVISE removes domain values with no compatible value in the other
domain; backtracking finds all consistent placements using **MRV** (minimum
remaining values) to pick the next variable and **LCV** (least constraining
value) to order values.  Cells are scored by how many consistent placements
contain them; the highest-support cells are fired at.

### LOGIC — Propositional / First-Order Knowledge Base

Encodes the board as a propositional CNF knowledge base:

* one Boolean variable `P_e` per 2-cell ship placement `e` (in First-Order
  Logic: `Placement(head, tail)` with axiom `Adjacent(head, tail)`);
* misses add unit clauses `¬P_e` for every placement covering the missed cell;
* hits keep placements covering every hit cell;
* a domain clause requires at least one placement to be true.

A small DPLL SAT solver with unit propagation answers per-cell queries:
`possible(cell)` (KB satisfiable with a placement covering the cell) and
`entailed(cell)` (KB unsatisfiable if no covering placement is true).
Entailed cells are fired first, then cells shared by the most remaining
placements.

### GA — Genetic Algorithm Heuristic

The chromosome is a weight vector for three easy-to-explain cell features:

* `prior` — probability a uniformly random placement covers the cell;
* `contact` — closeness to the last hit / revealed ship cell;
* `parity` — checkerboard parity preference.

The GA evolves weights by tournament selection, arithmetic crossover,
Gaussian mutation and elitism.  Fitness = negative mean shells over seeded
games.  The agent loads the evolved genome from `results/ga_genome.json`
(fallback `(0.55, 0.35, 0.10)`).  Train with
`python -m battleship.ga_agent --train --population 8 --generations 4 --games 4
--seed 12345 --n 8 --k 3 --enemy E1`.

### Belief helper shared by BAYES and HMM

Both belief agents store a probability vector over the `4*n^2` hidden states.
Decision rule: in **choose_salvo**, pick the `k` cells with the largest
marginal probability of containing the ship (`belief @ cover`), breaking exact
ties uniformly at random.  The shared helpers live in
`battleship/agent_base.py`.

---

## 6. Running tests

```bash
python3 -m pytest -q
```

Current result: **224 passed**.  The suite covers transition tables vs the
slow geometry oracle, config validation, enemy probability rules and sampling,
game rules (damage, reveal rate, radar accuracy, turn limit, determinism and
seeding), all nine agents and their algorithm helpers, metrics, experiment
task builders, CSV/plots smoke tests, failure-analysis helpers, console
output, GUI helper functions and (when a display is available) a live Tkinter
app smoke test.

---

## 7. Console demo and GUI

### Console

```bash
python3 -m battleship.play --agent HMM --enemy E2 --mode A --seed 3
python3 -m battleship.play --agent HMM --assumed-enemy E0 --enemy E2 --seed 3
python3 -m battleship.play --agent SEARCH --agent-method bfs --enemy E1 --seed 3
python3 -m battleship.play --agent GAME --agent-method minimax --enemy E2 --seed 3
```

Options include `--agent` (`SEARCH,GAME,LP,BAYES,HMM,QL,CSP,LOGIC,GA`),
`--agent-method` (`bfs/dfs/ucs/astar` for SEARCH,
`minimax/expectiminimax/alphabeta` for GAME), `--assumed-enemy` (HMM only),
`--enemy` (`E0,E1,E2`), `--mode` (`A,B`), `--seed`, `--n`, `--k`,
`--ship-hp`, `--max-turns`, `--reveal-p` (decimal or fraction like `1/30`),
`--radar-p`, `--allow-backward` and `--show-ship` (prints the hidden ship's
head/tail and heading for inspection).  The console prints the board after
every turn and a final win/loss + timing summary.

### GUI

```bash
python3 -m battleship.gui
```

![Battleship Command dashboard](docs/screenshots/gui_dashboard.png)

The GUI is a **bright, high-contrast command-centre dashboard** designed for
projectors: deep-navy icon sidebar, soft off-white canvas (`#eaf0f7`), white
cards, dark ink text, strongly saturated accessible accents (emerald, blue,
orange, red, purple), larger fonts and grid cells, and **symbols + labels**
instead of colour-only cues.  The ship artwork in `assets/` is used as the
sidebar logo, the mission-panel visual and an optional revealed-ship overlay.

* **Sidebar and top bar**: ship logo and working navigation icons —
  **Overview** (full dashboard), **Battle** (full-width board with enlarged
  grid, mission panel and controls), **Analytics** (full-width belief heatmap
  plus performance/outcomes/recent-turns strip), **Agents** (selectable roster
  cards for all nine syllabus agents + Human, each with a **week badge** and
  **topic label**, a short algorithm description, and a Mode A / reveal
  explainer) and **Settings** (toggles the Mission Control drawer).  The top
  bar has the page title with live subtitle, working search box (matches
  agents/enemies and pre-fills Mission Control), tracking/human/victory status
  pill, settings gear and **New game** button.
* **KPI cards**: Turn, Shells fired, Ship HP and Belief entropy, each with a
  contextual status tag, sub-caption and live sparkline; updated every turn.
* **Live engagement (left card)**: board canvas plus mission panel.  Latest
  salvos are red (hit) / grey (miss) with readable marks and older salvos
  fade progressively.  Amber outlines mark a reveal's pre-move head/tail and
  orange marks human-selected cells.  A **Reveal ship** toggle draws the ship
  over the two occupied cells, rotated to its heading (with a grid + arrow
  fallback when Pillow/image loading is unavailable).  The mission panel
  shows the agent name with a short description, a compact **“WHAT IS THIS
  AGENT DOING?”** explanation of the live agent status, status pill,
  enemy/reveal-p/last-decision/belief-states metrics, ship visual,
  salvo/HP/turn footer and always-visible **Reset**, **Undo**, **Step**,
  **Play/Pause** and **Fire** controls.
* **Undo**: restores the full game state from before the last turn (including
  a pending human salvo selection), or **Ctrl+Z**.  Cleared by **New game**
  and **Reset**.
* **Belief heatmap (right card)**: per-cell marginal probability for belief
  agents using a light-sky-to-deep-blue ramp, max-marginal read-out, gradient
  legend, plain-text symbol legend, **Heatmap** / **Reveal ship** toggles and
  a custom Tk canvas **Entropy over turns** area chart with a dashed
  uniform-prior reference line.  Human mode and non-belief agents show
  explanatory placeholders.
* **Bottom row**: **Agent performance** horizontal bars (Shells/Turns toggle)
  loaded from `results/exp1_main.csv` for the current enemy/mode, a
  current-run **Salvo outcomes** donut (misses, hits, reveals), and a
  **Recent turns** observation stream with the last salvo/reveal entries.
* **Mission Control drawer (Settings)**: toggled by the gear or Settings nav
  button (Esc closes).  The dashboard runs **Mode A only**.  Contains agent
  dropdown (all nine agents + `Human`), **agent method** dropdown (enabled
  for SEARCH and GAME), HMM-only assumed-model dropdown (`auto/E0/E1/E2`),
  enemy, spinboxes for `k / n / ship_hp / seed / max_turns`, an editable
  **Reveal probability** field defaulting to `1/30` (accepts decimals,
  fractions like `1/20`, `0`), a live description of the selected agent,
  a Mode A summary, backward checkbox, playback speed slider (30–800 ms/turn),
  New game/Reset/Undo/Step/Play-Pause buttons and game status.
* **Mode A & reveal probability**: **Mode A** gives hit/miss feedback on
  every salvo plus a rare pre-move reveal.  The **Reveal probability** field
  in Mission Control (and shown as **REVEAL PROB** in the mission panel)
  controls how often that reveal happens; press **New game** to apply a new
  value.
* **Human play mode**: choose `Agent = Human`, press **New game**, click `k`
  cells (orange outlines, click again to deselect), then press **Fire**.
* Play/Pause uses a non-blocking `root.after()` loop.  The GUI contains no
  game rules: it only builds a `Config`, owns a `Match`, draws its state and
  calls `Match.step()`.

---

## 8. Experiments

Headless, multiprocessing, deterministic and GUI-free:

```bash
python3 -m battleship.experiments --games 100 --sweep-games 50 --workers 2 --out results
```

The generated numbers in `results/` were produced with this command using
`--seed 12345` (default): **100 games** per Experiment-1 setting and **50 games**
per Experiment-2 sweep setting; the spatial-cost table always uses 120 games
per board size.  `--games` sets games per setting for Experiment 1 and by
default also for Experiment 2; `--sweep-games` overrides the sweep count.
`--only exp1|exp2|spatial` runs a part; `--skip-plots` omits figures; `--seed`
sets the base seed (default `12345`).

### Experiment 1 — main comparison and mismatch matrix

* **54 main settings**: nine agents × enemies `E0,E1,E2` × modes `A,B`.
* **18 mismatch settings**: `HMM` assuming `E0/E1/E2` against real
  `E0/E1/E2` in both modes (`HMM@Ex` when assumed differs from real).

Outputs: `results/exp1_main.csv`, `results/exp1_mismatch.csv`,
`results/exp1_games.csv` (per-game records: sunk, turns, shells, decision
time, belief entries, table memory), `results/belief_entropy.csv` (mean
belief entropy per turn for BAYES and HMM).

Reported statistics per setting: mean/std/95% CI of shells (failures charged
`max_turns * k`), median shells, mean turns, success rate with Wilson 95%
interval, decision time per turn and per game, belief entries and table
memory bytes.

### Experiment 2 — one-factor sweeps

22 sweep points × 3 agents (`HMM`, `QL`, `GA`) × 3 enemies = 198 settings
(Mode A except the radar sweep, which uses Mode B):

| sweep | values |
|---|---|
| `ship_hp` | 1, 2, 3, 4, 5 |
| `k` | 1, 3, 5 |
| `reveal_p` | 0, 1/30, 0.1, 0.2 |
| `allow_backward` | off, on |
| `n` | 8, 10, 12 |
| `radar_p` | 0.0, 0.5, 0.7, 0.9, 1.0 (Mode B) |

`results/exp2_sweeps.csv` stores all sweep results;
`results/balanced_summary.csv` ranks each sweep's points with a transparent
balanced criterion: for each point, average shells over enemies per agent,
pick the best agent, compute `improvement = 1 - best / average_other`,
`score = improvement * min(1, best_turns / 10)` (penalising trivially short
games), and qualify when best success ≥ 90 %, mean turns ≥ 8 and improvement
≥ 10 %; the highest-scoring qualifying point per sweep (fallback: highest
score) is marked `selected`.

**Spatial-cost growth** (`results/spatial_cost.csv`): board sizes
`n = 6, 8, 10, 12, 14, 16, 20`, table memory (states `4n²`, valid states
`4n(n-1)`, legal transitions, transition-table bytes, geometry bytes, total
bytes, belief bytes) and measured HMM vs E1 decision time per turn over 120
games per size.

### Figures (`results/*.png`)

* `shells_by_agent_enemy.png` — mean shells per agent for each enemy, Mode A/B
* `mismatch_matrix.png` — HMM assumed-vs-real enemy heatmaps
* `sweep_curves.png` — all Experiment-2 sweep curves (shells vs parameter)
* `decision_time.png` — decision time per turn and per game by agent
* `belief_entropy.png` — mean belief entropy per turn for BAYES/HMM × enemies × modes
* `spatial_cost.png` — table memory and HMM decision time vs board size
* `reveal_help.png` and `entropy_miss_streaks.png` — failure analysis figures

### Failure analysis

```bash
python3 -m battleship.failure_analysis --games 100 --workers 2 --out results
```

Reuses Experiment-1 CSVs if present (otherwise computes them) and writes:

1. `failure_mismatch.csv` — extra shells of each wrong assumed model vs the
   matched HMM row, for Mode A and B.
2. `failure_hmm_models.csv` — matched HMM vs `HMM@E0/E1/E2` against E2 in
   both modes.
3. `entropy_miss_streaks.csv`, `entropy_miss_streak_games.csv` +
   `entropy_miss_streaks.png` — belief entropy (bits) after 1, 2, ... up to
   15+ consecutive zero-damage turns for the two belief agents (BAYES and
   HMM) vs E2 in Mode A with `reveal_p = 0`, compared with uniform entropy
   `log2(4n(n-1))`.
4. `failure_reveal_help.csv` + `reveal_help.png` — paired per-game comparison
   of `reveal_p = 0` vs `1/30` for every one of the nine agents × enemy in
   Mode A with a 95 % CI on the shell saving.
5. `failure_analysis.txt` — short plain-text summary of all four analyses.

---

## 9. Results and findings

All numbers below were produced with the commands in Section 8
(`--games 100 --sweep-games 50 --workers 2 --seed 12345`; default
`n=10, k=3, ship_hp=3, max_turns=60, reveal_p=1/30`, Mode A unless stated).
Full pipeline output is in `results/`.

### 9.1 Experiment 1 — main comparison (mean shells, success rate)

**Mode A** (hit/miss + rare reveal), 100 games per setting:

| agent | vs E0 | vs E1 | vs E2 |
|---|---|---|---|
| SEARCH | 122.1 (72 %) | 157.4 (43 %) | 164.2 (29 %) |
| GAME | 35.7 (100 %) | 24.3 (100 %) | **23.5 (100 %)** |
| LP | 43.6 (99 %) | 29.3 (100 %) | 26.3 (100 %) |
| BAYES | 110.7 (82 %) | 119.8 (77 %) | 102.9 (87 %) |
| HMM | **34.8 (100 %)** | 25.4 (100 %) | 25.4 (100 %) |
| QL | 120.1 (79 %) | 122.2 (67 %) | 110.9 (86 %) |
| CSP | 113.1 (83 %) | 125.4 (73 %) | 111.5 (74 %) |
| LOGIC | 106.6 (81 %) | 116.8 (76 %) | 116.3 (72 %) |
| GA | 91.8 (88 %) | 105.6 (61 %) | 109.3 (60 %) |

* **GAME (expectiminimax/alpha-beta), HMM and LP are the strong agents.**
  GAME is best against E2 (23.5 shells) and essentially ties HMM against E1
  (24.3 vs 25.4), because both use the enemy movement model; HMM is best
  against the random drifter E0 (34.8 shells, 100 %).  LP solves a zero-sum
  mixed strategy and stays close behind (26.3–43.6 shells, 99–100 %).
* **Measurement-only BAYES struggles against an evading ship** (77–87 %
  success, 103–120 shells) because misses eliminate states without a
  prediction step re-spreading probability.  HMM's forward prediction is the
  difference between a useful filter and a near-baseline one.
* **Search, CSP, LOGIC, QL and GA are valid but weaker strategies.**  They
  do not model the enemy's movement; CSP/LOGIC do strong logical elimination
  of placements but degrade as misses accumulate; QL learns macro-tactics
  (greedy/contact/parity/random) but the tactical reward is sparse; GA uses a
  static three-feature heuristic.  SEARCH is the clearest baseline: a fixed
  search order works early but wastes shells after contact.

**Mode B** (radar added; only HMM consumes radar):

| agent | vs E0 | vs E1 | vs E2 |
|---|---|---|---|
| SEARCH, BAYES, QL, CSP, LOGIC, GA (radar ignored) | same as Mode A | same as Mode A | same as Mode A |
| GAME / LP (movement models, radar ignored) | 35.7 / 43.6 | 24.3 / 29.3 | 23.5 / 26.3 |
| **HMM** | **9.0 (100 %)** | **8.9 (100 %)** | **8.9 (100 %)** |

With the noisy post-move radar, HMM sinks the ship in about **9 shells (3
salvos, 100 % success)** against all three enemies.  Even a `radar_p = 0`
report is a uniformly random neighbour of the true head, which still localises
the ship to a small neighbourhood, so HMM gains massively from the extra
observation.

**Decision time and memory (n=10, average over enemies/modes):**

| agent | ms / turn | ms / game | belief entries |
|---|---|---|---|
| SEARCH | 0.34 | 17.07 | 0 |
| GAME | 3.12 | 29.26 | 0 |
| LP | 2.45 | 26.16 | 0 |
| BAYES | 0.48 | 17.48 | 400 (=4n²) |
| HMM | 0.82 | 5.06 | 400 |
| QL | 0.39 | 15.48 | 0 |
| CSP | 6.03 | 234.95 | 0 |
| LOGIC | 16.85 | 642.84 | 0 |
| GA | 0.53 | 17.88 | 0 |

The shared transition tables occupy 135,440 bytes (132.3 KiB) for `n=10`.
GAME and LP spend a few milliseconds per turn enumerating movement models /
solving a small LP; LOGIC is the slowest because it builds and queries a CNF
knowledge base each turn; BP-style belief agents and GA are sub-millisecond to
around a millisecond per turn.

### 9.2 Mismatch matrix — wrong assumed model (HMM, Mode A)

Mean shells with `+extra` relative to matched HMM in parentheses:

| assumed \ real | E0 | E1 | E2 |
|---|---|---|---|
| **E0** | 34.8 (matched) | 41.5 (+16.1) | 60.9 (+35.5, 95 %) |
| **E1** | 47.7 (+12.9) | 25.4 (matched) | 36.0 (+10.6) |
| **E2** | 48.5 (+13.7) | 36.6 (+11.2) | 25.4 (matched) |

Assuming a simpler movement model than reality is worse than the reverse:
assuming E0 against the cautious E2 costs **+35.5 shells** and drops success
to 95 %, whereas assuming E2 against E0 costs +13.7 shells.  In Mode B the
mismatch penalty is essentially gone (8.88–9.09 shells across the matrix)
because the radar report dominates the update.  See
`results/mismatch_matrix.png` and `results/failure_hmm_models.csv`.

### 9.3 Effect of ship HP and other sweeps

**Ship HP** (HMM, QL, GA averaged over E0/E1/E2, 50 games each):

| ship_hp | HMM shells (success, turns) | QL shells (success) | GA shells (success) |
|---|---|---|---|
| 1 | 20.3 (100 %, 6.8) | 46.9 (100 %) | 32.7 (97 %) |
| 2 | 24.1 (100 %, 8.0) | 79.9 (95 %) | 60.7 (91 %) |
| 3 | 26.8 (100 %, 8.9) | 115.7 (81 %) | 90.0 (77 %) |
| 4 | 28.8 (100 %, 9.6) | 139.3 (61 %) | 113.5 (65 %) |
| 5 | 31.0 (100 %, 10.3) | 156.7 (43 %) | 138.9 (47 %) |

* **HMM is nearly insensitive to HP**: each extra HP costs about 2–3 extra
  shells on average while success stays 100 %.  **QL and GA fall off a cliff**
  as HP rises (success drops to 43 % / 47 % at HP 5): without motion
  prediction they run out of turns and converge to the failure charge.

Other Experiment-2 findings (`results/exp2_sweeps.csv`,
`results/sweep_curves.png`):

* **Salvo size k** (HMM shells / mean turns): `k=1`: 21.8 / 21.8 (97 %);
  `k=3`: 26.8 / 8.9 (100 %); `k=5`: 33.5 / 6.7 (100 %).  Larger salvos cost
  more shells but finish in fewer turns; QL/GA success at `k=1` is only
  15 % / 11 %.
* **Reveal probability** (HMM average shells over enemies): `p=0`: 32.5;
  `1/30`: 26.8; `0.1`: 22.8; `0.2`: 19.0 (100 % success at every p).  QL is
  almost flat (115.6 → 109.6), while GA improves from 97.0 to 71.0 at p=0.2
  because GA uses revealed contacts as its anchor.
* **Backward moves on**: HMM gets slightly worse (29.2 vs 26.8 shells, 100 %
  success); QL improves (101.6 vs 115.7) and GA gets slightly worse (97.1 vs
  90.0).  Backward moves change the reachable states and the predictive model
  can handle them, at the cost of a larger state space.
* **Board size n**: HMM 23.7 / 26.8 / 37.6 shells for n=8/10/12 (100 %
  success); QL 84.7 / 115.7 / 140.5; GA 86.4 / 90.0 / 117.1.
* **Radar accuracy radar_p** (Mode B, HMM shells): 0.0: 9.5; 0.5: 9.1;
  0.7: 9.0; 0.9: 8.8; 1.0: 8.8.  QL and GA are unchanged because they ignore
  radar.  Radar accuracy gives quickly diminishing returns because even an
  inaccurate report localises the ship to a small neighbourhood.
* **Balanced-settings summary** (`results/balanced_summary.csv`): using the
  documented criterion the selected point per sweep is `ship_hp=5`, `k=3`,
  `reveal_p=0`, `allow_backward=on`, `n=12` and `radar_p=0.0`.  The radar
  sweep has mean turns < 8 at every point, so no radar point qualifies under
  the non-triviality rule and the fallback reports the highest raw score
  (`radar_p=0.0`); see the `qualifies` column.
* **Spatial cost** (`results/spatial_cost.csv`):

| n | states 4n² | valid states | table bytes | KiB | HMM ms/turn | HMM ms/game |
|---|---|---|---|---|---|---|
| 6 | 144 | 120 | 27,280 | 26.6 | 0.62 | 3.33 |
| 8 | 256 | 224 | 66,176 | 64.6 | 0.58 | 4.51 |
| 10 | 400 | 360 | 135,440 | 132.3 | 0.70 | 5.97 |
| 12 | 576 | 528 | 248,896 | 243.1 | 1.01 | 11.51 |
| 14 | 784 | 728 | 423,440 | 413.5 | 0.95 | 12.84 |
| 16 | 1024 | 960 | 679,040 | 663.1 | 2.17 | 30.80 |
| 20 | 1600 | 1520 | 1,528,640 | 1492.8 | 5.86 | 117.62 |

  The belief vector grows as `4n²`; the dense cover and distance tables grow
  as `O(n⁴)` bytes (26.6 KiB → 1.49 MiB from n=6 to n=20), and HMM decision
  time per turn grows from about 0.6 ms to 5.9 ms.

### 9.4 Failure-mode analysis

Written to `results/failure_analysis.txt` plus the dedicated CSVs/plots.

1. **Wrong assumed model** — see the mismatch matrix in §9.2: the biggest
   penalty is `HMM@E0` against real E2 (+35.5 shells, success 95 %).
2. **HMM movement models vs E2** (`results/failure_hmm_models.csv`, 100
   games): matched `HMM` 25.4 shells (8.5 turns, 100 %); `HMM@E1` 36.0 shells
   (12.0 turns, 100 %); `HMM@E0` 60.9 shells (20.3 turns, 95 %).  In Mode B:
   8.9 / 8.9 / 9.1 shells respectively.
3. **Belief entropy after repeated misses (Mode A, `reveal_p=0`, BAYES/HMM vs
   E2)** — with only misses and no reveals/hits, the two belief designs behave
   differently:
   * **BAYES** (measurement only) starts at 8.44 bits after 1 miss and drops
     monotonically to **6.15 bits** after 15+ misses (about 72 % of the
     8.49-bit uniform prior over 360 valid states).  Elimination narrows the
     belief, but with no prediction step the ship can easily move outside the
     surviving states, and when all are invalidated the belief resets to
     uniform.
   * **HMM** (with forward prediction) starts lower (6.04 bits after 1 miss),
     rises to a peak of **7.13 bits at 5 misses** (84 % of uniform), then
     settles around **6.85 bits** at 15+ misses (81 %).  Each turn re-spreads
     probability over reachable next states, keeping uncertainty alive.
   See `results/entropy_miss_streaks.png`.
4. **Value of the 1-in-30 reveal** (100 paired games per agent × enemy,
   Mode A, positive = fewer shells; 95 % CI on the paired saving;
   `success` is no-reveal → with-reveal):

| agent | avg saving | vs E0 | vs E1 | vs E2 | success E0 / E1 / E2 |
|---|---|---|---|---|---|
| SEARCH | -0.3 | -2.3 [-8.7, +4.1] | -0.3 [-5.7, +5.1] | +1.6 [-4.7, +7.9] | 76→72% / 47→43% / 31→29% |
| GAME | **+5.9** | +12.3 [+7.1, +17.5] | +3.7 [+1.4, +6.1] | +1.8 [+0.7, +2.9] | 99→100% / 100→100% / 100→100% |
| LP | **+7.9** | +16.0 [+9.7, +22.4] | +4.7 [+1.6, +7.7] | +3.1 [+1.5, +4.8] | 97→99% / 100→100% / 100→100% |
| BAYES | -1.0 | +4.2 [-4.2, +12.6] | -6.8 [-16.5, +2.9] | -0.2 [-7.2, +6.7] | 75→82% / 81→77% / 83→87% |
| HMM | **+5.9** | +12.2 [+7.5, +16.9] | +4.0 [+1.9, +6.1] | +1.6 [+0.6, +2.5] | 99→100% / 100→100% / 100→100% |
| QL | -3.3 | -1.2 [-10.5, +8.0] | -7.5 [-16.5, +1.5] | -1.1 [-9.4, +7.2] | 74→79% / 73→67% / 83→86% |
| CSP | -1.2 | +3.8 [-4.6, +12.3] | -6.2 [-14.9, +2.4] | -1.2 [-9.3, +6.9] | 78→83% / 76→73% / 74→74% |
| LOGIC | -1.3 | +1.5 [-5.5, +8.6] | -5.2 [-13.7, +3.2] | -0.3 [-8.8, +8.2] | 82→81% / 74→76% / 73→72% |
| GA | +5.7 | +6.6 [-0.9, +14.1] | +4.9 [-3.7, +13.4] | +5.5 [-2.6, +13.7] | 85→88% / 62→61% / 53→60% |

   **Reveal helps the agents that already predict movement.**  GAME, LP and
   HMM save shells against all three enemies with 95 % CIs above zero —
   biggest against the random drifter E0 (+12.2 to +16.0 shells), where a
   revealed position constrains a large uniform belief.  GA also benefits
   (+4.9 to +6.6 shells, though its CIs include zero).  SEARCH, BAYES, QL,
   CSP and LOGIC show no reliable gain from rare reveals (savings near zero or
   negative, CIs spanning zero); the occasional extra hit does not change
   their elimination/search strategy enough to offset game-to-game noise.
   The per-setting CSV is `results/failure_reveal_help.csv`; the plot is
   `results/reveal_help.png`.

---

## 10. Design notes / viva talking points

* **Single parameter object**: every rule and experiment knob is a field of
  the frozen `Config`; the CLI, experiments and GUI all construct it and
  validation is centralised in `Config.__post_init__`.
* **Game logic is separated from presentation**: `Game` knows nothing about
  agents or Tk; `Match` coordinates game + agent + timing; the GUI/console
  only read public fields and call `Match.step()`.
* **One enemy rule shared by environment and inference**:
  `action_probabilities` is the only implementation of the movement law.  The
  environment evaluates one row, predictive agents build the full table; a
  test asserts they agree to machine precision for all enemies and memories.
* **Each agent is a small textbook module**: one file per course topic, short
  step comments and pure helpers that can be explained and unit-tested
  independently.  `agents.py` only dispatches.
* **Why GAME, LP and HMM are strongest**: they explicitly use the enemy
  movement model (`GAME` in a depth-2 game tree, `LP` in a zero-sum
  hide-and-seek LP, `HMM` in Bayes + forward prediction).  `BAYES` has the
  measurement update but no motion model, and the remaining agents focus on
  their own course algorithms without modelling enemy movement.
* **Why HMM@E0 is the worst mismatch**: assuming uniform random movement
  against cautious E2 (which flees the last three salvos) ignores the strongest
  signal in the game; the forward filter then places mass on states the real
  enemy will never reach.  The reverse mismatch is milder.
* **Why HMM dominates Mode B**: the radar is an extra likelihood that
  collapses the belief to a tiny neighbourhood every turn; the HMM prediction
  step still helps between reports, and even a low-accuracy report is
  informative because it names a neighbour of the true head.
* **Why BAYES entropy shrinks while HMM spreads**: a Bayes-only filter can
  only eliminate states on misses (entropy decreases); HMM adds the
  transition prediction `P(s' | s)` that spreads probability to reachable
  next states (entropy stays higher).
* **LP without SciPy**: `battleship/simplex.py` implements the simplex
  tableau and the standard zero-sum game transformation (`Ax >= 1, x >= 0`)
  in pure Python; tiny negative probabilities from floating-point error are
  clamped before sampling.
* **Logic entailment**: the CNF knowledge base and DPLL solver are tiny and
  inspectable; unit propagation keeps the base assignment when a query is
  tested, so entailed cells are actually derived.
* **GA training**: weights are evolved offline from seeded games and saved in
  `results/ga_genome.json`; the agent falls back to sensible default weights
  if the file is missing.
* **Complexity**: the belief vector has `4n^2` entries (O(n^2)); the dense
  cover matrix and pairwise distance matrix have O(n^4) entries, fine for
  typical boards (tens of KiB up to a few MiB) and documented in
  `spatial_cost.csv`.
