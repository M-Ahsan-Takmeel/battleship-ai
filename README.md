# Battleship AI with an Evading Enemy Ship

A complete, reproducible Python project for hunting a hidden 2-cell ship that
evades after every salvo.  The project contains:

* a **headless game engine** (pure rules, RNG streams, no GUI coupling),
* **three enemy movement models** (`E0`, `E1`, `E2`) sharing one action
  probability function with the agents' belief filter,
* **six firing agents**: two baselines (`B1`, `B2`) and four Bayesian
  belief-tracking agents (`P0`, `P1`, `P2`, `P3`),
* a **multiprocessing experiment runner** producing CSV tables and figures,
* a **failure-analysis script** (wrong assumed model, P2 vs P3, belief
  collapse after repeated misses, value of the rare reveal),
* a **Tkinter GUI** restyled as a dark command-centre dashboard (board, belief
  heatmap, live entropy chart, human play mode, ship logo from the supplied
  artwork) and a **console demo**.

Every tunable parameter lives in the frozen dataclass
`battleship.config.Config`, shared by the CLI, the experiment runner and the
GUI.

---

## 1. Installation

Requirements: Python 3.10+ (developed on 3.13), `numpy`, `matplotlib`,
`pytest`; Tkinter for the GUI only.  Pillow is optional and only used to scale
the ship PNG logo smoothly (Tk falls back to `tk.PhotoImage` when Pillow is
absent).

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
  agents.py            B1, B2, P0, P1, P2, P3 + belief helpers + make_agent()
  match.py             Match coordinator (game + agent + timing) and play_game()
  metrics.py           mean/std/95% CI, Wilson interval, entropy, summaries
  experiments.py       multiprocessing runner for Experiments 1 & 2 (CSV/plots)
  failure_analysis.py  focused failure-mode experiments and report
  plots.py             matplotlib/Agg figures from the result CSVs
  play.py              console demo  (python -m battleship.play ...)
  gui.py               Tkinter GUI  (python -m battleship.gui)
tests/                 pytest suite (engine, agents, experiments, GUI, console)
results/               generated CSVs, PNG figures, failure_analysis.txt
assets/
  ship_transparent.png background-removed ship artwork (original colours)
  ship_light.png       light/silver variant for the dark dashboard theme
  source/              original uploaded ship and dashboard reference images
design/
  overview.html        static HTML/CSS mockup of the dashboard design
  assets/              copies of the ship artwork used by the mockup
docs/screenshots/
  gui_dashboard.png    live Tkinter dashboard screenshot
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

### 3.4 Seeding and reproducibility

Game `i` (`game_index`) of an experiment with base seed produces five
independent RNG streams from `np.random.SeedSequence([seed, i]).spawn(5)`:

| stream | purpose |
|---|---|
| 0 | initial ship state |
| 1 | enemy movement sampling |
| 2 | radar accuracy / neighbour draw (Mode B) |
| 3 | reveal coin flip (every salvo) |
| 4 | agent randomness (ties, random salvos, B2 order, P3 choices) |

The environment streams do not depend on how an agent uses stream 4, so every
agent faces the **same initial ship and the same enemy/radar/reveal
randomness** for a given `game_index`.  This also makes paired comparisons
(for example `reveal_p = 0` vs `1/30`) exact in the game index.

---

## 4. Enemy models (one shared rule)

The function `battleship.enemies.action_probabilities(tables, enemy, memory)`
is the single source of truth.  It is called both by the engine (to sample the
ship's move) and by the belief filter (to predict the next hidden state).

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
`(tables, enemy, memory)` and marked read-only.  The environment only needs
the ship's current state's row; a small scalar path computes exactly the same
row (verified by tests) and reuses the full cached table when a matched belief
agent has already computed it.

---

## 5. Agents

All agents implement `choose_salvo() -> list[int]` and `observe(obs)`, and are
created through `battleship.agents.make_agent`.  `P2@Ex` notation selects an
assumed model for mismatch experiments.

### Baselines

* **B1 Random Salvo** — `k` distinct uniformly random cells every turn.
  (Implemented with `k` smallest uniform keys, avoiding `rng.choice` overhead
  with identical distribution.)
* **B2 Last-Known-Position** — checks the checkerboard parity sweep (even
  cells row-major, then odd cells row-major) until first contact.  Because
  adjacent cells have opposite parity, every ship placement is guaranteed to
  contain a sweep cell.  Contact = hit, reveal, or Mode-B radar.  The anchor
  is the revealed head/tail cells (highest priority), else hit cells, else
  the radar cell.  Whenever the anchor changes, a ring pattern resets:
  anchor cells first, then all cells ordered by Manhattan distance from the
  anchor (row-major ties), cycling if exhausted.

### Belief agents

Every belief agent stores a probability vector over the `4*n^2` hidden
states, initialised uniformly over valid states.  At decision time it fires
the `k` cells with the largest **marginal** probability of containing the
ship (each state covers its head and tail cell; marginals = `belief @ cover`),
breaking exact ties uniformly at random.  After the outcome, `observe` runs:

1. **Measurement update** on the pre-move state:
   * a miss zeroes every state covering a missed cell;
   * a hit keeps only states covering every hit cell;
   * a reveal collapses the belief to the single revealed state;
   * non-zero results are normalised; an all-zero vector resets to uniform.
2. **Prediction step** (skipped by P0): push the belief through the assumed
   enemy model's action probabilities, using the last three salvos including
   the salvo just fired as the enemy's memory.  Propagation is a single
   `np.bincount` over all legal `(state, action)` transitions.
3. **Mode B radar**: multiply by the radar likelihood
   `P(report | state)` (true head with `radar_p`, neighbours share the
   remainder according to their degree) and renormalise.

Variants:

| agent | model used in prediction | extra |
|---|---|---|
| **P0** | none (ship stays where it was) | — |
| **P1** | uniform random movement (`E0`) | — |
| **P2** | matched real model by default, or `assumed_enemy` / `P2@Ex` | — |
| **P3** | same as P2 | picks uniformly among remaining cells whose marginal is within `p3_tolerance` of the best |

`P2` and `P3` precompute the next prediction kernel in `choose_salvo`,
because the salvo (and therefore the enemy's next memory) is known before the
outcome arrives.

---

## 6. Running tests

```bash
python -m pytest -q
```

The suite covers: transition tables vs the slow geometry oracle, config
validation, enemy probability rules and sampling, game rules (damage, reveal
rate, radar accuracy, turn limit, determinism/seeding), agent contracts and
belief updates, metrics, experiment task builders, CSV/plots smoke tests,
failure-analysis helpers, console output, GUI helper functions and (when a
display is available) a live Tkinter app smoke test.

---

## 7. Console demo and GUI

### Console

```bash
python -m battleship.play --agent P2 --enemy E1 --mode A --seed 3
python -m battleship.play --agent P2 --enemy E2 --mode B --seed 3 --show-ship
```

Options include `--agent` (`B1,B2,P0,P1,P2,P3`), `--assumed-enemy`,
`--enemy` (`E0,E1,E2`), `--mode` (`A,B`), `--seed`, `--n`, `--k`,
`--ship-hp`, `--max-turns`, `--reveal-p` (decimal or fraction like `1/30`),
`--radar-p`, `--p3-tolerance`, `--allow-backward` and `--show-ship` (prints
the hidden ship's head/tail and heading for inspection).  The console prints
the board after every turn and a final win/loss + timing summary.

### GUI

```bash
python -m battleship.gui
```

![Battleship Command dashboard](docs/screenshots/gui_dashboard.png)

The GUI uses a dark command-centre dashboard theme matching the mockup in
[`design/overview.html`](design/overview.html): near-black background, rounded
cards, muted grey labels, green/blue/orange accents, and the background-removed
ship artwork from `assets/` as the sidebar logo, mission-panel visual and
revealed board overlay.

* **Sidebar and top bar**: ship logo and working navigation icons —
  **Overview** (full dashboard), **Battle** (full-width board with enlarged
  grid, mission panel and controls), **Analytics** (full-width belief heatmap
  plus performance/outcomes/recent-turns strip), **Agents** (a distinct Agent
  roster page with selectable B1/B2/P0–P3/Human cards, one-line descriptions
  of each algorithm and a **Mode A only** / reveal-probability explainer) and
  **Settings** (toggles the Mission Control drawer).  The top bar has the page
  title with live subtitle, working search box (matches agents/enemies and
  pre-fills Mission Control), tracking/human/victory status pill, settings
  gear and **New game** button.
* **KPI cards**: Turn, Shells fired, Ship HP and Belief entropy, each with a
  contextual status tag, sub-caption and live sparkline; updated every turn.
* **Live engagement (left card)**: board canvas plus mission panel.  Latest
  salvos are red (hit) / grey (miss) and older salvos fade progressively.
  Gold outlines mark a reveal's pre-move head/tail and orange marks
  human-selected cells.  A **Reveal ship** toggle
  draws the supplied ship photo over the two occupied cells, rotated to match
  its heading (N/E/S/W), with a grid + arrow fallback if Pillow or the image
  is unavailable.  The mission panel also shows the agent name with a short
  algorithm description, status pill, enemy/reveal p/last decision/belief
  states metrics, ship visual, salvo/HP/turn footer and always-visible
  **Reset**, **Undo**, **Step**, **Play/Pause** and **Fire** transport buttons.
* **Undo**: restores the full game state from before the last turn (including
  a pending human salvo selection so you can adjust and re-fire), or **Ctrl+Z**.
  The stack is cleared by **New game** and **Reset**; clicking Undo while
  playing stops playback first.
* **Belief heatmap (right card)**: per-cell marginal probability for belief
  agents as a dark-blue-to-green ramp, with max-marginal read-out, gradient
  legend, notes, **Heatmap** / **Reveal ship** toggles, and a custom Tk
  canvas **Entropy over turns** area chart with a dashed uniform-prior
  reference line.  Human mode and baselines show explanatory placeholders.
* **Bottom row**: **Agent performance** horizontal bars (Shells/Turns toggle)
  loaded from `results/exp1_main.csv` for the current enemy/mode, a current-run
  **Salvo outcomes** donut (misses, hits, reveals), and a **Recent
  turns** observation stream with the last salvo/reveal entries.
* **Mission Control drawer (Settings)**: toggled by the gear or Settings nav
  button (Esc closes).  The dashboard runs **Mode A only** (the drawer shows a
  fixed Mode A badge).  Contains agent dropdown (`B1`, `B2`, `P0`–`P3`,
  `Human`), assumed-model dropdown (`auto/E0/E1/E2`, enabled for `P2`/`P3`),
  enemy, spinboxes for `k / n / ship_hp / seed / max_turns`, an editable
  **Reveal probability** field defaulting to `1/30` (also accepts `0.1`, `0`,
  fractions like `1/20`; it sets `reveal_p` for the next game), P3 tolerance,
  a live description of the selected agent, a Mode A summary, backward
  checkbox, playback speed slider (30–800 ms/turn),
  New game/Reset/Undo/Step/Play-Pause buttons and game status.
* **Mode A & reveal probability**: **Mode A** gives hit/miss feedback on
  every salvo plus a rare pre-move reveal.  The **Reveal probability** field
  in Mission Control (and shown as **REVEAL PROB** in the mission panel)
  controls how often that reveal happens; press **New game** to apply a new
  value.  Mode B remains an engine/CLI/experiment option but is not exposed
  in the GUI.
* **Status lines and footer**: the board footer and outcome line show the last
  salvo, hits, HP, reveal reports and final win/loss summary; a footer
  note credits the dashboard source.
* **Human plays mode**: choose `Agent = Human`, press **New game**, click `k`
  cells (orange outlines, click again to deselect), then press **Fire**.
* Play/Pause uses a non-blocking `root.after()` loop.  The GUI contains no
  game rules: it only builds a `Config`, owns a `Match`, draws its state and
  calls `Match.step()`.

---

## 8. Experiments

Headless, multiprocessing, deterministic and GUI-free:

```bash
python -m battleship.experiments --games 1000 --workers 2 --out results
```

`--games` sets games per setting for Experiment 1 and by default also for
Experiment 2; `--sweep-games` overrides the sweep count.  Game count is a
required CLI argument in practice (default 1000); every reported setting in
`results/` was run with **1000 games**.  `--only exp1|exp2|spatial` runs a
part; `--skip-plots` omits figures; `--seed` sets the base seed
(default `12345`).

### Experiment 1 — main comparison and mismatch matrix

* 36 main settings: agents `B1,B2,P0,P1,P2,P3 x enemies E0,E1,E2 x modes A,B`.
* 18 mismatch settings: `P2` assuming `E0/E1/E2` against real `E0/E1/E2` in
  both modes (`P2@Ex` when assumed differs from real).

Outputs: `results/exp1_main.csv`, `results/exp1_mismatch.csv`,
`results/exp1_games.csv` (per-game records: sunk, turns, shells, decision
time, belief entries, table memory), `results/belief_entropy.csv`
(mean belief entropy per turn).

Reported statistics per setting: mean/std/95% CI of shells (failures charged
`max_turns * k`), median shells, mean turns, success rate with Wilson 95%
interval, decision time per turn and per game (choose + observe), belief
entries (`4*n^2` for belief agents, 0 otherwise) and table memory bytes.

### Experiment 2 — one-factor sweeps

22 sweep points × 3 agents (`B1`, `B2`, `P2`) × 3 enemies = 198 settings,
1000 games each (Mode A except the radar sweep, which uses Mode B):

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
balanced criterion: average P2 shells over enemies vs the better baseline
(B1/B2), improvement fraction, a score penalising trivially short games, and
qualification rules (`P2 success >= 90%`, `P2 mean turns >= 8`, baseline
success `<= 97%`, improvement `>= 15%`); the best qualifying point per sweep
is marked `selected`.

**Spatial-cost growth** (`results/spatial_cost.csv`): board sizes
`n = 6, 8, 10, 12, 14, 16, 20`, table memory (states `4n^2`, valid states
`4n(n-1)`, legal transitions, transition-table bytes, geometry bytes, total
bytes, belief bytes) and measured P2 vs E1 decision time per turn over 120
games per size.

### Figures (`results/*.png`)

* `shells_by_agent_enemy.png` — mean shells per agent for each enemy, Mode A/B
* `mismatch_matrix.png` — P2 assumed-vs-real enemy heatmaps
* `sweep_curves.png` — all Experiment-2 sweep curves (shells vs parameter)
* `decision_time.png` — decision time per turn and per game by agent
* `belief_entropy.png` — mean belief entropy per turn for P0–P3 × enemies × modes
* `spatial_cost.png` — table memory and P2 decision time vs board size

### Failure analysis

```bash
python -m battleship.failure_analysis --games 1000 --workers 2 --out results
```

Reuses Experiment-1 CSVs if present (otherwise computes them) and writes:

1. `failure_mismatch.csv` — extra shells of each wrong assumed model vs
   matched P2 (`failure_mismatch` table).
2. `failure_e2_p2_p3.csv` and `p3_tolerance_sweep.csv` + `p3_tolerance.png` —
   matched P2 vs tolerant P3 against E2 and a tolerance sweep
   (0, 0.01, 0.05, 0.1, 0.2).
3. `entropy_miss_streaks.csv`, `entropy_miss_streak_games.csv` +
   `entropy_miss_streaks.png` — belief entropy (bits) after 1, 2, ... up to
   15+ consecutive zero-damage turns for all belief agents P0–P3 vs E2 in
   Mode A with `reveal_p = 0` (to isolate consecutive misses), compared with
   the uniform entropy `log2(4n(n-1))`.
4. `failure_reveal_help.csv` + `reveal_help.png` — paired per-game comparison
   of `reveal_p = 0` vs `1/30` for every agent × enemy in Mode A with a 95%
   CI on the shell saving.
5. `failure_analysis.txt` — short plain-text summary of all four analyses.

---

## 9. Results and findings

All reported numbers below were produced with the commands in Section 8
using `--games 1000 --workers 2 --seed 12345` (each setting: 1,000 games,
default `n=10, k=3, ship_hp=3, max_turns=60, reveal_p=1/30`, Mode A unless
stated).  Full pipeline output is in `results/`; the tables and figures named
below are generated files.

### 9.1 Experiment 1 — main comparison (mean shells, success rate)

**Mode A** (hit/miss + rare reveal):

| agent | vs E0 | vs E1 | vs E2 |
|---|---|---|---|
| B1 Random | 128.4 (70.3 %) | 127.5 (71.1 %) | 129.1 (69.8 %) |
| B2 Last-known | 114.8 (80.0 %) | 154.0 (45.5 %) | 158.0 (36.2 %) |
| P0 No prediction | 115.8 (76.4 %) | 110.7 (79.9 %) | 106.7 (83.2 %) |
| P1 Uniform model | 37.7 (100 %) | 43.6 (99.4 %) | 55.9 (96.3 %) |
| **P2 Matched model** | **37.7 (100 %)** | **27.4 (100 %)** | **24.5 (100 %)** |
| P3 Matched + tolerance | 44.2 (99.3 %) | 33.9 (100 %) | 25.7 (100 %) |

* **Best agent per enemy (Mode A): P2 on E0 (tied with P1, 37.7 shells), E1
  (27.4), and E2 (24.5)** — every P2 game sinks the ship, and the cost falls
  as the enemy becomes more predictable (E0 → E2).  P1 ties P2 vs E0 because
  P1 *is* the matched model there; its error grows with more evasive enemies
  (43.6 vs E1, 55.9 vs E2).  P3's default tolerance 0.05 costs 1.2–6.5 shells
  on top of P2.
* **B2** is the better baseline only against the random drifter E0; against
  E1/E2 its ring pattern cycles around a stale anchor and it is worse than
  even B1 (154–158 shells, <50 % success).  **P0** behaves like a weak
  baseline in Mode A because misses erode its belief without prediction
  re-spreading it.
* **Mode B** (radar added):

| agent | vs E0 | vs E1 | vs E2 |
|---|---|---|---|
| B1 | 128.4 (70.3 %) | 127.5 (71.1 %) | 129.1 (69.8 %) |
| B2 | 13.9 (100 %) | 13.6 (100 %) | 13.6 (100 %) |
| P0 | 14.6 (100 %) | 14.0 (100 %) | 14.0 (100 %) |
| P1 | 9.1 (100 %) | 9.1 (100 %) | 9.1 (100 %) |
| **P2** | **9.1 (100 %)** | **9.1 (100 %)** | **9.0 (100 %)** |
| P3 | 9.1 (100 %) | 9.1 (100 %) | 9.1 (100 %) |

  With a radar report after every move, all belief agents converge to about
  9 shells (3 salvos, 100 % success); P2 is still marginally best but P1/P3
  are statistically indistinguishable.  B2 also benefits hugely from the
  per-turn anchor refresh (13.6–13.9 shells).  B1 ignores all observations and
  is unchanged.

**Decision time and memory (n=10, single core, per-agent average over
enemies and modes):**

| agent | ms / turn | ms / game | belief entries |
|---|---|---|---|
| B1 | 0.048 | 2.05 | 0 |
| B2 | 0.067 | 0.62 | 0 |
| P0 | 0.410 | 7.83 | 400 (=4n²) |
| P1 | 0.465 | 4.04 | 400 |
| P2 | 0.783 | 4.65 | 400 |
| P3 | 0.671 | 4.70 | 400 |

The shared transition tables occupy 135,440 bytes (132.3 KiB) for `n=10`.
Belief agents cost well under 1 ms per decision; P2 is the most expensive
because it builds the matched enemy probability table (cached and shared
with the environment).

### 9.2 Mismatch matrix — wrong assumed model (Mode A)

Mean shells with `+extra` relative to matched P2 in parentheses:

| assumed \ real | E0 | E1 | E2 |
|---|---|---|---|
| **E0** | 37.7 (matched) | 43.6 (+16.2) | 55.9 (+31.4, 96.3 % succ) |
| **E1** | 45.2 (+7.4) | 27.4 (matched) | 35.1 (+10.6) |
| **E2** | 48.6 (+10.9) | 35.3 (+7.9) | 24.5 (matched) |

Assuming a simpler movement model than reality is worse than the reverse:
assuming E0 against the cautious E2 costs **+31.4 shells** and drops success
to 96.3 %, whereas assuming E2 against E0 costs +10.9 shells.  In Mode B the
mismatch penalty disappears (all 9.0–9.1 shells) because the radar report
dominates the update.  See `results/mismatch_matrix.png`.

### 9.3 P3 tolerance vs P2 (E2, Mode A)

`P2` 24.5 shells; `P3` tolerance 0→24.5, 0.01→23.6, 0.05→25.7, 0.1→34.5,
0.2→41.2.  A tiny tolerance is harmless (possibly slightly helpful through
extra tie exploration), but larger tolerances waste shells on clearly
suboptimal cells (`results/p3_tolerance.png`).

### 9.4 Effect of ship HP and other sweeps

**Ship HP** (averaged over E0/E1/E2, 1000 games each):

| ship_hp | P2 shells (success, turns) | B1 shells (success) | B2 shells (success) |
|---|---|---|---|
| 1 | 22.7 (100 %, 7.6) | 50.5 (97 %) | 65.8 (93 %) |
| 2 | 27.2 (100 %, 9.1) | 93.1 (87 %) | 109.3 (77 %) |
| 3 | 29.9 (100 %, 10.0) | 128.3 (70 %) | 142.3 (54 %) |
| 4 | 32.0 (100 %, 10.7) | 152.3 (49 %) | 160.3 (35 %) |
| 5 | 34.1 (100 %, 11.4) | 166.7 (29 %) | 170.5 (21 %) |

* **P2 is nearly insensitive to HP**: each extra HP costs only ~2–3 extra
  shells on average (sublinear) because P2 consistently re-acquires the ship
  and salvos can deal 2 damage; success stays 100 %.  Per enemy, P2 shells
  from HP 1→5 are E0 28.4→42.4, E1 21.1→31.5, E2 18.8→28.3.
* **Baselines fall off a cliff**: as HP rises, B1/B2 run out of turns and the
  reported cost converges to the 60×3 = 180-shell failure charge; success
  drops from 97 %/93 % at HP 1 to 29 %/21 % at HP 5.  HP is therefore a
  strong stress test separating adaptive belief tracking from sweep
  heuristics.

Other Experiment-2 findings (`results/exp2_sweeps.csv`,
`results/sweep_curves.png`):

* **Salvo size k** (P2 shells / mean turns): k=1: 21.2 / 21.2; k=3:
  29.9 / 10.0; k=5: 35.5 / 7.1.  Larger salvos cost more shells but finish in
  fewer turns; P2 succeeds ≥97 % at every k, while B1/B2 have 13 %/3 %
  success at k=1 and 95 %/94 % at k=5.
* **Reveal probability** (P2 average shells over enemies): p=0: 36.6;
  1/30: 29.9; 0.1: 22.6; 0.2: 17.7.  Per enemy for P2: p=0→1/30→0.1→0.2 is
  E0 50.4→37.7→26.5→19.5, E1 32.3→27.4→21.4→17.1, E2 27.1→24.5→20.0→16.4.
  B1 stays at 128.3 at every p (it ignores observations); B2 improves only
  from 143.3 to 125.7 at p=0.2.
* **Backward moves on**: P2 gets slightly worse (31.5 vs 29.9 shells, 99.8 %
  success vs 100 %); B2 improves dramatically (106.7 vs 142.3 shells, 80 % vs
  54 % success) because backward moves keep the ship near the ring anchor.
  B1 is almost unchanged (126.4 vs 128.3).
* **Board size n**: P2 23.1 / 29.9 / 36.6 shells for n=8/10/12 (success
  100 %/100 %/99.6 %); B1 93.4 / 128.3 / 151.5 (92 %/70 %/45 %); B2
  109.3 / 142.3 / 158.1 (84 %/54 %/34 %).
* **Radar accuracy radar_p** (Mode B, P2 shells): 0.0: 9.5; 0.5: 9.2;
  0.7: 9.1; 0.9: 8.9; 1.0: 8.8.  B2: 18.9 / 14.6 / 13.7 / 12.9 / 12.6.
  Even `radar_p=0` reports a uniformly random neighbour of the true head,
  which still localises the ship to a small neighbourhood, so radar accuracy
  gives quickly diminishing returns for belief filtering.
* **Balanced-settings summary** (`results/balanced_summary.csv`): using the
  documented criterion, the selected point per sweep is `ship_hp=5`,
  `k=3`, `reveal_p=1/30`, `allow_backward=off`, `n=10` and `radar_p=0.0`.
  The radar sweep has mean turns < 8 at every point, so no radar point
  qualifies under the non-triviality rule and the fallback reports the
  highest raw score (`radar_p=0.0`) — see the `qualifies` column.
* **Spatial cost** (`results/spatial_cost.csv`):

| n | states 4n² | valid states | table bytes | KiB | P2 ms/turn | P2 ms/game |
|---|---|---|---|---|---|---|
| 6 | 144 | 120 | 27,280 | 26.6 | 0.463 | 2.49 |
| 8 | 256 | 224 | 66,176 | 64.6 | 0.481 | 3.75 |
| 10 | 400 | 360 | 135,440 | 132.3 | 0.488 | 4.18 |
| 12 | 576 | 528 | 248,896 | 243.1 | 0.630 | 7.19 |
| 14 | 784 | 728 | 423,440 | 413.5 | 0.885 | 12.01 |
| 16 | 1024 | 960 | 679,040 | 663.1 | 1.674 | 23.71 |
| 20 | 1600 | 1520 | 1,528,640 | 1492.8 | 3.340 | 67.02 |

  The belief vector grows as `4n²`; the dense cover and distance tables grow
  as `O(n⁴)` bytes (26.6 KiB → 1.49 MiB from n=6 to n=20), and P2 decision
  time per turn grows from 0.46 ms to 3.34 ms.

### 9.5 Failure-mode analysis

Written to `results/failure_analysis.txt` plus the dedicated CSVs/plots.

1. **Wrong assumed model** — see the mismatch matrix in §9.2: the biggest
   penalty is P2@E0 against real E2 (+31.4 shells, success 96.3 %).
2. **E2 vs P2 vs P3** — P2 24.5 shells (8.2 turns) vs P3 25.7 (8.6 turns) in
   Mode A; 9.0 vs 9.1 in Mode B.  Increasing P3's tolerance to 0.1/0.2 raises
   Mode-A cost to 34.5/41.2 shells.
3. **Belief entropy after repeated misses (Mode A, reveal_p=0)** — with only
   misses and no reveals/hits, the belief filter loses information:
   * **P1** (uniform-motion prediction) climbs from 6.55 bits after 1 miss to
     8.20 bits after 15+ misses — **97 % of the 8.49-bit uniform prior**
     (`log2(360)`), i.e. it drifts back toward uniform.
   * **P2/P3** (matched E2 model) rise from ~6.3–6.5 bits to a peak of
     ~7.1–7.2 bits (84 % of uniform) at 3 misses and settle on an ~80 %
     plateau: the greedy E2 prediction keeps concentrating on states far
     from the missed cells, offsetting part of the entropy gain.
   * **P0** (no prediction) starts at 8.44 bits and loses entropy to
     elimination as misses rule out states (6.16 bits at 15+ misses), until
     all surviving states are invalidated and the belief resets to uniform.
   See `results/entropy_miss_streaks.png`.
4. **Value of the 1-in-30 reveal** (paired per-game saving vs `reveal_p=0`,
   Mode A, positive = fewer shells; 95 % CI on the saving):

| agent | average saving | vs E0 | vs E1 | vs E2 |
|---|---|---|---|---|
| B1 | 0.00 | 0.00 | 0.00 | 0.00 |
| B2 | +1.07 | +1.91 | +0.48 | +0.81 |
| P0 | −1.39 | +0.39 | −2.24 | −2.32 |
| P1 | **+25.31** | +12.61 | +20.42 | +42.91 |
| P2 | **+6.73** | +12.61 | +4.92 | +2.66 |
| P3 | **+10.72** | +20.11 | +8.66 | +3.38 |

   * B1 cannot use a reveal (it ignores observations) — exactly 0 saving.
   * B2 gains little (~1 shell; confidence intervals mostly include 0).
   * P0 is slightly *harmed* against evasive E1/E2: without prediction, a
     reveal anchors its belief on the stale pre-move position.
   * P1 gains the most (25.3 shells on average; 43 % of the E2 cost) because
     its uniform-motion filter cannot track a dodging ship without the
     occasional collapse; P3 gains 10.7.
   * P2 gains 12.6 shells vs E0 (25 %), 4.9 vs E1 (15 %) and 2.7 vs E2
     (10 %) — helpful in every case, with a CI strictly above 0, but smaller
     when the matched model already predicts the evasion well.  In absolute
     average shells over enemies at 1/30, P2 is 29.9 vs 36.6 without reveal
     (about 18 % lower).

---

## 10. Design notes / viva talking points

* **Single parameter object**: every rule and experiment knob is a field of
  the frozen `Config`; the CLI, experiments and GUI all construct it and
  validation is centralised in `Config.__post_init__`.
* **Game logic is separated from presentation**: `Game` knows nothing about
  agents or Tk; `Match` coordinates game + agent + timing; the GUI/console
  only read public fields and call `Match.step()`.
* **One enemy rule shared by environment and inference**: `action_probabilities`
  is the only implementation of the movement law.  The environment evaluates
  one row, the belief agent builds the full table; a test asserts they agree
  to machine precision for all enemies and memories.
* **Vectorisation**: transition tables are immutable numpy arrays built once;
  belief prediction is one `bincount` over all legal transitions; belief
  updates are boolean matrix operations on a precomputed `(S, C)` cover
  matrix.  Resulting single-core decision times are around a millisecond per
  turn (see `decision_time.png`).
* **Why B2 can lose to B1 in Mode A**: B2 sweeps efficiently until first
  contact, but after a hit/reveal it greedily cycles expanding rings around a
  stale anchor; an evading ship leaves the anchor and the cyclic ring pattern
  wastes many shells.  Mode-B radar resets the anchor every turn, making B2
  strong there.
* **Why P0 collapses**: without a prediction step the filter only eliminates
  states; if the ship evades and repeated misses invalidate all surviving
  states, the belief resets to uniform.
* **Why P3 is worse than P2**: randomly exploring cells whose marginals are
  within a tolerance wastes salvos on clearly suboptimal cells; the failure
  analysis quantifies this as tolerance grows.
* **Complexity**: the belief vector has `4n^2` entries (O(n^2)); the dense
  cover matrix and pairwise distance matrix have O(n^4) entries, which is
  fine for typical boards (tens of KiB up to a few MiB) and documented in
  `spatial_cost.csv`.  Prediction is O(number of legal transitions) = O(n^2)
  per action table with numpy vectorisation.
