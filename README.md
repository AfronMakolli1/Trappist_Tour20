# SpOC 2022 – Trappist Tour

Bi-objective (ΔV, mission time) MGA-1DSM tour of the seven TRAPPIST-1 planets, scored by hypervolume
w.r.t. `[2500 m/s, 4000 d]`. `submission.json` is the result: **100 decision vectors, hypervolume 5,888,415**
(ESA's `combine_scores` reports it as −5,888,415). It was verified with the ESA evaluation code
(pykep 2.6.4 + pygmo, on Windows and on Kaggle's Linux; the earlier 5,864,979 submission was also cross-checked under
Python 3.8 + pykep 2.6.0, the official setup, this one was not): every vector is in bounds, a permutation,
≥ 13,000 km clear of the star-distance limit, and stable under rounding noise. The front spans ΔV 0–2435 m/s and
T 1842–1519 days.

| file | what |
|---|---|
| `trappist_udp.py` | ESA evaluation code (UDP), from a third-party copy (PaulinaHeine/Trappist_Tour) since ESA's download was unreachable; fitness/constraints untouched; edits: header, HV reference point set to the challenge's [2500, 4000], `plot()` uses `fig.add_subplot` for newer matplotlib |
| `fast_eval.py` | numba port of the fitness (~4-5x faster than `udp.fitness`); `python fast_eval.py` checks it against pykep |
| `search.py` | leg-by-leg beam search over planet orders and legs (`run`), and a fixed-order local variant (`run_local`) |
| `refine.py` | refinement rounds around the best pooled trajectories: `local`, `warm`/`warmx` (continue each base's own legs), `suffix:K` (keep the first K legs, re-search the rest), `scan:K` (as suffix, leg K+1 first mapped over 0.3-1.05x its duration); append `:lev` to pick the bases by hypervolume leverage (front points next to the largest empty ΔV×T rectangles) and `:LO-HI` to restrict them to a ΔV range, e.g. `suffix:1:lev:0-1000`; `compact:N` builds the pool file; `python refine.py` self-checks the base selection |
| `lottery.py` | front-aware lottery over new first legs: thousands of new (arrival at b, leg 1 to c) nodes, each completed by a small beam of its own, pruned against the current front; `python lottery.py` self-checks the selection |
| `polish.py` | chain polish of pooled trajectories (re-polish leg by leg, moves legs off the Lambert singularity) |
| `scalar.py` | allocation-free leg kernels used in the search hot loops (bit-identical, ~2x faster; `python scalar.py` checks that) |
| `hv.py` | 2D hypervolume and exact max-HV 100-subset selection |
| `make_submission.py` | pools runs, picks the best 100, re-verifies with pykep + pygmo, writes `submission.json` and `front.npz` |
| `campaign.py` | gentle search loop for your own machine: refine/lottery rounds on a few threads at idle priority and in Windows 11 efficiency mode, each folded into `runs/pool.npz` at once; at the end rebuilds and verifies `submission.json` if the pool improved |
| `run.bat` | Windows launcher: builds `env\` on first use (micromamba + conda-forge), then runs `campaign.py` |
| `trappist_kaggle.ipynb` | Kaggle notebook (instructions in Albanian): builds the env, gets the code from GitHub (Kaggle secret `GITHUB_TOKEN` for a private repo) or from an attached dataset, self-checks, runs `campaign.py` on all CPUs (10 min on Run All, 10 h on Save & Run All), verifies with the ESA code and puts `submission.json`, `front.npz`, `pool.npz` in `results/` |
| `runs/pool.npz` | compacted pool of every campaign run (first nondominated layers); the input that rebuilds `submission.json` |
| `front.npz` | the 100 submitted vectors with their pykep objectives (`x`, `F`) |
| `submission.json` | the submission file for optimize.esa.int |

## Approach

The spacecraft arrives from 10 AU at nearly escape speed. ΔV-free arrival happens after T0 ≈ 1497 d,
and arriving earlier costs roughly 8.5–12 m/s per day. Inside the system, each flyby removes only about
150–250 km²/s² of orbital energy, and each leg lasts about one orbital period of the current orbit. So a
tour shrinks like ~136 → 54 → 42 → 30 → 28 → 25 days (b and c are the only strong "capture" planets).
The front is therefore T ≈ T0(ΔV₀) + tour(ΔV_DSM). Spending ΔV in a periapsis DSM on the first leg
(~7 m/s per day saved) is cheaper than arriving earlier.

The trajectory is chaotic: 1 m/s at periapsis shifts the next periapsis passage by ~10⁹ m. That makes
full-vector gradient polishing useless, so everything is built leg by leg:

1. **First legs**: random (u, v, T0, first planet), ranked per ΔV bin by T0 + best capture period.
2. **Each next leg**: flyby geometries are gridded. The crossings of the ballistic orbit with the target
   planet's orbit (plus shortened, powered variants) seed Nelder–Mead on (β, rp, η, T), minimising
   DSM + λ·T for several λ.
3. **Beam**: states are kept per 50 m/s cumulative-ΔV bin, ranked by time + capture heuristic.
4. Many seeds are pooled. `refine.py` then re-searches fixed planet orders from perturbed first legs.
   Narrow perturbations (T0 ± 1–3 d) paid off most; the tour is a combinatorial path through a few
   discrete phasing windows per leg, so good tours belong to specific arrival windows.

5. **What moved the score most after the plateau** (5.748M → 5.855M):
   - Warm-start continuation: each perturbed copy of a front trajectory re-polishes its own legs instead of
     rediscovering their phasing windows.
   - Suffix re-search: the luck is in leg 1, so keep the first K legs and re-search the tail in free order.
   - Larger leg-1 periapsis DSMs: new trajectory families arriving earlier.
   - Chain polish: rescues near-singular trajectories.

6. **Front-aware lottery** (`lottery.py`, 5.855M → 5.865M). On the pooled front, the time left after arriving at a planet is a tight
   multiple of the capture period h there (3.1–4.0 h after leg 1, 3.2–3.8 h after leg 2, …). So a first-leg node
   can be judged before its tail is searched. Each batch samples new arrivals at b and maps leg 1 to c over
   contiguous 2-day duration windows (40–170 d, deep periapsis-DSM shortcuts included). It keeps only the nodes
   whose potential T + 3.5 h beats the front, and completes each with a small beam of its own. Every state that
   cannot beat the front even with the best luck ever seen is dropped at once. About 1 node in 150 ends at or
   below the front, at roughly 15 nodes per second on 4 cores.

7. **Leverage-weighted refinement on more cores** (5.865M → 5.882M). `refine.py MODE:ARG:lev` picks its bases
   from the front points next to the largest empty ΔV×T rectangles instead of the lowest-ΔV ones. About 80 minutes
   on 16 threads: `warm`/`suffix`/`scan` rounds with `:lev`, a loop of cheap `warm:0.5–4` rounds (5–15 s each),
   and lottery batches in parallel, all pooling into `runs/`.

8. **Ten hours on Kaggle** (5.882M → 5.888M). `trappist_kaggle.ipynb` ran the same `campaign.py` loop on Kaggle's
   4 CPUs (Save & Run All, 10 h). Its pool came back as `runs/pool.npz`; rebuilding on Windows gave the same 100
   vectors and hypervolume.

**Robustness.** Lambert arcs with transfer angles within ~0.1° of 0/180/360° can flip branch under
rounding: one candidate jumped from 1964 to 6668 m/s under a 1e-14 relative perturbation. So the search
rejects them, and `make_submission.py` keeps only vectors whose objectives respond smoothly (ΔV within 1 m/s,
constraint still satisfied with ≥ 500 km margin) under 1e-13 relative noise, and every Lambert arc stays at sin(angle) ≥ 1e-3. Objectives used for the
selection come from pykep itself, not the numba port.

Typical front trajectory: arrive at b after ~1497 d (no ΔV), b → c → f/g → … with mostly ballistic
legs of ~136, 54, 42, 30, 28, 25 d, total ~1810 d. The fast end arrives ~200 d earlier and adds
periapsis DSMs on the first leg (~1600 d at 2500 m/s).

Reproduce. pykep 2.6.x is needed. 2.6.4 is on conda-forge only; PyPI has `pykep==2.6` just for
Python 3.6-3.8, and PyPI's default pykep 3.x has a different API that cannot import `trappist_udp.py`.

```
micromamba create -p env -c conda-forge python=3.11 pykep=2.6.4 pygmo numpy scipy numba matplotlib
env/bin/python make_submission.py runs/pool.npz        # exact check: rebuilds submission.json byte for byte
env/bin/python fast_eval.py; env/bin/python hv.py; env/bin/python scalar.py; env/bin/python lottery.py   # self-checks
```

**Run it on your own machine (Windows), gently.** Double-click `run.bat`, or from a terminal in this folder:

```
run.bat --minutes 120 --threads 2 --rest 1
```

The first run downloads micromamba and builds `env\` (about 1 GB). It then searches for `--minutes` (default 60)
and stops early on Ctrl+C. Heat stays low because:
- it uses only `--threads` CPU threads (default: a quarter of them);
- it runs at idle priority and in Windows 11 efficiency mode (about 30% lower clocks, measured);
- it pauses after each round for `--rest` times the round's duration (default 0.5).

For less heat, use fewer threads or a longer rest. Each finished round goes into `runs/pool.npz` straight away. At the
end, if the pool improved, `submission.json` and `front.npz` are rebuilt and checked with the ESA code; then commit
them. The window shows one line per round; details go to `runs/campaign.log`. On Linux: `env/bin/python campaign.py`.

Searching further by hand (illustrative; seeds are not a recipe for the exact pool). Every step reads and writes `runs/`:

```
env/bin/python search.py 0                                         # global beam run -> runs/beam_0.npz (~3 min, 4 cores)
env/bin/python lottery.py runs/lot_1.npz 1 8 1500 1280 1500 runs/*.npz   # 8 lottery batches of 1500 new arrivals (T0 1280-1500 d)
env/bin/python refine.py warm:2 runs/warm2_s1.npz 1 80 runs/*.npz   # refinement round (also local:DT, warmx:DT, suffix:K, scan:K)
env/bin/python refine.py compact:3000 runs/pool.npz runs/*.npz      # fold all runs back into the pool
env/bin/python make_submission.py runs/pool.npz                    # select, verify, write submission.json
```
