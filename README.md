# quincke-sim

A simulation of **magnetic Quincke rollers**: tiny magnetic beads (0.02 mm) that roll when a strong electric field makes them spin, and can be steered, chained and piled up with a magnet.

![Changing the magnet direction and the electric drive in the live page](docs/live.gif)

It is modelled on the experiments in Reyes Garza et al., *Magnetic Quincke rollers with tunable single-particle dynamics and collective states*, [Science Advances 9, eadh2522 (2023)](https://www.science.org/doi/10.1126/sciadv.adh2522). This is an independent project, not the authors' code.

## Try it

**[Open the live simulation](https://bhaveshagarwal67.github.io/quincke-sim/)** in your browser. There is nothing to install. To use it offline, download [`live3d.html`](live3d.html) and open the file. Sliders change the electric drive **E** and the magnetic field **B** while the beads move, and the page tells you when your settings leave the range that was compared with the paper.

## What it shows

**Chains.** A magnetic field links the beads. They fall apart when it is removed.

![Beads forming chains, then falling apart](docs/chains.gif)

**Vortex.** A crowd held by a round magnet circles one way, and the other way after each pause. Orange is anticlockwise, blue is clockwise.

![A crowd of beads circling, stopping and reversing](docs/vortex.gif)

**Piles.** A magnet pulls beads against a wall. Strong drive shakes the pile loose. This one is slowed down about 2.3 times.

![A pile swelling when the drive is on](docs/pile.gif)

## How close is it to the experiment?

| | Simulation | Paper |
|---|---|---|
| Beads in chains at 0.67 / 0.84 / 0.93 / 1.01 V/µm | 99 / 99 / 97 / 41% | 100 / 96 / 81 / 35% |
| Chains 10 s after the magnet is removed | 0 to 5% left | fall apart |
| Pile growth at 2.3 V/µm, Fig. 3A / 3B / 3C | 1.63 / 1.85 / 1.34× | 1.53 / 2.11 / 1.34× |
| Vortex at 1.2 V/µm | steady, one direction | steady, one direction |
| Reversal when the drive restarts | 10 of 10 | every time |

The paper's chain and pile numbers were read off one published image each, so they are rough.

**Please read this before using the results:**

- **The model is fitted.** The repulsion between beads and their random motion were tuned to the chain and pile data. Pile depths at 1.9 V/µm were left out of the fit and came within 7%.
- **The vortex and its reversal are put in by hand.** Crowded beads are told to roll the way their neighbours do, and most restart the opposite way. The simulation shows this behaviour but does not explain it.
- **Known misses:** chains break too little at 0.93 V/µm, and the Fig. 3B pile does not grow at 1.2 V/µm (1.37× in the paper).
- **The motion is flat.** Beads move only across the floor. In the 3D pages their turning is drawn as rolling without slipping, not simulated.

A separate, physics-first version with nothing fitted between beads (`stage9_full_crowd.py`) gets the trends for chains and piles but does **not** produce the vortex. [`NOTES.md`](NOTES.md) covers every stage, including what failed.

## Run it yourself

You need Python 3 and `gcc` (the fast part is C and compiles itself).

```bash
pip install -r requirements.txt

python3 simulate.py chains 0.9 8     # drive [V/µm], magnetic field [mT]
python3 simulate.py pile 3B 2.0      # field direction as in Fig. 3A, 3B or 3C, then drive
python3 simulate.py vortex 1.4       # drive
python3 simulate.py                  # full comparison with the paper, about 6 min
python3 live3d.py                    # rebuild the live page
```

## What is where

| File | What it is |
|---|---|
| `simulate.py`, `simulate_kernel.c` | The fitted simulation: start here |
| `live3d.html` | Live 3D page with E and B sliders (built by `live3d.py` from `live_sim.js` and `live3d_template.html`) |
| `view3d.html` | 3D replay of recorded runs (built by `view3d.py`) |
| `quincke_core.py` | Shared physics and parameters, with the source of each value |
| `stage1_…` to `stage9_…` | How the model was built, from one bead to a full crowd |
| `NOTES.md` | The physics, every choice made, checks and open questions |

![Comparison of the simulation with the paper](simulate.png)
