# double-pendulum

An interactive double pendulum simulator. It animates the pendulum with a fading
trail and shows a Lyapunov map of starting angles: click a point on the map to
start the pendulum from those angles and see how chaotic it is.

![Double pendulum simulator: the animated pendulum with its trail on the left, the Lyapunov map and controls on the right](docs/screenshot.png)

## Install

Requires Python 3.9+.

With venv:

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy numba pyqtgraph PySide6
```

Or with conda:

```bash
conda create -n double-pendulum -c conda-forge python=3.12 numpy numba pyqtgraph pyside6
conda activate double-pendulum
```

## Run

```bash
python main.py
```

A Lyapunov map is already cached in `data/`. To rebuild it:

```bash
python scripts/compute_map.py --force
```

To run the tests:

```bash
pip install pytest
pytest
```
