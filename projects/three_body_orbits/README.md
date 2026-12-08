# Three-body orbit simulation

This directory holds Python code for simulating three gravitating bodies in `astro-projects`. The scripts integrate Newton's equations of motion using fourth-order Runge-Kutta (RK4) steps and track system invariants over time.

## Physics model

Each body $i$ has mass $m_i$, position $\mathbf{r}_i$, and velocity $\mathbf{v}_i$ under mutual Newtonian gravity:

$$m_i \frac{d^2\mathbf{r}_i}{dt^2} = G \sum_{j \neq i} m_i m_j \frac{\mathbf{r}_j - \mathbf{r}_i}{\|\mathbf{r}_j - \mathbf{r}_i\|^3}$$

Initial conditions shift into the center-of-mass frame so total linear momentum stays zero. Each run logs total mechanical energy and total angular momentum to monitor numerical step accuracy.

## Planned files

- `simulate.py`: Sets initial conditions, calls RK4 integration, and saves trajectory and diagnostic arrays.
- `diagnostics.py`: Computes energy drift, angular momentum error, and trajectory separation metrics.
- `plots.py`: Generates orbit plots and time-series error charts.

## Usage

Run commands from the `projects/three_body_orbit` folder on the `main` branch:

```bash
python simulate.py
python plots.py