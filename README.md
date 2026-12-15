# An exact generalized Riemann problem solver of arbitrary order for strictly hyperbolic systems

Yucheng Zhang, Digvijay Wadekar and Clint Dawson, [arXiv:2612.21518](https://arxiv.org/abs/2612.21518).

This repository holds the paper and the code that reproduces its figures, tables and results.

## Contents

The three notebooks in `code/` are the place to start:

- `01_quick_start.ipynb`: the solver as a black box, for shallow water and Euler, against TT and a simulation
- `02_figures_and_tables.ipynb`: every figure and table of the paper, made from the stored results
- `03_numbers_in_the_text.ipynb`: numbers stated in the paper's sentences, recomputed and checked against the paper

The code, also in `code/`:

- `grpm_solver.py`: implementation B (NumPy, SciPy)
- `grpkit/`: implementation A (`grpm_general`, `rp_general`, `elementary`; JAX), the specialised Euler and shallow-water solvers, and the reference schemes of the simulations and of Figure 3
- `general_grpm.py`: a black-box interface with `exact()` (implementation B, or A on request), `tt()` (Toro-Titarev), `simulate()` and `compare()`
- `euler_problems.py`: the Euler equations of the tests, with Toro's exact Riemann solver
- `tools/`: the scripts that make the figures, tables and numbers of the paper (see below)
- `results/`: the stored results they are made from

`paper/` holds the LaTeX source of the preprint (elsarticle).

## Quick start

All commands are run in `code/`.

```bash
pip install -r requirements.txt
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
python3 -W ignore tools/make_paper_figs.py      # figures and tables, about 20 s
python3 -W ignore tools/check_paper_numbers.py  # numbers in the text, about 1.5 min
cd ../paper && latexmk -pdf exact_grpm_general.tex
```

`make_paper_figs.py` writes the figures and tables of the paper from `code/results/`; only the series of Figure 3 are recomputed. `check_paper_numbers.py` recomputes numbers that the paper states in its sentences (33 statements) and checks each against the value written in the paper; for Section 5.1 it uses `castro_toro_by_hand.py`, which computes orders one and two of the Castro-Toro test by hand.

The three notebooks run as they are in Jupyter, about 2.5 min together.

## Recomputing the stored results

Each figure and table is made from a file in `code/results/`. To compute these files again, run in `code/`:

```bash
# specialised.json: Table 4 (about 2 min, with the default number of threads)
env -u OMP_NUM_THREADS JAX_PLATFORMS=cpu python3 -W ignore tools/specialised.py

# exact_solutions.json, a_vs_b.json, castro_toro_coefficients.json, units.json:
# Tables 2, 3, 4, A.5, A.6 and most numbers in the text (about 70 min)
JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 python3 -W ignore tools/experiments.py \
    exact_solutions a_vs_b castro_toro_coefficients units

# run_times.json: run times of Section 4.4 (about 1 min, alone on an idle machine)
JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 python3 -W ignore tools/experiments.py run_times

# exact_flow_and_swe.npz: Figures 4 and 5, and the twelve shallow-water cases
# of Section 5.3 (about 2 min)
JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 python3 -W ignore tools/exact_flow_and_swe.py

# robustness.json: a few numbers in Sections 4.3, 4.4 and 5.2 (about 1.5 min)
JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 python3 tools/robustness_cases.py

# simulations.json: Table A.7 (on a GPU; simulations with 256 000 cells)
python3 -W ignore tools/simulations.py mhd van_der_waals

# castro_toro_rcm.npz: Figure 3 (on a GPU; random choice method, 128 000 cells)
python3 -W ignore tools/castro_toro.py
```

Then run `make_paper_figs.py` and `check_paper_numbers.py` again.

With these thread settings the commands reproduce the stored results exactly (the two GPU runs were repeated on one GPU only). Another number of BLAS threads changes quantities at the level of 1e-12 to 1e-11 in their last digits. The paper quotes bounds that hold either way, except the median of the Euler problems against the specialised solver in Table 4 (1.4e-13 with the default number of threads, 1.5e-13 with one thread).

## Acknowledgements

The code was written with the help of Claude Opus 5.5 (Anthropic). Claude Fable 5.2 (Anthropic) and GPT 6.2 Astra (OpenAI) were used as adversarial reviewers that searched the code for errors.
