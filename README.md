# SlipperyPathNavigation

## About
Each *Solver.py file implements an algorithms to "solve" the path navigation on the FrozenLake environment 

https://gymnasium.farama.org/environments/toy_text/frozen_lake/

the main.py file generates maps and calls the solvers in order to obtain performance metrics about each algorithm.

## Run
Tested in Python 3.15.2

```powershell
pip install -r requirements.txt
python main.py
```

## Reproducing the report

```
python run_experiments.py main      # all search, local search and value iteration runs (~70 min on 2 cores)
python run_experiments.py horizon   # value iteration with different step limits (~6 min)
python run_experiments.py ga        # the three genetic algorithms (~80 min)
python make_report_assets.py report_assets
```

`run_experiments.py` writes one JSON line per method, map and setting to `results/`.
`make_report_assets.py` builds every figure and table of the report from these files.
Settings: map sizes 4, 6, 8, 10, 12, 16, 20; map seeds 0-9 (GAs: sizes 4, 6, 8 and seeds 0-4);
frozen probability 0.8; deterministic and slip p = 0.8, 0.6, 1/3; step limit T = 25 * size;
planning seed 0; 1000 evaluation games with seeds 1000-1999.
The report numbers were produced with Python 3.13 and Gymnasium 1.3.0.
