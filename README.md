# SlipperyPathNavigation

## About
Each *Solver.py file implements an algorithms to "solve" the path navigation on the FrozenLake environment 

https://gymnasium.farama.org/environments/toy_text/frozen_lake/

## Run
You can run the experiments in your machine by following the instructions below. Alternatively, you can check the GitHub Actions tab for previous runs. 

Runs on Python 3.15.2, but should work with other versions as well.

Make sure to clear the results folder before running the scripts

```
pip install -r requirements.txt

rm -rf results
python run_experiments.py main      # all search, local search and value iteration runs (~70 min)
python run_experiments.py horizon   # value iteration with different step limits (~6 min)
python run_experiments.py ga        # the three genetic algorithms (~80 min)

rm -rf results report_assets
python make_report_assets.py report_assets
```

`run_experiments.py` writes one JSON line per method, map and setting to `results/`.

`make_report_assets.py` builds figures and tables from the jsonl files.
