# Runs all the experiments used in the report and writes one JSON line per
# (solver, map, setting) to a results file.
#
#   python run_experiments.py main      -> all non-GA solvers, all sizes, all slip levels
#   python run_experiments.py ga        -> the three genetic algorithms (small maps only)
#   python run_experiments.py horizon   -> value iteration win probability for different step limits
#
# Every run uses 2 worker processes. Results go to results/<experiment>.jsonl.

import os
os.environ["TQDM_DISABLE"] = "1"

import sys
import json
import warnings
from multiprocessing import Pool
from time import perf_counter

warnings.filterwarnings("ignore")

from gymnasium.envs.toy_text.frozen_lake import generate_random_map
from AStarSolver import AStarSolver
from AStarWeightedSolver import AStarWeightedSolver
from AndOrSolver import AndOrSolver
from BFSSolver import BFSSolver
from DFSSolver import DFSSolver
from IDSSolver import IDSSolver
from DijkstraSolver import DijkstraSolver
from GreedySolver import GreedySolver
from ReplanningAStarSolver import ReplanningAStarSolver
from ValueIterationSolver import ValueIterationSolver
from HillClimbingSolver import HillClimbingSolver
from SimulatedAnnealingSolver import SimulatedAnnealingSolver
from GeneticSolver import GeneticSolver
from GeneticSolverNeural import GeneticSolverNeural
from GeneticSolverNeuralWithHoles import GeneticSolverNeuralWithHoles

# ---------------- settings ----------------
FROZEN_PROB = 0.8
EVALUATION_GAMES = 1000
EVALUATION_SEED = 1000      # games use seeds 1000..1999, planning uses seed 0
PLANNING_SEED = 0


def step_limit(size):
    # Gymnasium uses 100 steps for 4x4 and 200 for 8x8, i.e. 25 steps per row.
    # We keep the same rule for every size so big maps are not cut short.
    return 25 * size


SOLVERS = {
    "BFS": (BFSSolver, {}),
    "DFS": (DFSSolver, {}),
    "IDS": (IDSSolver, {}),
    "Greedy": (GreedySolver, {}),
    "Dijkstra": (DijkstraSolver, {}),
    "A*": (AStarSolver, {}),
    "Weighted A* (1.5)": (AStarWeightedSolver, {"weight": 1.5}),
    "Weighted A* (2.0)": (AStarWeightedSolver, {"weight": 2.0}),
    "Weighted A* (3.0)": (AStarWeightedSolver, {"weight": 3.0}),
    "Replanning A*": (ReplanningAStarSolver, {}),
    "AND-OR": (AndOrSolver, {}),
    "Value Iteration": (ValueIterationSolver, {"gamma": 0.99, "theta": 1e-4}),
    "Hill Climbing": (HillClimbingSolver, {"iterations": 1000, "training_games": 30}),
    "Simulated Annealing": (SimulatedAnnealingSolver, {"iterations": 1000, "training_games": 30,
                                                       "start_temperature": 0.02, "end_temperature": 0.0002}),
    "GA (move list)": (GeneticSolver, {"population_size": 100, "max_gens": 100,
                                       "mutation_rate": 0.05, "early_return": True}),
    "Neural GA": (GeneticSolverNeural, {"number_of_hidden_units": 100, "population_size": 100, "max_gens": 100,
                                        "mutation_rate": 0.05, "mutation_strength": 0.1,
                                        "random_gen_deviation": 0.5, "early_return": True}),
    "Neural GA + holes": (GeneticSolverNeuralWithHoles, {"number_of_hidden_units": 100, "population_size": 100,
                                                         "max_gens": 100, "mutation_rate": 0.05,
                                                         "mutation_strength": 0.1, "random_gen_deviation": 0.5,
                                                         "early_return": True}),
}
GA_NAMES = ["GA (move list)", "Neural GA", "Neural GA + holes"]
MAIN_NAMES = [n for n in SOLVERS if n not in GA_NAMES]


def make_config(size, seed, success_rate, max_steps=None):
    slippery = success_rate < 1.0
    return {
        "map_name": [size, FROZEN_PROB, seed],
        "desc": generate_random_map(size, FROZEN_PROB, seed),
        "is_slippery": slippery,
        "success_rate": success_rate,
        "max_episode_steps": max_steps or step_limit(size),
        "seed": PLANNING_SEED,
        "evaluation_games": EVALUATION_GAMES if slippery else 1,
        "evaluation_seed": EVALUATION_SEED,
    }


def run_one(job):
    name, size, seed, success_rate, max_steps = job
    solver, args = SOLVERS[name]
    config = make_config(size, seed, success_rate, max_steps)
    start = perf_counter()
    instance = solver(config, **args)
    planning_time = perf_counter() - start
    instance.metrics["planning_time_seconds"] = planning_time
    if max_steps is not None:      # horizon experiment: only the exact probability matters
        metrics = dict(instance.metrics)
    else:
        metrics = instance.evaluate(config)
    clean = {k: (float(v) if isinstance(v, (int, float, bool)) else v)
             for k, v in metrics.items() if isinstance(v, (int, float, bool, str))}
    return {"solver": name, "size": size, "seed": seed, "success_rate": success_rate,
            "max_episode_steps": config["max_episode_steps"], "metrics": clean}


def jobs_for(experiment):
    jobs = []
    if experiment == "main":
        for size in [4, 6, 8, 10, 12, 16, 20]:
            for seed in range(10):
                for p in [1.0, 0.8, 0.6, 1 / 3]:
                    for name in MAIN_NAMES:
                        jobs.append((name, size, seed, p, None))
    elif experiment == "ga":
        for size in [4, 6, 8]:
            for seed in range(5):
                for p in [1.0, 1 / 3]:
                    for name in GA_NAMES:
                        jobs.append((name, size, seed, p, None))
    elif experiment == "horizon":
        for size in [4, 6, 8, 10, 12, 16, 20]:
            for seed in range(10):
                for steps in [100, 200, step_limit(size), 1000, 5000]:
                    jobs.append(("Value Iteration", size, seed, 1 / 3, steps))
    # slow jobs first so the two workers finish at about the same time
    jobs.sort(key=lambda j: -j[1])
    return jobs


if __name__ == "__main__":
    experiment = sys.argv[1]
    os.makedirs("results", exist_ok=True)
    out_path = f"results/{experiment}.jsonl"
    done = set()
    if os.path.exists(out_path):   # resume: skip jobs already in the file
        for line in open(out_path):
            r = json.loads(line)
            done.add((r["solver"], r["size"], r["seed"], round(r["success_rate"], 4),
                      r["max_episode_steps"] if experiment == "horizon" else None))
    jobs = [j for j in jobs_for(experiment)
            if (j[0], j[1], j[2], round(j[3], 4), j[4]) not in done]
    print(f"{experiment}: {len(jobs)} jobs to run", flush=True)
    start = perf_counter()
    with Pool(2) as pool, open(out_path, "a") as out:
        for i, result in enumerate(pool.imap_unordered(run_one, jobs, chunksize=1), 1):
            out.write(json.dumps(result) + "\n")
            out.flush()
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} done, {perf_counter() - start:.0f} s", flush=True)
