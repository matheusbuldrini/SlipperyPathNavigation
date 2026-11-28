import random
from Solver import Solver
from typing import Literal, cast
import numpy as np

DEBUG = False

INF = 10000000
GOAL = b'G'
HOLE = b'H'


class GeneticSolver(Solver):

    map: np.ndarray
    map_height: int
    map_width: int
    actions: list[Literal[0, 1, 2, 3]]
    possible_actions = [0, 1, 2, 3]

    def get_position(self):
        return self.gym_env.unwrapped.s

    def __init__(self,gym_env,population_size,max_gens, mutation_rate, early_return):
        super().__init__(gym_env)

        self.population_size = population_size
        self.max_gens = max_gens
        self.mutation_rate = mutation_rate
        self.early_return = early_return
        self.max_actions_per_individual = self.env_config["max_episode_steps"]
        self.random = random.Random(self.env_config["seed"])
        
        if DEBUG:
            print(f"{self.__class__.__name__} initialized with map:")
            print("map height:", self.map_height)
            print("map width:", self.map_width)
            print("initial position:", self.get_position())
            print(self.map)
            print("solving...")

        best_individual, best_fitness = self.genetic()

        planning_succeeded = best_fitness >= INF - self.max_actions_per_individual
        self.actions = list(best_individual)
        self.metrics["planning_succeeded"] = planning_succeeded
        self.metrics["nodes_expanded"] = None

        if DEBUG:
            print("best:", (best_individual, best_fitness))
            print("list of actions:", self.actions)
            if not planning_succeeded:
                print("could not solve")

    def get_next_action(self) -> Literal[0, 1, 2, 3]:
        if len(self.actions) > 0:
            action = self.actions.pop(0)
            return cast(Literal[0, 1, 2, 3], action)
        raise EOFError("No actions!")


    # individual = tuple(action1, action2, action3, ... , actionN)
    def generate_random_individual(self):
        return tuple(self.random.choices(self.possible_actions, k=self.max_actions_per_individual))

    def select_parents(self, population, k):
        return self.get_best(population, k)
    
    def get_best(self, population, k):
        def get_fitness(item):
            # item = (individual, fitness)
            return item[1]
        
        sorted_pop = sorted(population.items(), key=get_fitness, reverse=True)
        return sorted_pop[:k]

    # receives [(tuple(action1, actionN), fitness), ((tuple(action1, actionN), fitness)]
    # should return just the tuple of actions (not with the fitness)
    def crossover(self, parents):
        result = []
        len_parents = len(parents) - 1
        for i in range(self.max_actions_per_individual):
            parent_idx = self.random.randint(0, len_parents)
            result.append(parents[parent_idx][0][i])
        return tuple(result)

    # receives tuple(action1, actionN)
    # should return just the tuple of actions (not with the fitness)
    def mutate(self, individual):
        new_actions = list(individual)
        for i in range(len(new_actions)):
            if self.random.random() < self.mutation_rate:
                new_actions[i] = self.random.choice(self.possible_actions)
        return tuple(new_actions)
    
    # get next gen:
    # 1st: crossover:
    #   pick randomly one action from one parent or the other
    # 2nd: add a bit of mutation
    # done, generated one child
    # repeat: select parents again, do crossover and mutation again and repeat untill population is full
    def get_next_gen(self, population):
        new_pop = dict()
        counter = 0
        limit = 10*self.population_size

        # keep best (elitism)
        best = self.get_best(population, 1)[0]
        if DEBUG: print("best" + str(best))
        new_pop[best[0]]=best[1]

        while len(new_pop) < self.population_size and counter < limit:
            counter += 1
            parents = self.select_parents(population, 2)
            child_actions = self.crossover(parents)
            child_actions = self.mutate(child_actions)

            if child_actions not in new_pop:
                new_pop[child_actions] = 0

        if len(new_pop) < self.population_size:
            print("WARNING: could not fully generate next gen. too many duplicated children.")

        return new_pop

    def genetic(self):
        population = dict() # population[individual] = fitness
        #generate first individuals
        for i in range(self.population_size):
            individual = self.generate_random_individual()
            population[individual] = 0 # init fitness = 0

        for gen_number in range(self.max_gens):
            if DEBUG: print(gen_number)
            goal_reached = False
            for individual in population:
                self.gym_env.reset(seed=self.env_config["seed"])
                self.metrics["planning_simulation_count"] += 1

                # fitness = INF - steps    if reached goal 
                #            steps          otherwise
                steps = 0
                reward = 0
                for action in individual:
                    observation, reward, terminated, truncated, info = self.gym_env.step(action)
                    if float(reward) > 0 or float(reward) < 0 or terminated or truncated:
                        break
                    steps += 1

                if float(reward) > 0:
                    goal_reached = True
                    new_fitness = INF - steps
                else:
                    new_fitness = steps
                population[individual] = new_fitness

                if self.early_return and goal_reached:
                    return self.get_best(population, 1)[0]

            # print population
            if DEBUG:
                for individual,fitness in population.items():
                    print(f"{fitness}: {individual}")

            next_gen = self.get_next_gen(population)
            if DEBUG: 
                print("next gen:")
                for c in next_gen:
                    if DEBUG: print("\t"+str(c))

            #last gen
            if gen_number == self.max_gens -1:
                break
            
            population = next_gen

        return self.get_best(population, 1)[0]
