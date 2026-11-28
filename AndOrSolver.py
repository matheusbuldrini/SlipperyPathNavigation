from Solver import Solver
from typing import Literal, cast
import numpy as np
import random

DEBUG = False

GOAL = b'G'
HOLE = b'H'

class AndOrSolver(Solver):
    
    map: np.ndarray
    map_height: int
    map_width: int

    def get_position(self):
        return self.gym_env.unwrapped.s

    def __init__(self, gym_env, max_nodes=1000):
        super().__init__(gym_env)
        self.nodes_expanded = 0
        self.max_nodes = max_nodes
        self.random = random.Random(self.env_config["seed"])

        if DEBUG: 
            print(f"{self.__class__.__name__} initialized with map:")
            print("map height:", self.map_height)
            print("map width:", self.map_width)
            print("initial position:", self.get_position())
            print(self.map)
            print("solving...")
        self.plan = self.and_or_search()
        self.current_plan = None
        self.metrics["planning_succeeded"] = self.plan is not None
        self.metrics["nodes_expanded"] = self.nodes_expanded
        if DEBUG: 
            print("solution:")
            print(self.plan)

    def get_next_action(self) -> Literal[0, 1, 2, 3]:
        if self.current_plan is None:
            self.current_plan = self.plan
            if self.current_plan is None:
                raise EOFError("No actions!")
        else:
            previous_action = list(self.current_plan.keys())[0]
            current_state = self.get_position()
            self.current_plan = self.current_plan[previous_action][current_state]

        action = list(self.current_plan.keys())[0]
        return cast(Literal[0, 1, 2, 3], action)

    def is_goal(self, state):
        x = state % self.map_width
        y = int(state / self.map_width)
        return self.map[y][x] == GOAL
    
    def is_hole(self, state):
        x = state % self.map_width
        y = int(state / self.map_width)
        return self.map[y][x] == HOLE

    def get_possible_outcomes(self, state, action):
        outcomes = []
        for prob, next_state, reward, terminated in self.gym_env.unwrapped.P[state][action]:
            if prob > 0:
                outcomes.append((prob, next_state, reward, terminated))
        return outcomes

    def is_cycle(self, state, path):
        return state in path

    def get_actions(self, state):
        # action order affects the number of recursive calls
        actions = [0, 1, 2, 3]
        self.random.shuffle(actions)
        return actions

    # plan = {action: {outcome_state: sub_plan}}

    def and_or_search(self):
        return self.or_search(self.get_position(), set())

    def or_search(self, state, path):
        if self.is_goal(state):
            return {}
        if self.nodes_expanded >= self.max_nodes:
            return None
        # reject cycles - reject paths that revisit the same tile
        if self.is_cycle(state, path):
            return None
        if self.is_hole(state):
            return None
        self.nodes_expanded += 1
        for action in self.get_actions(state):
            result = self.get_possible_outcomes(state, action)
            path_plus_state = path.union({state})
            plan = self.and_search(result, path_plus_state)
            if plan is not None:
                return {action: plan}
        return None

    def and_search(self, states, path):
        plans = {}
        if not states:
            return None
        for prob, s, reward, terminated  in states:
            plan = self.or_search(s, path)
            if plan is None:
                return None
            plans[s] = plan
        return plans
