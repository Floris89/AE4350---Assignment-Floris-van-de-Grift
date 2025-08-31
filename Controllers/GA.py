import numpy as np
import math
import random as rnd
from typing import TYPE_CHECKING
from Controllers.General import Policy

if TYPE_CHECKING:
    from Operators import *

class ReconPolicy(Policy):

    def __init__(
            self,
            exploration_weight: float,
            target_position_weight: float,
            risk_tolerance: float,
            risk_weight: float,
            return_weight: float,
            risk_velocity_factor: float,
            return_margin: float
    ):

        # Store weights.
        self.exploration_weight = exploration_weight
        self.target_position_weight = target_position_weight
        self.risk_tolerance = risk_tolerance
        self.risk_weight = risk_weight
        self.return_weight = return_weight
        self.risk_velocity_factor = risk_velocity_factor
        self.return_margin = return_margin

    def make_decision(self, agent: 'ReconAgent', risk_interpolation_fill_value: float = np.nan):

        # Set variables to store best direction.
        best_direction = [0, 0]
        best_score = -np.inf
        best_direction_risk = 0

        # Set trackers for score and feasible directions.
        score_tracker = []
        feasible_directions = []

        # Loop over directions the agent could move in.
        for dx_i  in [-1, 0, 1]:
            for dy_j in [-1, 0, 1]:

                # Set the direction in terms of area size.
                direction = [dx_i, dy_j]

                # Get direction in terms of position.
                new_x = agent.position[0] + dx_i * agent.environment.area_size
                new_y = agent.position[1] + dy_j * agent.environment.area_size

                # Skip the direction if it is not feasible.
                if new_x > agent.environment.x_range[-1] or new_x < agent.environment.x_range[0] or new_y > agent.environment.y_range[-1] or new_y < agent.environment.y_range[0]:
                    continue
                elif (agent.position == agent.environment.home_base_coordinates or agent.position == agent.environment.forward_base_coordinates) and direction == [0, 0]:
                    continue
                else:
                    feasible_directions.append(direction)

                # Check if the area has previously been explored.
                previously_explored = agent.knowledge.previously_visited(new_x, new_y)

                # Interpolate the risk for the new areas given the current map knowledge.
                if not previously_explored:
                    direction_risk, direction_uncertainty = agent.knowledge.interpolate_elimination_knowledge(new_x, new_y, risk_interpolation_fill_value)
                else:
                    direction_risk = agent.environment.get_elimination_chance(new_x, new_y)
                    direction_uncertainty = 0

                # Get the distance to the target area, normalized by the diagonal distance of the operating map.
                normalized_distance_to_target = math.dist([new_x, new_y], agent.target_position) / agent.environment.diagonal_size

                # Calculate the fuel required to directly go back to the nearest base.
                return_distance = min(math.dist([new_x, new_y], agent.environment.home_base_coordinates),
                                                 math.dist([new_x, new_y], agent.environment.forward_base_coordinates))

                normalized_return_fuel_required = (return_distance * self.return_margin * agent.fuel_economy - agent.fuel) / agent.initial_fuel

                # Evaluate the final direction metrics.
                exploration_score = direction_uncertainty * self.exploration_weight
                # flocking_score = flocking_bonus * self.flocking_weight
                flocking_score = 0
                target_score = (1 - normalized_distance_to_target) * self.target_position_weight
                risk_penalty = max(0, (direction_risk - agent.defence_units * 0.005 - self.risk_tolerance) * self.risk_weight)
                return_penalty = normalized_return_fuel_required * self.return_weight

                direction_score = exploration_score + flocking_score + target_score - risk_penalty - return_penalty

                # Add score to the tracker.
                score_tracker.append(direction_score)

                if direction_score > best_score:
                    best_score = direction_score
                    best_direction = direction
                    best_direction_risk = direction_risk

        # If there is no difference in the direction being taken, just pick a random one.
        if len(set(score_tracker)) == 1:
            best_direction = feasible_directions[rnd.randint(0, len(feasible_directions) - 1)]

        velocity = agent.minimum_velocity + min(1, self.risk_velocity_factor * best_direction_risk) * (agent.max_allowed_velocity - agent.minimum_velocity)

        return best_direction, velocity
