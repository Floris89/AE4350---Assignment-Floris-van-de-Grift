from Operators import *
from Controllers.General import Policy
import numpy as np

import random as rnd


class DummyHomeBasePolicy(Policy):

    def make_decision(self, agent: Agent, fuel_available):

        if isinstance(agent, ReconAgent):
            freight = 0
        else:
            freight = rnd.uniform(0, rnd.uniform(0, 0.33) * agent.max_carrying_capacity)

        fuel = min(0.9 * fuel_available, rnd.uniform(0.3, rnd.uniform(0, 0.7) * agent.max_carrying_capacity))
        defence_units = rnd.randint(0, int(rnd.uniform(0, 1) * (agent.max_carrying_capacity - freight - fuel) / 10))

        # Get home and forward base coordinates
        home_coordinates = agent.environment.home_base_coordinates
        forward_coordinates = agent.environment.forward_base_coordinates

        # Get all environment coordinate ranges
        env_x_range = agent.environment.x_range
        env_y_range = agent.environment.y_range

        # Get possible target positions between home and forward base
        if home_coordinates[0] < forward_coordinates[0]:
            target_x_range = [x for x in env_x_range if home_coordinates[0] <= x <= forward_coordinates[0]]
        else:
            target_x_range = [x for x in env_x_range if forward_coordinates[0] <= x <= home_coordinates[0]]

        target_y_range = [y for y in env_y_range if home_coordinates[1] < y < forward_coordinates[1]]

        # Select random target position within the defined ranges
        target_position = [rnd.choice(target_x_range), rnd.choice(target_y_range)]

        return fuel, defence_units, freight, target_position

class DummyForwardBasePolicy(Policy):

    def make_decision(self, agent: Agent, fuel_available):

        fuel = min(0.9 * fuel_available, rnd.uniform(0, rnd.uniform(0, 0.33) * agent.max_carrying_capacity))
        defence_units = rnd.randint(0, int(rnd.uniform(0, 1) * (agent.max_carrying_capacity - fuel) / 10))
        target_position = agent.environment.home_base_coordinates

        return fuel, defence_units, 0, target_position

class DummyGeneralPolicy(Policy):

    def make_decision(self, home_base: HomeCommander, forward_base: ForwardCommander):
        return {
            'new_home_recon_agents': min(5, home_base.n_free_agents) if len(home_base.agents_container.agents) <= 5 else 0,
            'new_home_security_agents': 0,
            'new_home_transport_agents': 0,
            'home_redeployment_agents': [home_base.stored_agents[-1]] if len(home_base.stored_agents) > 0 and len(home_base.agents_container.agents) <= 5 else [],
            'forward_redeployment_agents': [forward_base.stored_agents[-1]] if len(forward_base.stored_agents) > 0 and len(home_base.agents_container.agents) <= 5 else []
        }

