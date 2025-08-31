from abc import abstractmethod
import copy
import matplotlib.pyplot as plt
import numpy as np
import math
import random as rnd
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from Storage import *

class Agent:

    """
    Base class for agent types. This class forms a basis for the other agents to function from.
    """

    def __init__(
            self,
            environment: 'Environment',
            agents_container: 'AgentContainer',
            ID: str,
            knowledge: 'AgentKnowledge',
            start_position: list,
            fuel: float,
            defence_units: int,
            freight: float,
            minimum_velocity: float,
            maximum_velocity: float,
            max_carrying_capacity: float,
            agent_color: str,
            fuel_consumption_per_km: float = 0.1,
    ):

        # Set the environment and container in which the agent exists in the open world.
        self.environment = environment
        self.agents_container = agents_container
        self.ID = ID
        self.agents_container.add_agent(agent=self)

        # Initialize knowledge container.
        self.knowledge = copy.deepcopy(knowledge)

        # Set the initial position of the agent and empty velocity. Velocity is always changed when agent is moved.
        self.position = start_position.copy()
        self.velocity = None

        # Set agent elimination status.
        self.eliminated = False

        # Set color of agent to plot.
        self.color = agent_color

        # Set attributes for resources.
        self.fuel = fuel
        self.initial_fuel = fuel
        self.defence_units = defence_units
        self.freight = freight

        self.max_carrying_capacity = max_carrying_capacity

        # Set attributes for limit of the velocity the agent can have.
        self.minimum_velocity = minimum_velocity
        self.maximum_velocity = maximum_velocity

        # Set distance to track movement of agent.
        self.movement_direction = None
        self.distance_covered_in_area = 0

        # Set action attribute. Only relevant for RL.
        self.action = None

        # Set attribute for a target area the agent must move to.
        self.target_position = [None, None]
        self.newly_deployed = True

        # Set fuel consumption
        self.fuel_economy = fuel_consumption_per_km

        # Set plotting attribute
        self.moving_agent = None

    def draw_in_environment(self, ax: plt.Axes) -> None:
        """
        Method to plot draw the agent in the environment.
        """

        if self.moving_agent is None:
            self.moving_agent = ax.scatter(self.position[0], self.position[1], color=self.color)

        else:
            if not self.eliminated:
                self.moving_agent.set_offsets(self.position)
            else:
                self.moving_agent.set_offsets([np.nan, np.nan])

    def move(
            self,
            direction: list,
            velocity: float,
            time_step: float
    ) -> None:

        # When direction changes, set distance covered in area to 0.
        if direction != self.movement_direction:
            self.distance_covered_in_area = 0

        # Set movement direction.
        self.movement_direction = direction

        # Change the velocity to the input velocity.
        self.velocity = velocity

        # Change the distance covered in the area.
        if direction != [0, 0]:
            self.distance_covered_in_area += velocity * time_step

        # Check if the agent passes to a new area.
        if self.distance_covered_in_area >= self.environment.area_size:

            # If the agent was newly deployed, change the newly deployed status to False.
            if self.newly_deployed:
                self.newly_deployed = False

            # Set the new position of the agent
            self.position[0] += direction[0] * self.environment.area_size
            self.position[1] += direction[1] * self.environment.area_size

            self.distance_covered_in_area = 0

            # When the agent reaches the target position, set the target position to the nearst base.
            if self.position == self.target_position:

                if self.distance_from_home_base > self.distance_from_forward_base:
                    self.target_position = self.environment.forward_base_coordinates
                else:
                    self.target_position = self.environment.home_base_coordinates

        # Adjust fuel for the distance covered.
        if direction != [0, 0]:
            self.fuel -= velocity * time_step * self.fuel_economy
        else:
            self.fuel -= time_step * self.fuel_economy * self.minimum_velocity

        # When the agent runs out of fuel, it is eliminated.
        if self.fuel < 0:
            self.eliminated = True

    @abstractmethod
    def evaluate_survival(self) -> None:
        pass

    @property
    def distance_from_home_base(self):
        return math.dist(self.position, self.environment.home_base_coordinates)

    @property
    def distance_from_forward_base(self):
        return math.dist(self.position, self.environment.forward_base_coordinates)

    @property
    def distance_from_target(self) -> float:
        """
        Returns the distance from the target position.
        """
        return math.dist(self.position, self.target_position)

    @property
    def carrying_weight(self) -> float:
        """
        Returns current carrying weight.
        """
        return self.fuel + self.defence_units * 10 + self.freight

    @property
    def max_allowed_velocity(self) -> float:
        """
        Returns maximum allowed speed for the current weight being carried.
        """
        return self.minimum_velocity + (1 - self.carrying_weight / self.max_carrying_capacity) * (self.maximum_velocity - self.minimum_velocity)


class ReconAgent(Agent):

    """
    Class to define the recon agent.
    """

    def __init__(
            self,
            ID: str,
            environment: 'Environment',
            agents_container: 'AgentContainer',
            knowledge: 'AgentKnowledge',
            start_position: list,
            fuel: float,
            defence_units: int,
            minimum_velocity: float = 25,
            maximum_velocity: float = 85,
            max_carrying_capacity: float = 500,
            fuel_consumption_per_km: float = 0.1,
    ):

        super().__init__(
            environment=environment,
            agents_container=agents_container,
            knowledge=knowledge,
            ID=ID,
            start_position=start_position,
            fuel=fuel,
            defence_units=defence_units,
            freight=0,
            minimum_velocity=minimum_velocity,
            maximum_velocity=maximum_velocity,
            max_carrying_capacity=max_carrying_capacity,
            fuel_consumption_per_km=fuel_consumption_per_km,
            agent_color='orange'
        )

        self.knowledge_gained = 0

    def evaluate_survival(
            self,
    ) -> None:

        # Get elimination chance on the map.
        base_elimination_chance = self.environment.get_elimination_chance(self.position[0], self.position[1])

        # Get old size of elimination knowledge to determine how much knowledge was gained.
        old_knowledge_size = len(self.knowledge)

        # Add knowledge.
        self.knowledge.add_elimination_chance_knowledge(
            x=self.position[0],
            y=self.position[1],
            elimination_chance=base_elimination_chance
        )
        if self.position[1] != self.environment.y_range[-1]:
            self.knowledge.add_elimination_chance_knowledge(
                x=self.position[0],
                y=self.position[1] + self.environment.area_size,
                elimination_chance=self.environment.get_elimination_chance(self.position[0], self.position[1] + self.environment.area_size)
            )
        if self.position[1] != self.environment.y_range[0]:
            self.knowledge.add_elimination_chance_knowledge(
                x=self.position[0],
                y=self.position[1] - self.environment.area_size,
                elimination_chance=self.environment.get_elimination_chance(self.position[0], self.position[1] - self.environment.area_size)
            )
        if self.position[0] != self.environment.x_range[0]:
            self.knowledge.add_elimination_chance_knowledge(
                x=self.position[0] - self.environment.area_size,
                y=self.position[1],
                elimination_chance=self.environment.get_elimination_chance(self.position[0]  - self.environment.area_size, self.position[1])
            )
        if self.position[0] != self.environment.x_range[-1]:
            self.knowledge.add_elimination_chance_knowledge(
                x=self.position[0] + self.environment.area_size,
                y=self.position[1],
                elimination_chance=self.environment.get_elimination_chance(self.position[0] + self.environment.area_size, self.position[1])
            )

        # Update knowledge gained.
        self.knowledge_gained += len(self.knowledge) - old_knowledge_size

        # Get the defence units from other agents in the area.
        agents_in_area = self.agents_container.get_agents_in_area(self.position)
        if len(agents_in_area) > 0:
            extra_defence_units = 0
            for agent in agents_in_area:
                extra_defence_units += agent.defence_units
        else:
            extra_defence_units = 0

        # First use standard method to evaluate survival
        if rnd.uniform(0, 1) < base_elimination_chance - (self.defence_units + extra_defence_units) * 0.005 - self.velocity * 0.001:

            # If the previous evaluation resulted in elimination, there is a 20% chance of survival.
            if rnd.uniform(0, 1) < 0.8:
                self.eliminated = True
