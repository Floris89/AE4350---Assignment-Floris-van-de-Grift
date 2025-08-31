import numpy as np
from typing import TYPE_CHECKING, Union

from Utility import FastLocalInterpolator

if TYPE_CHECKING:
    from Operators import Agent
    from .Environments import *


class AgentContainer:

    """
    Class to contain all active agents in the environment. This class also contain a method to get the agents in a
    certain position.
    """

    def __init__(
            self,
            environment: 'Environment'
    ):

        self.environment = environment
        self.agents = []

        self.n_eliminated_agents = 0

    def add_agent(
            self,
            agent: 'Agent'
    ) -> None:

        self.agents.append(agent)

    def remove_agent(
            self,
            agent: 'Agent'
    ) -> None:

        self.agents.remove(agent)

    def get_agents_in_area(
            self,
            position: list
    ) -> list:

        agents_in_area = []

        for agent in self.agents:
            if agent.position == position:
                agents_in_area.append(agent)

        return agents_in_area


class AgentKnowledge:

    def __init__(
            self,
            environment: 'Environment'
    ):

        self.environment = environment

        self.elimination_chance_knowledge = np.zeros_like(environment.elimination_chance_grid)
        self.previously_visited_grid = np.zeros_like(environment.elimination_chance_grid, dtype=bool)

        # Set corner points to true for previously explored. This allows for better interpolation of risk.
        self.previously_visited_grid[0, 0] = True
        self.previously_visited_grid[0, -1] = True
        self.previously_visited_grid[-1, 0] = True
        self.previously_visited_grid[-1, -1] = True

    def __add__(self, other):

        # Get the points where the other knowledge is nonzero, and where the other knowledge has been.
        other_knowledge_mask = other.elimination_chance_knowledge != 0
        other_visited_mask = other.previously_visited_grid == True

        # Create a new instance of the knowledge class, this is the combined knowledge.
        combined_knowledge = AgentKnowledge(self.environment)

        # Set the combined knowledge to the knowledge of the current instance and add the knowledge of the other. The
        # knowledge of the other always overwrites the current knowledge. The same is done for the points that have
        # previously been visited.
        combined_knowledge.elimination_chance_knowledge = self.elimination_chance_knowledge
        combined_knowledge.previously_visited_grid = self.previously_visited_grid
        combined_knowledge.elimination_chance_knowledge[other_knowledge_mask] = other.elimination_chance_knowledge[other_knowledge_mask]
        combined_knowledge.previously_visited_grid[other_visited_mask] = True

        return combined_knowledge

    def __len__(self):
        return int(np.count_nonzero(self.previously_visited_grid))

    def add_elimination_chance_knowledge(
            self,
            x: float,
            y: float,
            elimination_chance: float
    ):
        # Get the indices of the x and y values in the grids.
        i = np.searchsorted(self.environment.x_range, x)
        j = np.searchsorted(self.environment.y_range, y)

        # Change the elimination risk at the given x and y coordinates.
        self.elimination_chance_knowledge[i, j] = elimination_chance
        self.previously_visited_grid[i, j] = True

    def plot_elimination_knowledge(self):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()

        c = ax.pcolor(self.environment.grid_x, self.environment.grid_y, self.elimination_chance_knowledge, vmin=0, vmax=1)
        ax.set_aspect('equal')

        fig.colorbar(c, ax=ax)

        plt.show()

    def interpolate_elimination_knowledge(
            self,
            x: Union[float, np.ndarray],
            y: Union[float, np.ndarray],
            fill_value: float = np.nan
    ):

        if isinstance(x, float) and isinstance(y, float):
            interpolated_points = np.column_stack((x, y))

            mask = self.previously_visited_grid
            known_points = np.column_stack((
                self.environment.grid_x[mask].ravel(),
                self.environment.grid_y[mask].ravel()
            ))
            known_values = self.elimination_chance_knowledge[mask].ravel()
            interpolator = FastLocalInterpolator(known_points, known_values, k=min(np.count_nonzero(mask), 8), fill_value=fill_value)

            result, uncertainty = interpolator(interpolated_points)

            return result[0], uncertainty[0]

        else:
            xx, yy = np.meshgrid(x, y, indexing='ij')
            interpolated_points = np.column_stack((xx.ravel(), yy.ravel()))

            mask = self.previously_visited_grid
            known_points = np.column_stack((
                self.environment.grid_x[mask].ravel(),
                self.environment.grid_y[mask].ravel()
            ))
            known_values = self.elimination_chance_knowledge[mask].ravel()
            interpolator = FastLocalInterpolator(known_points, known_values, k=min(np.count_nonzero(mask), 8), fill_value=fill_value)

            results, uncertainties = interpolator(interpolated_points)

            return results.reshape(xx.shape), uncertainties.reshape(xx.shape)

    def previously_visited(
            self,
            x: Union[float, np.ndarray],
            y: Union[float, np.ndarray],
    ):
        # Get environment bounds
        x_min, x_max = self.environment.x_range[0], self.environment.x_range[-1]
        y_min, y_max = self.environment.y_range[0], self.environment.y_range[-1]

        if isinstance(x, float) and isinstance(y, float):
            # Check if out of bounds
            if x < x_min or x > x_max or y < y_min or y > y_max:
                return True
            i = np.searchsorted(self.environment.x_range, x)
            j = np.searchsorted(self.environment.y_range, y)
            return self.previously_visited_grid[i, j]
        else:
            x = np.asarray(x)
            y = np.asarray(y)
            # Create mask for out-of-bounds
            out_x = (x < x_min) | (x > x_max)
            out_y = (y < y_min) | (y > y_max)
            out_mask = np.outer(out_x, np.ones_like(y, dtype=bool)) | np.outer(np.ones_like(x, dtype=bool), out_y)
            # Indices for in-bounds
            i = np.clip(np.searchsorted(self.environment.x_range, x), 0, self.environment.x_range.size - 1)
            j = np.clip(np.searchsorted(self.environment.y_range, y), 0, self.environment.y_range.size - 1)
            patch = self.previously_visited_grid[np.ix_(i, j)]
            # Set out-of-bounds to True
            patch[out_mask] = True
            return patch
