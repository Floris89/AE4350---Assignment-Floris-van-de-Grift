import noise
import matplotlib.pyplot as plt
import numpy as np
import random as rnd
import math


class Environment:

    def __init__(
            self,
            length: float,
            width: float,
            area_size: float,
            home_base_center_offset: list = [0, 0],
            forward_base_center_offset: list = [0, 0],
            difficulty: float = 1.0,
            n_max_hotspots: int = 10
    ):

        # Raise an error if the combination of length or width with the area size yields a non-integer number of cells.
        if width % area_size != 0 or length % area_size != 0:
            raise ValueError('Length and width must be divisible by the area size.')

        # Set area size.
        self.area_size = area_size

        # Store the diagonal distance in the area.
        self.diagonal_size = np.sqrt(length ** 2 + width ** 2)

        # Generate a grid in the environment.
        self.x_range = np.arange(-width / 2 + area_size / 2, width / 2 + area_size / 2, area_size)
        self.y_range = np.arange(area_size / 2, length + area_size / 2, area_size)

        self.grid_x, self.grid_y = np.meshgrid(self.x_range, self.y_range, indexing='ij')

        # Get the coordinates of the home and forward base.
        # Check whether the map consists of an even or uneven number of areas in the width direction.
        if ((width / area_size) % 2) == 0:
            self.home_base_coordinates = [home_base_center_offset[0] * area_size  + area_size / 2, home_base_center_offset[1] * area_size + area_size / 2]
            self.forward_base_coordinates = [forward_base_center_offset[0] * area_size  + area_size / 2, length - forward_base_center_offset[1] * area_size - area_size / 2]
        else:
            self.home_base_coordinates = [home_base_center_offset[0] * area_size, home_base_center_offset[1] * area_size + area_size / 2]
            self.forward_base_coordinates = [forward_base_center_offset[0] * area_size, length - forward_base_center_offset[1] * area_size - area_size / 2]

        # Get the largest order of magnitude of the dimensions of the environment.
        length_om = math.floor(math.log10(length))
        width_om = math.floor(math.log10(width))
        noise_scale = 10 ** (max([length_om, width_om]) - 1)

        # Assign structured risks to the environment.
        self.elimination_chance_grid = np.zeros_like(self.grid_x)
        for i, x_i in enumerate(self.x_range):
            for j, y_j in enumerate(self.y_range):
                    self.elimination_chance_grid[i, j] = difficulty * max(0, min(1, rnd.uniform(1, 2.5) * (noise.pnoise2(x_i / noise_scale, y_j / noise_scale) + y_j / length) / 2))

        # Randomly shuffle the elimination chance in the width direction.
        self.elimination_chance_grid = np.roll(self.elimination_chance_grid, shift=rnd.randint(0, 10 ** width_om), axis=0)

        # Generate a random number of elimination hotspots.
        hotspots_coordinates = [(self.x_range[rnd.randint(0, len(self.x_range) - 1)], self.y_range[rnd.randint(0, len(self.y_range) - 1)]) for _ in range(rnd.randint(1, n_max_hotspots))]
        for i, x_i in enumerate(self.x_range):
            for j, y_j in enumerate(self.y_range):
                elimination_chance = 0
                for hotspot_x, hotspot_y in hotspots_coordinates:
                    distance_to_hotspot = abs(math.hypot(hotspot_x - x_i, hotspot_y - y_j))
                    elimination_chance += difficulty * max(0, 1 - distance_to_hotspot / (3 * area_size)) # Hotspot extends three area sizes in all perpendicular directions.

                self.elimination_chance_grid[i, j] = min(difficulty, self.elimination_chance_grid[i, j] + rnd.uniform(0.5, 1) * elimination_chance)

        # Set the elimination risk around the bases to zero.
        for i, x_i in enumerate(self.x_range):
            for j, y_j in enumerate(self.y_range):
                if (abs(x_i - self.home_base_coordinates[0]) <= area_size and abs(y_j - self.home_base_coordinates[1]) <= area_size) or (abs(x_i - self.forward_base_coordinates[0]) <= area_size and abs(y_j - self.forward_base_coordinates[1]) <= area_size):
                    self.elimination_chance_grid[i, j] = 0

    def get_elimination_chance(
            self,
            x: np.ndarray,
            y: np.ndarray
    ) -> np.ndarray:

        """
        Get the elimination chance at a given point.
        """

        # Get the indices of the x and y values in the grids.
        i = np.searchsorted(self.x_range, x)
        j = np.searchsorted(self.y_range, y)

        return self.elimination_chance_grid[i, j]

    def change_elimination_chance(
            self,
            x: np.ndarray,
            y: np.ndarray,
            new_elimination_chance
    ) -> None:

        """
        Method to adapt the elimination chance at some given coordinate(s)
        """

        # Get the indices of the x and y values in the grids.
        i = np.searchsorted(self.x_range, x)
        j = np.searchsorted(self.y_range, y)

        # Change the elimination risk at the given x and y coordinates.
        self.elimination_chance_grid[i, j] = new_elimination_chance

    def draw_elimination_chance_grid(self, show: bool = True):

        """
        Method to draw the elimination grid. Also return the figure and axis on which the grid is drawn.
        """

        fig, ax = plt.subplots()

        c = ax.pcolor(self.grid_x, self.grid_y, self.get_elimination_chance(self.grid_x, self.grid_y), vmin=0, vmax=1)
        ax.scatter(self.home_base_coordinates[0], self.home_base_coordinates[1], color='red')
        plt.annotate('Home base', xy=(self.home_base_coordinates[0], self.home_base_coordinates[1]), xytext=(self.home_base_coordinates[0] + 0.1, self.home_base_coordinates[1] + 0.2), color='red', fontsize=12)
        ax.scatter(self.forward_base_coordinates[0], self.forward_base_coordinates[1], color='blue')
        plt.annotate('Forward base', xy=(self.forward_base_coordinates[0], self.forward_base_coordinates[1]), xytext=(self.forward_base_coordinates[0] + 0.1, self.forward_base_coordinates[1] + 0.2), color='blue', fontsize=12)
        ax.set_aspect('equal')

        fig.colorbar(c, ax=ax)

        if show:
            plt.show()

        return fig, ax, c

if __name__ == '__main__':

    Environment(
        length=60,
        width=60,
        area_size=2,
        home_base_center_offset=[-5, 5],
        forward_base_center_offset=[0, 5]
    ).draw_elimination_chance_grid()