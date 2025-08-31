import matplotlib.pyplot as plt
import numpy as np
import random as rnd
from scipy.stats import linregress

from Simulators.GA import parallel_recon_training_simulation
from Controllers.GA import *


class GeneticAlgorithm:

    def __init__(
            self,
            population_size: int,
            policy_to_optimize: str,
            percentage_to_breed: float,
            simulation_arguments: dict,
            fitness_evaluations_per_generation: int
    ):

        # Set some attributes relevant to the population inception.
        self.population_size = population_size
        self.policy_to_optimize = policy_to_optimize
        self.percentage_to_breed = percentage_to_breed
        self.simulation_arguments = simulation_arguments
        self.fitness_evaluations_per_generation = fitness_evaluations_per_generation

        # Initialize a list to contain the population.
        self.population = []
        self.fitness_history = []

        # Make the initial population.
        if self.policy_to_optimize == 'recon':
            for _ in range(population_size):
                # Copy the simulation arguments.
                simulator_input = self.simulation_arguments.copy()

                # Change the recon policy in the simulator input.
                simulator_input['recon_policy'] = ReconPolicy(
                    exploration_weight=rnd.uniform(0, 5),
                    target_position_weight=rnd.uniform(0, 5),
                    risk_tolerance=rnd.uniform(0, 1),
                    risk_weight=rnd.uniform(0, 5),
                    return_margin=rnd.uniform(0, 5),
                    return_weight=rnd.uniform(0, 5),
                    risk_velocity_factor=rnd.uniform(0, 5)
                )

                # Add the simulator input to the population.
                self.population.append(simulator_input)

    def run(self, termination_threshold: float = 1e-2, converged_generations_for_termination: int = 3,
            max_generations: int = 250, plot_progress: bool = False):

        # Compute the population fitness.
        all_fitness = []
        for _ in range(self.fitness_evaluations_per_generation):
            # Get the fitness of the simulator outputs.
            if self.policy_to_optimize == 'recon':
                generation_fitness = parallel_recon_training_simulation(self.population)
            all_fitness.append(generation_fitness)

        # Correct the fitness for standard deviation.
        corrected_generation_fitness = np.mean(all_fitness, axis=0) - np.std(all_fitness, axis=0)

        # Get the parameters for the breeding population.
        min_breeding_fitness = np.percentile(corrected_generation_fitness, 100 - self.percentage_to_breed)
        breeding_fitness = [fitness for fitness in corrected_generation_fitness if fitness >= min_breeding_fitness]
        mean_breeding_fitness = np.mean(breeding_fitness)
        self.fitness_history.append(mean_breeding_fitness)

        # Set up control to drive and track the generation loop.
        iterate_generations = True
        converged_generations = 0
        generation_counter = 0
        stagnation_counter = 0
        mutation_factor = 0

        # Evolve the policy until the value of the fitness function converges.
        while iterate_generations:

            # Get the population to breed.
            breeding_mask = corrected_generation_fitness >= min_breeding_fitness
            breeding_population = [simulator_input for simulator_input, keep in zip(self.population, breeding_mask) if
                                   keep]

            # Replace the population with the breeding population.
            self.population = breeding_population.copy()

            # Breed the breeding population until the population reaches the desired size again.
            while len(self.population) < self.population_size:

                # Select two random individuals from the breeding population
                parent_1 = breeding_population[rnd.randint(0, len(breeding_population) - 1)]
                parent_2 = breeding_population[rnd.randint(0, len(breeding_population) - 1)]

                # Breed the policy that must be optimized.
                new_simulator_input = self.simulation_arguments.copy()
                if self.policy_to_optimize == 'recon':

                    # Sometimes inject a random new individual.
                    if rnd.uniform(0, 1) < mutation_factor * 0.1 + 0.1:
                        # Copy the simulation arguments.
                        new_simulator_input = self.simulation_arguments.copy()

                        # Change the recon policy in the simulator input.
                        new_simulator_input['recon_policy'] = ReconPolicy(
                            exploration_weight=rnd.uniform(0, 5),
                            target_position_weight=rnd.uniform(0, 5),
                            risk_tolerance=rnd.uniform(0, 1),
                            risk_weight=rnd.uniform(0, 5),
                            return_margin=rnd.uniform(0, 5),
                            return_weight=rnd.uniform(0, 5),
                            risk_velocity_factor=rnd.uniform(0, 5)
                        )

                    else:
                        # Get the parent policies.
                        parent_1_policy = parent_1['recon_policy']
                        parent_2_policy = parent_2['recon_policy']

                        # Generate some random mutation.
                        mutations = np.zeros(8)
                        if rnd.choice([True, False]):
                            mutations_mask = np.random.randint(0, 2, 8, dtype=bool)
                            mutations[mutations_mask] = 0.1 * (mutation_factor + 1) * np.random.uniform(-5, 5, len(mutations[mutations_mask]))

                        # Make the new input the average of the parents. Also add some random 'mutation' for random individuals
                        new_simulator_input['recon_policy'] = ReconPolicy(
                            exploration_weight=max(0, (parent_1_policy.exploration_weight + parent_2_policy.exploration_weight) / 2 + mutations[0]),
                            target_position_weight=max(0, (parent_1_policy.target_position_weight + parent_2_policy.target_position_weight) / 2 + mutations[1]),
                            risk_tolerance=max(0, (parent_1_policy.risk_tolerance + parent_2_policy.risk_tolerance) / 2 + mutations[3]),
                            risk_weight=max(0, (parent_1_policy.risk_weight + parent_2_policy.risk_weight) / 2 + mutations[4]),
                            return_margin=max(0, (parent_1_policy.return_margin + parent_2_policy.return_margin) / 2 + mutations[5]),
                            return_weight=max(0, (parent_1_policy.return_weight + parent_2_policy.return_weight) / 2 + mutations[6]),
                            risk_velocity_factor=max(0, (parent_1_policy.risk_velocity_factor + parent_2_policy.risk_velocity_factor) / 2 + mutations[7])
                        )

                # Add the new child to the population.
                self.population.append(new_simulator_input)

            # Increase generation counter.
            generation_counter += 1

            # Reevaluate the fitness for the new policies.
            new_fitness = []
            for _ in range(self.fitness_evaluations_per_generation):
                # Get the fitness of the simulator outputs.
                if self.policy_to_optimize == 'recon':
                    new_generation_fitness = parallel_recon_training_simulation(
                        self.population[len(breeding_population):])
                new_fitness.append(new_generation_fitness)

            # Correct the fitness for standard deviation.
            new_corrected_generation_fitness = np.mean(new_fitness, axis=0) - np.std(new_fitness, axis=0)
            corrected_generation_fitness = np.array(breeding_fitness + new_corrected_generation_fitness.tolist())
            min_breeding_fitness = np.percentile(corrected_generation_fitness, 100 - self.percentage_to_breed)
            breeding_fitness = [fitness for fitness in corrected_generation_fitness if fitness >= min_breeding_fitness]
            new_mean_breeding_fitness = np.mean(breeding_fitness)

            # Adapt the mutation rate if the fitness development is stagnating.
            if generation_counter >= 5:
                # Evaluate the slope at which the fitness is developing.
                fitness_slope, _, _, _, _ = linregress(list(range(3)), self.fitness_history[-3:])

                # If the generations are plateauing, increase the mutation factor. This increases the number of
                # new individuals and the mutation amplitude.
                if fitness_slope < 0.25 * (self.fitness_history[-1] - self.fitness_history[0]) / len(self.fitness_history):
                    stagnation_counter += 1
                elif stagnation_counter != 0:
                    stagnation_counter -= 1

                if stagnation_counter == 3:
                    mutation_factor += 1
                    stagnation_counter = 0
                    print(f'Fitness is increasing at a rate of {fitness_slope} per iteration. Increasing mutation factor to {mutation_factor}.')
                elif stagnation_counter == 0 and mutation_factor != 0:
                    mutation_factor = 0
                    print(f'Fitness is increasing at a rate of {fitness_slope} per iteration. Decreasing mutation factor to {mutation_factor}.')

            # Add to the converged iterations counter if relative change in mean breeding fitness is under the threshold.
            if (abs(mean_breeding_fitness - new_mean_breeding_fitness) / abs(new_mean_breeding_fitness) < termination_threshold and mutation_factor > 0) or mutation_factor >= 3:
                converged_generations += 1
            else:
                converged_generations = 0

            # End the iteration if the number of converged iterations has been reached, or if the max number of
            # generation has been reached.
            if converged_generations == converged_generations_for_termination:
                iterate_generations = False
            elif generation_counter == max_generations:
                iterate_generations = False
                print(f'Max generations reached! Mean breeding fitness = {new_mean_breeding_fitness}')

            # Print some information on the progress of the iterations.
            if generation_counter % 10 == 0:
                print(f'Generation {generation_counter}: Mean breeding fitness = {new_mean_breeding_fitness}')

            # Adjust breeding fitness.
            mean_breeding_fitness = new_mean_breeding_fitness
            self.fitness_history.append(mean_breeding_fitness)

            # Add to the plot if required
            if plot_progress:
                try:
                    line.set_xdata(list(range(len(self.fitness_history))))
                    line.set_ydata(self.fitness_history)
                    ax.relim()
                    ax.autoscale_view()
                    fig.canvas.draw()
                    fig.canvas.flush_events()
                except:
                    plt.ion()
                    fig, ax = plt.subplots()
                    line, = ax.plot(list(range(len(self.fitness_history))), self.fitness_history, 'bo-')

        # Return the best policy.
        best_mask = corrected_generation_fitness == max(corrected_generation_fitness)
        best_simulation_input = [simulator_input for simulator_input, keep in zip(self.population, best_mask) if keep][
            0]
        if self.policy_to_optimize == 'recon':
            best_policy = best_simulation_input['recon_policy']
        elif self.policy_to_optimize == 'security':
            best_policy = best_simulation_input['security_policy']

        # Turn off interactive plots once the procedure has finished.
        if plot_progress:
            plt.ioff()

        return best_policy
