
from GA import GeneticAlgorithm

simulation_arguments = {
    'time_step': 2/50,
    'max_time': 5,
    'initial_home_base_fuel': 50000,
    'initial_home_base_defence_units': 50000,
    'initial_n_home_base_agents': 50,
    'initial_forward_base_fuel': 50000,
    'initial_forward_base_defence_units': 50000,
    'difficulty': 0.8,
    'plot': False
}

algorithm = GeneticAlgorithm(
            population_size=100,
            policy_to_optimize='recon',
            percentage_to_breed=30,
            simulation_arguments=simulation_arguments,
            fitness_evaluations_per_generation=5,
        )


if __name__ == '__main__':


    best_policy = algorithm.run(
        plot_progress=True,
        termination_threshold=2.5e-2,
        converged_generations_for_termination=3
    )

    print(f"""
    Optimization complete.
    Best policy parameters:
    Exploration weight: {best_policy.exploration_weight}
    Target position weight {best_policy.target_position_weight}
    Risk tolerance: {best_policy.risk_tolerance}
    Risk weight: {best_policy.risk_weight}
    Return margin: {best_policy.return_margin}
    Return weight: {best_policy.return_weight}
    Risk velocity factor: {best_policy.risk_velocity_factor}
    """)

