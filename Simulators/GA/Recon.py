import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor, as_completed
import random as rnd
import numpy as np
from typing import TYPE_CHECKING

from Controllers import GA
from Operators import *
from Storage import *
from DUMMY.dummy_controllers import DummyHomeBasePolicy, DummyForwardBasePolicy, DummyGeneralPolicy

if TYPE_CHECKING:
    from Controllers.General import Policy


def recon_training_simulation(
        recon_policy: 'Policy',
        time_step: float,
        max_time: float,
        initial_home_base_fuel: float,
        initial_home_base_defence_units: int,
        initial_n_home_base_agents: int,
        initial_forward_base_fuel: float,
        initial_forward_base_defence_units: int,
        difficulty: float = 1,
        plot: bool = False
):

    # Create a new environment.
    environment_length = 60
    environment_width = 60
    environment = Environment(
        length=environment_length,
        width=environment_width,
        area_size=2,
        home_base_center_offset=[rnd.randint(-5, 5), rnd.randint(0, 5)],
        forward_base_center_offset=[rnd.randint(-5, 5), rnd.randint(0, 5)],
        difficulty=difficulty
    )

    # Initialize agent container.
    agents_container = AgentContainer(environment)

    # Initialize general policy.
    general_policy = DummyGeneralPolicy()

    # Initialize home base and forward base commander.
    home_base_commander = HomeCommander(
        controller=DummyHomeBasePolicy(),
        initial_fuel=initial_home_base_fuel,
        initial_defence_units=initial_home_base_defence_units,
        initial_freight=0,
        initial_n_agents=initial_n_home_base_agents,
        agents_container=agents_container,
        environment=environment
    )

    forward_base_commander = ForwardCommander(
        controller=DummyForwardBasePolicy(),
        initial_fuel=initial_forward_base_fuel,
        initial_defence_units=initial_forward_base_defence_units,
        initial_n_agents=0,
        agents_container=agents_container,
        environment=environment
    )

    # Initialize mission time and controller to stop mission simulation.
    run_mission = True
    mission_time = 0

    # Initialize the plot if required.
    if plot:
        plt.ion()
        fig, ax, c = environment.draw_elimination_chance_grid(show=False)

    # Run the mission simulation till termination
    while run_mission:

        # Let the general policy make a decision.
        general_decision = general_policy.make_decision(home_base_commander, forward_base_commander)

        # Send new agents from the home base.
        for _ in range(general_decision['new_home_recon_agents']):
            home_base_commander.send_new_agent(
                agent_type='recon',
            )

        # Send configured agents from the forward base.
        for agent in general_decision['home_redeployment_agents']:
            home_base_commander.send_configured_agent(agent)
        for agent in general_decision['forward_redeployment_agents']:
            forward_base_commander.send_configured_agent(agent)

        # Loop over the active agents in the operating space and move them according to the policy for the agent type.

        for agent in agents_container.agents:

            # Let the agent make a decision.
            direction, velocity = recon_policy.make_decision(agent)

            agent.move(
                direction=direction,
                velocity=velocity,
                time_step=time_step
            )

        # Loop over the active agent in the operating space and assess their survival.
        for agent in agents_container.agents:

            # Asses the survival of the agent if it entered a new area.
            if not agent.eliminated and agent.distance_covered_in_area == 0 and agent.velocity is not None:
                agent.evaluate_survival()

            # Plot new position of the agent in the environment.
            if plot:
                agent.draw_in_environment(ax)

            # Update the active agents.
            if agent.eliminated:
                agents_container.n_eliminated_agents += 1
                agents_container.remove_agent(agent)

        # Increase the mission time.
        mission_time += time_step

        # Let the commanders check if any agents have arrived at their base. This also collects the information and
        # supplies from the agent.
        home_base_commander.collect_agents()
        forward_base_commander.collect_agents()

        # Plot the updated operating space if required. Security agents may change the operating space.
        if plot:
            c.set_array(environment.elimination_chance_grid.ravel())
            c.changed()

            fig.canvas.draw()
            fig.canvas.flush_events()

        # Terminate the mission simulation when time runs out, or when there are no more agents in the field
        if len(agents_container.agents) == 0 and home_base_commander.n_free_agents == 0 and len(forward_base_commander.stored_agents) == 0:
            run_mission = False
        elif mission_time >= max_time:
            run_mission = False

    # Switch off plotting settings when plotting.
    if plot:
        plt.ioff()

    # Determine the amount of freight has been shipped from the home base to the forward base, the amount of fuel that
    # has been used, the number of agents that were lost. Agents that are in the field are also viewed as lost.
    normalized_fuel_used = (initial_home_base_fuel - home_base_commander.fuel) / initial_home_base_fuel
    normalized_n_agents_lost = (agents_container.n_eliminated_agents + len(agents_container.agents)) / initial_n_home_base_agents

    # Plot final knowledge of the home commander.
    if plot:
        home_base_commander.knowledge.plot_elimination_knowledge()

    # Return the policy fitness. Subtract 8 from the number of visited places to account for the corners points and the
    # areas discovered around the base.
    return (
            5 * (home_base_commander.knowledge.previously_visited_grid.sum() + forward_base_commander.knowledge.previously_visited_grid.sum() - 8) / np.size(environment.elimination_chance_grid)
            - 1 * normalized_fuel_used
            - 1 * normalized_n_agents_lost
            )


def parallel_recon_training_simulation(simulation_inputs):
    results = [None] * len(simulation_inputs)

    with ProcessPoolExecutor(max_workers=8) as executor:
        futures = {
            executor.submit(recon_training_simulation, **input_dict): idx
            for idx, input_dict in enumerate(simulation_inputs)
        }
        for future in as_completed(futures):
            idx = futures[future]
            results[idx] = future.result()

    return results


if __name__ == '__main__':

    simulation_arguments = {
        'recon_policy': GA.ReconPolicy(
            exploration_weight=1.060282921785845,
            target_position_weight=1.689859606627353,
            flocking_weight=2.091044130395542,
            risk_tolerance=0.3216228113860251,
            risk_weight=2.49006103337603,
            return_margin=2.7494237449420966,
            return_weight=4.005904078903693,
            risk_velocity_factor=3.0763460374823346
        ),
        'time_step': 2 / 25,
        'max_time': 10,
        'initial_home_base_fuel': 25000,
        'initial_home_base_defence_units': 25000,
        'initial_n_home_base_agents': 50,
        'initial_forward_base_fuel': 25000,
        'initial_forward_base_defence_units': 25000,
        'plot': True
    }

    fitness = recon_training_simulation(**simulation_arguments)
    print(fitness)