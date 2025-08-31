import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor, as_completed
from matplotlib.axes import Axes
from typing import TYPE_CHECKING

from Operators import *
from Storage import *

if TYPE_CHECKING:
    from Controllers.General import Policy

def simulate_mission_step(
        agents_container: AgentContainer,
        home_base_commander: HomeCommander,
        forward_base_commander: ForwardCommander,
        recon_policy: 'Policy',
        general_policy: 'Policy',
        time_step: float,
        plot_ax: Axes = None
):
    # Let the general policy decide on which agents to send.
    general_orders = general_policy.make_decision(home_base_commander, forward_base_commander)

    # Send new agents from the home base.
    for _ in range(general_orders['new_home_recon_agents']):
        home_base_commander.send_new_agent(
            agent_type='recon',
        )

    for _ in range(general_orders['new_home_security_agents']):
        home_base_commander.send_new_agent(
            agent_type='security'
        )
    for _ in range(general_orders['new_home_transport_agents']):
        home_base_commander.send_new_agent(
            agent_type='transport'
        )

    # Send configured agents from the home base.
    for agent in general_orders['home_redeployment_agents']:
        home_base_commander.send_configured_agent(agent)

    # Send configured agents from the forward base.
    for agent in general_orders['forward_redeployment_agents']:
        forward_base_commander.send_configured_agent(agent)

    # Loop over the active agents in the operating space and move them according to the policy for the agent type.
    for agent in agents_container.agents:
        if not agent.eliminated:

            if isinstance(agent, ReconAgent):
                direction, velocity = recon_policy.make_decision(agent)
                agent.move(
                    direction=direction,
                    velocity=velocity,
                    time_step=time_step
                )

            # Plot new position of the environment.
            if plot_ax:
                agent.draw_in_environment(ax=plot_ax)

    # Loop over all agents to assess their survival in case they have moved. Note that the distance covered in an
    # area is set to zero once an agent travels to a new area.
    for agent in agents_container.agents:
        if not agent.eliminated and agent.distance_covered_in_area == 0 and agent.velocity is not None:
            agent.evaluate_survival()

        # Removes the agent if it is eliminated.
        if plot_ax and agent.eliminated:
            agent.draw_in_environment(ax=plot_ax)

        # Update the active agents.
        if agent.eliminated:
            agents_container.n_eliminated_agents += 1
            agents_container.remove_agent(agent)

    # Let the commanders check if any agents have arrived at their base. This also collects the information and
    # supplies from the agent.
    home_base_commander.collect_agents()
    forward_base_commander.collect_agents()


def simulate_mission(
        environment: Environment,
        recon_policy: 'Policy',
        home_base_policy: 'Policy',
        forward_base_policy: 'Policy',
        general_policy: 'Policy',
        time_step: float,
        max_time: float,
        initial_home_base_fuel: float,
        initial_home_base_defence_units: int,
        initial_home_base_freight: float,
        initial_n_home_base_agents: int,
        initial_forward_base_fuel: float,
        initial_forward_base_defence_units: int,
        initial_n_forward_base_security_agents: int,
        plot: bool = False
):

    # Initialize agent container.
    agents_container = AgentContainer(environment)

    # Initialize home base and forward base commander.
    home_base_commander = HomeCommander(
        controller=home_base_policy,
        initial_fuel=initial_home_base_fuel,
        initial_defence_units=initial_home_base_defence_units,
        initial_freight=initial_home_base_freight,
        initial_n_agents=initial_n_home_base_agents,
        agents_container=agents_container,
        environment=environment
    )

    forward_base_commander = ForwardCommander(
        controller=forward_base_policy,
        initial_fuel=initial_forward_base_fuel,
        initial_defence_units=initial_forward_base_defence_units,
        initial_n_agents=initial_n_forward_base_security_agents,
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
    else:
        ax = None

    # Run the mission simulation till termination
    while run_mission:

        # Perform a step in the mission simulation.
        simulate_mission_step(
            agents_container=agents_container,
            home_base_commander=home_base_commander,
            forward_base_commander=forward_base_commander,
            recon_policy=recon_policy,
            general_policy=general_policy,
            time_step=time_step,
            plot_ax=ax
        )

        # Increase the mission time.
        mission_time += time_step

        # Plot the updated operating space if required. Security agents may change the operating space.
        if plot:
            c.set_array(environment.elimination_chance_grid.ravel())
            c.changed()

            fig.canvas.draw()
            fig.canvas.flush_events()

        # Terminate the mission simulation when time runs out, or when there are no more agents in the field.
        if len(agents_container.agents) == 0 and home_base_commander.n_free_agents == 0 and len(home_base_commander.stored_agents) == 0:
            run_mission = False
        elif mission_time >= max_time:
            run_mission = False

    # Switch off plotting settings when plotting.
    if plot:
        plt.ioff()

    # Determine the amount of freight has been shipped from the home base to the forward base, the amount of fuel that
    # has been used, the number of agents that were lost. Agents that are in the field are also viewed as lost.
    freight_delivered = forward_base_commander.freight
    fuel_used = ((initial_home_base_fuel - home_base_commander.fuel) +
                 (initial_forward_base_fuel - forward_base_commander.fuel) +
                 sum([agent.fuel for agent in agents_container.agents]))
    n_agents_lost = agents_container.n_eliminated_agents + len(agents_container.agents)

    # Plot final knowledge of the home commander.
    if plot:
        home_base_commander.knowledge.plot_elimination_knowledge()

    # Return the attributes that may be used to evaluate the fitness of the policies.
    return {
        'recon_policy': recon_policy,
        'home_base_policy': home_base_policy,
        'forward_base_policy': forward_base_policy,
        'general_policy': general_policy,
        'freight_delivered': freight_delivered,
        'fuel_used': fuel_used,
        'n_agents_lost': n_agents_lost,
        'mission_time': mission_time,
        'knowledge': home_base_commander.knowledge
    }

def run_simulations_in_parallel(simulation_inputs):
    results = [None] * len(simulation_inputs)

    with ProcessPoolExecutor(max_workers=8) as executor:
        futures = {
            executor.submit(simulate_mission, **input_dict): idx
            for idx, input_dict in enumerate(simulation_inputs)
        }
        for future in as_completed(futures):
            idx = futures[future]
            results[idx] = future.result()

    return results
