import copy
from typing import TYPE_CHECKING

from Storage import *
from .Agents import *

if TYPE_CHECKING:
    from Controllers import *

class Commander:

    def __init__(
            self,
            controller: 'Policy',
            initial_fuel: float,
            initial_defence_units: int,
            initial_freight: float,
            initial_n_agents: int,
            agents_container: AgentContainer,
            environment: Environment,
    ):

        # Assign the controller to the commander.
        self.controller = controller

        # Assign initial values to resources.
        self.fuel = initial_fuel
        self.defence_units = initial_defence_units
        self.freight = initial_freight
        self.n_free_agents = initial_n_agents

        # Assign counters for the number of agents of each class sent to determine their ID.
        self.recon_agent_counter = 0
        self.security_agent_counter = 0
        self.transport_agent_counter = 0

        # Set an attribute to store agents that have been configured.
        self.stored_agents = []

        # Initialize empty environment knowledge.
        self.knowledge = AgentKnowledge(environment)

        # Assign agent container and environment.
        self.agents_container = agents_container
        self.environment = environment

        # Assign the position of the commander from the home base coordinates.
        self.position = None

    def collect_agents(self):

        for agent in self.agents_container.agents:
            if agent.position == self.position and not agent.newly_deployed:

                # Add agent to base storage, along with its resources. Also remove the agent from active agents container.
                self.stored_agents.append(agent)
                self.agents_container.remove_agent(agent)

                self.fuel += agent.fuel
                self.defence_units += agent.defence_units
                self.freight += agent.freight

                # Set agent resources to zero.
                agent.fuel = 0
                agent.defence_units = 0
                agent.freight = 0

                # Combine information from the commander and agent.
                self.knowledge += agent.knowledge

    def send_configured_agent(
            self,
            agent: Agent,
    ):

        # Let the controller make a decision on how many resources to give to the agent.
        fuel, defence_units, freight, target_position = self.controller.make_decision(agent, self.fuel)

        # Assign supplies to agent
        agent.newly_deployed = True
        agent.fuel = fuel
        agent.initial_fuel = fuel
        agent.defence_units = defence_units
        agent.freight = freight
        agent.target_position = target_position

        # Assign knowledge to agent.
        agent.knowledge = copy.deepcopy(self.knowledge)
        if isinstance(agent, ReconAgent):
            agent.knowledge_gained = 0

        # Remove assigned supplies from base storage
        self.fuel -= fuel
        self.defence_units -= defence_units
        self.freight -= freight

        # Remove agent from storage.
        self.stored_agents.remove(agent)

        # Add agent to active agents.
        self.agents_container.add_agent(agent)

    @property
    def stored_recon_agents(self):

        recon_agents = []

        for agent in self.stored_agents:
            if isinstance(agent, ReconAgent):
                recon_agents.append(agent)

        return recon_agents


class HomeCommander(Commander):

    def __init__(
            self,
            controller: 'Policy',
            initial_fuel: float,
            initial_defence_units: int,
            initial_freight: float,
            initial_n_agents: int,
            agents_container: AgentContainer,
            environment: Environment,
    ):

        super().__init__(
            controller=controller,
            initial_fuel=initial_fuel,
            initial_defence_units=initial_defence_units,
            initial_freight=initial_freight,
            initial_n_agents=initial_n_agents,
            agents_container=agents_container,
            environment=environment
        )

        self.position = environment.home_base_coordinates

    def send_new_agent(
            self,
            agent_type: str,
    ):
        # Adjust number of free agents in base.
        self.n_free_agents -= 1

        # Assign and send recon type agent.
        if agent_type == 'recon':

            agent = ReconAgent(
                environment=self.environment,
                agents_container=self.agents_container,
                knowledge=self.knowledge,
                ID='home_recon_' + str(self.recon_agent_counter),
                start_position=self.position,
                fuel=0,
                defence_units=0,
            )

            self.recon_agent_counter += 1

        # Let the controller decide how many resources to give the agent type.
        fuel, defence_units, freight, target_position = self.controller.make_decision(agent, self.fuel)

        # Set the supplies of the agent.
        agent.fuel = fuel
        agent.initial_fuel = fuel
        agent.defence_units = defence_units
        agent.freight = freight
        agent.target_position = target_position
        agent.newly_deployed = True

        # Adjust the base supplies.
        self.fuel -= fuel
        self.defence_units -= defence_units
        self.freight -= freight


class ForwardCommander(Commander):

    def __init__(
            self,
            controller: 'Policy',
            initial_fuel: float,
            initial_defence_units: int,
            initial_n_agents: int,
            agents_container: AgentContainer,
            environment: Environment,
    ):
        super().__init__(
            controller=controller,
            initial_fuel=initial_fuel,
            initial_defence_units=initial_defence_units,
            initial_freight=0,
            initial_n_agents=initial_n_agents,
            agents_container=agents_container,
            environment=environment
        )

        # Set the position and number of free agents. Forward bases have no free agents. Only configured agents.
        self.position = environment.forward_base_coordinates
        self.n_free_agents = 0
