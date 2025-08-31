from Simulators import simulate_mission
from Storage import *
from Controllers import GA
from DUMMY.dummy_controllers import DummyGeneralPolicy, DummyHomeBasePolicy, DummyForwardBasePolicy

environment = Environment(
    length=60,
    width=60,
    area_size=2,
    home_base_center_offset=[-5, 5],
    forward_base_center_offset=[10, 5],
    difficulty=0.8
)

recon_policy = GA.ReconPolicy(
    exploration_weight=1.122,
    risk_tolerance=0,
    risk_weight=2.045,
    return_margin=3.404,
    return_weight=3.880,
    risk_velocity_factor=2.227,
    target_position_weight=2.045,
)

out_dict = simulate_mission(
    environment=environment,
    recon_policy=recon_policy,
    home_base_policy=DummyHomeBasePolicy(),
    forward_base_policy=DummyForwardBasePolicy(),
    general_policy=DummyGeneralPolicy(),
    time_step=2/50,
    max_time=5,
    initial_home_base_fuel=5e3,
    initial_home_base_defence_units=5e3,
    initial_home_base_freight=5e3,
    initial_n_home_base_agents=5,
    initial_forward_base_fuel=5e3,
    initial_forward_base_defence_units=5e3,
    initial_n_forward_base_security_agents=0,
    plot=True
)
