AE4350 - Bio-Inspired Intelligence for Aerospace Applications Assignment
Floris van de Grift
5013240

This repository contains the code for the assignment of the course AE4350 - Bio-Inspired Intelligence for Aerospace
Applications. For this assignment, an evolutionary algorith is implemented to optimize the behavior of a drone agent
in a 2D, high-risk environment.

Below is a small description of the repository structure:

- In the 'Testing' is a file that can be used to simulate individual agent policies. When running this script, the user
will see the agents move in the environment. When the simulation finishes, the user is also presented with the map of
the knowledge that has been collected by the agents and brought back to the home base.
- In the 'Training' folder, the main evolutionary algorithm is implemented. When running this script, the user will
train the agents over a number of generations. The user can also specify some hyper parameters for the training session.
- The 'Controllers' folder contains the policy implementations that can be used by the agents.
- The 'DUMMY' folder contains dummy controllers that can be used without any training involved.
- The 'GA' folder contains the implementation of the genetic algorithm that is used to evolve the agents.
- The 'Operators' folder contains the object that represents the drone agents.
- The 'Simulators' folder contains the implementation of the simulation environment. In other words, these control the
interaction of agents with the environment.
- The 'Storage' folder contains the implementation of the environment in which the agents operate. It also contains the
implementation of the knowledge map that is used to store the knowledge collected by the agents.
- The 'Utility' folder contains the interpolation function used by the agents to estimate the elimination chance in
unexplored areas.