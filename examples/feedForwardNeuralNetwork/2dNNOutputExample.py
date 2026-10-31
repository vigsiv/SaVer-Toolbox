"""
Feedforward ReLU Network Output Reach Set -- HSCC 2025 paper, Section 5.1, Fig. 5.

A ReLU network with 4 inputs, 10 hidden units and 2 outputs (Xavier-uniform weights, torch seed
128) driven by standard Cauchy inputs (numpy seed 22). Its output reach set is certified with a
2-norm ball candidate of radius 20,000 centred at the origin.

Accuracy:  both constructions use confidence 1 - beta = 0.999 and Delta = 0.001.
    Scenario, beta = 0.001:                  12,510 samples (certified accuracy 0.999).
    DKW, beta = 0.001, epsilon = 0.001:      3,800,452 samples (1 - 0.001 - 0.001 = 0.998).

Design:  each method draws its own Cauchy inputs. probability() checks the set before and after
    modifySet() adjusts the radius: DKW prints the fraction of outputs inside, scenario whether
    every output is inside.

Writes 2dNNOutputExample.png (600 dpi) into examples/feedForwardNeuralNetwork: the scenario outputs, the
candidate circle and the two modified circles. The save path is relative to the repository root.

Run from the repository root:
    MPLBACKEND=Agg python examples/feedForwardNeuralNetwork/2dNNOutputExample.py
"""
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from saverToolbox import levelSetFunction, verify

# Set the seed for reproducibility
torch.manual_seed(128)

betaDKW = 0.001
epsilonDKW = 0.001
Delta = 1-0.999
verifDKW = verify.usingDKW(epsilonDKW, betaDKW, Delta, reachType='set')   # a reach set is a tube with one time step (T = 1)
betaScenario = 0.001
verifScenario = verify.usingScenario(betaScenario, Delta, reachType='set')


# Define the parameters of the distribution
num_dimensions = 4

# Seed the random number generator for reproducibility
np.random.seed(22)

# Generate samples from a standard Cauchy distribution
samplesDKW = np.random.standard_cauchy((verifDKW.samplesRequired(), num_dimensions))
samplesScenario = np.random.standard_cauchy((verifScenario.samplesRequired(), num_dimensions))


class ReLUFeedforwardNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ReLUFeedforwardNetwork, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        nn.init.normal_(self.fc1.weight, mean=0, std=0.01)
        nn.init.normal_(self.fc1.bias, mean=0, std=0.01)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)
        # fc1 is drawn a second time on purpose: the draws advance the seeded stream, so removing these
        # two lines would change the network and the levels recorded in ffNNExpectedOutput.txt
        nn.init.normal_(self.fc1.weight, mean=0, std=0.01)
        nn.init.normal_(self.fc1.bias, mean=0, std=0.01)
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# Define the dimensions of the network
input_size = num_dimensions
hidden_size = 10
output_size = 2

# Create an instance of the ReLU feedforward network
network = ReLUFeedforwardNetwork(input_size, hidden_size, output_size)
torch.nn.init.xavier_uniform_(network.fc1.weight)
torch.nn.init.xavier_uniform_(network.fc2.weight)

# Convert samples to a PyTorch tensor
samples_tensor_DKW = torch.tensor(samplesDKW, dtype=torch.float32)
samples_tensor_Scenario = torch.tensor(samplesScenario, dtype=torch.float32)

# Evaluate the network using the samples
output_tensor_DKW = network(samples_tensor_DKW)
output_tensor_Scenario = network(samples_tensor_Scenario)

# Convert the output to a numpy array
samplesDKW = output_tensor_DKW.detach().cpu().numpy()
samplesScenario = output_tensor_Scenario.detach().cpu().numpy()

# Center of the norm-ball
center = np.array(0.0)
zero_radius_fixed = np.array(20000)
normSDF = levelSetFunction.norm(center,zero_radius_fixed,norm=2)

# Add SDF: 
verifDKW.specification(normSDF)
verifScenario.specification(normSDF)

# Add samples to the verifier
verifDKW.addSamples(samplesDKW.T)            # network outputs (N, 2) -> (n, N): one column per sample
verifScenario.addSamples(samplesScenario.T)

# Check if the samples satisfy the specification: 
verifDKW.probability()
verifScenario.probability()

# Modify the set:
setReductionDKW = verifDKW.modifySet()
setReductionScenario = verifScenario.modifySet()

# Check if the samples satisfy the specification: 
verifDKW.probability()
verifScenario.probability()
print(f"Levels: DKW {float(setReductionDKW):.3f}, scenario {float(setReductionScenario):.3f}")

plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})
plt.figure(figsize=(3.3, 3.3))

# Plot the samples
plt.plot(samplesScenario[:,0],samplesScenario[:,1], 'o', label='Neural Network Output')

# Plot 2-norm ball of a specific radius
theta = np.linspace(0, 2 * np.pi, 100)
x = zero_radius_fixed * np.cos(theta)
y = zero_radius_fixed * np.sin(theta)
plt.plot(x, y, 'r',label='Original 2-Norm Specification')

# Plot 2-norm ball of a specific radius
theta = np.linspace(0, 2 * np.pi, 100)
x = (zero_radius_fixed+setReductionDKW) * np.cos(theta)
y = (zero_radius_fixed+setReductionDKW) * np.sin(theta)
plt.plot(x, y, 'orange',label='Modified DKW 2-Norm Specification')

theta = np.linspace(0, 2 * np.pi, 100)
x = (zero_radius_fixed+setReductionScenario) * np.cos(theta)
y = (zero_radius_fixed+setReductionScenario) * np.sin(theta)
plt.plot(x, y, 'green',label='Modified Scenario 2-Norm Specification')


# Add labels and legend:
plt.xlabel('Output 1')
plt.ylabel('Output 2')
plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))

# Save and show the plot
print('Saving plot...')
plt.savefig('./examples/feedForwardNeuralNetwork/2dNNOutputExample.png', bbox_inches='tight',format='png', dpi=600)


