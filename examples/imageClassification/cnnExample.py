"""
MNIST Image Classifier Under Pixel Noise -- HSCC 2025 paper, Section 5.2.

A pretrained LeNet-style CNN in evaluation mode classifies the first MNIST test image under
Gaussian pixel noise, torch seed 42. The specification is that the noisy image is still assigned
its true label.

Accuracy:  both constructions use confidence 1 - beta = 0.999 and Delta = 0.01.
    Scenario, beta = 0.001:                  1,251 samples (certified accuracy 0.99).
    DKW, beta = 0.001, epsilon = 0.01:       38,005 samples (1 - 0.01 - 0.01 = 0.98).

Disturbance:  zero-mean Gaussian noise with standard deviation 0.5 is added to the denormalized
    image, clamped to [0, 1] and renormalized with the MNIST mean 0.1307 and standard deviation
    0.3081 (logit_samples in cnnUtils.py). Each method draws its own noisy images.

Candidate:  the polytope of 10-dimensional logit vectors whose true-class logit is at least every
    other logit (define_classification_polytope_w_b in verifUtils.py), as
    levelSetFunction.polytope.

Data:  the MNIST test set from examples/imageClassification/data (download=False) and the
    weights from examples/imageClassification/lenetMnistModel.pth.

Prints, for each method, the sample count, the fraction of noisy images assigned the true label,
the level theta, the fraction of samples inside the modified set, and the certified accuracy and
confidence.

Writes original7.png, noisy7DKW.png and noisy7Scenario.png (the clean image and one noisy image
per method) into examples/imageClassification. The data, weight and image paths are relative to
the repository root; cnnUtils and verifUtils are imported from the script's own folder.

Run from the repository root:  MPLBACKEND=Agg python examples/imageClassification/cnnExample.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
import numpy as np
from saverToolbox import levelSetFunction, verify
from cnnUtils import denorm,img_show,logit_samples
from verifUtils import define_classification_polytope_w_b

betaDKW = 0.001
epsilonDKW = 0.01
Delta = 1-0.99
verifDKW = verify.usingDKW(epsilonDKW, betaDKW, Delta, reachType='set')   # a reach set is a tube with one time step (T = 1)
betaScenario = 0.001
verifScenario = verify.usingScenario(betaScenario, Delta, reachType='set')

pretrained_model = "./examples/imageClassification/lenetMnistModel.pth"

# Set random seed for reproducibility
torch.manual_seed(42)
# LeNet Model definition, from the PyTorch FGSM tutorial (BSD 3-Clause; see LICENSE in this folder)
class cnnLeNet(nn.Module):
    def __init__(self):
        super(cnnLeNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return x

# MNIST dataset and transform
mnist_dataset = datasets.MNIST(root='./examples/imageClassification/data', train=False, download=False, transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
            ]))

# Initialize the network
model = cnnLeNet()
# Load the pretrained model
model.load_state_dict(torch.load(pretrained_model, weights_only=True,map_location=torch.device('cpu')))
# Set the model in evaluation mode. In this case this is for the Dropout layers: 
model.eval()

#load normalized image
norm_image, label = mnist_dataset[0]
norm_image = norm_image.unsqueeze(0)
print(f"Original digit: {label}")
print("---------------------------------")

#Denormalize image:
mean = torch.tensor([0.1307])
std = torch.tensor([0.3081])
image = denorm(norm_image,mean=mean, std=std)
img_show(image,save_image = True,save_name = './examples/imageClassification/original7.png')

#define transformation to be applied as required by nn
trans = transforms.Normalize((0.1307,), (0.3081,))
#standard deviation of noise
sd = 0.5
#generate noisy transformed images and corresponding nn output logits
noisySamplesDKW,noisyLogitsDKW = logit_samples(image,model,trans,verifDKW.samplesRequired(),sd)
noisySamplesScenario,noisyLogitsScenario = logit_samples(image,model,trans,verifScenario.samplesRequired(),sd)
img_show(denorm(noisySamplesDKW[0],mean=mean, std=std),save_image = True,save_name = './examples/imageClassification/noisy7DKW.png')
img_show(denorm(noisySamplesScenario[0],mean=mean, std=std),save_image = True,save_name = './examples/imageClassification/noisy7Scenario.png')

#Defining polytope for given class index
wDKW,bDKW = define_classification_polytope_w_b(noisyLogitsDKW[0],label)
sdfDKW = levelSetFunction.polytope(wDKW,bDKW)
wScenario,bScenario = define_classification_polytope_w_b(noisyLogitsScenario[0],label)
sdfScenario = levelSetFunction.polytope(wScenario,bScenario)
verifDKW.specification(sdfDKW)
verifScenario.specification(sdfScenario)

# Add the noisy samples to the verification problem: 
verifDKW.addSamples(np.asarray(noisyLogitsDKW).T)            # logits (N, 10) -> (n = 10, N)
verifScenario.addSamples(np.asarray(noisyLogitsScenario).T)

# Check if the samples satisfy the specification: 
verifDKW.probability()
verifScenario.probability()

# Modify the set so that it meets the specification, and check again:
verifDKW.modifySet()
verifScenario.modifySet()
verifDKW.probability()
verifScenario.probability()

# Results to report
def classified_fraction(logits):
    """Fraction of noisy samples the network assigns to the true class (inside the polytope)."""
    return float(np.mean(np.argmax(np.asarray(logits), axis=1) == label))

print("Results ----------------------------------------------------------")
print(f"Digit {label}, Gaussian pixel noise with standard deviation {sd}; specification: classified as {label}")
print(f"DKW:      {verifDKW.samplesRequired():,} samples, {classified_fraction(noisyLogitsDKW):.5f} classified as {label}; "
      f"level theta = {float(verifDKW.theta):.6f}, {verifDKW.empiricalCDF(0.0):.5f} of samples inside the modified set; "
      f"certified accuracy {verifDKW.certifiedAccuracy():.4f} with confidence {1 - verifDKW.betaTotal:.4f}")
print(f"Scenario: {verifScenario.samplesRequired():,} samples, {classified_fraction(noisyLogitsScenario):.5f} classified as {label}; "
      f"level theta = {float(verifScenario.theta):.6f}, all samples inside the modified set; "
      f"certified accuracy {verifScenario.certifiedAccuracy():.4f} with confidence {1 - verifScenario.beta:.4f}")


