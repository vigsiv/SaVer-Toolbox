# Third-party benchmark sources

Several examples use controllers, models or published results from other neural network
verification and reachability work. This file tracks where each one came from. Every file kept here is
identical to files upstream from other verification and reachability work, unless the table says otherwise.

## Sherlock

[Sherlock](https://github.com/souradeep-111/sherlock) is an output range analysis tool for
feedforward ReLU networks. Its
[`systems_with_networks`](https://github.com/souradeep-111/sherlock/tree/master/systems_with_networks)
folder holds closed-loop benchmarks with neural network controllers in the Sherlock text format,
which `saverToolbox.utils.MatlabNN` reads. Sherlock is under the MIT License, copyright 2018
Souradeep Dutta. Its license text is kept in [`SHERLOCK_LICENSE`](SHERLOCK_LICENSE).

| Example | Upstream folder | Files kept here | Python port of the upstream dynamics |
|---|---|---|---|
| `adaptiveCruiseControl/` | [`ARCH_2019/ACC`](https://github.com/souradeep-111/sherlock/tree/master/systems_with_networks/ARCH_2019/ACC) | `modifiedController2.txt` is upstream `modified_controller_2.nt` | `acc_dynamics_vectorized` in `adaptiveCruiseControl.py` ports `system_eq_dis.m` |
| `quadrotor/` | [`Ex_Quadrotor`](https://github.com/souradeep-111/sherlock/tree/master/systems_with_networks/Ex_Quadrotor) | `trialController3.txt` is upstream `trial_controller_3` | `quadrotor_dynamics_vectorized` in `quadrotor.py` ports `system_eq_dis.m` |
| `ballAndBeam/` | [`Ex_19`](https://github.com/souradeep-111/sherlock/tree/master/systems_with_networks/Ex_19) | `neuralNetworkController.txt` is upstream `neural_network_controller` | `ball_and_beam_vectorized` in `ballAndBeam.py` and `geometry.py` ports `system_eq_dis.m`. Both scripts load the controller with the output offset 10 and scale 1 that `simulate_with_NN.m` passes to `NN_output` |

## Spacecraft docking

The 2D spacecraft docking benchmark is by U. J. Ravaioli, J. Cunningham, J. McCarroll,
V. Gangal, K. Dunlap and K. L. Hobbs (Air Force Research Laboratory, public release case
AFRL-2021-4045). It is distributed with the ARCH-COMP AINNCS benchmarks. The files kept in
`dockingCWH/docking/` match
[`benchmarks/Docking`](https://github.com/verivital/ARCH-COMP2024/tree/main/benchmarks/Docking)
in the ARCH-COMP 2024 repository. Neither that repository nor the benchmark folder states a license.
However, the benchmark description is marked "Approved for public release. Distribution is unlimited."

| File kept here | Contents |
|---|---|
| `spacecraftDockingBenchmarkDescription.pdf` | Benchmark description, upstream `spacecraft_docking_benchmark_description.pdf` |
| `specification.txt` | Initial set, control step and safety property |
| `model.onnx` | Neural network controller, which `dockingCWH.py` loads |

`dockingCWH.py` ports the Clohessy-Wiltshire dynamics in upstream `dynamics.m`. The benchmark
first appeared in the
[ARCH-COMP 2022 repository](https://github.com/verivital/ARCH-COMP2022/tree/main/benchmarks/Docking),
where these three files are identical. Upstream also has the controller in MATLAB format, which is
not kept here.

## DDReach

`improveConformalReach/ddreach.py` re-certifies a published conformal reach tube. It comes from
N. Hashemi, L. Lindemann and J. V. Deshmukh, "Statistical Reachability Analysis of Stochastic
Cyber-Physical Systems Under Distribution Shift," *IEEE Transactions on Computer-Aided Design of
Integrated Circuits and Systems*, 43(11), 2024
([arXiv:2407.11609](https://arxiv.org/abs/2407.11609)). The code is in the
[DDReach repository](https://github.com/Navidhashemicodes/DDReach), in folder
[`Conf_TNN_overall_ss_trajectory_TCPS_robust_TV/Test_cases/Submission/super_nonlinear_MSE_quantile_stochasticsystem_comp_independent`](https://github.com/Navidhashemicodes/DDReach/tree/ad22edbfda50774355af2b46503791709478dce1/Conf_TNN_overall_ss_trajectory_TCPS_robust_TV/Test_cases/Submission/super_nonlinear_MSE_quantile_stochasticsystem_comp_independent),
at commit `ad22edb`. The DDReach repository states no license.

| File here | How it relates to upstream |
|---|---|
| `ddreachPeriodicBounds.csv` | Extracted from upstream `result.fig`, not copied. The quantile-trained flowpipe comes from `Results/super_nonlinear_result_addLP.mat` and the MSE-trained flowpipe from `Results/super_nonlinear_result_MSE_addLP.mat`. Each time step is the bounding box of the flowpipe's star sets, computed as upstream `plotter.m` does. The test-trajectory envelope is for reference only. The header comments in the file give the details. |
| `simulate_ddreach_periodic` in `ddreach.py` | A port of upstream `nonlinear.m` and `nonlin_nln_Datagenerator_ss.m`. The dynamics, the initial set and the process noise covariance are the same. |

Upstream `main_data_generator_nonlin.m` sets the measurement noise covariance to zero as
committed. `ddreach.py` adds measurement noise of variance 0.0025, a value chosen here rather
than taken from upstream. It accounts for most of the spread of their test trajectories at k = 0,
which reach about ±0.71 although the initial set is [-0.5, 0.5]².

## TaxiNet

The TaxiNet examples use the X-Plane taxiing simulator of the NASA ULI project at Stanford, from
the [NASA_ULI_Xplane_Simulator repository](https://github.com/StanfordASL/NASA_ULI_Xplane_Simulator/tree/051fa492b650545442c790cf04a8cdb19632bd02)
at commit `051fa49` (Apache License 2.0). The four files in `taxiNet/simulatorRun/` listed below
are identical to upstream. Its license is
kept next to them in `taxiNet/simulatorRun/LICENSE`.

| File kept here | Upstream file | Contents |
|---|---|---|
| `tinyTaxiNet.nnet` | `models/TinyTaxiNet.nnet` | TinyTaxiNet, the neural network that estimates the cross-track error and heading error from a downsampled camera image |
| `nnet.py` | `src/simulation/nnet.py` | Reader for the `.nnet` network format |
| `xpc3.py` | `src/xpc3.py` | Python client for X-Plane Connect |
| `xpc3Helper.py` | `src/xpc3_helper.py` | X-Plane helper functions for the taxiing problem, by K. Julian and S. Katz |

`runRecordSim.py` and the recorded runs in `taxiNet/taxiNetTraj.h5` were made for this
repository. `runRecordSim.py` taxis the aircraft in X-Plane 11 with TinyTaxiNet and a
proportional rudder controller in the loop, and records each run's cross-track error, downtrack
position, rudder command and camera images to an HDF5 file. `runRecordSim.py` adapts upstream
code: the image processing and state estimate (`getCurrentImage`, `getState`) come from
`src/simulation/tiny_taxinet.py`, the controller (`getControl`) from
`src/simulation/controllers.py`, and parts of the simulation loop from `src/simulation/run_sim.py`.
The image noise (`noisy`) and the recording of many runs to HDF5 are new. The committed
`taxiNetTraj.h5` keeps the cross-track error, downtrack position and rudder command of 429 runs.

## MNIST image classifier

`imageClassification/cnnExample.py` builds on the PyTorch
[adversarial example (FGSM) tutorial](https://github.com/pytorch/tutorials/blob/5672cd98a7671eda4d9122b10f8eec580f74d03e/beginner_source/fgsm_tutorial.py)
in the [PyTorch tutorials repository](https://github.com/pytorch/tutorials) (BSD 3-Clause License,
copyright 2017-2022 PyTorch contributors). Its license text is kept in
[`imageClassification/LICENSE`](imageClassification/LICENSE).

| File here | How it relates to upstream |
|---|---|
| `lenetMnistModel.pth` | The pretrained network the tutorial links for download as `lenet_mnist_model.pth`. Not compared byte for byte, because the tutorial hosts it on Google Drive. |
| `cnnLeNet` in `cnnExample.py` | The tutorial's `Net` class, renamed, returning the logits instead of their log-softmax. |
| `denorm` in `cnnUtils.py` | The tutorial's `denorm` without its default mean and standard deviation or their conversion from lists to tensors. |
| `data/MNIST/raw/` | The MNIST test and training sets of Y. LeCun, C. Cortes and C. J. C. Burges, as torchvision unpacks them. `cnnExample.py` reads only the test set, but torchvision refuses to load it without the training files. The [Keras documentation](https://keras.io/api/datasets/mnist/) states that LeCun and Cortes hold the copyright and that the dataset is available under the [Creative Commons Attribution-Share Alike 3.0 license](https://creativecommons.org/licenses/by-sa/3.0/). |
