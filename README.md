# Computational Neuroscience Tutorial 

**[Run the interactive CNT dashboard locally](dashboard/README.md)**

Run the models on your computer, change parameters in the browser, and inspect
activity and synaptic dynamics while a simulation is integrating.

This tutorial has been designed for the following classes:

- [25-26] Introduction to Algorithms for Modeling Virtual Brain Twins, Psy MSc, IUSS/UNIPV
- [23-24-25-26] Brain modelling, AI BSc, Human-Centered-IA, UNIMI/PV/B
- [22-23-24] Numerical methods in Neuroscience, Physics MSc, UNIPI, Pisa, Italy
- [21-22-23-24] Biorobotics and Complex Systems, Physics MSc, UNIPI, Pisa, Italy
- [21-22-23] Neural Modeling for Neural Engineering, PhD in Biorobotics, SSSA, Pisa
- [2021] Large Scale Network Simulations, PhD in Neuroscience, INT, Marseille, France

## Introduction to

- Spiking Neural Networks (SNNs) by using PyNN language and/or Brian2 stand-alone simulator

PyNN is a Python library for simulating neural networks. It provides a common interface for a variety of neural simulators, such as NEURON, NEST, and Brian, making it easy to switch between them without having to change the model code. PyNN allows users to define and simulate neural networks using a high-level, neuron-centric interface, similar to the way models are described in neuroscience literature. It is used in many research and education projects to study neural systems, and can be used to simulate models of the brain, as well as artificial neural networks. Brian is a simulator for spiking neural networks. It is written in the Python programming language and is available on almost all platforms. 

- Neural mass modelling with The Virtual Brain simulator 

TheVirtualBrain is a framework for the simulation of the dynamics of large-scale brain networks with biologically realistic connectivity. TheVirtualBrain uses tractographic data (DTI/DSI) to generate connectivity matrices and build cortical and subcortical brain networks. The connectivity matrix defines the connection strengths and time delays via signal transmission between all network nodes. Various neural mass models are available in the repertoire of TheVirtualBrain and define the dynamics of a network node. Together, the neural mass models at the network nodes and the connectivity matrix define the Virtual Brain. TheVirtualBrain simulates and generates the time courses of various forms of neural activity including Local Field Potentials (LFP) and firing rate, as well as brain imaging data such as EEG, MEG and BOLD activations as observed in fMRI. TheVirtualBrain is foremost a scientific simulation platform and provides all means necessary to generate, manipulate and visualize connectivity and network dynamics. In addition, TheVirtualBrain comprises a set of classical time series analysis tools, structural and functional connectivity analysis tools, as well as parameter exploration facilities by launching parallel simulations on a cluster.

## S.I.M.U.L.A.T.I.O.N. project

**How do you design a spiking neural network simulation?** Start with a prediction and decide what would count as evidence against it. The [ten design questions](notebooks/intro/SIMULATION%20Framework/#ten-design-questions) help you choose the cells, connections, inputs, numerical methods and measurements for your experiment.

Use the [design worksheet](notebooks/intro/SIMULATION%20Framework/Design_sheet.pdf) with any simulator. Then try the four [Python examples](notebooks/intro/SIMULATION%20Framework/#running-the-examples) to see how individual decisions affect the result.

| Example | Question to test |
| --- | --- |
| [1. Ten neuron models](notebooks/intro/SIMULATION%20Framework/SIMULATION_cell_models.ipynb) | Can a single current step distinguish models with different synaptic kinetics? |
| [2. Small circuits and numerical methods](notebooks/intro/SIMULATION%20Framework/SIMULATION_mini_labs.ipynb) | Why can the same nine arrivals produce nine, three or zero spikes? |
| [3. Stimuli and target populations](notebooks/intro/SIMULATION%20Framework/SIMULATION_inputs.ipynb) | How does the response change when you vary the waveform or the cells receiving it? |
| [4. Propagation and logic in a recurrent network](notebooks/intro/SIMULATION%20Framework/SIMULATION_Vogels_Abbott.ipynb) | Can a synchronous volley reach a distant population, and can another input block transmission? |

## Interactive neural model dashboard

The [`dashboard/`](dashboard/) provides **Spiking** pages for single-compartment neurons
and the existing PyNN single-cell/E/I network experiments, and **Large Scale** pages
for isolated TVB population models or oscillators (with a network placeholder).
It includes explicit equations, terms/units, bibliography, editable inputs/parameters,
voltage-reference checkboxes, state traces and result downloads. See the
[dashboard instructions](dashboard/README.md) for installation, current model coverage
and the network-development roadmap.

Spiking lessons also include Single clique, a
[new local cell-model comparison notebook](notebooks/intro/eg_cell%20and%20networks/eg_testing-cell-models-local.ipynb),
Decaying, Diverging, Small World and the 4000-cell Brian2 COBA benchmark. SpiNNaker-only
models and the original STDP experiment are linked to their source notebooks.

## Live synaptic dynamics

The local dashboard uses an orange palette and provides editable parameters,
plots and result downloads for the Brian2, PyNN and TVB experiments. Optional
progressive plots show activity during integration in the single-neuron explorer,
PyNN E/I benchmark and synaptic-plasticity lessons. Simulation speed depends on
the model, parameters and computer; simulated time need not match elapsed time.
Final downloads retain the full recording.

Two additional [Vogels–Abbott-derived network experiments](docs/balanced-plasticity.md)
explore Tsodyks–Markram short-term depression/facilitation and long-term E→E
spike-pair STDP. The long-term lesson adds optional pruning: an explicit rule
deactivates connections whose weights remain weak for a chosen interval. Weight
changes, retained connections and candidate paths can then be compared before and
after a run. These paths describe the weighted graph; they do not establish that
spikes propagated along them. Both lessons support a seeded static control and
export the run configuration and connection identifiers. The original static
benchmark remains available separately.

Use the [dashboard-only installation](dashboard/README.md#smaller-dashboard-only-installation)
for the interactive app, or install the full tutorial below. Both run through
`dashboard/launch.py` and use the same local Python models.

## Vogels & Abbott (2005): signal propagation and logic gates

Follow the [Brian2 notebook](notebooks/intro/Balance%20Network%20Theory/Vogels_Abbott_2005_Brian2.ipynb)
through all eight figures: autonomous COBA/CUBA activity, rate and synfire
propagation, interacting pathways, and logic circuits. The example uses 10,000
neurons and includes saved plots, calibration records, and explicit replication
limitations. Its modules are in
[`notebooks/intro/utils/va2005/`](notebooks/intro/utils/va2005/).

The default walkthrough now displays the **computed 441-point Figure 1 map**
(lifetime, firing rate and ISI CV), loading its saved numerical results. Set
`RECOMPUTE_FIGURE1 = True` to repeat that full sweep. Other optional switches
enable the remaining long protocols. NOT and switch pass the tested conditions;
XOR and flip-flop still need calibration, so this is not a complete quantitative replication.
See the [execution and validation guide](docs/vogels-abbott-2005.md).


## STDP pathway-learning experiment

The [STDP notebook](notebooks/intro/Balance%20Network%20Theory/STDP_Pathway_Learning_Brian2.ipynb) starts with a short explanation of spike-timing-dependent
plasticity, then measures the background, selects an existing six-layer pathway,
trains its activity sequence, and tests novel L1-only signals with frozen weights.
It uses the 10,000-neuron reconstruction and compares fixed weights, ordered STDP,
shuffled training, and manual pathway enhancement. The completed 24-sequence pilot
and all plots are loaded by default; `RECOMPUTE = True` repeats the experiments.
Ordered training strengthens the selected connections in this pilot, but does
**not** improve held-out transmission over the static control. See the
[protocol and recorded results](docs/stdp-pathway-learning.md).

## Google Colab notebooks

Use [Vogels_Abbott_2005_Brian2_Colab.ipynb](notebooks/intro/Balance%20Network%20Theory/Vogels_Abbott_2005_Brian2_Colab.ipynb)
for the paper walkthrough, or
[STDP_Pathway_Learning_Brian2_Colab.ipynb](notebooks/intro/Balance%20Network%20Theory/STDP_Pathway_Learning_Brian2_Colab.ipynb)
for the learning experiment. Both contain their supporting code and a setup cell
for a Python 3.12+ CPU runtime. The original network size and scientific settings
are retained, including the all-neuron conductance diagnostic in CNT and the
open student question in STDP.

STDP opens the completed pilot by default. Upload the generated archive
`notebooks/intro/Balance Network Theory/CNT_STDP_reference.zip` (about 204 MiB), or select
`recompute` to run a new experiment without that archive. The ZIP is an ignored
delivery artifact; regenerate it with
`python notebooks/intro/utils/va2005/build_colab_notebooks.py` when preparing a
fresh checkout for students. See the [Colab guide](docs/colab-notebooks.md) for
upload, Drive, recomputation and result-export instructions.

## Student quick start: run locally

The tutorial can run on a student's computer with Python 3.11 or 3.12. The root
[`requirements.txt`](requirements.txt) installs JupyterLab, the common notebook tools,
PyNN/Brian2, TVB example data and surface support, and the dashboard. It includes the
smaller dashboard requirements file.

Choose the instructions for your computer or teaching server:

| Platform | Step-by-step guide |
| --- | --- |
| Ubuntu | [Install, open notebooks and launch the dashboard](docs/quickstart.md#ubuntu) |
| Windows | [Command Prompt and PowerShell instructions](docs/quickstart.md#windows) |
| SANDS / JupyterLab | [Select a kernel and check the hosted dashboard route](docs/quickstart.md#sands-hosted-jupyterlab) |

Download CNT with Git, or [download and extract the ZIP](https://github.com/albertoarturovergani/CNT/archive/refs/heads/main.zip):

```bash
git clone --depth 1 https://github.com/albertoarturovergani/CNT.git
cd CNT
```

### Ubuntu / Linux / macOS

From the repository root, install the course and open the notebooks:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

For the dashboard, use a terminal in the repository root with the environment active:

```bash
cd dashboard
python launch.py
```

### Windows PowerShell

With Python 3.11 or 3.12 selected, run from the repository root. These commands use
the environment's Python directly, so an activation script is unnecessary:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

For the dashboard, use another PowerShell window in the repository root:

```powershell
cd dashboard
..\.venv\Scripts\python.exe launch.py
```

If `.venv` was instead created inside `dashboard/`, use
`.\.venv\Scripts\python.exe launch.py` from that directory. The
[Windows guide](docs/quickstart.md#windows) includes installation for that case and
the Command Prompt alternative. `source .venv/bin/activate` is a bash command.

In either local setup, open a notebook from `notebooks/` in JupyterLab or open the
local browser URL printed by the dashboard launcher. Keep its terminal running.
See the
[usage guide](docs/quickstart.md#use-the-dashboard) for running experiments and
downloading results, or the [environment guide](docs/environments.md) for more detail.

### SANDS / hosted JupyterLab

Use the same root requirements in a dedicated CPU environment, register it as the
**CNT (Brian2 / TVB)** kernel and open the notebooks in SANDS's existing JupyterLab
window. Follow the [SANDS instructions](docs/quickstart.md#sands-hosted-jupyterlab).
The dashboard additionally needs the platform's authenticated proxy route, whose
availability is not confirmed. Use the local Ubuntu or Windows procedure if that
remote route is unavailable.

## Optional: SpiNNaker hardware examples

Some notebooks use sPyNNaker-specific neuron or plasticity models and require a
SpiNNaker hardware environment. On [SANDS](https://sands.cs.man.ac.uk/), select the
managed **sPyNNaker** kernel for the
[hardware balanced-network example](notebooks/intro/Balance%20Network%20Theory/paper_balance-network_sPyNNaker.ipynb).
Platform access uses [EBRAINS](https://www.ebrains.eu/) credentials. The common
student setup and dashboard use Brian2/TVB on the CPU. The same repository can be
used locally or on a teaching server; see the
[hosted JupyterLab notes](docs/environments.md#dashboard-from-hosted-jupyterlab).

For course issues, write to albertoarturo.vergani@unipv.it.

## Repository layout

The notebooks are grouped by topic. The folder names below include spaces, so quote
their paths in shell commands.

```text
CNT/
├── cnt_paths.py                    # shared local path resolution
├── notebooks/
│   ├── intro/
│   │   ├── PyNN Tutorial/          # main course notebook
│   │   ├── SIMULATION Framework/   # ten design questions and four examples
│   │   ├── eg_cell and networks/   # cell/network examples and exercises
│   │   ├── Balance Network Theory/
│   │   └── utils/                 # python_utils.py, VA and va2005 support
│   ├── numerical methods/
│   │   ├── brian2/
│   │   ├── TVB/
│   │   └── utils.py
│   └── outputs/                   # generated results
├── dashboard/
└── docs/
```

Open JupyterLab from the repository root or a folder inside this checkout. Notebook
setup cells locate the repository before resolving shared utilities and local data;
generated results are kept under `notebooks/outputs/`. Keep the checkout together
when copying it to another computer.

For example, from the repository root:

```bash
python -m jupyterlab "notebooks/intro/PyNN Tutorial/CNT_notebook.ipynb"
```

## Content:

- [Main Course Notebook](notebooks/intro/PyNN%20Tutorial/CNT_notebook.ipynb)
- [S.I.M.U.L.A.T.I.O.N. project](notebooks/intro/SIMULATION%20Framework/) · [Design worksheet](notebooks/intro/SIMULATION%20Framework/Design_sheet.pdf) · [Code review](notebooks/intro/SIMULATION%20Framework/Tip1_code_review.pdf)
- [Example: Blank Network](notebooks/intro/eg_cell%20and%20networks/eg_blank-network.ipynb)
- [Example: Decaying Network](notebooks/intro/eg_cell%20and%20networks/eg_decaying-network.ipynb)
- [Example: Diverging Network](notebooks/intro/eg_cell%20and%20networks/eg_diverging-network.ipynb)
- [Example: Entry Network](notebooks/intro/eg_cell%20and%20networks/eg_entry-network.ipynb)
- [Example: Single Cell](notebooks/intro/eg_cell%20and%20networks/eg_single-cell.ipynb)
- [Example: Single Clique](notebooks/intro/eg_cell%20and%20networks/eg_single-clique.ipynb)
- [Example: Small-World Network](notebooks/intro/eg_cell%20and%20networks/eg_small-world-network.ipynb)
- [Testing: Cell Models in the Network](notebooks/intro/eg_cell%20and%20networks/eg_testing-cell-models-network.ipynb)
- [Testing: All locally supported PyNN/Brian2 and CNT Brian2 cell models](notebooks/intro/eg_cell%20and%20networks/eg_testing-cell-models-local.ipynb)
- [Testing: STDP Model in the Network](notebooks/intro/eg_cell%20and%20networks/eg_testing-STDP-model-network.ipynb)
- [Exercise: Network A](notebooks/intro/eg_cell%20and%20networks/ex_network_A.ipynb)
- [Exercise: Network B](notebooks/intro/eg_cell%20and%20networks/ex_network_B.ipynb)
- [Paper: Balanced Network (brian2)](notebooks/intro/Balance%20Network%20Theory/paper_balance-network_brian2.ipynb)
- [Paper: Vogels & Abbott (2005), figure-by-figure Brian2 reconstruction](notebooks/intro/Balance%20Network%20Theory/Vogels_Abbott_2005_Brian2.ipynb)
- [STDP: learned pathway strengthening and frozen-weight testing](notebooks/intro/Balance%20Network%20Theory/STDP_Pathway_Learning_Brian2.ipynb)
- [Paper: Balanced Network (sPyNNaker)](notebooks/intro/Balance%20Network%20Theory/paper_balance-network_sPyNNaker.ipynb)
- [Numerical neuroscience: part A](notebooks/numerical%20methods/neuroscience_A.ipynb)
- [Numerical neuroscience: part B](notebooks/numerical%20methods/neuroscience_B.ipynb)
- [Examples with Brian2](notebooks/numerical%20methods/brian2/)
- [TVB Models](notebooks/numerical%20methods/TVB/)
- [Utility Functions for Numerical Methods](notebooks/numerical%20methods/utils.py)


## Knowledge assumptions: 

- basis of spiking neural network theory (https://neuronaldynamics.epfl.ch/online/index.html) or (https://neuromatch.io/academy/)
- familiarity with physical quantities related to electric circuits (e.g., voltages, conductances, currents, etc)
- basic python coding (numpy, work with dictionaries, some matplotlib tools, etc)

## Links
- [PyNN](http://neuralensemble.org/docs/PyNN/index.html)
- [SpiNNaker](http://apt.cs.manchester.ac.uk/projects/SpiNNaker/)
- [EBRAINS](https://ebrains.eu/)
- [The Human Brain Project](https://www.humanbrainproject.eu/en/)
