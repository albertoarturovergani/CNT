# S.I.M.U.L.A.T.I.O.N. project

**How do you design a spiking neural network simulation?**

A design connects a scientific question to an experiment that could change your mind. Decide what to vary, what to keep fixed and which observation would distinguish two possible explanations. The ten letters of **S.I.M.U.L.A.T.I.O.N.** give you a way to check those decisions in any modelling environment.

For example, suppose two stimuli each evoke thirteen spikes. Saving only the counts would hide a difference in timing. If your prediction concerns synchrony, you need spike times and cell identities. A change in the question can send you back to an earlier decision.

## Ten design questions

| Tip | Decision | Question |
| --- | --- | --- |
| 1 · **S** | Scientific question | What prediction will you test, and what would challenge it? |
| 2 · **I** | Implementation | Which software and hardware support the required test? |
| 3 · **M** | Model neurons | Which cell types and dynamics matter for the prediction? |
| 4 · **U** | Underlying graph | Which neurons can connect, and how are partners chosen? |
| 5 · **L** | Learning rules | Which synapses, if any, can change during a run, and how? |
| 6 · **A** | Applied inputs | Which signals reach which cells, and when? |
| 7 · **T** | Transmission | How strong is each synaptic effect, and when does it arrive? |
| 8 · **I** | Integration | Which solver and time step resolve the relevant dynamics? |
| 9 · **O** | Observations | What will you record, at what resolution and for how long? |
| 10 · **N** | Network analysis | Which measure and control distinguish the explanations? |

Use the [design worksheet](Design_sheet.pdf) before writing code. Give each group one decision to defend and ask a second group to suggest a control. The [code review exercise](Tip1_code_review.pdf) tests whether an implementation counts spikes or distinct responding neurons.

## Four worked examples

Each example illustrates one way to answer the questions. Predict the result before running the relevant cell, then change one assumption.

1. **[One current step, ten PyNN classes](SIMULATION_cell_models.ipynb)**
   Compare voltage traces and event counts. Decide whether current injection can reveal a difference between two synaptic time courses. Uses PyNN with Brian 2.
2. **[Relays, connectivity and integration](SIMULATION_mini_labs.ipynb)**
   Follow spikes through diverging and converging paths. Close a feedback loop, rewire a ring and compare numerical updates against a known solution. Uses NumPy and Matplotlib with an optional NEST relay check.
3. **[Waveforms and target populations](SIMULATION_inputs.ipynb)**
   Compare a step and a sinusoid. Stimulate a single neuron, a reciprocal pair, subsets of excitatory or inhibitory cells, or the whole network. Test for a response at the driving frequency. Uses PyNN with NEST in sections 1–2 and Brian 2 in sections 3–5.
4. **[Vogels and Abbott in ten decisions](SIMULATION_Vogels_Abbott.ipynb)**
   Bring the ten questions together in a recurrent network of 10,000 neurons. Inspect spontaneous activity, test an embedded pathway at two fixed strengths and evaluate a signal switch across all four input combinations. The notebook includes reference plots and runs in Brian 2.

## Running the examples

Open a full copy of the repository. The network experiments use the [simulation code](../utils/va2005/va2005_core.py) and [circuit construction](../utils/va2005/va2005_logic.py) from the shared utilities. Start each notebook with a fresh kernel.

The [project requirements](requirements.txt) specify the packages used on Linux x86-64 with Python 3.12. They include PyNN 0.14.1. Use a separate environment because the general course environment selects an earlier PyNN version. From the repository root, run these commands in a Linux terminal.

```bash
python3.12 -m venv "$HOME/.venvs/cnt-simulation"
source "$HOME/.venvs/cnt-simulation/bin/activate"
python -m pip install -r "notebooks/intro/SIMULATION Framework/requirements.txt"
python -m pip install jupyterlab
python -m ipykernel install --user --name cnt-simulation --display-name "Python (SIMULATION)"
python -m jupyterlab "notebooks/intro/SIMULATION Framework"
```

Choose **Python (SIMULATION)** in JupyterLab and run the cells in order. On a managed JupyterLab service such as EBRAINS Lab, use a writable checkout and a compatible kernel. Where supported, install and register the environment in the terminal and select it in the existing session. No neuromorphic hardware is required.

If NEST is unavailable, you can still run the NumPy mini-labs, the Brian 2 sections of the inputs notebook and the final example with their respective dependencies. The final notebook can optionally save a fresh set of measurements under `notebooks/outputs/`.

## Further experiments

- [PyNN tutorial](../PyNN%20Tutorial/CNT_notebook.ipynb) for connection rules, weights and delays.
- [Structural and functional connectivity](../eg_methods/connectivity_snn.ipynb) for comparing the graph with recorded activity.
- [Spectral analysis](../eg_methods/fooof_snn.ipynb) for separating candidate peaks from aperiodic activity.
- [Recurrent network experiments](../Balance%20Network%20Theory/Vogels_Abbott_2005_Brian2.ipynb) for other input protocols and logic circuits.

These additional examples have their own [environment instructions](../../../docs/environments.md).
