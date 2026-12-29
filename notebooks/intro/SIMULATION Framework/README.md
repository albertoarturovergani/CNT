# S.I.M.U.L.A.T.I.O.N. framework

Which decisions shape a spiking neural network simulation? Start with a prediction, make one design choice at a time, and decide how to tell whether the result supports the prediction.

[Open the notebook](SIMULATION_framework.ipynb) · [Print the design worksheet](Design_sheet.pdf) · [Try the code review exercise](Tip1_code_review.pdf)

## Use it in class

Choose one question on the worksheet. Write down a decision and a prediction. Give the sheet to another team and ask them to design a test. Then run the notebook to see one implementation in Python with PyNN, NEST and Brian 2.

| Tip | Category | Decision |
| --- | --- | --- |
| 01 · S | Scientific question | Define an observable prediction and its control. |
| 02 · I | Implementation | Choose the simulator and hardware. |
| 03 · M | Model neurons | Choose cell dynamics and population sizes. |
| 04 · U | Underlying graph | Specify partners and connection rules. |
| 05 · L | Learning rules | Define plastic contacts and when they can change. |
| 06 · A | Applied inputs | Distinguish background drive, teaching events and cues. |
| 07 · T | Transmission | Assign conductances, weights and delays. |
| 08 · I | Integration | Test the solver and time step. |
| 09 · O | Observations | Select measurements and a protocol. |
| 10 · N | Network analysis | Test the conclusion against alternative explanations. |

## Run the experiment

Open the notebook in JupyterLab or upload the notebook alone to [EBRAINS Lab](https://handbook.ebrains.eu/tools-and-resources/lab/). Start a Python kernel in a writable directory and run the cells in order. The reference runs used Linux x86-64, Python 3.12 and both CPU simulators locally.

Tip 2 checks the installed packages. The default `auto` setting can install dependencies and a compatible Python interpreter in a temporary environment. This requires network access and enough space. Choose `current` to prevent downloads. No other CNT files are needed for a standalone run.

Each run creates a new `SNN_design_*` folder under `notebooks/outputs/` in a CNT checkout, or under the current working directory for a standalone notebook. The notebook prints the path. Compare the summary CSV, the response plot and the per-simulator JSON records.

## What to compare

Keep the graph and input schedule fixed. Train one circuit with fixed synapses and another with spike-timing-dependent plasticity on a selected pathway. Freeze the weights. Compare how often the output group responds with and without a cue. Then change just the connectivity seed or just the integration step. Which conclusion survives both tests?

## Related CNT material

- [Main PyNN tutorial](../PyNN%20Tutorial/CNT_notebook.ipynb) for the simulator interface.
- [Balanced network examples](../Balance%20Network%20Theory/) for dedicated network models.
- [Numerical methods](../../numerical%20methods/) for further work on integration.
