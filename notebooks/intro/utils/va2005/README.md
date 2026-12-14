# Vogels & Abbott (2005) notebook support

These modules support the [introductory notebook](../../Balance%20Network%20Theory/Vogels_Abbott_2005_Brian2.ipynb).
See the [example guide](../../../../docs/vogels-abbott-2005.md) for installation,
protocols, output paths and current replication limitations.

Run the notebook interactively, or execute it from the repository root with:

```bash
python notebooks/intro/utils/va2005/run_notebook.py
```

The VA2005 simulation modules and the STDP extension stay together, including `va2005_fig1.py`. The notebook adds this directory to
`sys.path` and calls `set_output_directory` so every direct experiment and nested
sweep writes under `notebooks/outputs/vogels_abbott_2005/`.
`reference_results/` contains retained preparation records, not a mutable run cache.

Figure 1 is always displayed from the completed 441-point numerical grid in
`reference_results/figure1_scan.npz`; its PNG/SVG exports and provenance are
preserved there too. Set `RECOMPUTE_FIGURE1 = True` in the notebook to repeat
the full scan. This switch is separate from loading and plotting the saved result.

## STDP pathway-learning extension

The [STDP notebook](../../Balance%20Network%20Theory/STDP_Pathway_Learning_Brian2.ipynb)
uses `va2005_stdp.py`, `va2005_stdp_analysis.py` and `va2005_stdp_experiment.py`.
Its computed pilot is preserved in `reference_results/stdp_pathway_learning/`.
Run `python notebooks/intro/utils/va2005/run_notebook.py --stdp` from the root,
or read the [experiment guide](../../../../docs/stdp-pathway-learning.md).
## All-neuron conductance fraction

The VA2005 notebook's background section measures `gE / (gE + gI)` for every
neuron at every recorded time, then calculates the population mean and standard
deviation. [va2005_balance.py](va2005_balance.py) repeats the identical baseline
with all-cell recording and checks that spikes and sample times match. It retains
compact summaries, per-neuron temporal statistics and example traces in an NPZ
cache, without changing the model or the existing Figure 1 / STDP reference data.

The notebook exports `conductance_balance_by_time.csv`,
`conductance_balance_by_neuron.csv`, a summary JSON and a figure under
`notebooks/outputs/vogels_abbott_2005/`. The ratio is a conductance fraction, not
a current-balance criterion; zero total conductance is undefined and valid counts
are reported. The shaded standard deviation describes population heterogeneity,
not uncertainty in the mean.

Run the numerical and tiny-network checks with:

```bash
python notebooks/intro/utils/va2005/validate_conductance_balance.py
```

## Google Colab delivery

The [Colab guide](../../../../docs/colab-notebooks.md) describes the two portable
notebooks. [build_colab_notebooks.py](build_colab_notebooks.py) generates them
from the current local notebooks and embeds the small source/Figure 1 snapshot.
[cnt_colab.py](cnt_colab.py) verifies the optional STDP reference archive and
exports runtime results. Scientific model sources and original notebooks are
read without modification. The large delivery ZIP is generated beside the Colab notebooks in
`notebooks/intro/Balance Network Theory/` and remains excluded from Git.

Run the packaging and integrity checks with:

```bash
python notebooks/intro/utils/va2005/validate_colab.py
```
