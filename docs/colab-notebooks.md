# CNT notebooks in Google Colab

These two English notebooks run the CNT experiments in a Google Colab Python runtime:

| Notebook | Purpose | Default behavior |
| --- | --- | --- |
| [Vogels_Abbott_2005_Brian2_Colab.ipynb](../notebooks/intro/Balance%20Network%20Theory/Vogels_Abbott_2005_Brian2_Colab.ipynb) | Paper walkthrough, including population activity and conductance fractions across all neurons | Run the walkthrough simulations and display the supplied Figure 1 sweep |
| [STDP_Pathway_Learning_Brian2_Colab.ipynb](../notebooks/intro/Balance%20Network%20Theory/STDP_Pathway_Learning_Brian2_Colab.ipynb) | Learn an existing six-group pathway with STDP, then test frozen weights | Load the supplied reference experiment; recomputation is optional |

Each notebook embeds a small ZIP containing its runtime Python modules, the saved Figure 1 grid, and the repository markers needed by the shared path helper. Uploading the notebook is sufficient to obtain this code. The large STDP reference arrays are supplied separately.

## Open and set up a notebook

1. Open [Google Colab](https://colab.research.google.com/) and use **File → Upload notebook** to upload one of the files above.
2. Select a **CPU** runtime. The notebooks use Brian2's NumPy CPU backend with **10,000 neurons**; choosing a GPU does not accelerate this backend.
3. Run the setup cells before any scientific imports. They require **Python 3.12 or newer** and install `brian2==2.10.1`, `numpy>=2,<3`, `scipy`, and `matplotlib`.
4. If setup reports that an already loaded library changed, restart the runtime as instructed, then rerun the setup cells. Continuing with an old imported version can produce inconsistent behavior.
5. For `Vogels_Abbott_2005_Brian2_Colab.ipynb`, continue with **Run all**. For the STDP notebook, first choose the data mode below.

The saved Figure 1 grid is a previously computed sweep, not a fresh sweep performed by opening the notebook. The notebook distinguishes this grid from simulations run during the walkthrough.

## STDP: load the reference experiment

Keep the form setting `COLAB_STDP_MODE = 'reference'`. Obtain the companion archive from the local repository:

```text
notebooks/intro/Balance Network Theory/CNT_STDP_reference.zip
```

This generated archive is approximately **204 MiB** and is ignored by Git. It must accompany the STDP notebook when the notebook is shared for reference-mode use.

In the data-loading cell, either upload that ZIP from your computer or select its path in Google Drive. Drive access is optional: enable the mount option and authorize it only if you choose the Drive route. The notebook checks the reference cache before using it. After loading, run the remaining cells to inspect the baseline, training, frozen-weight tests, controls, tables, and figures.

The supplied 24-sequence pilot is a real negative functional result: ordered training increases forward pathway weights, but does **not** improve held-out propagation over the untrained condition. The notebook retains this interpretation and ends with an open student question. Weight growth alone is not evidence that the route transmits a new signal faithfully.

## STDP: recompute an experiment

Set `COLAB_STDP_MODE = 'recompute'` and choose a fresh `RUN_ID`. This mode runs preparation, baseline measurements, training, calibration, held-out tests, and quiet controls instead of loading the reference arrays. The reference ZIP is not required for this mode.

The full network size and scientific protocol are retained. Recomputing therefore takes substantially more time and memory than reviewing the reference experiment. Colab resources and runtime duration vary; no completion time is guaranteed. See the [Colab resource limits](https://research.google.com/colaboratory/faq.html).

Change learning parameters deliberately and compare the reported controls. If calibration or pilot results guide parameter tuning, use a new held-out test seed for the next evaluation. Repeatedly optimizing against the same test signal makes it a tuning set rather than a held-out test.

## Save your results

Run the export cell after the analysis. Its default ZIP contains tables, figures, and JSON summaries. Enable `INCLUDE_NUMERICAL_ARRAYS = True` if you also need the larger NPZ arrays for further analysis. Pickle caches and runtime internals are excluded.

Use the optional download action to save the ZIP to your computer. Alternatively, explicitly enable Drive access and the Drive-copy option to preserve it there. Save a copy of the executed notebook as well if you want to retain its displayed outputs.

Files in the runtime are temporary: Colab deletes idle virtual machines and enforces a maximum lifetime. Saving the notebook does not save every runtime file, so preserve the exports before disconnecting. See the [Colab FAQ](https://research.google.com/colaboratory/faq.html).

## Regenerate the Colab copies locally

From the repository root, run:

```bash
python notebooks/intro/utils/va2005/build_colab_notebooks.py
```

The generator writes both Colab notebooks beside the original notebooks and creates the companion reference archive beside them in `notebooks/intro/Balance Network Theory/`. It packages the current runtime modules, including `cnt_colab.py`; regenerate the copies when those modules or the original notebooks change. Keep the notebook and reference archive from the same generation together.

The original notebooks remain the local versions of the experiments. Hosted Colab execution has not been verified here; follow the setup and cache checks in the generated notebooks before interpreting results.


## Validation scope

Both generated notebooks completed end-to-end execution locally from fresh,
isolated support snapshots: 25 code cells and 20 figures for CNT; 27 code cells
and 7 figures for STDP in reference mode. The all-neuron conductance diagnostic,
reference loading and result-archive creation completed without errors. Eight
packaging tests and five repository path/link checks passed. The recompute setup
was also checked without a reference archive.

The distributed copies have cleared outputs so that new displays come from the
student's run. A hosted Google Colab session, interactive upload/download, Drive
authorization, and a fresh full STDP retraining in Colab were not exercised here.
