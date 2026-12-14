# Vogels & Abbott (2005) notebook support

These modules support the [introductory notebook](../../Balance%20Network%20Theory/CNT_Vogels_Abbott_2005_Brian2.ipynb).
See the [example guide](../../../../docs/vogels-abbott-2005.md) for installation,
protocols, output paths and current replication limitations.

Run the notebook interactively, or execute it from the repository root with:

```bash
python notebooks/intro/utils/va2005/run_notebook.py
```

The five `va2005_*.py` modules stay together, including `va2005_fig1.py`. The notebook adds this directory to
`sys.path` and calls `set_output_directory` so every direct experiment and nested
sweep writes under `notebooks/outputs/vogels_abbott_2005/`.
`reference_results/` contains retained preparation records, not a mutable run cache.

Figure 1 is always displayed from the completed 441-point numerical grid in
`reference_results/figure1_scan.npz`; its PNG/SVG exports and provenance are
preserved there too. Set `RECOMPUTE_FIGURE1 = True` in the notebook to repeat
the full scan. This switch is separate from loading and plotting the saved result.
