# CNT teaching portal

The buildless site is published at the repository's GitHub Pages project path.
All local asset references are relative, so it also works under a preview prefix.

## Preview

From the repository root:

```bash
python -m http.server 8080 --directory site
```

Open `http://localhost:8080`. Use an HTTP server rather than opening `index.html`
as a local file: the catalogue and deployment configuration are loaded with `fetch`.

## Connect the Python dashboard

Set `dashboard_url` in `config.json` to the verified HTTPS base URL of the deployed
Streamlit service. The Pages workflow can also set it from the optional repository
variable `CNT_DASHBOARD_URL`. A blank URL intentionally shows the local setup guide
and a clear message that the online dashboard has not been connected.

The portal does not run or emulate Python simulations. “Dashboard implemented” is
a model-coverage label, separate from the hosting-service status. The service must
be reachable and configured before the portal can open simulations online.

The catalogue uses the dashboard's allowlisted query routes, including:

- `?section=spiking&lesson=cell&model=lif`
- `?section=spiking&lesson=single_clique`
- `?section=spiking&lesson=pynn-network`
- `?section=large-scale&lesson=node&model=JansenRit`

Native PyNN entries open the shared cell-model comparison page, where the model can
be selected. Planned and notebook-only entries link directly to their documented
source or roadmap. A catalogue selection can be shared with `?entry=tvb-JansenRit`.

## Refresh the catalogue

`catalogue.json` is a committed metadata snapshot, generated from the same model
definitions, equations, glossaries and bibliography used in the Python dashboard.
Refresh it with the installed dashboard environment:

```bash
python site/build_catalogue.py
```

The script discovers the installed TVB and PyNN registries, so review any version
or coverage changes before committing the new snapshot. It reads model metadata
without running simulations. The generated `source_commit` identifies the checkout
used to assemble the snapshot. Course notebook links and teaching questions are
curated in the generator. Published pages need no Python or package installation.

The hero is a labeled schematic of modeling scales; it is not simulated data.
The full equation source is available as LaTeX in the inspector and rendered in
the Python dashboard. The site uses system fonts and has no third-party runtime,
analytics or CDN dependency.
