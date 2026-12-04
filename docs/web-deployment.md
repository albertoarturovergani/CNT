# Publish the CNT web laboratory

The portal and the Python dashboard use the same CNT repository. GitHub Pages
serves `site/`; a Python host runs `dashboard/launch.py`. The portal's dashboard
link remains unavailable until an actual HTTPS dashboard address is configured.
Its notebook links and model catalogue work independently.

## 1. Publish the portal on GitHub Pages

1. Integrate the web-laboratory changes into `main`.
2. In CNT, open **Settings → Pages → Build and deployment** and select
   **GitHub Actions** as the source. This is a one-time repository-owner action.
3. Open **Actions → Publish CNT portal → Run workflow**, selecting `main`.
   Later changes to the site trigger publication automatically.
4. Confirm the deployment URL shown by the completed workflow. The usual project
   address is `https://albertoarturovergani.github.io/CNT/`.

The workflow publishes only the prepared static site. Notebook outputs and the
Python environment are excluded. It uses GitHub's built-in workflow token with
Pages-specific permissions; no personal access token or `gh-pages` branch is needed.
Creating this workflow alone does not enable Pages in repository settings.

## 2. Run the Python dashboard

### Portable container

From the repository root, with Docker installed:

```bash
docker build -t cnt-dashboard .
docker run --rm -p 8501:8501 cnt-dashboard
```

Open `http://localhost:8501`. For a host that supplies `PORT`, the same image honors
that value. For example:

```bash
docker run --rm -e PORT=10000 -p 10000:10000 cnt-dashboard
```

The image uses Python 3.12, installs `dashboard/requirements-lock.txt`, runs as an
unprivileged user, and bounds numerical-library thread counts. Its command uses
`python launch.py` so Brian2 initializes on the main thread before Streamlit's
session threads start. The working directory also loads the dashboard's existing
Streamlit configuration. The HTTP health endpoint is `/_stcore/health`.

The lock file records the tested runtime package versions. The broader
`dashboard/requirements.txt` remains available for local course environments.
Re-test the numerical and application checks when refreshing the lock. The Python
base-image tag still receives maintenance updates; record the image digest with
each release when an exactly repeatable container image is required.

### Render Blueprint

`render.yaml` defines one Docker web service, named `cnt-dashboard`. Connect the
CNT repository in your Render account and create a Blueprint from the branch
containing that file. No branch is hard-coded: the service follows the Blueprint's
branch. After integration, select `main` for the maintained deployment.

The supplied plan is **Free**, with no database or persistent disk. Confirm the
chosen plan in Render before creating the service. This configuration is intended
for a small deployment trial; the documented free instance has 512 MB of memory
and idles after a period without traffic. It is not a validated capacity for TVB,
large networks, or a class of simultaneous students. First compilation of a model
can add time and memory use. A failed trial must be assessed before choosing a
larger plan; this configuration never upgrades itself.

A local Python 3.12 application smoke check on 2026-12-04 reached about 435 MiB
peak resident memory just opening the dashboard through Streamlit AppTest. This
includes the test harness and is not a measurement of Render, but leaves little
headroom within 512 MB. Treat full model execution and simultaneous users as
separate capacity checks; use an appropriately sized existing teaching server or
select a larger host only after assessing its resources and cost.

After the build succeeds, verify all of the following at the **actual address
returned by Render**:

- The health endpoint responds.
- The model catalogue loads.
- A short LIF run and a small network run complete and export results.
- A short TVB isolated-node run completes if that model is needed for teaching.

The `checksPass` setting makes subsequent automatic deployments wait for the
branch's CI checks. Deployments can also be started in Render. Service names are
not proof that a particular `onrender.com` address exists; use the returned URL.

## 3. Connect the portal to the deployed dashboard

There are two supported configuration routes:

1. Set `dashboard_url` in `site/config.json` to the verified HTTPS base address
   and commit it. The address must have no query string, fragment or credentials.
2. Set the GitHub **repository variable** `CNT_DASHBOARD_URL` under
   **Settings → Secrets and variables → Actions → Variables**, then rerun the
   **Publish CNT portal** workflow. This public URL is not a secret. The build
   script serializes it into JSON and leaves source files unchanged.

An empty or absent variable retains the committed value. A blank committed value
keeps the portal's honest offline state. The browser never uses GitHub credentials
or invokes GitHub Actions to calculate a simulation.

Optionally set `CNT_PORTAL_URL` on the Python host to the verified portal address.
The dashboard then includes a sidebar link back to the tutorial.

## 4. Local checks and preview

From the repository root:

```bash
python scripts/check_site.py site
python scripts/build_site.py --output /tmp/cnt-pages-preview
python scripts/check_site.py /tmp/cnt-pages-preview
python -m http.server 8080 --directory /tmp/cnt-pages-preview
```

Use a new/empty output directory on each build. Open `http://localhost:8080`.
The link checker validates relative assets and anchors, JSON syntax, and the
dashboard URL format. A browser check is still needed for layout and interaction.

The **CNT web checks** workflow also checks JavaScript syntax, runs selected
numerical/progressive tests, builds the container and checks its launcher/health
endpoint. A health response verifies the web process; it does not benchmark every
model or measure multi-user capacity.

## Operating scope

The host runs the existing Brian2, PyNN/Brian2 and TVB implementations. Pages
remains the static entry point. Catalogue entries identify notebook-only or
planned experiments. Progressive plots show partial results as integration runs;
their wall-clock speed depends on the selected model and host.

The two [balanced-network plasticity experiments](balanced-plasticity.md) also
stream partial activity and synaptic histories. The default 400-cell, 5-second
protocol is a teaching-scale computation; larger sizes and durations are bounded
by the application's recording and computation limits. A static-control
comparison runs a second simulation and therefore takes additional compute time.

Session results live in memory. Users should download data and configurations
before closing a session or before a service restart. Brian2/PyNN execution is
serialized within one server process by the existing simulator lock; additional
users can wait for an active calculation. Test the intended class size and model
presets before teaching. Larger deployments may need separate worker processes.

## Official deployment references

- [GitHub Pages custom workflows](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages)
- [Render Blueprint specification](https://render.com/docs/blueprint-spec)
- [Docker on Render](https://render.com/docs/docker)
- [Render free-instance limits](https://render.com/docs/free)
- [Streamlit Docker deployment](https://docs.streamlit.io/deploy/tutorials/docker)
