"""Refresh the committed static catalogue from CNT's own model metadata.

Run with the dashboard environment: python site/build_catalogue.py
This reads metadata; it never runs a simulation. The published site needs no Python.
"""

from pathlib import Path
import inspect
import json
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))

from cnt_dashboard.cells import CELLS, PENDING_CELLS
from cnt_dashboard.model_notes import CELL_EQUATIONS, CELL_NOTES, cell_glossary
from cnt_dashboard.notebook_catalogue import EXPERIMENTS, HARDWARE_MODELS
from cnt_dashboard.references import model_references
from cnt_dashboard import populations
from cnt_dashboard.population_notes import population_notes
from cnt_dashboard.cell_comparison import pynn_cell_models

REPO = "https://github.com/albertoarturovergani/CNT/blob/main/"

CELL_SUMMARIES = {
    "lif": "C dv/dt = gL (EL − v) + I(t)\nAt v ≥ Vth: v ← Vr, with refractory time tref.",
    "izhikevich": "dv/dt = (0.04v² + 5v + 140 − u + I(t)) / ms\ndu/dt = a(bv − u) / ms\nAt v ≥ 30: v ← c, u ← u + d.",
    "adex": "C dv/dt = gL (EL − v) + gL ΔT exp((v − VT)/ΔT) + I(t) − w\nτw dw/dt = a(v − EL) − w\nAt v > VT + 5ΔT: v ← Vr, w ← w + b.",
    "hh": "C dv/dt = gL (EL − v) − gNa m³h (v − ENa) − gK n⁴ (v − EK) + I(t)\ndq/dt = αq(1 − q) − βq q, for q = m, h, n.",
    "morris_lecar": "C dv/dt = −gL(v − EL) − gCa m∞(v)(v − ECa) − gK n(v − EK) + I(t)\ndn/dt = cosh((v − V3)/(2V4)) (n∞(v) − n) / τn",
}
CELL_QUESTIONS = {
    "lif": ["How do membrane capacitance and leak conductance change the charging time?", "How does a current step change the interval between spikes?"],
    "izhikevich": ["How do recovery parameters a and b change the trajectory?", "What happens when the spike-triggered recovery increment d changes?"],
    "adex": ["How does spike-triggered adaptation change firing across a sustained input?", "How does the exponential onset differ from the spike-counting cutoff?"],
    "hh": ["How do sodium and potassium activation evolve during an action potential?", "How does reducing the integration step affect the trace?"],
    "morris_lecar": ["How do voltage and potassium activation move through state space?", "How does applied current change the trajectory?"],
}

# Short descriptions of the native formulations documented in population_notes.py
# and the installed TVB classes. Keep generated API/Sphinx boilerplate out of the UI.
POPULATION_DESCRIPTIONS = {
    "Linear": "A one-variable linear model. Use it as a baseline for growth or decay and for checking the relation between the damping coefficient and the trajectory.",
    "Generic2dOscillator": "A two-variable dynamical system with configurable nullclines. Explore how the polynomial terms and time scales change its trajectories.",
    "Kuramoto": "A phase oscillator. In the isolated-node experiment its phase advances according to its intrinsic angular frequency; there is no coupling to other nodes.",
    "SupHopf": "The normal form of a supercritical Hopf bifurcation in Cartesian coordinates. Explore the transition between a stable fixed point and a limit cycle.",
    "Hopfield": "The native TVB continuous activity and threshold formulation of the Hopfield model family. The dashboard explores one node with zero incoming network coupling.",
    "WilsonCowan": "Interacting excitatory and inhibitory population activities with nonlinear response functions. Examine the effects of local feedback, external drive and population time scales.",
    "JansenRit": "A cortical-column neural mass model with postsynaptic-potential dynamics and a sigmoid population response. Inspect its six state variables in the isolated-node setting.",
    "ZetterbergJansen": "A population model in the Zetterberg–Jansen family, with interacting postsynaptic-potential variables and their time derivatives.",
    "LarterBreakspear": "A population model derived from modified Morris–Lecar dynamics, including an inhibitory population variable and nonlinear population response functions.",
    "ReducedSetFitzHughNagumo": "A reduced representation of heterogeneous excitatory and inhibitory FitzHugh–Nagumo populations. Inspect each state variable and its native modes.",
    "ReducedSetHindmarshRose": "A reduced representation of heterogeneous excitatory and inhibitory Hindmarsh–Rose populations, including slow adaptation modes.",
    "ReducedWongWang": "A reduced population model with a synaptic gating variable and a nonlinear response function. Explore local recurrent feedback, input and the synaptic time scale.",
    "ReducedWongWangExcInh": "An excitatory/inhibitory extension of the reduced Wong–Wang formulation, with separate synaptic gating variables and local population interactions.",
    "DecoBalancedExcInh": "An excitatory/inhibitory Wong–Wang formulation with a gain parameter in the response functions. Inspect its local dynamics with long-range coupling set to zero.",
    "MontbrioPazoRoxin": "A mean-field reduction of quadratic integrate-and-fire neurons. Population firing rate and mean voltage describe the isolated population's dynamics.",
    "CoombesByrne": "A quadratic integrate-and-fire population reduction with firing rate, mean voltage and two variables describing synaptic conductance dynamics.",
    "CoombesByrne2D": "A two-variable population reduction in which synaptic conductance is proportional to firing rate. Compare its firing-rate and voltage dynamics with the four-variable formulation.",
    "DumontGutkin": "Interacting excitatory and inhibitory quadratic integrate-and-fire populations, with firing-rate, mean-voltage and local synaptic-drive variables.",
    "GastSchmidtKnosche_SD": "A quadratic integrate-and-fire population reduction with synaptic-depression adaptation. Inspect firing rate, mean voltage and the adaptation-filter states.",
    "GastSchmidtKnosche_SF": "A quadratic integrate-and-fire population reduction with spike-frequency adaptation. Inspect firing rate, mean voltage and the adaptation-filter states.",
    "Epileptor": "A six-dimensional phenomenological model of seizure dynamics, combining subsystems operating on different time scales.",
    "Epileptor2D": "A two-dimensional reduction of the Epileptor family. Explore the interaction between a fast coordinate and the slow permittivity variable.",
    "EpileptorRestingState": "An extension of the Epileptor with an additional oscillator subsystem, designed to represent resting-state fluctuations alongside epileptiform dynamics.",
    "EpileptorCodim3": "A fast–slow bursting model organized around a codimension-three bifurcation structure. A slow variable controls the path taken by the fast subsystem.",
    "EpileptorCodim3SlowMod": "The codimension-three Epileptor formulation with additional ultra-slow variables that change the endpoints of the bifurcation path.",
    "ZerlautAdaptationFirstOrder": "A conductance-based mean-field formulation for excitatory and inhibitory populations, with adaptation currents and first-order population activity dynamics.",
    "ZerlautAdaptationSecondOrder": "A conductance-based mean-field formulation with adaptation and second-order activity covariance variables, extending the first-order description.",
    "KIonEx": "A mean-field model linking population activity and membrane voltage to potassium exchange, channel activation and ionic concentration dynamics.",
}
POPULATION_SUMMARIES = {
    "Linear": "dx/dt = γx",
    "Kuramoto": "dθ/dt = ω     (isolated node)",
    "SupHopf": "dx/dt = (a − x² − y²)x − ωy\ndy/dt = (a − x² − y²)y + ωx",
    "MontbrioPazoRoxin": "τ dr/dt = Δ / (πτ) + 2Vr\nτ dV/dt = V² − π²τ²r² + η + Jτr + I",
    "ReducedWongWang": "x = w JN S + Io\nH(x) = (a x − b) / (1 − exp(−d(a x − b)))\ndS/dt = −S/τs + (1 − S) γ H(x)",
}


def rows(glossary):
    return [{"symbol": row["Symbol / code"], "meaning": row["Meaning"], "unit": row["Unit"]} for row in glossary]


def clean(text):
    text = re.sub(r":(?:math|class|ref):`([^`]+)`", r"\1", text)
    return " ".join(text.strip().split())


entries = []
for key, spec in CELLS.items():
    entries.append({"id": key, "title": spec.label, "family": "cell", "status": "dashboard", "backend": "Brian2",
        "description": spec.description, "route": {"section": "spiking", "lesson": "cell", "model": key},
        "source": REPO + (spec.notebooks[0] if spec.notebooks else "dashboard/cnt_dashboard/cells.py"),
        "source_label": "Source notebook" if spec.notebooks else "Implementation source", "code": REPO + "dashboard/cnt_dashboard/cells.py",
        "equation": CELL_SUMMARIES[key], "equations_latex": CELL_EQUATIONS[key], "parameters": rows(cell_glossary(key)),
        "notes": CELL_NOTES[key], "questions": CELL_QUESTIONS[key], "references": model_references(key),
        "input_unit": spec.input_unit, "default_dt": spec.dt_ms})

entries.append({"id": "pynn-single", "title": "PyNN single-cell experiment", "family": "cell", "status": "dashboard", "backend": "PyNN / Brian2",
    "description": "The original IF_cond_exp lesson with an alternating current and a current step. Inspect membrane voltage, input and recorded spike events.",
    "route": {"section": "spiking", "lesson": "pynn-single"}, "source": REPO + "notebooks/intro/eg_single-cell.ipynb", "source_label": "Source notebook",
    "notes": "The original preset uses dt = 1 ms and a 0.1 ms refractory parameter. Reduce dt to examine discrete-time effects. Native PyNN units include mV, ms, nA, nF and μS.",
    "questions": ["How does the voltage response differ between alternating and step input?", "How does the integration step influence spike timing?"]})

for key, spec in EXPERIMENTS.items():
    entries.append({"id": key, "title": spec["label"], "family": "cell" if spec["section"] == "single" else "network",
        "status": "notebook" if spec.get("link_only") else "dashboard", "backend": "SpiNNaker" if spec.get("link_only") else "PyNN / Brian2",
        "description": spec["description"], "route": {"section": "spiking", "lesson": key}, "source": REPO + spec["notebook"], "source_label": "Source notebook",
        "notes": " ".join(spec["notes"]), "parameters": [{"symbol": name, "meaning": f"Default: {values[0]:g}", "unit": values[3]} for name, values in spec["fields"].items()],
        "questions": ["Which observable changes when you vary one input or connection parameter?", "Can you reproduce the experiment from its saved configuration?"]})

entries.append({"id": "pynn-network", "title": "Excitatory / inhibitory network", "family": "network", "status": "dashboard", "backend": "PyNN / Brian2",
    "description": "A recurrent IF_cond_exp network with excitatory, inhibitory and external populations. Inspect spike rasters, connectivity and selected voltage and conductance traces.",
    "route": {"section": "spiking", "lesson": "pynn-network"}, "source": REPO + "notebooks/intro/paper_balance-network_sPyNNaker.ipynb", "source_label": "Source notebook",
    "notes": "The dashboard uses the Brian2 CPU backend even though the source notebook filename contains sPyNNaker. Changing size or connection probability does not preserve in-degree or firing-rate balance.",
    "questions": ["How does changing inhibitory weight affect population activity?", "What changes when size or connectivity probability increases?"]})

# Native PyNN names come from the same discovery function as the comparison page.
import pyNN.brian2 as pynn
for name in pynn_cell_models():
    model = getattr(pynn, name)
    description = clean(inspect.getdoc(model) or "Native injectable PyNN neuron class.").split("Parameters")[0][:550]
    entries.append({"id": "pynn-" + name, "title": name + " · PyNN", "family": "cell", "status": "dashboard", "backend": "PyNN / Brian2",
        "description": description, "route": {"section": "spiking", "lesson": "cell_models"},
        "source": REPO + "notebooks/intro/eg_testing-cell-models-local.ipynb", "source_label": "Comparison notebook",
        "code": REPO + "dashboard/cnt_dashboard/cell_comparison.py",
        "notes": "Select this model in the dashboard's cell-model comparison. Dimensional models receive a current step in nA; equal current does not imply equal excitability across different native parameter sets. Synaptic-kernel variants can coincide without presynaptic input.",
        "questions": ["How does the voltage response compare with another native model under the same injected current?", "Which parameter or synaptic assumption distinguishes this formulation?"]})

for name in populations.available_models():
    meta = populations.model_metadata(name)
    notes = population_notes(name)
    description = POPULATION_DESCRIPTIONS.get(name, "Native TVB population or oscillator model, explored as one isolated node. Inspect the state variables, equations and original references below.")
    entries.append({"id": "tvb-" + name, "title": name, "family": "population", "status": "dashboard", "backend": "TVB · isolated node",
        "description": description, "route": {"section": "large-scale", "lesson": "node", "model": name},
        "source": REPO + "notebooks/numerical-methods/TVB/D_comparisonModels.ipynb", "source_label": "TVB comparison notebook",
        "code": REPO + "dashboard/cnt_dashboard/population_notes.py", "equation": POPULATION_SUMMARIES.get(name), "equations_latex": notes["equations"],
        "parameters": rows(notes["glossary"]), "notes": notes["scope"] + " " + notes["note"],
        "questions": ["How does the initial condition affect the trajectory?", "Which parameter changes the time scale or qualitative behavior of the isolated node?"],
        "references": model_references(name, population=True), "states": meta["state_variables"], "modes": meta["modes"], "version": meta["version"]})

entries.append({"id": "tvb-network", "title": "TVB network experiments", "family": "population", "status": "planned", "backend": "TVB",
    "description": "A planned extension from isolated population models to connected networks with coupling, delays and external inputs.",
    "source": REPO + "dashboard/README.md#next-stage-network-dynamics", "source_label": "Development roadmap",
    "notes": "The current dashboard contains a placeholder for this section. The original TVB network notebooks remain available in the course notebook catalogue."})
for index, model in enumerate(PENDING_CELLS):
    entries.append({"id": "planned-cell-" + str(index), "title": model["model"], "family": "cell", "status": "planned", "backend": "Adapter pending",
        "description": model["status"], "source": REPO + "dashboard/README.md#glif-and-e-glif-integration", "source_label": "Integration notes",
        "notes": "The source formulation, reset rules, parameter fits and reference traces need to be established before a runnable adapter is added."})
entries.append({"id": "spinnaker-models", "title": "SpiNNaker-specific cell models", "family": "cell", "status": "notebook", "backend": "SpiNNaker hardware",
    "description": "Hardware-specific neuron classes in the original comparison: " + ", ".join(HARDWARE_MODELS) + ".",
    "source": REPO + "notebooks/intro/eg_testing-cell-models-network.ipynb", "source_label": "Original hardware notebook",
    "notes": "These classes require the original SpiNNaker environment. They are distinct from the native PyNN/Brian2 models in the local comparison."})

NOTEBOOKS = [
    ("Main course notebook", "intro/CNT_notebook.ipynb"),
    ("Blank network", "intro/eg_blank-network.ipynb"),
    ("Entry network", "intro/eg_entry-network.ipynb"),
    ("Network exercise A", "intro/ex_network_A.ipynb"),
    ("Network exercise B", "intro/ex_network_B.ipynb"),
    ("TVB introduction", "numerical-methods/TVB/intro.ipynb"),
    ("TVB regional simulation", "numerical-methods/TVB/A_tutorial_region_simulation.ipynb"),
    ("TVB surface simulation", "numerical-methods/TVB/B_tutorial_surface_simulation.ipynb"),
    ("TVB evoked responses · part 1", "numerical-methods/TVB/C_tutorial_EvokedResponses_1.ipynb"),
    ("TVB evoked responses · part 2", "numerical-methods/TVB/C_tutorial_EvokedResponses_2.ipynb"),
    ("TVB Epileptor tutorial", "numerical-methods/TVB/E_tutorial_epileptor.ipynb"),
    ("Jansen–Rit · Brian2 notebook", "numerical-methods/brian2/1995_JensenRit.ipynb"),
    ("Wang · Brian2 notebook", "numerical-methods/brian2/2002_Wang.ipynb"),
    ("Brette · Brian2 notebook", "numerical-methods/brian2/2011_Brette.ipynb"),
    ("Rossant · Brian2 notebook", "numerical-methods/brian2/2011_Rossant.ipynb"),
    ("Vogels · Brian2 notebook", "numerical-methods/brian2/2011_Vogels.ipynb"),
    ("Numerical neuroscience · part A", "numerical-methods/neuroscience_A.ipynb"),
    ("Numerical neuroscience · part B", "numerical-methods/neuroscience_B.ipynb"),
]
for index, (title, path) in enumerate(NOTEBOOKS):
    entries.append({"id": "notebook-" + str(index), "title": title, "family": "course", "status": "notebook", "backend": "Original notebook",
        "description": "Part of the CNT teaching repository. Open the source notebook to follow its explanations, code and exercises.",
        "source": REPO + "notebooks/" + path, "source_label": "Open notebook",
        "notes": "Use the student quick-start guide to prepare the appropriate environment. Notebook availability does not imply a corresponding dashboard adapter."})

catalogue = {"schema_version": 1,
    "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    "source": REPO + "dashboard/README.md", "entries": entries}
(ROOT / "site" / "catalogue.json").write_text(json.dumps(catalogue, ensure_ascii=False, indent=2) + "\n")
print(f"Wrote {len(entries)} entries to site/catalogue.json")
