"""Streamlit rendering callbacks for bounded, in-progress simulation previews."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


def live_callback(placeholder, prefix, *, network=False):
    """Use on the Streamlit script thread; this function starts no worker threads."""
    frame_number = 0

    def update(frame):
        nonlocal frame_number
        frame_number += 1
        with placeholder.container():
            st.progress(min(1., frame["fraction"]),
                        text=f"Simulated {frame['elapsed_ms']:g} / {frame['duration_ms']:g} ms")
            if network:
                figure = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                       row_heights=[.6, .4], vertical_spacing=.09)
                offset = 0
                for name, colour in (("exc", "#5eead4"), ("inh", "#fb7185"), ("thalamus", "#a5b4fc")):
                    population = frame["populations"][name]
                    raster = population["raster"]
                    figure.add_trace(go.Scattergl(x=raster["time_ms"], y=raster["cell_index"] + offset,
                        mode="markers", marker={"size": 3, "color": colour}, name=f"{name} spikes"), row=1, col=1)
                    if name != "thalamus":
                        figure.add_trace(go.Scatter(x=population["time_ms"], y=population["voltage_mV"],
                            line={"color": colour}, name=f"{name} cell 0"), row=2, col=1)
                    offset += population["cell_count"]
                figure.update_yaxes(title_text="Cell index (stacked)", row=1, col=1)
                figure.update_yaxes(title_text="mV", row=2, col=1)
            else:
                figure = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                       row_heights=[.2, .8], vertical_spacing=.09)
                figure.add_trace(go.Scatter(x=frame["spikes_ms"], y=np.zeros(len(frame["spikes_ms"])),
                    mode="markers", marker={"symbol": "line-ns", "size": 10, "color": "#fbbf24"},
                    name="Spikes (preview)"), row=1, col=1)
                figure.add_trace(go.Scatter(x=frame["time_ms"], y=frame["voltage"],
                    line={"color": "#5eead4"}, name="Voltage (preview)"), row=2, col=1)
                figure.update_yaxes(showticklabels=False, row=1, col=1)
                figure.update_yaxes(title_text=frame["voltage_unit"], row=2, col=1)
            figure.update_xaxes(range=[0, frame["duration_ms"]])
            figure.update_xaxes(title_text="Simulated time [ms]", row=2, col=1)
            figure.update_layout(height=430, template="plotly_dark",
                margin={"l": 20, "r": 20, "t": 20, "b": 10}, legend={"orientation": "h"})
            # Each update is a new plot instance inside the replaceable container.
            st.plotly_chart(figure, width="stretch", key=f"{prefix}-live-{frame_number}")
            st.caption("Integration in progress. Preview: up to 2,000 trace samples and 5,000 events per population. "
                       "Full recordings are available when the run finishes. Update speed depends on computation.")
    return update
