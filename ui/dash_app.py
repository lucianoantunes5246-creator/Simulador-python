from __future__ import annotations

from math import pi, sqrt
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, callback, dcc, html
from dash.exceptions import PreventUpdate

from backend.app.core.geodesics import orbit_r_phi_nc, orbit_u_phi
from backend.app.core.observables import legacy_veff_nc_plot, nc_horizons, ueff_schwarzschild

ASSETS_DIR = Path(__file__).with_name("assets")

app = Dash(__name__, title="SI-NC Dash", assets_folder=str(ASSETS_DIR))
server = app.server

THEME = {
    "paper": "#101829",
    "plot": "#101829",
    "grid": "#2a3650",
    "text": "#f3ede0",
    "accent": "#f6c453",
    "secondary": "#7dc4ff",
    "success": "#5ee2b0",
    "danger": "#ff7e79",
    "fill": "rgba(246, 196, 83, 0.12)",
}

CLASSICAL_DEFAULTS = {
    "particle": "massive",
    "M": 1.0,
    "energy_input": 1.05,
    "use_energy_bar": ["on"],
    "L": 4.2,
    "r0": 20.0,
    "radial_sign": "in",
    "turns": 6,
    "n": 4000,
    "auto_range": ["on"],
    "r_min": 2.2,
    "r_max": 50.0,
    "n_veff": 2000,
}

NC_ORBIT_DEFAULTS = {
    "particle": "massive",
    "M": 1.0,
    "theta": 0.05,
    "E": 0.48,
    "L": 4.0,
    "r0": 20.0,
    "r_stop": 120.0,
    "radial_sign": "in",
    "turns": 6,
    "n": 4000,
}

NC_POTENTIAL_DEFAULTS = {
    "preset": "fig5",
    "particle": "massive",
    "M": 0.09,
    "theta": 0.001,
    "E": 0.3,
    "L": 0.1,
    "r_min": 0.001,
    "r_max": 2.0,
    "n_veff": 2000,
}

NC_PRESETS = {
    "fig5": {
        "particle": "massive",
        "M": 0.09,
        "theta": 0.001,
        "E": 0.3,
        "L": 0.1,
        "r_min": 0.001,
        "r_max": 2.0,
        "n_veff": 2000,
    },
    "fig6": {
        "particle": "massive",
        "M": 0.09,
        "theta": 0.001,
        "E": 0.3,
        "L": 0.4,
        "r_min": 0.001,
        "r_max": 2.0,
        "n_veff": 2000,
    },
    "fig7": {
        "particle": "photon",
        "M": 0.09,
        "theta": 0.001,
        "E": 0.3,
        "L": 0.6,
        "r_min": 0.001,
        "r_max": 2.0,
        "n_veff": 2000,
    },
}


def base_layout(title: str) -> dict:
    return {
        "title": title,
        "paper_bgcolor": THEME["paper"],
        "plot_bgcolor": THEME["plot"],
        "font": {"family": "Georgia, serif", "color": THEME["text"]},
        "height": 520,
        "margin": {"l": 55, "r": 30, "t": 56, "b": 50},
        "hovermode": "closest",
        "legend": {"orientation": "h", "y": 1.08, "x": 0.0},
    }


def axis_layout(title: str, extra: dict | None = None) -> dict:
    axis = {
        "title": {"text": title, "font": {"color": THEME["text"]}},
        "gridcolor": THEME["grid"],
        "zerolinecolor": THEME["grid"],
        "linecolor": THEME["grid"],
        "tickfont": {"color": THEME["text"]},
    }
    if extra:
        axis.update(extra)
    return axis


def empty_figure(title: str, message: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        **base_layout(title),
        xaxis=axis_layout(""),
        yaxis=axis_layout(""),
        annotations=[
            {
                "text": message,
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
                "font": {"color": THEME["text"], "size": 16},
            }
        ],
    )
    return fig


def metric_card(label: str, value: str) -> html.Div:
    return html.Div(
        [html.Div(label, className="metric-label"), html.Div(value, className="metric-value")],
        className="metric-card",
    )


def downsample_xy(x: np.ndarray, y: np.ndarray, max_points: int = 7000) -> tuple[np.ndarray, np.ndarray]:
    n = min(len(x), len(y))
    if n <= max_points:
        return x[:n], y[:n]
    step = int(np.ceil(n / max_points))
    return x[:n:step], y[:n:step]


def trim_arrays(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    mask = np.ones_like(arrays[0], dtype=bool)
    for arr in arrays:
        mask &= np.isfinite(arr)
    invalid = np.where(~mask)[0]
    if invalid.size == 0:
        return arrays
    idx = int(invalid[0])
    return tuple(arr[:idx] for arr in arrays)


def compute_range(x: np.ndarray, y: np.ndarray, pad_frac: float = 0.08) -> tuple[list[float], list[float]] | None:
    if len(x) == 0 or len(y) == 0:
        return None
    xmin = float(np.min(x))
    xmax = float(np.max(x))
    ymin = float(np.min(y))
    ymax = float(np.max(y))
    center_x = (xmin + xmax) / 2.0
    center_y = (ymin + ymax) / 2.0
    half = max(xmax - xmin, ymax - ymin) / 2.0
    half = half if half > 0 else 1.0
    radius = half * (1.0 + pad_frac)
    return [center_x - radius, center_x + radius], [center_y - radius, center_y + radius]


def classical_energy_values(
    particle: str,
    energy_input: float,
    use_energy_bar: bool,
    L: float,
) -> tuple[float, float, str]:
    if particle == "massive":
        if use_energy_bar:
            inside = 2.0 * energy_input + 1.0
            if inside <= 0:
                raise ValueError("Para corpos massivos no modo Ebar, use Ebar >= -0.5.")
            E_spec = sqrt(inside)
        else:
            if energy_input <= 0:
                raise ValueError("Use E > 0.")
            E_spec = energy_input
        return E_spec, (E_spec * E_spec - 1.0) / 2.0, "Ebar"

    if energy_input <= 0:
        raise ValueError("Use E > 0.")
    if L <= 0:
        raise ValueError("Use L > 0.")
    return energy_input, (energy_input / L) ** 2, "k = 1/b^2"


def classical_critical_points(M: float, L: float, particle: str) -> list[tuple[float, float]]:
    if particle == "photon":
        if M <= 0:
            return []
        r = 3.0 * M
        v = 1.0 / (27.0 * M * M)
        return [(r, v)]

    disc = 1.0 - (12.0 * M * M) / (L * L)
    if disc <= 0:
        return []
    sqrt_disc = sqrt(disc)
    u1 = (1.0 - sqrt_disc) / (6.0 * M)
    u2 = (1.0 + sqrt_disc) / (6.0 * M)

    def to_ueff(u: float) -> float:
        return (-M * u) + 0.5 * (L * L) * (u * u) - (M * L * L) * (u * u * u)

    return sorted([(1.0 / u1, to_ueff(u1)), (1.0 / u2, to_ueff(u2))], key=lambda item: item[0])


def auto_range_values(M: float, particle: str, critical_points: list[tuple[float, float]]) -> tuple[float, float]:
    r_min = max(2.05 * M, 2.05)
    r_max = 30.0 * M
    if particle == "massive" and critical_points:
        r_max = max(r_max, 2.0 * max(point[0] for point in critical_points))
    return r_min, r_max


def spaced_extrema(indices: np.ndarray, min_distance: int = 10) -> list[int]:
    kept: list[int] = []
    for idx in indices.tolist():
        if not kept or idx - kept[-1] >= min_distance:
            kept.append(idx)
    return kept


def legacy_nc_critical_points(r: np.ndarray, values: np.ndarray) -> list[dict]:
    if len(values) < 3:
        return []

    center = values[1:-1]
    prev_values = values[:-2]
    next_values = values[2:]
    maxima_ids = np.where((center > prev_values) & (center >= next_values))[0] + 1
    minima_ids = np.where((center < prev_values) & (center <= next_values))[0] + 1
    maxima_ids = spaced_extrema(maxima_ids)
    minima_ids = spaced_extrema(minima_ids)

    points = []
    for idx in maxima_ids:
        points.append({"r": float(r[idx]), "value": float(values[idx]), "kind": "maximo"})
    for idx in minima_ids:
        points.append({"r": float(r[idx]), "value": float(values[idx]), "kind": "minimo"})
    return sorted(points, key=lambda item: item["r"])


def legacy_nc_mass_band(L: float, critical_points: list[dict]) -> tuple[float, float] | None:
    if L <= 0 or not critical_points:
        return None

    center = critical_points[0]["r"]
    if L < 2.0:
        width = 0.4
        center -= 0.2
    elif 2.0 <= L < 3.0:
        width = 0.4
        center -= 0.3
    else:
        width = 0.5

    return center - width / 2.0, center + width / 2.0


def classical_results(params: dict) -> dict:
    M = params["M"]
    horizon = 2.0 * M
    photon_sphere = 3.0 * M
    E_spec, energy_line, energy_label = classical_energy_values(
        params["particle"], params["energy_input"], params["use_energy_bar"], params["L"]
    )

    if params["r0"] <= horizon:
        raise ValueError(f"Raio inicial invalido. Use r0 > 2M ({horizon:.3f}).")
    if params["n"] < 100:
        raise ValueError("Numero de pontos da orbita invalido. Use n >= 100.")
    if params["n_veff"] < 10:
        raise ValueError("Numero de pontos do potencial invalido. Use n_veff >= 10.")

    critical_points = classical_critical_points(M, params["L"], params["particle"])
    if params["auto_range"]:
        r_min, r_max = auto_range_values(M, params["particle"], critical_points)
    else:
        r_min = params["r_min"]
        r_max = params["r_max"]
    if r_min <= horizon:
        raise ValueError(f"Intervalo invalido. Use r_min > 2M ({horizon:.3f}).")
    if r_max <= r_min:
        raise ValueError("Intervalo de r invalido. Ajuste r_min e r_max.")

    phi_max = 2.0 * pi * max(1.0, min(20.0, params["turns"]))
    phi, r = orbit_u_phi(
        M=M,
        L=params["L"],
        r0=params["r0"],
        E=E_spec,
        radial_sign=params["radial_sign"],
        phi_max=phi_max,
        n=params["n"],
        particle=params["particle"],
    )
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    phi, r, x, y = trim_arrays(phi, r, x, y)
    captured = bool(len(r) > 0 and np.min(r) <= (horizon * 1.0005))

    r_grid = np.linspace(r_min, r_max, params["n_veff"], dtype=np.float64)
    u_eff = ueff_schwarzschild(r_grid, M=M, L=params["L"], particle=params["particle"])
    b = params["L"] / E_spec if E_spec != 0 else np.inf
    b_crit = 3.0 * sqrt(3.0) * M

    return {
        "orbit": {"phi": phi, "r": r, "x": x, "y": y, "captured": captured},
        "potential": {
            "r": r_grid,
            "u_eff": u_eff,
            "energy_line": energy_line,
            "energy_label": energy_label,
            "critical_points": critical_points,
        },
        "meta": {
            "phi_max": phi_max,
            "horizon": horizon,
            "photon_sphere": photon_sphere,
            "b": b,
            "b_crit": b_crit,
            "E_spec": E_spec,
            "Ebar": (E_spec * E_spec - 1.0) / 2.0,
            "points_returned": int(len(r)),
            "r_min": r_min,
            "r_max": r_max,
        },
    }


def nc_results(orbit_params: dict, potential_params: dict) -> dict:
    phi_max = 2.0 * pi * max(1.0, min(20.0, orbit_params["turns"]))
    horizons_orbit = nc_horizons(orbit_params["M"], orbit_params["theta"])
    orbit_outer = horizons_orbit[-1] if horizons_orbit else None
    if orbit_outer is not None and orbit_params["r0"] <= orbit_outer:
        raise ValueError(f"Raio inicial invalido. Use r0 > r+ ({orbit_outer:.3f}).")
    if potential_params["r_max"] <= potential_params["r_min"]:
        raise ValueError("Intervalo de r invalido. Ajuste r_min e r_max.")

    phi, r = orbit_r_phi_nc(
        M=orbit_params["M"],
        theta=orbit_params["theta"],
        L=orbit_params["L"],
        r0=orbit_params["r0"],
        E=orbit_params["E"],
        radial_sign=orbit_params["radial_sign"],
        phi_max=phi_max,
        n=orbit_params["n"],
        particle=orbit_params["particle"],
        r_outer_horizon=orbit_outer,
        r_stop=orbit_params["r_stop"],
    )
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    phi, r, x, y = trim_arrays(phi, r, x, y)

    captured = bool(orbit_outer is not None and len(r) > 0 and np.min(r) <= (orbit_outer * 1.0005))
    clipped_by_r_stop = bool(orbit_params["r_stop"] is not None and len(r) > 0 and np.max(r) >= orbit_params["r_stop"])

    r_grid = np.linspace(potential_params["r_min"], potential_params["r_max"], potential_params["n_veff"], dtype=np.float64)
    V_eff = legacy_veff_nc_plot(
        r_grid,
        theta=potential_params["theta"],
        L=potential_params["L"],
        particle=potential_params["particle"],
    )
    invalid_idx = np.where(~np.isfinite(V_eff))[0]
    if invalid_idx.size > 0:
        idx0 = int(invalid_idx[0])
        r_grid = r_grid[:idx0]
        V_eff = V_eff[:idx0]
        if len(r_grid) == 0:
            raise ValueError("Nao foi possivel gerar um grafico valido para o potencial com esses parametros.")

    critical_points = legacy_nc_critical_points(r_grid, V_eff)
    concentration_band = (
        legacy_nc_mass_band(potential_params["L"], critical_points)
        if potential_params["particle"] == "massive"
        else None
    )
    horizons_potential = nc_horizons(potential_params["M"], potential_params["theta"])
    potential_outer = horizons_potential[-1] if horizons_potential else None

    return {
        "orbit": {
            "phi": phi,
            "r": r,
            "x": x,
            "y": y,
            "captured": captured,
            "clipped_by_r_stop": clipped_by_r_stop,
            "outer_horizon": orbit_outer,
            "phi_max": phi_max,
            "points_returned": int(len(r)),
        },
        "potential": {
            "r": r_grid,
            "V_eff": V_eff,
            "outer_horizon": potential_outer,
            "critical_points": critical_points,
            "concentration_band": concentration_band,
            "energy_line": potential_params["E"] if potential_params["particle"] == "massive" else None,
            "energy_label": "E" if potential_params["particle"] == "massive" else None,
            "asymptote": None,
        },
        "meta": {
            "orbit_b": orbit_params["L"] / orbit_params["E"] if orbit_params["E"] != 0 else np.inf,
            "orbit_horizons": horizons_orbit,
            "potential_horizons": horizons_potential,
        },
    }


def make_orbit_figure(
    x: np.ndarray,
    y: np.ndarray,
    title: str,
    horizon: float | None = None,
    photon_sphere: float | None = None,
) -> go.Figure:
    x_plot, y_plot = downsample_xy(x, y)
    ranges = compute_range(x_plot, y_plot)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=x_plot, y=y_plot, mode="lines", name="trajetoria", line={"color": THEME["accent"], "width": 2})
    )
    if len(x_plot) > 0:
        fig.add_trace(
            go.Scatter(
                x=[x_plot[0]],
                y=[y_plot[0]],
                mode="markers",
                name="inicio",
                marker={"size": 9, "color": THEME["secondary"]},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[x_plot[-1]],
                y=[y_plot[-1]],
                mode="markers",
                name="fim",
                marker={"size": 10, "symbol": "x", "color": THEME["text"]},
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0.0],
            y=[0.0],
            mode="markers",
            name="BH",
            marker={"size": 11, "color": THEME["text"]},
        )
    )

    shapes = []
    if horizon is not None and np.isfinite(horizon):
        shapes.append(
            {
                "type": "circle",
                "xref": "x",
                "yref": "y",
                "x0": -horizon,
                "y0": -horizon,
                "x1": horizon,
                "y1": horizon,
                "line": {"width": 2, "dash": "dot", "color": THEME["accent"]},
                "fillcolor": THEME["fill"],
            }
        )
    if photon_sphere is not None and np.isfinite(photon_sphere):
        shapes.append(
            {
                "type": "circle",
                "xref": "x",
                "yref": "y",
                "x0": -photon_sphere,
                "y0": -photon_sphere,
                "x1": photon_sphere,
                "y1": photon_sphere,
                "line": {"width": 1, "dash": "dash", "color": THEME["grid"]},
            }
        )

    fig.update_layout(
        **base_layout(title),
        xaxis=axis_layout("x", {"range": ranges[0] if ranges else None}),
        yaxis=axis_layout("y", {"scaleanchor": "x", "range": ranges[1] if ranges else None}),
        shapes=shapes,
    )
    return fig


def make_potential_figure(
    r: np.ndarray,
    values: np.ndarray,
    energy_line: float | None,
    energy_label: str | None,
    title: str,
    y_title: str,
    horizon: float | None = None,
    photon_sphere: float | None = None,
    critical_points: list[tuple[float, float]] | list[dict] | None = None,
    mass_band: float | None = None,
    highlight_band: tuple[float, float] | None = None,
    asymptote: float | None = None,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=r, y=values, mode="lines", name=y_title, line={"color": THEME["secondary"], "width": 2})
    )
    if energy_line is not None and energy_label:
        fig.add_trace(
            go.Scatter(
                x=r,
                y=np.full_like(r, energy_line, dtype=float),
                mode="lines",
                name=energy_label,
                line={"color": THEME["accent"], "dash": "dash"},
            )
        )
    if critical_points:
        if isinstance(critical_points[0], dict):
            minima = [point for point in critical_points if point["kind"] == "minimo"]
            maxima = [point for point in critical_points if point["kind"] == "maximo"]
            if minima:
                fig.add_trace(
                    go.Scatter(
                        x=[point["r"] for point in minima],
                        y=[point["value"] for point in minima],
                        mode="markers",
                        name="minimos",
                        marker={"size": 9, "color": THEME["success"], "symbol": "circle"},
                    )
                )
            if maxima:
                fig.add_trace(
                    go.Scatter(
                        x=[point["r"] for point in maxima],
                        y=[point["value"] for point in maxima],
                        mode="markers",
                        name="maximos",
                        marker={"size": 10, "color": THEME["accent"], "symbol": "x"},
                    )
                )
        else:
            fig.add_trace(
                go.Scatter(
                    x=[point[0] for point in critical_points],
                    y=[point[1] for point in critical_points],
                    mode="markers",
                    name="extremos",
                    marker={"size": 9, "color": THEME["success"]},
                )
            )

    shapes = []
    if highlight_band is not None:
        shapes.append(
            {
                "type": "rect",
                "x0": highlight_band[0],
                "x1": highlight_band[1],
                "y0": 0,
                "y1": 1,
                "xref": "x",
                "yref": "paper",
                "line": {"width": 0},
                "fillcolor": "rgba(100, 149, 237, 0.28)",
            }
        )
    if mass_band is not None and mass_band > 0:
        shapes.append(
            {
                "type": "rect",
                "x0": 0,
                "x1": mass_band,
                "y0": 0,
                "y1": 1,
                "xref": "x",
                "yref": "paper",
                "line": {"width": 0},
                "fillcolor": "rgba(125, 196, 255, 0.16)",
            }
        )
    if asymptote is not None:
        shapes.append(
            {
                "type": "line",
                "x0": 0,
                "x1": 1,
                "y0": asymptote,
                "y1": asymptote,
                "xref": "paper",
                "yref": "y",
                "line": {"width": 1, "dash": "dash", "color": THEME["grid"]},
            }
        )
    if horizon is not None and np.isfinite(horizon):
        shapes.append(
            {
                "type": "line",
                "x0": horizon,
                "x1": horizon,
                "y0": 0,
                "y1": 1,
                "xref": "x",
                "yref": "paper",
                "line": {"width": 2, "dash": "dot", "color": THEME["accent"]},
            }
        )
    if photon_sphere is not None and np.isfinite(photon_sphere):
        shapes.append(
            {
                "type": "line",
                "x0": photon_sphere,
                "x1": photon_sphere,
                "y0": 0,
                "y1": 1,
                "xref": "x",
                "yref": "paper",
                "line": {"width": 1, "dash": "dash", "color": THEME["grid"]},
            }
        )

    y_series = [values]
    if energy_line is not None:
        y_series.append(np.array([energy_line], dtype=float))
    y_values = np.concatenate(y_series)
    ymin = float(np.nanpercentile(y_values, 2))
    ymax = float(np.nanpercentile(y_values, 98))
    if critical_points:
        if isinstance(critical_points[0], dict):
            point_values = np.array([point["value"] for point in critical_points], dtype=float)
        else:
            point_values = np.array([point[1] for point in critical_points], dtype=float)
        ymin = min(ymin, float(np.min(point_values)))
        ymax = max(ymax, float(np.max(point_values)))
    span = max(1e-6, ymax - ymin)

    fig.update_layout(
        **base_layout(title),
        xaxis=axis_layout("r"),
        yaxis=axis_layout(y_title, {"range": [ymin - 0.08 * span, ymax + 0.08 * span]}),
        shapes=shapes,
    )
    return fig


def info_banner(text: str) -> html.Div:
    return html.Div(text, className="note-card")


def error_banner(text: str) -> html.Div:
    return html.Div(text, className="error-banner")


def field_group(label: str, component, hint: str | None = None) -> html.Div:
    children = [html.Label(label), component]
    if hint:
        children.append(html.Div(hint, className="field-hint"))
    return html.Div(children, className="field-group")


def number_input(component_id: str, value: float, step: float = 0.1, min_value: float | None = None) -> dcc.Input:
    kwargs = {
        "id": component_id,
        "type": "text",
        "value": str(value),
        "inputMode": "decimal",
        "autoComplete": "off",
        "className": "input-base",
    }
    return dcc.Input(**kwargs)


def parse_float_value(value, label: str) -> float:
    if isinstance(value, (int, float, np.integer, np.floating)):
        parsed = float(value)
    else:
        text = str(value or "").strip()
        if not text:
            raise ValueError(f"Preencha o campo {label}.")
        text = text.replace(" ", "").replace(",", ".")
        try:
            parsed = float(text)
        except ValueError as exc:
            raise ValueError(f"Valor invalido em {label}. Use apenas numeros, com ponto ou virgula decimal.") from exc

    if not np.isfinite(parsed):
        raise ValueError(f"Valor invalido em {label}.")
    return parsed


def parse_int_value(value, label: str) -> int:
    parsed = parse_float_value(value, label)
    rounded = round(parsed)
    if not np.isclose(parsed, rounded):
        raise ValueError(f"{label} deve ser um numero inteiro.")
    return int(rounded)


def build_classical_tab() -> html.Div:
    return html.Div(
        className="panel-grid",
        children=[
            html.Div(
                className="controls-card",
                children=[
                    html.H2("Schwarzschild"),
                    html.Div(
                        className="field-grid",
                        children=[
                            field_group(
                                "Tipo de corpo",
                                dcc.Dropdown(
                                    id="cls-particle",
                                    options=[
                                        {"label": "Corpo massivo", "value": "massive"},
                                        {"label": "Foton", "value": "photon"},
                                    ],
                                    value=CLASSICAL_DEFAULTS["particle"],
                                    clearable=False,
                                    className="input-base",
                                ),
                            ),
                            field_group("Massa central (M)", number_input("cls-M", CLASSICAL_DEFAULTS["M"], min_value=0.001)),
                            html.Div(
                                [
                                    dcc.Checklist(
                                        id="cls-use-energy-bar",
                                        options=[{"label": "Usar Ebar para corpos massivos", "value": "on"}],
                                        value=CLASSICAL_DEFAULTS["use_energy_bar"],
                                        className="check-row",
                                    )
                                ]
                            ),
                            field_group("Energia", number_input("cls-energy-input", CLASSICAL_DEFAULTS["energy_input"], step=0.01)),
                            field_group("Momento angular (L)", number_input("cls-L", CLASSICAL_DEFAULTS["L"], min_value=0.001)),
                            field_group("Raio inicial (r0)", number_input("cls-r0", CLASSICAL_DEFAULTS["r0"], min_value=0.001)),
                            field_group(
                                "Direcao radial",
                                dcc.Dropdown(
                                    id="cls-radial-sign",
                                    options=[
                                        {"label": "in (cair)", "value": "in"},
                                        {"label": "out (sair)", "value": "out"},
                                    ],
                                    value=CLASSICAL_DEFAULTS["radial_sign"],
                                    clearable=False,
                                    className="input-base",
                                ),
                            ),
                            field_group("Voltas", number_input("cls-turns", CLASSICAL_DEFAULTS["turns"], step=1, min_value=1)),
                            field_group("Pontos da orbita", number_input("cls-n", CLASSICAL_DEFAULTS["n"], step=100, min_value=100)),
                            html.Div(
                                [
                                    dcc.Checklist(
                                        id="cls-auto-range",
                                        options=[{"label": "Auto r_min / r_max", "value": "on"}],
                                        value=CLASSICAL_DEFAULTS["auto_range"],
                                        className="check-row",
                                    )
                                ]
                            ),
                            field_group("r_min", number_input("cls-r-min", CLASSICAL_DEFAULTS["r_min"], step=0.1, min_value=0.001)),
                            field_group("r_max", number_input("cls-r-max", CLASSICAL_DEFAULTS["r_max"], step=1, min_value=0.001)),
                            field_group("Pontos do potencial", number_input("cls-n-veff", CLASSICAL_DEFAULTS["n_veff"], step=100, min_value=10)),
                            info_banner(
                                "O simulador agora esta em Dash, mas continua usando a mesma base fisica em Python para gerar orbitas e potencial efetivo."
                            ),
                            info_banner(
                                "No potencial classico, as mudancas que alteram o grafico sao principalmente: tipo de corpo, M, energia, L, r_min, r_max e pontos do potencial."
                            ),
                            info_banner(
                                "Ja r0, direcao radial, voltas e pontos da orbita afetam a trajetoria. Voce pode digitar com ponto ou virgula decimal e depois clicar em Gerar graficos."
                            ),
                            html.Div(
                                className="action-row",
                                children=[
                                    html.Button("Gerar graficos", id="cls-generate", n_clicks=0, className="action-button"),
                                    html.Div(
                                        "Ajuste os parametros e clique para atualizar a orbita e o potencial.",
                                        className="action-hint",
                                    ),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(
                className="content-stack",
                children=[
                    html.Div(id="classical-metrics", className="metrics-row"),
                    html.Div(
                        className="graph-grid",
                        children=[
                            html.Div(
                                className="content-card graph-shell",
                                children=[
                                    html.H2("Trajetoria relativistica"),
                                    dcc.Graph(id="classical-orbit-graph", config={"displaylogo": False, "responsive": True}),
                                    html.Div(id="classical-orbit-caption", className="caption"),
                                ],
                            ),
                            html.Div(
                                className="content-card graph-shell",
                                children=[
                                    html.H2("Energia potencial efetiva"),
                                    dcc.Graph(id="classical-potential-graph", config={"displaylogo": False, "responsive": True}),
                                    html.Div(id="classical-potential-caption", className="caption"),
                                ],
                            ),
                        ],
                    ),
                    html.Div(id="classical-alert"),
                ],
            ),
        ],
    )


def build_nc_tab() -> html.Div:
    return html.Div(
        className="panel-grid",
        children=[
            html.Div(
                className="controls-card",
                children=[
                    html.H2("Nao comutativo"),
                    html.Div(
                        className="field-grid",
                        children=[
                            field_group(
                                "Preset do potencial NC",
                                dcc.Dropdown(
                                    id="ncp-preset",
                                    options=[
                                        {"label": "Figura 5", "value": "fig5"},
                                        {"label": "Figura 6", "value": "fig6"},
                                        {"label": "Figura 7", "value": "fig7"},
                                        {"label": "Personalizado", "value": "custom"},
                                    ],
                                    value=NC_POTENTIAL_DEFAULTS["preset"],
                                    clearable=False,
                                    className="input-base",
                                ),
                            ),
                            html.H3("Orbita NC"),
                            field_group(
                                "Tipo da orbita",
                                dcc.Dropdown(
                                    id="nco-particle",
                                    options=[
                                        {"label": "Corpo massivo", "value": "massive"},
                                        {"label": "Foton", "value": "photon"},
                                    ],
                                    value=NC_ORBIT_DEFAULTS["particle"],
                                    clearable=False,
                                    className="input-base",
                                ),
                            ),
                            field_group("Massa (M)", number_input("nco-M", NC_ORBIT_DEFAULTS["M"], min_value=0.001)),
                            field_group("Theta", number_input("nco-theta", NC_ORBIT_DEFAULTS["theta"], step=0.01, min_value=0.000001)),
                            field_group("Energia (E)", number_input("nco-E", NC_ORBIT_DEFAULTS["E"], step=0.01, min_value=0.000001)),
                            field_group("Momento angular (L)", number_input("nco-L", NC_ORBIT_DEFAULTS["L"], min_value=0.000001)),
                            field_group("Raio inicial (r0)", number_input("nco-r0", NC_ORBIT_DEFAULTS["r0"], min_value=0.000001)),
                            field_group("Limite de fuga (r_stop)", number_input("nco-r-stop", NC_ORBIT_DEFAULTS["r_stop"], step=1, min_value=0.000001)),
                            field_group(
                                "Direcao radial",
                                dcc.Dropdown(
                                    id="nco-radial-sign",
                                    options=[
                                        {"label": "in (cair)", "value": "in"},
                                        {"label": "out (sair)", "value": "out"},
                                    ],
                                    value=NC_ORBIT_DEFAULTS["radial_sign"],
                                    clearable=False,
                                    className="input-base",
                                ),
                            ),
                            field_group("Voltas da orbita", number_input("nco-turns", NC_ORBIT_DEFAULTS["turns"], step=1, min_value=1)),
                            field_group("Pontos da orbita", number_input("nco-n", NC_ORBIT_DEFAULTS["n"], step=100, min_value=100)),
                            html.H3("Potencial NC"),
                            field_group(
                                "Tipo do potencial",
                                dcc.Dropdown(
                                    id="ncp-particle",
                                    options=[
                                        {"label": "Corpo massivo", "value": "massive"},
                                        {"label": "Foton", "value": "photon"},
                                    ],
                                    value=NC_POTENTIAL_DEFAULTS["particle"],
                                    clearable=False,
                                    className="input-base",
                                ),
                            ),
                            field_group("Massa (M)", number_input("ncp-M", NC_POTENTIAL_DEFAULTS["M"], min_value=0.001)),
                            field_group("Theta", number_input("ncp-theta", NC_POTENTIAL_DEFAULTS["theta"], step=0.01, min_value=0.000001)),
                            field_group("Energia (E)", number_input("ncp-E", NC_POTENTIAL_DEFAULTS["E"], step=0.01, min_value=0.0)),
                            field_group("Momento angular (L)", number_input("ncp-L", NC_POTENTIAL_DEFAULTS["L"], min_value=0.000001)),
                            field_group("r_min", number_input("ncp-r-min", NC_POTENTIAL_DEFAULTS["r_min"], step=0.001, min_value=0.000001)),
                            field_group("r_max", number_input("ncp-r-max", NC_POTENTIAL_DEFAULTS["r_max"], step=0.1, min_value=0.000001)),
                            field_group("Pontos do potencial", number_input("ncp-n-veff", NC_POTENTIAL_DEFAULTS["n_veff"], step=100, min_value=10)),
                            info_banner("Os presets do potencial reproduzem o comportamento qualitativo das Figuras 5, 6 e 7 usando apenas Python."),
                            info_banner(
                                "Na aba NC, os campos nco controlam a orbita. O potencial agora segue a formula do simulador antigo, entao a curva depende principalmente de particula, theta, L e intervalo de r."
                            ),
                            info_banner(
                                "Os campos aceitam ponto ou virgula decimal. Se algum numero ficar invalido, o simulador mostra a mensagem de erro logo abaixo dos graficos."
                            ),
                            html.Div(
                                className="action-row",
                                children=[
                                    html.Button("Gerar graficos", id="nc-generate", n_clicks=0, className="action-button"),
                                    html.Div(
                                        "Depois de ajustar os campos da orbita e do potencial, clique para recalcular tudo.",
                                        className="action-hint",
                                    ),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(
                className="content-stack",
                children=[
                    html.Div(id="nc-metrics", className="metrics-row"),
                    html.Div(
                        className="graph-grid",
                        children=[
                            html.Div(
                                className="content-card graph-shell",
                                children=[
                                    html.H2("Trajetoria nao comutativa"),
                                    dcc.Graph(id="nc-orbit-graph", config={"displaylogo": False, "responsive": True}),
                                    html.Div(id="nc-orbit-caption", className="caption"),
                                ],
                            ),
                            html.Div(
                                className="content-card graph-shell",
                                children=[
                                    html.H2("Potencial efetivo NC"),
                                    dcc.Graph(id="nc-potential-graph", config={"displaylogo": False, "responsive": True}),
                                    html.Div(id="nc-potential-caption", className="caption"),
                                ],
                            ),
                        ],
                    ),
                    html.Div(id="nc-alert"),
                ],
            ),
        ],
    )


app.layout = html.Div(
    className="page-shell",
    children=[
        html.Section(
            className="hero-card",
            children=[
                html.H1("Orbitas relativisticas, agora em Dash"),
                html.P(
                    "Esta copia troca a interface anterior por uma aplicacao Dash em Python, "
                    "mantendo a logica numerica do backend para Schwarzschild e para o caso nao comutativo."
                ),
            ],
        ),
        html.Div(
            className="tab-shell",
            children=[
                dcc.Tabs(
                    value="tab-classical",
                    children=[
                        dcc.Tab(
                            label="Schwarzschild",
                            value="tab-classical",
                            children=[build_classical_tab()],
                            className="custom-tab",
                            selected_className="custom-tab custom-tab--selected",
                        ),
                        dcc.Tab(
                            label="NC Schwarzschild",
                            value="tab-nc",
                            children=[build_nc_tab()],
                            className="custom-tab",
                            selected_className="custom-tab custom-tab--selected",
                        ),
                    ],
                )
            ],
        ),
    ],
)


@callback(
    Output("ncp-particle", "value"),
    Output("ncp-M", "value"),
    Output("ncp-theta", "value"),
    Output("ncp-E", "value"),
    Output("ncp-L", "value"),
    Output("ncp-r-min", "value"),
    Output("ncp-r-max", "value"),
    Output("ncp-n-veff", "value"),
    Input("ncp-preset", "value"),
    prevent_initial_call=True,
)
def apply_nc_preset(preset: str):
    if preset == "custom":
        raise PreventUpdate
    values = NC_PRESETS[preset]
    return (
        values["particle"],
        values["M"],
        values["theta"],
        values["E"],
        values["L"],
        values["r_min"],
        values["r_max"],
        values["n_veff"],
    )


@callback(
    Output("classical-metrics", "children"),
    Output("classical-orbit-graph", "figure"),
    Output("classical-orbit-caption", "children"),
    Output("classical-potential-graph", "figure"),
    Output("classical-potential-caption", "children"),
    Output("classical-alert", "children"),
    Input("cls-generate", "n_clicks"),
    State("cls-particle", "value"),
    State("cls-M", "value"),
    State("cls-energy-input", "value"),
    State("cls-use-energy-bar", "value"),
    State("cls-L", "value"),
    State("cls-r0", "value"),
    State("cls-radial-sign", "value"),
    State("cls-turns", "value"),
    State("cls-n", "value"),
    State("cls-auto-range", "value"),
    State("cls-r-min", "value"),
    State("cls-r-max", "value"),
    State("cls-n-veff", "value"),
)
def update_classical_tab(
    _n_clicks,
    particle,
    M,
    energy_input,
    use_energy_bar,
    L,
    r0,
    radial_sign,
    turns,
    n,
    auto_range,
    r_min,
    r_max,
    n_veff,
):
    try:
        params = {
            "particle": particle,
            "M": parse_float_value(M, "Massa central (M)"),
            "energy_input": parse_float_value(energy_input, "Energia"),
            "use_energy_bar": "on" in (use_energy_bar or []) and particle == "massive",
            "L": parse_float_value(L, "Momento angular (L)"),
            "r0": parse_float_value(r0, "Raio inicial (r0)"),
            "radial_sign": radial_sign,
            "turns": parse_int_value(turns, "Voltas"),
            "n": parse_int_value(n, "Pontos da orbita"),
            "auto_range": "on" in (auto_range or []),
            "r_min": parse_float_value(r_min, "r_min"),
            "r_max": parse_float_value(r_max, "r_max"),
            "n_veff": parse_int_value(n_veff, "Pontos do potencial"),
        }
        results = classical_results(params)
    except (TypeError, ValueError) as exc:
        metrics = [metric_card("Status", "Ajuste os parametros")]
        empty_orbit = empty_figure("Trajetoria relativistica", "Nao foi possivel gerar a orbita.")
        empty_potential = empty_figure("Energia potencial efetiva", "Nao foi possivel gerar o potencial.")
        return metrics, empty_orbit, "", empty_potential, "", error_banner(str(exc))

    meta = results["meta"]
    orbit_fig = make_orbit_figure(
        results["orbit"]["x"],
        results["orbit"]["y"],
        "Trajetoria relativistica",
        horizon=meta["horizon"],
        photon_sphere=meta["photon_sphere"],
    )
    potential_fig = make_potential_figure(
        results["potential"]["r"],
        results["potential"]["u_eff"],
        results["potential"]["energy_line"],
        results["potential"]["energy_label"],
        "Energia potencial efetiva",
        "U_eff",
        horizon=meta["horizon"],
        photon_sphere=meta["photon_sphere"],
        critical_points=results["potential"]["critical_points"],
    )

    metrics = [
        metric_card("2M", f"{meta['horizon']:.3f}"),
        metric_card("Esfera de fotons", f"{meta['photon_sphere']:.3f}"),
        metric_card("b = L/E", "inf" if not np.isfinite(meta["b"]) else f"{meta['b']:.3f}"),
        metric_card("E", f"{meta['E_spec']:.3f}"),
        metric_card("Ebar", f"{meta['Ebar']:.3f}"),
    ]
    orbit_caption = f"points_returned = {meta['points_returned']} | captured = {results['orbit']['captured']}"
    potential_caption = f"phi_max = {meta['phi_max']:.3f} rad | intervalo de r = [{meta['r_min']:.3f}, {meta['r_max']:.3f}]"
    if results["potential"]["critical_points"]:
        alert_text = "Pontos criticos: " + " | ".join(
            f"r={point[0]:.3f}, U={point[1]:.3f}" for point in results["potential"]["critical_points"]
        )
    else:
        alert_text = "Nenhum ponto critico analitico detectado para os parametros atuais."

    return metrics, orbit_fig, orbit_caption, potential_fig, potential_caption, info_banner(alert_text)


@callback(
    Output("nc-metrics", "children"),
    Output("nc-orbit-graph", "figure"),
    Output("nc-orbit-caption", "children"),
    Output("nc-potential-graph", "figure"),
    Output("nc-potential-caption", "children"),
    Output("nc-alert", "children"),
    Input("nc-generate", "n_clicks"),
    State("nco-particle", "value"),
    State("nco-M", "value"),
    State("nco-theta", "value"),
    State("nco-E", "value"),
    State("nco-L", "value"),
    State("nco-r0", "value"),
    State("nco-r-stop", "value"),
    State("nco-radial-sign", "value"),
    State("nco-turns", "value"),
    State("nco-n", "value"),
    State("ncp-particle", "value"),
    State("ncp-M", "value"),
    State("ncp-theta", "value"),
    State("ncp-E", "value"),
    State("ncp-L", "value"),
    State("ncp-r-min", "value"),
    State("ncp-r-max", "value"),
    State("ncp-n-veff", "value"),
)
def update_nc_tab(
    _n_clicks,
    orbit_particle,
    orbit_M,
    orbit_theta,
    orbit_E,
    orbit_L,
    orbit_r0,
    orbit_r_stop,
    orbit_radial_sign,
    orbit_turns,
    orbit_n,
    potential_particle,
    potential_M,
    potential_theta,
    potential_E,
    potential_L,
    potential_r_min,
    potential_r_max,
    potential_n_veff,
):
    try:
        orbit_params = {
            "particle": orbit_particle,
            "M": parse_float_value(orbit_M, "Massa da orbita (M)"),
            "theta": parse_float_value(orbit_theta, "Theta da orbita"),
            "E": parse_float_value(orbit_E, "Energia da orbita (E)"),
            "L": parse_float_value(orbit_L, "Momento angular da orbita (L)"),
            "r0": parse_float_value(orbit_r0, "Raio inicial da orbita (r0)"),
            "r_stop": parse_float_value(orbit_r_stop, "Limite de fuga (r_stop)"),
            "radial_sign": orbit_radial_sign,
            "turns": parse_int_value(orbit_turns, "Voltas da orbita"),
            "n": parse_int_value(orbit_n, "Pontos da orbita"),
        }
        potential_params = {
            "particle": potential_particle,
            "M": parse_float_value(potential_M, "Massa do potencial (M)"),
            "theta": parse_float_value(potential_theta, "Theta do potencial"),
            "E": parse_float_value(potential_E, "Energia do potencial (E)"),
            "L": parse_float_value(potential_L, "Momento angular do potencial (L)"),
            "r_min": parse_float_value(potential_r_min, "r_min do potencial"),
            "r_max": parse_float_value(potential_r_max, "r_max do potencial"),
            "n_veff": parse_int_value(potential_n_veff, "Pontos do potencial"),
        }
        results = nc_results(orbit_params, potential_params)
    except (TypeError, ValueError) as exc:
        metrics = [metric_card("Status", "Ajuste os parametros")]
        empty_orbit = empty_figure("Trajetoria nao comutativa", "Nao foi possivel gerar a orbita.")
        empty_potential = empty_figure("Potencial efetivo NC", "Nao foi possivel gerar o potencial.")
        return metrics, empty_orbit, "", empty_potential, "", error_banner(str(exc))

    orbit_fig = make_orbit_figure(
        results["orbit"]["x"],
        results["orbit"]["y"],
        "Trajetoria nao comutativa",
        horizon=results["orbit"]["outer_horizon"],
    )
    potential_fig = make_potential_figure(
        results["potential"]["r"],
        results["potential"]["V_eff"],
        results["potential"]["energy_line"],
        results["potential"]["energy_label"],
        "Potencial efetivo NC",
        "V_eff",
        horizon=results["potential"]["outer_horizon"],
        critical_points=results["potential"]["critical_points"],
        highlight_band=results["potential"]["concentration_band"],
        asymptote=results["potential"]["asymptote"],
    )

    orbit_info = results["orbit"]
    meta = results["meta"]
    metrics = [
        metric_card("b = L/E", "inf" if not np.isfinite(meta["orbit_b"]) else f"{meta['orbit_b']:.3f}"),
        metric_card("phi_max", f"{orbit_info['phi_max']:.3f}"),
        metric_card("r+", "sem horizonte" if orbit_info["outer_horizon"] is None else f"{orbit_info['outer_horizon']:.3f}"),
        metric_card("captured", str(bool(orbit_info["captured"]))),
        metric_card("r_stop clip", str(bool(orbit_info["clipped_by_r_stop"]))),
    ]
    orbit_caption = f"points_returned = {orbit_info['points_returned']} | horizons = {meta['orbit_horizons'] or 'nenhum'}"
    potential_caption = f"intervalo de r = [{potential_params['r_min']:.3f}, {potential_params['r_max']:.3f}] | horizons = {meta['potential_horizons'] or 'nenhum'}"
    if results["potential"]["critical_points"]:
        alert = info_banner(
            "Pontos criticos encontrados: "
            + " | ".join(
                f"r={point['r']:.3f}, V={point['value']:.3f}, {point['kind']}"
                for point in results["potential"]["critical_points"]
            )
        )
    else:
        alert = info_banner("Nenhum ponto critico detectado no intervalo exibido.")
    return metrics, orbit_fig, orbit_caption, potential_fig, potential_caption, alert
