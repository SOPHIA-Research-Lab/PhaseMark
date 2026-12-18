"""Analisis y graficado de archivos de resultados; lo usa el panel de visualizacion de Main.py."""
import os

import numpy as np
from matplotlib.figure import Figure

from complexity_fit import (
    ShapeFilter,
    parse_performance_file,
    filter_measurements,
    aggregate_measurements,
    classify,
    model_value,
    PerfFileFormatError,
    PerfMeasurementsMissingError,
)

METRICS = [("instr_reps", "Instructions"), ("time_reps", "Time")]
LABEL_SEPARATOR = "   "  # entre el nombre del archivo y su funcion en la leyenda
LEGEND_FONTSIZE = 9


# ============================================================
#  Analisis
# ============================================================

def analyze_file(txt_file, shape_filter: ShapeFilter):
    """Parsea un archivo de resultados y clasifica tiempo e instrucciones con
    complexity_fit. Devuelve tambien los puntos agregados (mediana + MAD) que
    ya filtro classify(), para poder graficarlos de forma consistente con el
    veredicto.

    Si el archivo no tiene el formato esperado, o lo tiene pero no contiene
    mediciones (p.ej. perf no estaba instalado en la maquina que lo genero),
    devuelve un resultado con 'parse_error' en vez de lanzar o de seguir con
    una lista vacia en silencio."""
    try:
        measurements = parse_performance_file(txt_file)
    except (PerfFileFormatError, PerfMeasurementsMissingError) as e:
        return {"filename": os.path.basename(txt_file), "parse_error": str(e)}

    filtered, n_discarded = filter_measurements(measurements, shape_filter)

    result = {
        "filename": os.path.basename(txt_file),
        "shape_filter": shape_filter,
        "n_discarded": n_discarded,
        "metrics": {},
    }
    for field_name, label in METRICS:
        verdict = classify(measurements, field_name=field_name, shape_filter=shape_filter)
        points = aggregate_measurements(filtered, field_name)
        result["metrics"][field_name] = {
            "label": label,
            "verdict": verdict,
            "points": points,
        }
    return result


def format_verdict_report(filename, metric_label, verdict) -> str:
    """Texto del reporte de un veredicto, tal como se muestra en el log de la GUI."""
    lines = []
    lines.append(f"--- {filename} | {metric_label} ---")
    if verdict.model_name is not None:
        lines.append(
            f"  Verdict: {verdict.model_name}  "
            f"(bootstrap confidence={verdict.confidence:.0%}, "
            f"R²_relative={verdict.r2:.6f}, R²_classical={verdict.r2_classical:.6f})"
        )
        lines.append(f"  Equation: {verdict.equation}")
    else:
        lines.append("  Verdict: ABSTAIN")
        lines.append(f"  Reason: {verdict.abstain_reason}")
        if verdict.bic_best_model is not None:
            lines.append(
                f"  Best BIC fit (not validated): {verdict.bic_best_model}  "
                f"R²_relative={verdict.r2:.6f}"
            )
            lines.append(f"  Equation: {verdict.equation}")

    lines.append(
        f"  Raw local slopes:            "
        f"{['%.2f' % s for s in verdict.local_slopes]}"
    )
    lines.append(
        f"  Corrected local slopes:      "
        f"{['%.2f' % s for s in verdict.local_slopes_corrected]}"
    )
    lines.append(f"  Asymptotic regime reached: {verdict.asymptotic_reached}")
    lines.append(
        f"  Points used: {verdict.n_points_used}  "
        f"(discarded by shape filter: {verdict.n_points_discarded})"
    )
    if verdict.signal_overhead_ratios:
        lines.append(
            f"  Useful points (signal >= overhead): "
            f"{verdict.n_useful_points}/{verdict.n_points_used}  "
            f"ratios (y-b)/b: {['%.2f' % r for r in verdict.signal_overhead_ratios]}"
        )

    if verdict.ranking:
        lines.append(
            "  Ranking (BIC, relative R² [used to choose], classical R², "
            "bootstrap frequency):"
        )
        for r in verdict.ranking:
            marker = " << WINNER" if r["name"] == verdict.model_name else ""
            r2c = r.get("r2_classical")
            r2c_str = f"{r2c:.6f}" if r2c is not None else "n/a"
            lines.append(
                f"    {r['name']:16s}  BIC={r['bic']:12.2f}  "
                f"R²_rel={r['r2']:.6f}  R²_class={r2c_str}  "
                f"freq={r.get('confidence', 0.0):.0%}{marker}"
            )

    if verdict.warnings:
        for w in verdict.warnings:
            lines.append(f"  ⚠ {w}")

    return "\n".join(lines)


def _sig3(value) -> str:
    """Numero con 3 cifras significativas, en notacion mathtext."""
    rounded = f"{value:.2e}"
    mantissa, exponent = rounded.split("e")
    exponent = int(exponent)
    if -3 <= exponent < 4:
        return f"{float(rounded):.{max(2 - exponent, 0)}f}"
    return rf"{mantissa} \times 10^{{{exponent}}}"


def fit_label(filename, model_name, a, b, r2, p=None) -> str:
    """Entrada de la leyenda: archivo, orden de complejidad, funcion ajustada y
    R2, p.ej. 'SHPC.txt   O(N) = 325 N + 1.73x10^4  (R2=0.9997)'."""
    # (orden dentro de O(...), termino que multiplica a 'a')
    forms = {
        "O(1)": ("1", ""),
        "O(sqrt N)": (r"\sqrt{N}", r"\sqrt{N}"),
        "O(N)": ("N", "N"),
        "O(N log N)": (r"N\,\log N", r"N\,\log_2 N"),
        "O(N^1.5)": ("N^{1.5}", "N^{1.5}"),
        "O(N^2)": ("N^{2}", "N^{2}"),
        "O(N^3)": ("N^{3}", "N^{3}"),
    }
    if model_name == "O(N^p) free":
        power = f"N^{{{p:.3g}}}"
        order, term = power, power
    else:
        order, term = forms[model_name]

    equation = _sig3(a)
    if term:
        equation += rf"\,{term}"
        if b != 0:
            equation += f" {'-' if b < 0 else '+'} {_sig3(abs(b))}"

    safe_name = filename.replace("$", r"\$")
    return f"{safe_name}{LABEL_SEPARATOR}$O({order}) = {equation}$  (R²={r2:.4f})"


def fit_legends(fig):
    """Evita que las leyendas se salgan de su eje: si una entrada no cabe en una
    linea, la funcion pasa debajo del nombre del archivo y, si aun asi no cabe,
    se reduce la letra. Se llama cada vez que cambia el tamaño de la figura."""
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is None:
            continue
        texts = legend.get_texts()
        limit = ax.get_window_extent(renderer).width * 0.97

        def too_wide():
            return legend.get_window_extent(renderer).width > limit

        for text in texts:
            text.set_text(text.get_text().replace("\n", LABEL_SEPARATOR))
            text.set_fontsize(LEGEND_FONTSIZE)
        if too_wide():
            for text in texts:
                text.set_text(text.get_text().replace(LABEL_SEPARATOR, "\n"))
        size = LEGEND_FONTSIZE
        while too_wide() and size > 6:
            size -= 0.5
            for text in texts:
                text.set_fontsize(size)


def create_plots(analysis_results):
    """Genera figura con 2 subplots: instrucciones y tiempo. Cada archivo tiene
    una sola entrada en la leyenda (puntos + curva) con su funcion ajustada.
    Linea discontinua: ajuste validado; punteada: el veredicto se abstuvo y se
    muestra el ajuste de menor BIC (el motivo queda en el log)."""
    fig = Figure(figsize=(6, 5))
    axes = fig.subplots(2, 1)
    axes_by_metric = {"instr_reps": axes[0], "time_reps": axes[1]}
    file_colors = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b']
    legends = {field_name: ([], []) for field_name, _ in METRICS}

    for idx, result in enumerate(analysis_results):
        color = file_colors[idx % len(file_colors)]
        fname = result["filename"]

        for field_name, label in METRICS:
            ax = axes_by_metric[field_name]
            m = result["metrics"][field_name]
            verdict = m["verdict"]
            points = m["points"]
            if not points:
                continue

            x = np.array([p.n_pixels for p in points], dtype=float)
            y = np.array([p.value for p in points], dtype=float)
            yerr = np.array([p.mad for p in points], dtype=float)

            data = ax.errorbar(x, y, yerr=yerr, fmt='o', color=color, markersize=5,
                               alpha=0.8, capsize=3, zorder=5)

            if verdict.model_name is not None:
                model, linestyle = verdict.model_name, '--'
                a, b, p = verdict.model_a, verdict.model_b, verdict.model_p
            else:
                model, linestyle = verdict.bic_best_model, ':'
                a, b, p = verdict.fit_a, verdict.fit_b, verdict.fit_p

            handle, text = data, fname
            if model is not None and a is not None:
                xx = np.linspace(x.min(), x.max(), 500)
                yy = model_value(model, xx, a, b, p)
                line, = ax.plot(xx, yy, linestyle=linestyle, color=color,
                                linewidth=2, alpha=0.8)
                handle, text = (line, data), fit_label(fname, model, a, b, verdict.r2, p)

            legends[field_name][0].append(handle)
            legends[field_name][1].append(text)

    axes[0].set_xlabel('Total pixels (N)', fontsize=11)
    axes[0].set_ylabel('Instructions', fontsize=11)
    axes[0].set_title('Computational complexity (instructions)', fontsize=12)
    axes[0].tick_params(labelsize=10)
    axes[0].grid(True, linestyle='--', alpha=0.4)

    axes[1].set_xlabel('Total pixels (N)', fontsize=11)
    axes[1].set_ylabel('Time (s)', fontsize=11)
    axes[1].set_title('Time complexity', fontsize=12)
    axes[1].tick_params(labelsize=10)
    axes[1].grid(True, linestyle='--', alpha=0.4)

    for field_name, (handles, labels) in legends.items():
        if handles:
            legend = axes_by_metric[field_name].legend(
                handles, labels, fontsize=LEGEND_FONTSIZE, loc='upper left')
            legend.set_in_layout(False)  # su ancho no debe encoger los ejes

    fig.tight_layout()
    return fig
