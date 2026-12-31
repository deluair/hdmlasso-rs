"""Refresh measured README sections from the recorded, verified run."""

import json
from pathlib import Path

result = json.loads(Path("benchmarks/results.json").read_text())
readme = Path("README.md")
text = readme.read_text()


def replace(section, lines):
    global text
    opening = f"<!-- {section} -->"
    closing = f"<!-- /{section} -->"
    start = text.index(opening) + len(opening)
    end = text.index(closing, start)
    text = text[:start] + "\n" + "\n".join(lines) + "\n" + text[end:]


s = result["sipp"]
replace(
    "sipp",
    [
        "| 1991 SIPP, unweighted | Result |",
        "|---|---:|",
        f"| Eligible / complete records | {s['eligible']:,} / {s['n']:,} |",
        f"| Mean net financial assets | ${s['mean_assets']:,.2f} |",
        f"| Eligible minus ineligible, raw | ${s['raw_difference']:,.2f} |",
        f"| Post-double-selection coefficient | ${s['estimate']:,.2f} |",
        *[
            f"| {name.upper()} standard error | ${s['se'][name]:,.2f} |"
            for name in ("hc0", "hc1", "hc2", "hc3")
        ],
        "",
        "Selected controls were " + ", ".join(f"`{v}`" for v in s["selected"]) + ". "
        f"The final rank was {s['rank']} and maximum leverage was {s['max_leverage']:.5f}.",
        "",
        (
            f"The coefficient differs from an exact rational refit by {result['validation_max_abs_error']['exact_pds']:.3g} dollars "
            f"and from statsmodels' floating-point pseudoinverse by {s['statsmodels_pinv_difference']:.3g} dollars."
        ),
    ],
)

labels = {
    "rust": "Rust serial",
    "rust_blocks": "Rust blocks (up to 8 workers)",
    "clang": "Clang C serial",
    "sklearn": "Python scikit-learn",
    "R": "Base R",
}
lines = [
    (
        f"{result['cpu']}, {result['physical_cpus'] or result['logical_cpus']} cores. "
        f"{result['n']:,} rows × {result['p']} columns, {result['nnz']:,} nonzeros. "
        f"The fit retained {result['nonzero_coefficients']} coefficients. "
        f"Maximum absolute KKT violation was {result['max_kkt_error']:.3g}."
    ),
    "",
    "| Engine | Median ms | Sweeps | Time / serial Rust | Time / block Rust | Max absolute Δβ |",
    "|---|---:|---:|---:|---:|---:|",
]
for name, row in result["runs"].items():
    lines.append(
        f"| {labels[name]} | {row['median_ms']:.3f} | {row['iterations']} | "
        f"{row['relative_to_serial']:.2f}× | {row['relative_to_blocks']:.2f}× | {row['max_abs_error']:.3g} |"
    )
replace("timings", lines)
readme.write_text(text)
