"""Digitize pulse_shape.png and fit an exponentially modified Gaussian (EMG).

The source image has no readable time-axis labels, so the output keeps pixel
coordinates and also reports time in horizontal-grid units.  The grid spacing
and origin are explicit constants below and can be replaced when the scope
time scale is known.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "pulse_shape.png"
DIGITIZED_CSV = ROOT / "pulse_shape_digitized.csv"
FIT_CSV = ROOT / "pulse_shape_emg_fit.csv"
FIT_JSON = ROOT / "pulse_shape_emg_fit.json"
OVERLAY_PNG = ROOT / "pulse_shape_emg_fit.png"

# The visible vertical grid lines are approximately 26.5 pixels apart.  The
# absolute time represented by one grid interval is not present in the PNG.
GRID_SPACING_PX = 26.5
TIME_ORIGIN_PX = 96.0
BASELINE_Y_PX = 329.0
X_MIN_PX = 100
X_MAX_PX = 235


def rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB [0, 1] to HSV [0, 1]."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = rgb.max(axis=-1)
    mn = rgb.min(axis=-1)
    d = mx - mn
    h = np.zeros_like(mx)
    nonzero = d > 1e-12
    red = (mx == r) & nonzero
    green = (mx == g) & nonzero
    blue = (mx == b) & nonzero
    h[red] = ((g[red] - b[red]) / d[red]) % 6.0
    h[green] = (b[green] - r[green]) / d[green] + 2.0
    h[blue] = (r[blue] - g[blue]) / d[blue] + 4.0
    h /= 6.0
    s = np.divide(d, mx, out=np.zeros_like(d), where=mx > 1e-12)
    return h, s, mx


def median_y(mask: np.ndarray, x: int) -> float:
    ys = np.flatnonzero(mask[:, x])
    return float(np.median(ys)) if ys.size else float("nan")


def digitize() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    image = np.asarray(Image.open(INPUT).convert("RGB"), dtype=np.float64) / 255.0
    h, s, v = rgb_to_hsv(image)
    r, g, b = image[..., 0], image[..., 1], image[..., 2]

    # Saturation/hue masks separate the plotted traces from gray grid lines.
    # The lower plot border and colored baseline are excluded from extraction.
    valid_y = np.indices(h.shape)[0] < 320
    red_mask = valid_y & (s > 0.35) & ((h < 0.06) | (h > 0.94)) & (r > 0.35)
    blue_mask = valid_y & (s > 0.20) & (h > 0.50) & (h < 0.75) & (b > 0.25)

    xs = np.arange(X_MIN_PX, X_MAX_PX + 1, dtype=float)
    red_y = np.array([median_y(red_mask, int(x)) for x in xs])
    blue_y = np.array([median_y(blue_mask, int(x)) for x in xs])

    def amplitude(y: np.ndarray) -> np.ndarray:
        a = np.maximum(BASELINE_Y_PX - y, 0.0)
        a[~np.isfinite(y)] = np.nan
        finite = np.isfinite(a)
        if finite.any() and np.nanmax(a) > 0:
            a /= np.nanmax(a)
        return a

    result = {
        "x_px": xs,
        "time_grid": (xs - TIME_ORIGIN_PX) / GRID_SPACING_PX,
        "red_y_px": red_y,
        "blue_y_px": blue_y,
        "red_amplitude": amplitude(red_y),
        "blue_amplitude": amplitude(blue_y),
    }

    with DIGITIZED_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(result.keys())
        for i in range(xs.size):
            writer.writerow(
                [
                    f"{result[k][i]:.8g}" if np.isfinite(result[k][i]) else ""
                    for k in result
                ]
            )
    return result["time_grid"], result


def erfc_approx(x: np.ndarray) -> np.ndarray:
    """Numerically stable vectorized approximation of complementary erf."""
    # Abramowitz & Stegun 7.1.26, maximum error about 1.5e-7.
    z = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * z)
    # erf(z) ~= 1 - P(t) exp(-z^2), so erfc(z) ~= P(t) exp(-z^2).
    poly = t * (
        0.254829592
        + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))
    )
    positive = poly * np.exp(-z * z)
    return np.where(x >= 0.0, positive, 2.0 - positive)


def emg_pdf(t: np.ndarray, mu: float, sigma: float, tau: float) -> np.ndarray:
    """Unit-area exponentially modified Gaussian probability density."""
    sigma = max(float(sigma), 1e-6)
    tau = max(float(tau), 1e-6)
    q = (mu + sigma * sigma / tau - t) / (math.sqrt(2.0) * sigma)
    exponent = (mu - t) / tau + 0.5 * (sigma / tau) ** 2
    exponent = np.clip(exponent, -700.0, 700.0)
    return 0.5 / tau * np.exp(exponent) * erfc_approx(q)


def fit_emg(t: np.ndarray, y: np.ndarray) -> dict[str, float | list[float]]:
    valid = np.isfinite(t) & np.isfinite(y) & (y > 0.02)
    t_fit = t[valid]
    y_fit = y[valid]

    best: tuple[float, float, float, float, float] | None = None

    def scan(mu_values: np.ndarray, sigma_values: np.ndarray, tau_values: np.ndarray) -> None:
        nonlocal best
        for mu in mu_values:
            for sigma in sigma_values:
                # Compute all tau values in one vectorized block.
                for tau in tau_values:
                    basis = emg_pdf(t_fit, float(mu), float(sigma), float(tau))
                    denom = float(np.dot(basis, basis))
                    if denom <= 0.0 or not np.isfinite(denom):
                        continue
                    scale = max(0.0, float(np.dot(y_fit, basis) / denom))
                    residual = y_fit - scale * basis
                    mse = float(np.mean(residual * residual))
                    if best is None or mse < best[0]:
                        best = (mse, float(mu), float(sigma), float(tau), scale)

    scan(
        np.linspace(0.0, 2.0, 41),
        np.linspace(0.04, 0.8, 32),
        np.geomspace(0.08, 5.0, 40),
    )
    assert best is not None

    # Refine around the coarse optimum.
    _, mu0, sigma0, tau0, _ = best
    scan(
        np.linspace(mu0 - 0.18, mu0 + 0.18, 37),
        np.linspace(max(0.015, sigma0 * 0.55), sigma0 * 1.55, 32),
        np.geomspace(max(0.025, tau0 * 0.55), tau0 * 1.55, 40),
    )
    mse, mu, sigma, tau, scale = best

    model = scale * emg_pdf(t, mu, sigma, tau)
    residual = y_fit - model[valid]
    rmse = float(np.sqrt(np.mean(residual * residual)))
    ss_tot = float(np.sum((y_fit - np.mean(y_fit)) ** 2))
    r2 = float(1.0 - np.sum(residual * residual) / ss_tot) if ss_tot > 0 else float("nan")
    peak_t = float(t[np.argmax(model)])
    return {
        "mu_grid": mu,
        "sigma_grid": sigma,
        "tau_grid": tau,
        "scale": scale,
        "rmse": rmse,
        "r2": r2,
        "peak_time_grid": peak_t,
        "n_points": int(t_fit.size),
    }


def write_fit_csv(t: np.ndarray, data: dict[str, np.ndarray], fits: dict[str, dict]) -> None:
    red_model = fits["red"]["scale"] * emg_pdf(
        t, fits["red"]["mu_grid"], fits["red"]["sigma_grid"], fits["red"]["tau_grid"]
    )
    blue_model = fits["blue"]["scale"] * emg_pdf(
        t, fits["blue"]["mu_grid"], fits["blue"]["sigma_grid"], fits["blue"]["tau_grid"]
    )
    with FIT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_grid", "red_observed", "red_emg", "blue_observed", "blue_emg"])
        for i, ti in enumerate(t):
            writer.writerow(
                [
                    f"{ti:.8g}",
                    f"{data['red_amplitude'][i]:.8g}" if np.isfinite(data["red_amplitude"][i]) else "",
                    f"{red_model[i]:.8g}",
                    f"{data['blue_amplitude'][i]:.8g}" if np.isfinite(data["blue_amplitude"][i]) else "",
                    f"{blue_model[i]:.8g}",
                ]
            )


def write_overlay(t: np.ndarray, data: dict[str, np.ndarray], fits: dict[str, dict]) -> None:
    width, height = 1100, 650
    left, top, right, bottom = 80, 30, 30, 70
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)

    xmin, xmax = float(t.min()), float(t.max())

    def xy(tx: float, amp: float) -> tuple[int, int]:
        px = left + (tx - xmin) / (xmax - xmin) * (width - left - right)
        py = top + (1.0 - np.clip(amp, 0.0, 1.1) / 1.1) * (height - top - bottom)
        return int(round(px)), int(round(py))

    draw.rectangle((left, top, width - right, height - bottom), outline="black", width=2)
    for frac in np.linspace(0.0, 1.0, 11):
        x = int(left + frac * (width - left - right))
        draw.line((x, top, x, height - bottom), fill=(225, 225, 225), width=1)
    for frac in np.linspace(0.0, 1.0, 6):
        y = int(top + frac * (height - top - bottom))
        draw.line((left, y, width - right, y), fill=(225, 225, 225), width=1)

    for name, color in (("red", (220, 30, 30)), ("blue", (30, 80, 220))):
        obs = data[f"{name}_amplitude"]
        pts = [xy(float(tx), float(amp)) for tx, amp in zip(t, obs) if np.isfinite(amp)]
        if len(pts) > 1:
            draw.line(pts, fill=color, width=3)
        fit = fits[name]
        model = fit["scale"] * emg_pdf(t, fit["mu_grid"], fit["sigma_grid"], fit["tau_grid"])
        draw.line([xy(float(tx), float(amp)) for tx, amp in zip(t, model)], fill=color, width=1)

    draw.text((left, height - 50), "time (horizontal grid divisions; absolute ns unavailable)", fill="black")
    draw.text((width - 220, top + 10), "thick: digitized / thin: EMG", fill="black")
    image.save(OVERLAY_PNG)


def main() -> None:
    t, data = digitize()
    fits = {
        "red": fit_emg(t, data["red_amplitude"]),
        "blue": fit_emg(t, data["blue_amplitude"]),
    }
    write_fit_csv(t, data, fits)
    write_overlay(t, data, fits)
    metadata = {
        "input": str(INPUT),
        "grid_spacing_px": GRID_SPACING_PX,
        "time_origin_px": TIME_ORIGIN_PX,
        "baseline_y_px": BASELINE_Y_PX,
        "time_unit": "horizontal grid divisions; multiply by scope ns/div when known",
        "fit": fits,
    }
    FIT_JSON.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print(f"Wrote {DIGITIZED_CSV}")
    print(f"Wrote {FIT_CSV}")
    print(f"Wrote {FIT_JSON}")
    print(f"Wrote {OVERLAY_PNG}")


if __name__ == "__main__":
    main()
