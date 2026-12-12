import io
from pathlib import Path
from typing import Any

import numpy as np
import requests

COLORS = ["orangered", "lime", "magenta", "aqua", "hotpink"]

SHORT_MATCH_LABELS = {
    "GLADEv23": "GLADE",
    "NEDLVS": "NED LVS",
    "NEDz": "NED z",
    "NEDz_extcats": "NED ext",
    "SDSS_spec": "SDSS spec",
    "LSPhotoZZou": "LS Zou",
    "PS1_photoz": "PS1",
    "twoMPZ": "2MPZ",
    "wiseScosPhotoz": "WISE Scos",
    "wise_color": "WISE color",
    "milliquas": "Milliquas",
    "LSPhotoZTap": "LS DR10",
    "T2LSPhotoZTap": "LS DR10 Tap",
    "NED2026": "NED",
}

DIGEST_REDSHIFT_CATALOGS = [
    "NED2026",
    "SDSS_spec",
    "NEDz",
    "NEDz_extcats",
    "GLADEv23",
    "LSPhotoZZou",
    "twoMPZ",
    "PS1_photoz",
    "wiseScosPhotoz",
]


def group_matches(matches, center_dec, tol_arcsec=0.4):
    """
    Group matches that are closer than tol_arcsec on sky.
    Returns list of groups: each group is list of match dicts.
    """
    groups: list[list[dict[str, Any]]] = []

    cosdec = np.cos(np.deg2rad(center_dec))

    for m in matches:
        if m["label"] == "T2NuclearFilter":
            continue
        try:
            ra = float(m["ra"])
            dec = float(m["dec"])
        except Exception:
            continue

        placed = False

        for g in groups:
            ref = g[0]
            dra = (ra - ref["ra"]) * cosdec * 3600.0
            ddec = (dec - ref["dec"]) * 3600.0
            dist = np.hypot(dra, ddec)

            if dist < tol_arcsec:
                g.append(m)
                placed = True
                break

        if not placed:
            groups.append([m])

    return groups


def short_match_label(label: str) -> str:
    return SHORT_MATCH_LABELS.get(label, label)


def plot_grouped_markers(
    ax,
    groups,
    *,
    center_ra,
    center_dec,
):
    """
    Project grouped RA/Dec positions into finder-image pixel coordinates and draw the
    colored circular markers. It also applies the RA-direction flip needed for the displayed
    finder orientation.
    """
    cosdec = np.cos(np.deg2rad(center_dec))

    for i, group in enumerate(groups):
        color = COLORS[i % len(COLORS)]

        # Use the first match as the representative position
        m = group[0]
        ra = float(m["ra"])
        dec = float(m["dec"])

        dra = (ra - center_ra) * cosdec * 3600
        ddec = (dec - center_dec) * 3600

        if not (np.isfinite(dra) and np.isfinite(ddec)):
            continue

        ax.plot(
            -dra,
            ddec,
            marker="o",
            markersize=6,
            markerfacecolor="none",
            markeredgecolor=color,
            markeredgewidth=0.5,
            zorder=5,
        )


def add_match_legend(ax, groups):
    """
    Draw a minimal text legend in a separate axis next to the finder. Each group gets one color.
    """
    ax.axis("off")

    y = 0.87
    line_step = 0.075
    block_gap = 0.035

    for i, group in enumerate(groups):
        color = COLORS[i % len(COLORS)]
        labels = sorted({short_match_label(str(m["label"])) for m in group})

        if not labels:
            continue

        # first line with color square
        ax.text(
            0.00,
            y,
            "■",
            color=color,
            fontsize=8,
            ha="left",
            va="top",
            family="monospace",
            alpha=0.95,
            transform=ax.transAxes,
        )
        ax.text(
            0.10,
            y,
            labels[0],
            color="black",
            fontsize=7,
            ha="left",
            va="top",
            family="monospace",
            alpha=0.9,
            transform=ax.transAxes,
        )
        y -= line_step

        # remaining labels underneath
        for lbl in labels[1:]:
            ax.text(
                0.10,
                y,
                lbl,
                color="black",
                fontsize=7,
                ha="left",
                va="top",
                family="monospace",
                alpha=0.9,
                transform=ax.transAxes,
            )
            y -= line_step

        y -= block_gap

        if y < 0.05:
            break


def get_finder_stamp(
    ra: float,
    dec: float,
    size: int = 240,
    surveys: list[str] | None = None,
    timeout: float = 8.0,
    fov_arcsec: float = 45.0,
) -> tuple[np.ndarray | None, str | None]:
    """
    Download a finder stamp centered at the given RA and Dec.

    The stamp is fetched from CDS HiPS services as a JPEG image and returned
    as a 2D grayscale numpy array together with a survey label.
    """

    if surveys is None:
        surveys = [
            "CDS/P/DESI-Legacy-Surveys/DR10/color",
            "CDS/P/PanSTARRS/DR1/color-z-zg-g",
            "CDS/P/DECaLS/DR5/color",
            "CDS/P/DES-DR2/ColorIRG",
            "CDS/P/Skymapper/DR4/color",
            "CDS/P/DSS2/color",
        ]

    labels = {
        "CDS/P/DESI-Legacy-Surveys/DR10/color": "LS DR10",
        "CDS/P/DES-DR2/ColorIRG": "DES",
        "CDS/P/Skymapper/DR4/color": "SkyMapper",
        "CDS/P/DECaLS/DR5/color": "DECaLS",
        "CDS/P/DSS2/color": "DSS2",
        "CDS/P/PanSTARRS/DR1/color-z-zg-g": "PS1",
    }

    BASE_URLS = [
        "https://alasky.cds.unistra.fr/hips-image-services/hips2fits",
        "https://alaskybis.cds.unistra.fr/hips-image-services/hips2fits",
    ]

    fov_deg = float(fov_arcsec) / 3600.0

    try:
        from PIL import Image, ImageOps  # noqa: PLC0415
    except Exception:
        return None, None

    for hips in surveys:
        try:
            params: dict[str, str | int | float] = {
                "hips": hips,
                "ra": ra,
                "dec": dec,
                "fov": fov_deg,
                "width": size,
                "height": size,
                "format": "jpg",
                "projection": "TAN",
            }
            r = None
            for base_url in BASE_URLS:
                try:
                    r = requests.get(base_url, params=params, timeout=timeout)
                except Exception:
                    continue

                if r.status_code == 200 and r.content:
                    break

                r = None

            if r is None:
                continue

            img = ImageOps.exif_transpose(Image.open(io.BytesIO(r.content))).convert(
                "RGB"
            )
            arr = np.asarray(img).astype(float) / 255.0

            return arr, labels.get(hips, hips)

        except Exception:
            continue

    return None, None


def add_gap_crosshair(
    ax, *, gap_frac: float = 0.2, lw: float = 1.0, alpha: float = 0.8
) -> None:
    """
    Draw a crosshair in axes coordinates that leaves a central gap.
    gap_frac=0.2 leaves the central 20% of the axis free in both directions.
    """
    if not (0.0 < gap_frac < 1.0):
        return

    g0 = 0.5 - gap_frac / 2.0
    g1 = 0.5 + gap_frac / 2.0

    # Vertical segments (x=0.5), leaving a gap [g0, g1]
    ax.plot(
        [0.5, 0.5], [0.0, g0], transform=ax.transAxes, lw=lw, alpha=alpha, color="white"
    )
    ax.plot(
        [0.5, 0.5], [g1, 1.0], transform=ax.transAxes, lw=lw, alpha=alpha, color="white"
    )

    # Horizontal segments (y=0.5)
    ax.plot(
        [0.0, g0], [0.5, 0.5], transform=ax.transAxes, lw=lw, alpha=alpha, color="white"
    )
    ax.plot(
        [g1, 1.0], [0.5, 0.5], transform=ax.transAxes, lw=lw, alpha=alpha, color="white"
    )


def render_finder_stamp(
    ax,
    ra: float,
    dec: float,
    *,
    cache_dir: str | None,
    name: str,
    size: int = 240,
    fov_arcsec: float = 45,
    crosshair_gap_frac: float = 0.1,
    matches: list[dict[str, Any]] | None = None,
    legend_ax=None,
) -> None:
    """
    Render a finder stamp.

    This includes:
    - Loading a HiPS finder stamp from a cache directory or downloading it.
    - Adding a gap crosshair to the finder stamp to indicate the center.
    - Grouping matches by their distance and plotting them as markers on the finder stamp.
    - Adding a legend with the grouped matches.
    """
    try:
        if cache_dir is not None:
            cache_key = f"{name}-{ra:.4f}-{dec:.4f}-{size}-{fov_arcsec:.4f}"
            cache_path = Path(cache_dir) / f"{cache_key}_FINDER.npz"
            if cache_path.exists():
                cached = np.load(cache_path, allow_pickle=True)
                stamp = cached["data"]
                label = str(cached["label"])  # type: str | None
            else:
                stamp, label = get_finder_stamp(
                    ra, dec, size=size, fov_arcsec=fov_arcsec
                )
                if stamp is not None and label is not None:
                    np.savez(
                        cache_path, data=np.asarray(stamp, dtype=float), label=label
                    )
        else:
            stamp, label = get_finder_stamp(ra, dec, size=size, fov_arcsec=fov_arcsec)
    except Exception:
        stamp, label = None, None

    if stamp is not None:
        half_fov = fov_arcsec / 2

        # normalize to one
        stamp = stamp / stamp.max()
        # calculate intensity and scale to arbitrary high number
        intensity = np.sum(stamp, axis=2)
        # scale with arcsinh: linear for small values, log for high
        ratio = np.ones_like(intensity)
        np.divide(intensity, np.arcsinh(intensity), where=intensity > 0, out=ratio)
        # scale image accordingly
        stamp = stamp / ratio[:, :, np.newaxis].repeat(3, axis=2)
        stamp = stamp / stamp.max()

        ax.imshow(
            np.asinh(stamp.data),
            aspect="equal",
            origin="upper",
            extent=[-half_fov, half_fov, -half_fov, half_fov],
        )
        add_gap_crosshair(ax, gap_frac=crosshair_gap_frac, lw=0.5, alpha=0.9)
        if matches:
            groups = group_matches(matches, dec)
            for m in matches:
                if m["label"] == "T2NuclearFilter":
                    groups.append([m])

            plot_grouped_markers(
                ax,
                groups,
                center_ra=ra,
                center_dec=dec,
            )

            if legend_ax is not None:
                add_match_legend(legend_ax, groups)
        ax.set_title(label or "Finder", fontdict={"fontsize": "small"})
    else:
        ax.text(
            0.5, 0.5, "Finder unavailable", ha="center", va="center", fontsize="small"
        )
        ax.set_title("Finder", fontdict={"fontsize": "small"})

    ax.tick_params(axis="both", which="major", labelsize=6)
    ax.tick_params(axis="both", which="minor", labelsize=6)
