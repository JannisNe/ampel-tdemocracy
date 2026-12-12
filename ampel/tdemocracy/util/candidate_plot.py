from collections.abc import Mapping
from itertools import cycle
from typing import Any

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.cosmology import FlatLambdaCDM
from astropy.table import Table
from astropy.time import Time
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator

from ampel.tdemocracy.T2NuclearFilter import NuclearFilterResult
from ampel.tdemocracy.util.cutout import plot_cutouts_and_get_fov
from ampel.tdemocracy.util.finder_stamp import render_finder_stamp

BANDPASSES = {
    # ZTF
    "ztfg": {"label": "ZTF g", "c": "green"},
    "ztfr": {"label": "ZTF r", "c": "red"},
    "ztfi": {"label": "ZTF i", "c": "orange"},
    # LSST
    "lsstu": {"label": "LSST u", "c": "blue"},
    "lsstg": {"label": "LSST g", "c": "green"},
    "lsstr": {"label": "LSST r", "c": "red"},
    "lssti": {"label": "LSST i", "c": "orange"},
    "lsstz": {"label": "LSST z", "c": "darkred"},
    "lssty": {"label": "LSST y", "c": "brown"},
}


def calc_mag(data: Table, snr: float, fallback_zp):
    # Prefer per-point zp from tabulator output, fallback to function argument
    if "zp" in data.colnames:
        zps = np.asarray(data["zp"], dtype=float)
    else:
        zps = np.full(len(data), float(fallback_zp), dtype=float)

    # -- Transform flux to mags (AB) --
    flux = np.asarray(data["flux"], dtype=float)
    fluxerr = np.asarray(data["fluxerr"], dtype=float)

    mag = np.full_like(flux, np.nan, dtype=float)
    det_mask = flux / fluxerr >= snr
    mag[det_mask] = -2.5 * np.log10(flux[det_mask]) + zps[det_mask]
    data["mag"] = mag

    # Asymmetric magnitude errors from flux±fluxerr
    flux_plus = flux + fluxerr
    flux_minus = flux - fluxerr

    # Guard against non-positive fluxes (log undefined)
    mag_plus = np.full_like(flux, np.nan, dtype=float)
    mag_minus = np.full_like(flux, np.nan, dtype=float)

    ok_plus = flux_plus > 0
    ok_minus = flux_minus > 0

    mag_plus[ok_plus] = -2.5 * np.log10(flux_plus[ok_plus]) + zps[ok_plus]
    mag_minus[ok_minus] = -2.5 * np.log10(flux_minus[ok_minus]) + zps[ok_minus]

    mag = np.asarray(data["mag"], dtype=float)

    data["magerrmin"] = mag - mag_plus
    data["magerrmax"] = mag_minus - mag


def offset_scatterplot(
    ax: plt.Axes,
    mean_ra: float,
    mean_dec: float,
    positions: Table,
    radius_arcsec: float,
):
    coords = SkyCoord(positions["ra"], positions["dec"], unit="deg")
    center = SkyCoord(ra=mean_ra, dec=mean_dec, unit="deg")
    dra, ddec = coords.spherical_offsets_to(center)
    dra = dra.to_value("arcsec")
    ddec = -ddec.to_value("arcsec")

    for b in np.unique(positions["band"]):
        bm = positions["band"] == b
        sm = positions["selected"]
        ax.errorbar(
            dra[bm & sm],
            ddec[bm & sm],
            xerr=positions["raErr"][bm & sm] * 3600,
            yerr=positions["decErr"][bm & sm] * 3600,
            fmt=".",
            c=BANDPASSES[b]["c"],
            zorder=10,
            elinewidth=0.5,
            alpha=0.4,
            mec="k",
            ms=1.5,
        )
        ax.errorbar(
            dra[bm & ~sm],
            ddec[bm & ~sm],
            xerr=positions["raErr"][bm & ~sm] * 3600,
            yerr=positions["decErr"][bm & ~sm] * 3600,
            fmt="x",
            c=BANDPASSES[b]["c"],
            zorder=10,
            elinewidth=0.5,
            alpha=0.2,
            mec="none",
            ms=1.5,
        )
    ax.set_aspect("equal")
    ax.set_ylim(-radius_arcsec, radius_arcsec)
    ax.set_xlim(-radius_arcsec, radius_arcsec)

    circle_radii = np.arange(0.1, radius_arcsec, 0.1)
    lws = cycle([0.1, 0.5])
    for r, lw in zip(circle_radii, lws, strict=False):
        ax.add_patch(plt.Circle((0, 0), r, lw=lw, ec="grey", fc="none", zorder=1))
    ax.axvline(0, lw=0.1, c="grey", zorder=1)
    ax.axhline(0, lw=0.1, c="grey", zorder=1)

    for loc in ["top", "bottom", "left", "right"]:
        ax.spines[loc].set_color("grey")
        ax.spines[loc].set_alpha(0.3)

    ax.tick_params(
        axis="both",  # changes apply to the x-axis
        which="both",  # both major and minor ticks are affected
        bottom=True,  # ticks along the bottom edge are off
        top=False,  # ticks along the top edge are off
        left=False,
        right=False,
        labelbottom=True,
        labelleft=False,
        color="grey",
        labelsize=6,
    )
    t = np.arange(0, radius_arcsec, 0.2)
    ax.set_xticks(list(-t[1:][::-1]) + list(t))


def fig_from_fluxtable(
    name: str,
    ampelid: str,
    ra: float,
    dec: float,
    fluxtable: Table,
    snr: float,
    position_table: Table,
    ztfulims: Table | None = None,
    tnsname: str | None = None,
    fritzlink: bool = True,
    attributes: list[str] | None = None,
    nuclear_filter_res: NuclearFilterResult | None = None,
    photz_list: list[str] | None = None,
    cutouts: Mapping[str, Mapping[str, bytes]] | None = None,
    mag_range: None | list = None,
    z: float | None = None,
    zp: float = 25.0,
    legend: bool = True,
    title: None | str = None,
    grid_interval: None | int = None,
    t_0_jd: None | float = None,
    finder_cache_dir: None | str = ".",
    cutout_cache_dir: None | str = ".",
    cutout_cache_key: str | None = None,
    finder_matches: list[dict[str, Any]] | None = None,
):
    """
    Create a lightcurve figure (in mag space) based on flux tables from AMPEL.

    If cutouts are provided, a multi-panel layout is used:
      - Science/Template/Difference cutouts
      - Finder stamp with marker of potential host matches
      - Lightcurve with optional model curve and rolling stacking of data points
      - Optional classification radar + text table
      - General info box (coords, attributes, photo-z)

    If no cutouts are provided, only the lightcurve is shown.
    """
    attributes = attributes or []
    photz_list = photz_list or []

    has_cutouts = bool(cutouts)
    has_matches = bool(finder_matches)

    cosmo = FlatLambdaCDM(H0=70, Om0=0.3)

    # TODO: remove?
    # Optional stacking (rolling binning per band)
    raw_fluxtable = fluxtable  # keep for background plotting

    calc_mag(fluxtable, snr, zp)
    calc_mag(raw_fluxtable, snr, zp)

    if z is not None and np.isnan(z):
        z = None

    # --------------------------------------------
    # General info box
    # --------------------------------------------

    info: list[str] = [f"ID: {name}", f"RA: {ra:.4f}", f"Dec: {dec:.4f}"]

    if str(ampelid) != str(name):
        info.append("AmpelID:")
        info.append(f"{ampelid}")

    sep = "------------------------"
    info.append(sep)
    if nuclear_filter_res:
        passed = "passed" if nuclear_filter_res.passed else "failed"
        info.append(f"Nuclear filter: {passed}")
        if (host := nuclear_filter_res.report.host) is not None:
            mp = nuclear_filter_res.report.mean_position
            info.append(
                f"Host dist: {host.distance:.2f}  (±{mp.circularized_error:.2f} {mp.std:.2f}) N={mp.n_sources}"
            )
            info.append("Types:")
            assert isinstance(host.info, dict)
            for cat_name, cat_info in host.info.items():
                cat_info_details = "; ".join(
                    [f"{v} ({k})" for k, v in cat_info.items()]
                )
                if len(cat_info_details):
                    info.append(f"   {cat_name}: {cat_info_details}")
    if attributes:
        info.append(sep)
        info.extend(attributes)
    if photz_list:
        info.append(sep)
        info.append("Photo-z:")
        info.extend(photz_list)

    info.append(sep)
    info.append("band   template [nJy]    reliability")
    sel_pos = position_table["selected"]
    for band in np.unique(position_table["band"]):
        pt = position_table[(position_table["band"] == band) & sel_pos]
        if len(pt) > 0:
            fq = np.quantile(pt["template_flux"], [0.5, 0.05, 0.95])
            rq = np.quantile(pt["reliability"], [0.5, 0.05, 0.95])
            info.append(f"{band}  {fq[0]:14.2f}    {rq[0]:5.2f}")

    # --------------------------------------------
    # General info box
    # --------------------------------------------

    # merge nuclear filter res into finder mathes
    if nuclear_filter_res and (host := nuclear_filter_res.report.host) is not None:
        assert finder_matches is not None
        finder_matches.append(
            {
                "label": "T2NuclearFilter",
                "ra": host.ra,
                "dec": host.dec,
            }
        )

    fig = plt.figure(figsize=(10, 7.9))
    lc_ax3 = None
    gs = GridSpec(
        nrows=3,
        ncols=38,
        figure=fig,
        height_ratios=[1.0, 1.35, 1.35],
        width_ratios=[1] * 38,
    )
    fig.subplots_adjust(
        left=0.09,
        right=0.98,
        top=0.93,
        bottom=0.10,
        wspace=0.35,
        hspace=0.45,
    )

    # Layout A: Cutouts + finder stamp.
    if has_cutouts:
        assert cutouts is not None

        # Top row: cutouts + finder + finder legend
        cutoutsci = fig.add_subplot(gs[0, 0:6])
        cutouttemp = fig.add_subplot(gs[0, 6:12])
        cutoutdiff = fig.add_subplot(gs[0, 12:18])
        scatterax = fig.add_subplot(gs[0, 18:24])
        cutoutfinder = fig.add_subplot(gs[0, 24:30])
        finderleg_ax = fig.add_subplot(gs[0, 30:38]) if has_matches else None
        offset_scatter_catalog_ax = fig.add_subplot(gs[0, 30:36])

        # Bottom row: lightcurve + attributes text box
        lc_ax1 = fig.add_subplot(gs[1, 0:20])
        lc_flux_ax = fig.add_subplot(gs[2, 0:20], sharex=lc_ax1)
        attr_ax = fig.add_subplot(gs[1, 24:32])
        attr_ax.axis("off")

        cutout_fov = (
            plot_cutouts_and_get_fov(
                cutouts=cutouts,
                axes=[cutoutsci, cutouttemp, cutoutdiff],
                cache_dir=cutout_cache_dir,
                cache_key=cutout_cache_key or name,
            )
            or 10
        )

    # Layout B: Lightcurve + finder + text box (no cutouts).
    else:
        # Left: lightcurve over full height
        lc_ax1 = fig.add_subplot(gs[:2, 0:19])
        lc_flux_ax = fig.add_subplot(gs[2, 0:19], sharex=lc_ax1)

        # Right top: finder + optional legend
        scatterax = fig.add_subplot(gs[0, 20:26])
        cutoutfinder = fig.add_subplot(gs[0, 26:32])
        finderleg_ax = fig.add_subplot(gs[0, 32:]) if has_matches else None
        offset_scatter_catalog_ax = fig.add_subplot(gs[0, 32:38])

        # Right bottom: info / class probabilities
        attr_ax = fig.add_subplot(gs[1, 23:32])
        attr_ax.axis("off")
        cutout_fov = 10

    has_host = (nuclear_filter_res is not None) and (
        nuclear_filter_res.report.host is not None
    )
    if not has_host:
        offset_scatter_catalog_ax.axis("off")
    render_finder_stamp(
        cutoutfinder,
        ra,
        dec,
        cache_dir=finder_cache_dir,
        name=name,
        size=240,
        fov_arcsec=cutout_fov,
        crosshair_gap_frac=0.1,
        matches=finder_matches,
        legend_ax=None if has_host else finderleg_ax,
    )

    offset_scatterplot(
        ax=scatterax,
        mean_ra=ra,
        mean_dec=dec,
        positions=position_table,
        radius_arcsec=0.5,
    )
    cutoutfinder.indicate_inset_zoom(scatterax)
    scatterax.set_title("diaObject offset", fontdict={"fontsize": "small"})
    cutoutfinder.tick_params(
        axis="both",  # changes apply to the x-axis
        which="both",  # both major and minor ticks are affected
        bottom=True,  # ticks along the bottom edge are off
        top=False,  # ticks along the top edge are off
        left=False,
        right=False,
        labelbottom=True,
        labelleft=False,
    )
    if has_host:
        assert nuclear_filter_res is not None
        host = nuclear_filter_res.report.host
        assert host is not None
        offset_scatterplot(
            ax=offset_scatter_catalog_ax,
            mean_ra=host.ra,
            mean_dec=host.dec,
            positions=position_table,
            radius_arcsec=0.5,
        )
        host_pos = SkyCoord(host.ra, host.dec, unit="deg")
        mean_pos = SkyCoord(ra, dec, unit="deg")
        ddra, ddec = mean_pos.spherical_offsets_to(host_pos)
        ddra_arcsec = ddra.to_value("arcsec")
        ddec_arcsec = ddec.to_value("arcsec")
        bounds = (
            -ddra_arcsec - 0.5,
            ddec_arcsec - 0.5,
            1,
            1,
        )
        cutoutfinder.indicate_inset(inset_ax=offset_scatter_catalog_ax, bounds=bounds)
        offset_scatter_catalog_ax.set_title(
            "Host offset", fontdict={"fontsize": "small"}
        )

    attr_ax.text(
        0.0,
        1.25,
        "\n".join(info),
        va="top",
        ha="left",
        fontsize=8.5,
        alpha=0.6,
        wrap=True,
        fontfamily="monospace",
    )

    # If redshift is given, calculate absolute magnitude via luminosity distance
    if z is not None:
        dist_l = cosmo.luminosity_distance(z).to(u.pc).value

        def mag_to_absmag(mag):
            return mag - 5 * (np.log10(dist_l) - 1)

        def absmag_to_mag(absmag):
            return absmag + 5 * (np.log10(dist_l) - 1)

        lc_ax3 = lc_ax1.secondary_yaxis(
            "right", functions=(mag_to_absmag, absmag_to_mag)
        )
        lc_ax3.set_ylabel("Absolute Magnitude [AB]")

    # Attribute line (kept close to original behavior)
    if attributes:
        fig.text(
            0.5,
            0.985,
            " · ".join(attributes),
            ha="center",
            va="top",
            fontsize=9,
            alpha=0.65,
        )

    if grid_interval is not None:
        lc_ax1.xaxis.set_major_locator(MultipleLocator(grid_interval))

    lc_ax1.grid(visible=True, axis="both", alpha=0.5)
    lc_flux_ax.grid(visible=True, axis="both", alpha=0.5)
    lc_ax1.set_ylabel("Magnitude [AB]")
    lc_flux_ax.set_ylabel("Flux [nJy]")
    lc_flux_ax.set_xlabel("JD")

    # Determine magnitude limits
    if mag_range is None:
        max_mag = np.nanmax(fluxtable["mag"]) + 0.3
        min_mag = np.nanmin(fluxtable["mag"]) - 0.3
        if np.isnan(max_mag):
            max_mag = np.nanmax(raw_fluxtable["mag"]) + 0.3
            min_mag = np.nanmin(raw_fluxtable["mag"]) - 0.3
        lc_ax1.set_ylim((max_mag, min_mag))
    else:
        lc_ax1.set_ylim((np.max(mag_range), np.min(mag_range)))

    # Plot points and upper limits per band
    selm = fluxtable["selected"]
    fp_m = fluxtable["source"] == "LSST_FP"
    for fid in BANDPASSES:
        bandm = fluxtable["band"] == fid

        for mec, fpm in zip(["none", "black"], [~fp_m, fp_m], strict=True):
            temp_tab_sel = fluxtable[bandm & selm & fpm]
            if len(temp_tab_sel) > 0:
                lc_ax1.errorbar(
                    temp_tab_sel["time"],
                    temp_tab_sel["mag"],
                    yerr=[temp_tab_sel["magerrmin"], temp_tab_sel["magerrmax"]],
                    color=BANDPASSES[fid]["c"],
                    fmt=".",
                    markersize=9,
                    label=BANDPASSES[fid]["label"] if mec == "none" else "",
                    mec=mec,
                    mew=0.5,
                    zorder=2,
                )
                lc_flux_ax.errorbar(
                    temp_tab_sel["time"],
                    temp_tab_sel["flux"],
                    yerr=temp_tab_sel["fluxerr"],
                    color=BANDPASSES[fid]["c"],
                    fmt=".",
                    markersize=9,
                    mec=mec,
                    mew=0.5,
                    zorder=2,
                )

            temp_tab_unsel = fluxtable[bandm & ~selm & fpm]
            if len(temp_tab_unsel) > 0:
                lc_ax1.errorbar(
                    temp_tab_sel["time"],
                    temp_tab_sel["mag"],
                    yerr=[temp_tab_sel["magerrmin"], temp_tab_sel["magerrmax"]],
                    color=BANDPASSES[fid]["c"],
                    fmt="x",
                    markersize=9,
                    mec=mec,
                    mew=0.5,
                    zorder=2,
                    alpha=0.6,
                )
                lc_flux_ax.errorbar(
                    temp_tab_sel["time"],
                    temp_tab_sel["flux"],
                    yerr=temp_tab_sel["fluxerr"],
                    color=BANDPASSES[fid]["c"],
                    fmt="x",
                    markersize=9,
                    mec=mec,
                    mew=0.5,
                    zorder=2,
                    alpha=0.6,
                )

        # Upper limits remain unchanged (typically not stacked)
        if ztfulims is not None:
            temp_tab_sel = ztfulims[ztfulims["band"] == fid]
            if len(temp_tab_sel) > 0:
                lc_ax1.scatter(
                    temp_tab_sel["time"],
                    temp_tab_sel["diffmaglim"],
                    c=BANDPASSES[fid]["c"],
                    marker="v",
                    s=20.0,
                    alpha=0.5,
                    zorder=0,
                )

    if legend:
        handles, labels = lc_ax1.get_legend_handles_labels()
        if handles:
            lc_ax1.legend(handles, labels, loc="best", fontsize="small")

    # Add annotations
    if fritzlink and not any("lsst" in str(b).lower() for b in fluxtable["band"]):
        lc_ax1.annotate(
            "See On Fritz",
            xy=(0.5, 1),
            xytext=(0.78, 0.10),
            xycoords="figure fraction",
            verticalalignment="top",
            color="royalblue",
            url=f"https://fritz.science/source/{name}",
            fontsize=12,
            bbox=dict(boxstyle="round", fc="cornflowerblue", ec="royalblue", alpha=0.4),
        )

    if tnsname is not None:
        lc_ax1.annotate(
            "See On TNS",
            xy=(0.5, 1),
            xytext=(0.78, 0.05),
            xycoords="figure fraction",
            verticalalignment="top",
            color="royalblue",
            url=f"https://www.wis-tns.org/object/{tnsname}",
            fontsize=12,
            bbox=dict(boxstyle="round", fc="cornflowerblue", ec="royalblue", alpha=0.4),
        )

    if t_0_jd is not None:
        lc_ax1.axvline(t_0_jd, linestyle=":")
    else:
        t_0_jd = float(np.mean(fluxtable["time"]))

    # Ugly hack because secondary_axis does not work with astropy.time.Time datetime conversion
    jd_min = min(float(np.min(fluxtable["time"])), float(t_0_jd))
    if ztfulims is not None:
        jd_min = min(float(np.min(ztfulims["time"])), jd_min)
    jd_max = max(float(np.max(fluxtable["time"])), float(t_0_jd))
    length = jd_max - jd_min

    if length > 0:
        lc_ax1.set_xlim((jd_min - (length / 20), jd_max + (length / 20)))
    else:
        lc_ax1.set_xlim((jd_min - 3, jd_max + 3))

    lc_ax2 = lc_ax1.twiny()
    lc_ax2.scatter(
        [Time(x, format="jd").datetime for x in [jd_min, jd_max]], [20, 20], alpha=0
    )

    lc_ax2.tick_params(axis="both", which="major", labelsize=8, rotation=30)
    lc_flux_ax.tick_params(axis="x", which="major", labelsize=8, rotation=30)
    lc_flux_ax.ticklabel_format(axis="x", style="plain")
    lc_ax1.tick_params(axis="y", which="major", labelsize=9)

    if lc_ax3 is not None:
        lc_ax3.tick_params(axis="both", which="major", labelsize=9)

    axes = (
        [lc_ax1, lc_ax2, lc_ax3, lc_flux_ax]
        if lc_ax3 is not None
        else [lc_ax1, lc_ax2, lc_flux_ax]
    )

    if title is not None:
        fig.suptitle(title, x=0.5, y=1, va="bottom")

    return fig, axes
