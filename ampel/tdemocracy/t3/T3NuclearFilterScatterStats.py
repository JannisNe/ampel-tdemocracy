import warnings
from collections.abc import Generator
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.table import Table
from astropy_healpix import HEALPix
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from ligo.skymap import plot  # type: ignore  # noqa: F401

from ampel.abstract.AbsPhotoT3Unit import AbsPhotoT3Unit
from ampel.abstract.AbsT3Unit import T
from ampel.struct.T3Store import T3Store
from ampel.struct.UnitResult import UnitResult
from ampel.tdemocracy.util.candidate_plot import BANDPASSES
from ampel.types import T3Send, UBson

RUBIN_BANDS = [f"lsst{b}" for b in "ugrizy"]


class T3NuclearFilterScatterStats(AbsPhotoT3Unit):
    """
    Plots characterizing the positional scatter of datapoints
    """

    #: output directory
    out_dir: str

    def post_init(self):
        self._out_dir = Path(self.out_dir)
        self._out_dir.mkdir(parents=True, exist_ok=True)

    def process(
        self,
        gen: Generator[T, T3Send, None],  # noqa: ARG002
        t3s: T3Store,
    ) -> UBson | UnitResult:
        summary_doc = t3s.get_mandatory_view("T3NuclearFilterSummaryTable")
        summary_table = Table(summary_doc.body)

        hp = HEALPix(nside=64, order="ring")
        values = np.zeros(hp.npix, dtype=int)
        pix_ind, count = np.unique(
            hp.lonlat_to_healpix(
                summary_table["lsst_obj_ra"] * u.deg,
                summary_table["lsst_obj_dec"] * u.deg,
            ),
            return_counts=True,
        )
        values[pix_ind] = count

        fig, ax = plt.subplots(subplot_kw={"projection": "astro degrees mollweide"})
        ax.imshow_hpx(values, cmap="cylon")  # type: ignore
        sm = ScalarMappable(norm=Normalize(vmin=0, vmax=max(values)), cmap="cylon")
        cbar = plt.colorbar(sm, ax=ax, orientation="horizontal", pad=0.08)
        cbar.set_label("Count")
        fig.savefig(self._out_dir / "skymap.pdf")
        plt.close()

        fig, ax = plt.subplots()
        ax.hist(summary_table["lsst_obj_offset"] * 3600, bins=50, label="all")
        ax.legend()
        ax.set_xlabel(r"offset [arcsec]")
        ax.set_ylabel("counts")
        fig.savefig(self._out_dir / "mean_pos_offsets.pdf")
        plt.close()

        fig, axs = plt.subplots(
            nrows=len(RUBIN_BANDS), figsize=(5, 7.5), sharex="all", sharey="all"
        )
        cs = [f"{b}_sep" for b in RUBIN_BANDS]
        dfc = summary_table[cs].to_pandas()
        m = dfc.notna().sum(axis=1) > 2  # at least three bands
        for c, b, ax in zip(cs, RUBIN_BANDS, axs, strict=True):
            data = dfc.loc[m, c] * 3600
            if any(data.notna()):
                ax.hist(
                    data,
                    color=BANDPASSES[b]["c"],
                    label=BANDPASSES[b]["label"],
                    histtype="bar",
                    ec="white",
                    alpha=0.8,
                )
                ax.legend()
        axs[-1].set_xlabel("Separation mean(band) - mean(other) [arcsec]")
        fig.supylabel("counts")
        fig.savefig(self._out_dir / "mean_pos_factors.pdf")
        plt.close()

        # typical distances and uncertainties
        fig, ax = plt.subplots()
        ax.hist(summary_table["std"], density=True)
        ax.set_xlabel(r"$\sigma$ [arcsec]")
        ax.set_ylabel("density")
        fig.tight_layout()
        fig.savefig(self._out_dir / "std_hist.pdf")
        plt.close()

        fig, axs = plt.subplots(nrows=len(RUBIN_BANDS), figsize=(5, 7.5), sharex="all")
        for b, ax in zip(RUBIN_BANDS, axs, strict=True):
            rms = summary_table[f"{b}_std"] * 3600
            if all(np.isnan(rms)):
                continue
            qs = np.nanquantile(rms, q=[0.05, 0.5, 0.95])
            ax.hist(
                rms,
                density=True,
                histtype="bar",
                ec="white",
                alpha=0.8,
                color=BANDPASSES[b]["c"],
                label=BANDPASSES[b]["label"],
            )
            ax.legend()
            ax.axvline(qs[1], color="k", ls="--")
            ylim = ax.get_ylim()
            ax.fill_between(qs[[0, -1]], y1=100, color="k", alpha=0.2, ec="none")
            ax.set_ylim(ylim)
        axs[-1].set_xlabel(r"$\sigma$ [arcsec]")
        fig.supylabel("density")
        fig.tight_layout()
        fig.savefig(self._out_dir / "std_hist_per_band.pdf")
        plt.close()

        fig, ax = plt.subplots()
        ax.hist(
            summary_table["std"] / np.sqrt(summary_table["n_sources"]), density=True
        )
        ax.set_xlabel(r"$\sigma / \sqrt{N_{\text{sources}}}$")
        ax.set_ylabel("density")
        fig.tight_layout()
        fig.savefig(self._out_dir / "mean_std_hist.pdf")
        plt.close()

        fig, ax = plt.subplots()
        ax.hist(summary_table["circularized_error"], density=True)
        ax.set_xlabel(r"$u_\mathrm{circ}$")
        ax.set_ylabel("density")
        fig.tight_layout()
        fig.savefig(self._out_dir / "u_circ_hist.pdf")
        plt.close()

        xx = np.linspace(0, 0.06)
        fig, ax = plt.subplots()
        ax.scatter(
            summary_table["std"] / np.sqrt(summary_table["n_sources"]),
            summary_table["circularized_error"],
            alpha=0.5,
            ec="none",
        )
        ax.plot(xx, xx, ls=":", color="k", alpha=0.3)
        ax.set_xlabel(r"$\sigma / \sqrt{N_{\text{sources}}}$")
        ax.set_ylabel(r"$u_\mathrm{circ}$")
        fig.tight_layout()
        fig.savefig(self._out_dir / "mean_std_vs_u_circ_hist.pdf")
        plt.close()
