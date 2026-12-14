from collections.abc import Generator
from pathlib import Path

import numpy as np
from astropy.table import Table, vstack
from astropy.time import Time
from matplotlib import pyplot as plt
from scipy.stats import chi2, kstest

from ampel.abstract.AbsPhotoT3Unit import AbsPhotoT3Unit
from ampel.abstract.AbsT3Unit import T
from ampel.struct.T3Store import T3Store
from ampel.struct.UnitResult import UnitResult
from ampel.tdemocracy.t3.T3NuclearFilterScatterStats import RUBIN_BANDS
from ampel.tdemocracy.util.candidate_plot import BANDPASSES
from ampel.types import StockId, T3Send, UBson


class T3NuclearFilterCalibration(AbsPhotoT3Unit):
    """
    Plot chi2 distribution of the scatter of datapoints around the catalog position
    """

    #: filename
    filename: str

    #: objects to use as calibrations, AGN/QSOs in an extended host
    calibration_indices: list[StockId]

    def post_init(self) -> None:
        self._filename = Path(self.filename)
        self._filename.parent.mkdir(parents=True, exist_ok=True)

    def process(
        self,
        gen: Generator[T, T3Send, None],
        t3s: T3Store,  # noqa: ARG002
    ) -> UBson | UnitResult:
        # collect complemented info
        calibration_sources = {}
        for tran_view in gen:
            if tran_view.id in self.calibration_indices:
                # unpack table
                if tran_view.extra is None or not (
                    table_dict := tran_view.extra.get("T3NuclearFilterIndividualTables")
                ):
                    raise ValueError("No table found in extra")

                calibration_sources[tran_view.id] = Table(table_dict)

        self.logger.info(f"Found {len(calibration_sources)} calibration sources")

        stacked_table = vstack(list(calibration_sources.values()))
        lsst_mask = stacked_table["time"] > Time("2026-07-01").mjd
        chi2_2d_cdf = chi2(2).cdf

        fig, axs = plt.subplots(
            nrows=len(RUBIN_BANDS), figsize=(5, 7.5), sharex="all", sharey="all"
        )
        for b, ax in zip(RUBIN_BANDS, axs, strict=True):
            for m, t, a in zip(
                [lsst_mask, ~lsst_mask], ["bar", "step"], [0.8, 1], strict=True
            ):
                g = stacked_table[(stacked_table["band"] == b) & m]
                if len(g) > 0:
                    err_2d_sq = g["raErr"] ** 2 + g["decErr"] ** 2
                    chi2_values = g["host_sep"] ** 2 / err_2d_sq
                    bins = np.linspace(0, min([5, max(chi2_values)]))
                    if max(chi2_values) > 5:
                        bins = np.array([*list(bins), max(chi2_values)])
                    ax.hist(
                        chi2_values,
                        density=True,
                        label=b if t == "bar" else "pre-LSST",
                        color=BANDPASSES[b]["c"],
                        bins=bins,
                        cumulative=True,
                        histtype=t,
                        alpha=a,
                    )
                    if t == "bar":
                        ks_res = kstest(chi2_values, chi2_2d_cdf)
                        ax.annotate(
                            f"p={ks_res.pvalue:.1e}",
                            xy=(1, 0),
                            xycoords="axes fraction",
                            xytext=(-2, 2),
                            textcoords="offset points",
                            ha="right",
                            va="bottom",
                        )
                        xx = np.linspace(0, 5, 100)
                        yy = chi2_2d_cdf(xx)
                        ax.plot(xx, yy, ls="-", color="k")
                    ax.legend(frameon=False, ncols=2)

        xlim = axs[-1].get_xlim()
        axs[-1].set_xlabel(r"$\Psi^2 / \delta_\mathrm{2d}^2$")
        axs[-1].set_xlim(0, min([5, xlim[1]]))
        fig.supylabel("density")
        fig.savefig(self._filename)
        plt.close()

        return
