from collections.abc import Generator, Mapping
from pathlib import Path
from typing import Any, Literal

from astropy.table import Table
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from ampel.abstract.AbsPhotoT3Unit import AbsPhotoT3Unit
from ampel.abstract.AbsTabulatedT2Unit import AbsTabulatedT2Unit
from ampel.content.DataPoint import DataPoint
from ampel.struct.T3Store import T3Store
from ampel.struct.UnitResult import UnitResult
from ampel.tdemocracy.T2NuclearFilter import NuclearFilterResult
from ampel.tdemocracy.util.candidate_plot import fig_from_fluxtable
from ampel.tdemocracy.util.cutout import build_cutouts_from_photopoints
from ampel.types import T3Send, UBson
from ampel.view.TransientView import TransientView


def attributes_from_t2(
    tview: TransientView,
    nearby_z: float = 0.02,
) -> tuple[list, Any]:
    """
    Collect information from potential T2 documents, return as list of str.
    """
    attributes: list[str] = []
    z = None

    t2res = tview.get_t2_body(unit="T2DigestRedshifts")
    if isinstance(t2res, dict) and t2res.get("ampel_z", -10) > 0:
        attributes.append("Ampel z: {:.2f}".format(t2res["ampel_z"]))
        z = t2res["ampel_z"]
        if t2res.get("ampel_z", 999) < nearby_z:
            attributes.append("Nearby")
        dist2host = t2res["ampel_dist"]
        attributes.append(f"Dist2host: {dist2host:.2f} arcsec")

    return attributes, z


def photz_from_t2s(
    tview: TransientView, local_catalogs: list[str] | None = None
) -> list:
    """
    Collect information from T2CatalogMatch, T2LSPhotoZ and T2CatalogMatchLocal documents, return as list of str.
    """
    photz_list = []
    t2res = tview.get_t2_body(unit="T2DigestRedshifts")

    if isinstance(t2res, dict) and t2res.get("ampel_z", -10) > 0:
        t2cat = tview.get_t2_body(unit="T2CatalogMatch")
        if isinstance(t2cat, dict):
            if t2cat.get("GLADEv23") and t2cat["GLADEv23"].get("z") is not None:
                photz_list.append("GLADE: {:.2f}".format(t2cat["GLADEv23"]["z"]))

            if t2cat.get("SDSS_spec") and t2cat["SDSS_spec"].get("z") is not None:
                photz_list.append("SDSS: {:.2f}".format(t2cat["SDSS_spec"]["z"]))

            if t2cat.get("NED2026") and t2cat["NED2026"].get("z") is not None:
                z = float(t2cat["NED2026"]["z"])
                zerr = t2cat["NED2026"].get("zunc")
                if zerr is not None:
                    photz_list.append(f"NED: {z:.4f} ± {float(zerr):.4f}")
                else:
                    photz_list.append(f"NED: {z:.4f}")

            if t2cat.get("NEDz") and t2cat["NEDz"].get("z") is not None:
                z = float(t2cat["NEDz"]["z"])
                zerr = t2cat["NEDz"].get("zunc")
                if zerr is not None:
                    photz_list.append(f"NED z: {z:.4f} ± {float(zerr):.4f}")
                else:
                    photz_list.append(f"NED z: {z:.4f}")

            if t2cat.get("NEDz_extcats") and t2cat["NEDz_extcats"].get("z") is not None:
                z = float(t2cat["NEDz_extcats"]["z"])
                zerr = t2cat["NEDz_extcats"].get("zunc")
                if zerr is not None:
                    photz_list.append(f"NED ext: {z:.4f} ± {float(zerr):.4f}")
                else:
                    photz_list.append(f"NED ext: {z:.4f}")

            if (
                t2cat.get("wiseScosPhotoz")
                and t2cat["wiseScosPhotoz"].get("zPhoto_Corr") is not None
            ):
                photz_list.append(
                    "wiseScos: {:.2f}".format(
                        float(t2cat["wiseScosPhotoz"]["zPhoto_Corr"])
                    )
                )

            if (
                t2cat.get("PS1_photoz")
                and t2cat["PS1_photoz"].get("z_phot") is not None
            ):
                ps1_photz = float(t2cat["PS1_photoz"]["z_phot"]) / 1000
                zerr_raw = t2cat["PS1_photoz"].get("z_photErr")
                if zerr_raw is not None:
                    ps1_photzerr = float(zerr_raw) / 10000
                    photz_list.append(f"PS1: {ps1_photz:.2f} ± {ps1_photzerr:.2f}")
                else:
                    photz_list.append(f"PS1: {ps1_photz:.2f}")

            if t2cat.get("LSPhotoZZou"):
                if (
                    t2cat["LSPhotoZZou"].get("specz") is not None
                    and t2cat["LSPhotoZZou"]["specz"] > -0.1
                ):
                    photz_list.append(
                        f"LSZou spec: {float(t2cat['LSPhotoZZou']['specz']):.4f}"
                    )

                if t2cat["LSPhotoZZou"].get("photoz") is not None:
                    z = float(t2cat["LSPhotoZZou"]["photoz"])
                    zerr = t2cat["LSPhotoZZou"].get("e_photoz")
                    if zerr is not None:
                        photz_list.append(f"LSZou: {z:.2f} ± {float(zerr):.2f}")
                    else:
                        photz_list.append(f"LSZou: {z:.2f}")

            if t2cat.get("twoMPZ"):
                if (
                    t2cat["twoMPZ"].get("zSpec") is not None
                    and t2cat["twoMPZ"]["zSpec"] > -0.1
                ):
                    photz_list.append(
                        f"2MPZ spec: {float(t2cat['twoMPZ']['zSpec']):.4f}"
                    )

                if (
                    t2cat["twoMPZ"].get("zPhoto") is not None
                    and t2cat["twoMPZ"]["zPhoto"] > -0.1
                ):
                    photz_list.append(f"2MPZ: {float(t2cat['twoMPZ']['zPhoto']):.2f}")

        t2ls = tview.get_t2_body(unit="T2LSPhotoZTap")
        if isinstance(t2ls, dict) and t2ls.get("T2LSPhotoZTap"):
            if (
                t2ls["T2LSPhotoZTap"].get("z_spec") is not None
                and t2ls["T2LSPhotoZTap"]["z_spec"] > -1
            ):
                photz_list.append(
                    f"LS DR10 spec: {float(t2ls['T2LSPhotoZTap']['z_spec']):.4f}"
                )

            if t2ls["T2LSPhotoZTap"].get("z_phot_median") is not None:
                z = float(t2ls["T2LSPhotoZTap"]["z_phot_median"])
                zerr = t2ls["T2LSPhotoZTap"].get("z_phot_std")
                if zerr is not None:
                    photz_list.append(f"LS DR10: {z:.2f} ± {float(zerr):.2f}")
                else:
                    photz_list.append(f"LS DR10: {z:.2f}")

        t2cat_local = tview.get_t2_body(unit="T2CatalogMatchLocal")
        if isinstance(t2cat_local, dict) and local_catalogs:
            for catalog_name in local_catalogs:
                entry = t2cat_local.get(catalog_name)
                if not isinstance(entry, Mapping):
                    continue
                if entry.get("z") is None:
                    continue

                z = float(entry["z"])
                zerr = (
                    entry.get("zunc")
                    or entry.get("z_err")
                    or entry.get("zErr")
                    or entry.get("z_photErr")
                    or entry.get("e_photoz")
                    or entry.get("zPhotoErr")
                )
                if zerr is not None:
                    photz_list.append(
                        f"{catalog_name} (local): {z:.4f} ± {float(zerr):.4f}"
                    )
                else:
                    photz_list.append(f"{catalog_name} (local): {z:.4f}")

    return photz_list


def is_flux_dp(dp: DataPoint) -> bool:
    """
    Checks if a given datapoint can be considered a flux-like measurement.
    """
    body = dp.get("body") or {}
    if not isinstance(body, dict):
        return False

    # Common flux-like measurement fields
    for fmeas in ("flux", "fluxpsf", "psfFlux", "mag", "magpsf"):
        if body.get(fmeas) is not None:
            return True

    return False


class T3NuclearFilterCandidates(AbsPhotoT3Unit, AbsTabulatedT2Unit):
    """
    Create a (pdf) plot summarizing lightcurves of candidates provided to the unit.
    """

    #: saving directories
    out_dir: str
    titleprefix: str = "AMPEL: "
    save_png: bool = False

    #: cutouts fetch parameters
    include_cutouts: bool = False
    internal_cutout_fetch: bool = False
    cutout_eligible: Literal["first", "last", "brightest"] = "brightest"
    cutout_fallback_tries: int = 2
    cutout_fallback_min_separation_hours: float = 15.0
    lsst_archive_insecure: bool = True
    lsst_archive_url: str = (
        "https://lsst-archive.ampel.zeuthen.desy.de/api/lsst/archive/v1/"
    )
    ztf_archive_url: str | None = None

    #: infos to include
    fritzlink: bool = True
    local_catalogs: list[str] = []  # Names of local catalogs to include

    #: snr for mag conversion
    min_snr: float = 5

    #: how many candidates to include
    max_per_category: int = 100
    max_iter: int | None = None

    check_all_dia_sources: bool = True

    def post_init(self) -> None:
        """
        Post-initialization routine for PlotTransientLightcurves.

        Creates save directories (including image cache if requested), sets up
        Slack WebClient (if enabled), and initializes ParsnipSncosmoSource
        if include_model_lightcurves is True.
        """
        self._out_dir = Path(self.out_dir)
        self._out_dir.mkdir(parents=True, exist_ok=True)

    def process(
        self,
        gen: Generator[TransientView, T3Send, None],
        t3s: None | T3Store = None,
    ) -> UBson | UnitResult:
        # set up counters
        n_passed = 0
        n_failed = 0
        n_iter = 0

        # get info from collection T3s
        if t3s is None:
            raise ValueError(f"{type(self).__name__} requires T3Store")
        summary_table = Table(t3s.get_mandatory_view("T3NucelarFilterSummaryTable"))
        summary_table.add_index("stock_id")
        with (
            PdfPages(self._out_dir / "nuclear_filter_passed.pdf") as passed_pdf,
            PdfPages(self._out_dir / "nuclear_filter_failed.pdf") as failed_pdf,
        ):
            for tran_view in gen:
                if (self.max_iter is not None) and (n_iter > self.max_iter):
                    break

                # --------------------------------------------
                # Unpack Complemented table
                # --------------------------------------------

                if tran_view.extra is None or not (
                    table_dict := tran_view.extra.get("T3NuclearFilterIndividualTables")
                ):
                    raise ValueError("No table found in extra")
                table = Table(table_dict)

                if table is None or len(table) == 0:
                    self.logger.debug("No flux table", extra={"stock": tran_view.id})
                    continue

                # --------------------------------------------
                # Unpack T2 res
                # --------------------------------------------

                n_dps = 0
                link = None
                assert tran_view.t1 is not None
                for t1 in tran_view.t1:
                    if (c_dps := len(t1["dps"])) > n_dps:
                        n_dps = c_dps
                        link = t1["link"]
                assert link is not None
                nuclear_filter_res_body = tran_view.get_t2_body(  # type: ignore
                    unit="T2NuclearFilter", link=int(link)
                )
                if not nuclear_filter_res_body:
                    continue
                nuclear_filter_res = NuclearFilterResult.model_validate(
                    nuclear_filter_res_body
                )

                passed = nuclear_filter_res.passed
                if (passed and (n_passed >= self.max_per_category)) or (
                    (not passed) and (n_failed >= self.max_per_category)
                ):
                    continue

                (attributes, z) = attributes_from_t2(tran_view)
                photz_list = photz_from_t2s(
                    tran_view, local_catalogs=self.local_catalogs
                )

                # --------------------------------------------
                # Cutouts
                # --------------------------------------------

                cutouts = None
                photopoints = [dp for dp in tran_view.t0 or [] if is_flux_dp(dp)]
                if not photopoints:
                    self.logger.debug("No photopoints", extra={"stock": tran_view.id})
                    continue

                name = " ".join(map(str, self.get_stock_name(photopoints)))

                if self.include_cutouts:
                    if self.internal_cutout_fetch:
                        selected_pps = [
                            pp
                            for pp, m in zip(
                                photopoints, table["selected"], strict=False
                            )
                            if m
                        ]
                        cutouts, cutout_cache_key = build_cutouts_from_photopoints(
                            selected_pps,
                            cutout_eligible=self.cutout_eligible,
                            cutout_fallback_min_separation_hours=self.cutout_fallback_min_separation_hours,
                        )
                        if cutouts:
                            self.logger.debug(
                                "Using internally fetched cutouts",
                                extra={
                                    "stock": tran_view.id,
                                    "cache_key": cutout_cache_key,
                                },
                            )
                    elif isinstance(tran_view.extra, dict):
                        for cutout_source in ("LSSTCutoutImages", "ZTFCutoutImages"):
                            raw = tran_view.extra.get(cutout_source)
                            if not isinstance(raw, dict):
                                continue
                            filtered = {k: v for k, v in raw.items() if v}
                            if filtered:
                                cutouts = filtered
                                self.logger.debug(
                                    "Found complemented cutouts",
                                    extra={
                                        "stock": tran_view.id,
                                        "source": cutout_source,
                                    },
                                )
                                break

                # --------------------------------------------
                # Gather additional data
                # --------------------------------------------

                ampelid = tran_view.id
                summary = summary_table.loc[tran_view.id]
                ra = summary["lsst_obj_ra"]
                dec = summary["lsst_obj_dec"]

                title = f"{self.titleprefix}: {name!r}-{ampelid!r} @ RA {ra:.3f} Dec {dec:.3f}"

                tnsname = None
                if (
                    isinstance(tran_view.extra, dict)
                    and "TNSReports" in tran_view.extra
                ):
                    tnsname = next(iter(tran_view.extra["TNSReports"])).get(
                        "objname", None
                    )

                # --------------------------------------------
                # Make plot
                # --------------------------------------------

                fig, _axes = fig_from_fluxtable(
                    name,
                    str(ampelid),
                    ra,
                    dec,
                    snr=self.min_snr,
                    fluxtable=table,
                    position_table=table,
                    nuclear_filter_res=nuclear_filter_res,
                    attributes=attributes,
                    photz_list=photz_list,
                    fritzlink=self.fritzlink,
                    tnsname=tnsname,
                    z=z,
                    cutouts=cutouts,
                    finder_matches=[],
                    title=title,
                )
                if passed:
                    passed_pdf.savefig(fig)
                    n_passed += 1
                else:
                    failed_pdf.savefig(fig)
                    n_failed += 1
                if self.save_png:
                    plt.savefig(self._out_dir / f"{tran_view.id}.png")
                plt.close(fig)

                n_iter += 1
