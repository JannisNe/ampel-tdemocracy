from collections.abc import Generator

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table
from mypy.types import Sequence

from ampel.abstract.AbsPhotoT3Unit import AbsPhotoT3Unit
from ampel.abstract.AbsT3Unit import T
from ampel.struct.T3Store import T3Store
from ampel.struct.UnitResult import UnitResult
from ampel.tdemocracy.T2NuclearFilter import NuclearFilterResult
from ampel.types import T3Send, UBson


def mean_position(
    ra: Sequence[float],
    dec: Sequence[float],
    ra_err: Sequence[float],
    dec_err: Sequence[float],
) -> SkyCoord:
    coords = SkyCoord(
        ra,
        dec,
        unit="deg",
    )
    circularized_errors = np.sqrt(np.array(ra_err) ** 2 + np.array(dec_err) ** 2)
    weights = 1 / circularized_errors
    normed_weights = weights / np.sum(weights)
    mean_pos = SkyCoord((coords.represent_as("cartesian") * normed_weights).sum())
    mean_pos.representation_type = "spherical"
    return mean_pos


class T3NuclearFilterSummaryTable(AbsPhotoT3Unit):
    #: bands to include in analysis
    bands = [f"lsst{b}" for b in "ugrizy"]

    def process(
        self,
        gen: Generator[T, T3Send, None],
        t3s: T3Store,  # noqa: ARG002
    ) -> UBson | UnitResult:
        rows = []
        for tran_view in gen:
            # unpack table
            if tran_view.extra is None or not (
                table_dict := tran_view.extra.get("T3NuclearFilterIndividualTables")
            ):
                raise ValueError("No table found in extra")
            table = Table(table_dict)
            stock_id = tran_view.id

            # collect T2NuclearFilter result
            t2_nuclear_filter_res = tran_view.get_latest_t2_body("T2NuclearFilter")
            if not isinstance(t2_nuclear_filter_res, dict):
                raise RuntimeError(f"No T2NuclearFilter data found for {stock_id!r}")
            nf_res = NuclearFilterResult.model_validate(t2_nuclear_filter_res)
            mean_pos = nf_res.report.mean_position
            mean_pos_coord = SkyCoord(
                mean_pos.mean_ra,
                mean_pos.mean_dec,
                unit="deg",
            )

            # get LSST_OBJ
            if tran_view.t0 is None:
                raise RuntimeError(f"No T0 found for {stock_id!r}")
            lsst_objs = [
                dp
                for dp in tran_view.t0
                if ("diaObjectId" in dp["body"]) and ("psfFlux" not in dp["body"])
            ]
            # ampel selects the diaObject with the most sources
            lsst_obj = sorted(lsst_objs, key=lambda x: x["body"]["nDiaSources"])[-1]
            obj_pos = SkyCoord(
                lsst_obj["body"]["ra"], lsst_obj["body"]["dec"], unit="deg"
            )

            # calculate separation between bands
            selm = table["selected"]
            band_separations = []
            band_scatter = []
            for f in self.bands:
                m = table["band"] == f
                if any(bandm := (m & selm)) and any(nbandm := ~m & selm):
                    # separation between band mean and other bands mean
                    band_table = table[bandm]
                    band_mean_pos = mean_position(
                        band_table["ra"],
                        band_table["dec"],
                        band_table["raErr"],
                        band_table["decErr"],
                    )
                    not_band_table = table[nbandm]
                    not_band_mean_pos = mean_position(
                        not_band_table["ra"],
                        not_band_table["dec"],
                        not_band_table["raErr"],
                        not_band_table["decErr"],
                    )
                    band_separations.append(
                        band_mean_pos.separation(not_band_mean_pos).to_value("deg")
                    )

                    # scatter per band
                    separations = (
                        SkyCoord(band_table["ra"], band_table["dec"], unit="deg")
                        .separation(band_mean_pos)
                        .to_value("deg")
                    )

                    if len(separations) > 2:
                        band_scatter.append(np.std(separations, ddof=1))
                    else:
                        band_scatter.append(np.nan)

                else:
                    band_separations.append(np.nan)
                    band_scatter.append(np.nan)

            rows.append(
                (
                    stock_id,
                    obj_pos.ra.to_value("deg"),
                    obj_pos.dec.to_value("deg"),
                    obj_pos.separation(mean_pos_coord).to_value("deg"),
                    max(table["time"]),
                    nf_res.passed,
                    mean_pos.std,
                    mean_pos.circularized_error,
                    mean_pos.n_sources,
                    *band_separations,
                    *band_scatter,
                )
            )

        summary_table = Table(
            np.array(rows),
            names=[
                "stock_id",
                "lsst_obj_ra",
                "lsst_obj_dec",
                "lsst_obj_offset",
                "latest_mjd",
                "passed",
                "std",
                "circularized_error",
                "n_sources",
            ]
            + [f"{b}_sep" for b in self.bands]
            + [f"{b}_std" for b in self.bands],
        )

        return {c: summary_table[c].tolist() for c in summary_table.colnames}
