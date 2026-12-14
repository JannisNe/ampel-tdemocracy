from collections.abc import Iterable

import numpy as np
from astropy.coordinates import SkyCoord
from tdemocracy.model import NuclearTransientReport

from ampel.abstract.AbsBufferComplement import AbsBufferComplement
from ampel.abstract.AbsTabulatedT2Unit import AbsTabulatedT2Unit
from ampel.content.DataPoint import DataPoint
from ampel.struct.AmpelBuffer import AmpelBuffer
from ampel.struct.T3Store import T3Store
from ampel.view.TransientView import TransientView


class T3NuclearFilterIndividualTables(AbsBufferComplement, AbsTabulatedT2Unit):
    def complement(self, it: Iterable[AmpelBuffer], t3s: T3Store) -> None:  # noqa: ARG002
        for buf in it:
            stock_id = buf["id"]

            # collect T2NuclearFilter result
            tran_view = TransientView.of(buf)
            t2_nuclear_filter_res = tran_view.get_latest_t2_body("T2NuclearFilter")
            if not isinstance(t2_nuclear_filter_res, dict):
                raise RuntimeError(f"No T2NuclearFilter data found for {stock_id!r}")
            report = NuclearTransientReport.model_validate(
                t2_nuclear_filter_res["report"]
            )

            # collect datapoints selected by T2NuclearFilter
            if tran_view.t0 is None:
                raise RuntimeError(f"No T0 data found for {stock_id!r}")
            datapoints = {
                dp["body"].get("diaSourceId")
                or dp["body"].get("diaForcedSourceId"): DataPoint(**dp)
                for dp in tran_view.t0
            }

            # assemble table
            flux_table = self.get_flux_table(datapoints.values())
            dp_ids = [p.id for p in report.photometry]
            flux_table["selected"] = [
                dp_id in dp_ids for (dp_id,) in flux_table.iterrows("id")
            ]
            for k in ["ra", "dec", "raErr", "decErr", "templateFlux", "reliability"]:
                flux_table[k] = [
                    datapoints[dp_id]["body"].get(k, np.nan)
                    for (dp_id,) in flux_table.iterrows("id")
                ]

            # calculate offset to mean position
            dp_coords = SkyCoord(flux_table["ra"], flux_table["dec"], unit="deg")
            mean_coord = SkyCoord(
                report.mean_position.mean_ra, report.mean_position.mean_dec, unit="deg"
            )
            dra_mean_pos, ddec_mean_pos = dp_coords.spherical_offsets_to(mean_coord)
            flux_table["mean_pos_dra"] = dra_mean_pos
            flux_table["mean_pos_ddec"] = ddec_mean_pos

            # calculate host offset if available
            if host := report.host:
                host_coord = SkyCoord(host.ra, host.dec, unit="deg")
                dra_host, ddec_host = dp_coords.spherical_offsets_to(host_coord)
                flux_table["host_dra"] = dra_host
                flux_table["host_ddec"] = ddec_host
                flux_table["host_sep"] = dp_coords.separation(host_coord).to_value(
                    "deg"
                )
            else:
                flux_table["host_dra"] = np.nan
                flux_table["host_ddec"] = np.nan

            # save to buffer
            payload = {k: flux_table[k].tolist() for k in flux_table.colnames}
            if "extra" not in buf or buf["extra"] is None:
                buf["extra"] = {self.__class__.__name__: payload}
            else:
                buf["extra"][self.__class__.__name__] = payload
