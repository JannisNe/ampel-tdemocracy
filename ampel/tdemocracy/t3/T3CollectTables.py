from collections.abc import Generator

from tdemocracy.model import NuclearTransientReport

from ampel.abstract.AbsPhotoT3Unit import AbsPhotoT3Unit
from ampel.abstract.AbsT3Unit import T
from ampel.abstract.AbsTabulatedT2Unit import AbsTabulatedT2Unit
from ampel.struct.T3Store import T3Store
from ampel.struct.UnitResult import UnitResult
from ampel.types import T3Send, UBson


class T3CollectTables(AbsPhotoT3Unit, AbsTabulatedT2Unit):
    def process(
        self,
        gen: Generator[T, T3Send, None],
        t3s: T3Store,  # noqa: ARG002
    ) -> UBson | UnitResult:
        tables = dict()
        for tran_view in gen:
            # load stock id
            if (stock := tran_view.stock) is None:
                raise RuntimeError("No stock found")

            stock_id = stock["stock"]

            # collect T2NuclearFilter result
            t2_nuclear_filter_res = tran_view.get_latest_t2_body("T2NuclearFilter")
            if not isinstance(t2_nuclear_filter_res, dict):
                raise RuntimeError(f"No T2NuclearFilter data found for {stock_id}")
            report = NuclearTransientReport.model_validate(
                t2_nuclear_filter_res["report"]
            )

            # collect datapoints selected by T2NuclearFilter
            if tran_view.t0 is None:
                raise RuntimeError(f"No T0 data found for {stock_id}")
            dp_ids = [p.id for p in report.photometry]
            datapoints = [dp for dp in tran_view.t0 if dp["id"] in dp_ids]

            # assemble table
            flux_table = self.get_flux_table(datapoints)
            dpid_index = {
                dpid: i for i, dpid in enumerate(flux_table.iterrows(*list("id")))
            }
            sorted_datapoints = sorted(datapoints, key=lambda dp: dpid_index[dp["id"]])
            for k in ["ra", "dec", "raErr", "decErr"]:
                flux_table[k] = [dp.get(k) for dp in sorted_datapoints]
            tables[stock_id] = {k: flux_table[k].tolist() for k in flux_table.colnames}

        return tables
