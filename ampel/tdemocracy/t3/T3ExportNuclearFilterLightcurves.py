from collections.abc import Generator
from pathlib import Path

from astropy.table import Table

from ampel.abstract.AbsPhotoT3Unit import AbsPhotoT3Unit
from ampel.abstract.AbsT3Unit import T
from ampel.abstract.AbsTabulatedT2Unit import AbsTabulatedT2Unit
from ampel.struct.T3Store import T3Store
from ampel.struct.UnitResult import UnitResult
from ampel.types import JDict, T3Send, UBson


class T3ExportNuclearFilterLightcurves(AbsPhotoT3Unit, AbsTabulatedT2Unit):
    #: directory to save the data
    save_dir: str
    t3table_config: None | int | JDict = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._save_dir = Path(self.save_dir).expanduser()
        self._save_dir.mkdir(parents=True, exist_ok=True)

    def process(
        self,
        gen: Generator[T, T3Send, None],
        t3s: T3Store,
    ) -> UBson | UnitResult:
        t3tables = t3s.get_mandatory_view("T3CollectTables", config=self.t3table_config)
        try:
            tables = dict(t3tables.body)
        except TypeError as e:
            raise RuntimeError("No suitable T3CollectTables data found") from e

        for view in gen:
            # saving to file
            stock_id = view.stock["stock"]
            table_dict = tables[str(stock_id)]
            fn = self._save_dir / f"{stock_id}_nuclear_filter.fits"
            Table(table_dict).write(fn, overwrite=True, format="fits")
            self.logger.debug(f"Wrote {fn}")

        return
