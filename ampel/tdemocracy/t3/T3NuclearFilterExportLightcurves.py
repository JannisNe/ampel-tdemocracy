from collections.abc import Generator
from pathlib import Path

from astropy.table import Table

from ampel.abstract.AbsPhotoT3Unit import AbsPhotoT3Unit
from ampel.struct.T3Store import T3Store
from ampel.struct.UnitResult import UnitResult
from ampel.types import JDict, T3Send, UBson
from ampel.view.TransientView import TransientView


class T3NuclearFilterExportLightcurves(AbsPhotoT3Unit):
    #: directory to save the data
    save_dir: str

    #: config of T3NuclearFilterIndividualTables to use
    t3table_config: None | int | JDict = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._save_dir = Path(self.save_dir).expanduser()
        self._save_dir.mkdir(parents=True, exist_ok=True)

    def process(
        self,
        gen: Generator[TransientView, T3Send, None],
        t3s: T3Store,  # noqa: ARG002
    ) -> UBson | UnitResult:
        for view in gen:
            # unpack table
            if view.extra is None or not (
                table_dict := view.extra.get("T3NuclearFilterIndividualTables")
            ):
                raise ValueError("No table found in extra")
            # saving to file
            stock_id = view.id
            fn = self._save_dir / f"{stock_id}_nuclear_filter.fits"
            Table(table_dict).write(fn, overwrite=True, format="fits")
            self.logger.debug(f"Wrote {fn}")

        return
