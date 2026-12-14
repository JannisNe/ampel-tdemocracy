from collections.abc import Generator
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table
from astropy.time import Time
from matplotlib import pyplot as plt

from ampel.abstract.AbsPhotoT3Unit import AbsPhotoT3Unit
from ampel.abstract.AbsT3Unit import T
from ampel.struct.T3Store import T3Store
from ampel.struct.UnitResult import UnitResult
from ampel.tdemocracy.util.nightsum import get_obs_log
from ampel.types import T3Send, UBson


class T3NuclearFilterRate(AbsPhotoT3Unit):
    #: output directory
    out_dir: str

    #: constraints on observations times
    observation_time_min: str
    observation_time_max: str

    def post_init(self):
        self._out_dir = Path(self.out_dir)
        self._out_dir.mkdir(parents=True, exist_ok=True)

        self._observation_time_min = Time(self.observation_time_min)
        self._observation_time_max = Time(self.observation_time_max)

    def process(
        self,
        gen: Generator[T, T3Send, None],
        t3s: T3Store,
    ) -> UBson | UnitResult:
        # gather the last diaSource, i.e. the triggering alert per T1 state
        rows = []
        for view in gen:
            if (t1s := view.t1) is None:
                raise ValueError("No T1 available")
            if (t0s := view.t0) is None:
                raise ValueError("No T0 available")
            stock = view.id
            for t1 in t1s:
                times = [
                    dp["body"]["midpointMjdTai"]
                    for dp in t0s
                    if (dp["id"] in t1["dps"]) and ("LSST_DP" in dp["tag"])
                ]
                latest_time = max(times)
                rows.append((stock, latest_time))
        latest_times = pd.DataFrame(rows, columns=["stock", "latest_mjd"])

        summary_doc = t3s.get_mandatory_view("T3NuclearFilterSummaryTable")
        summary_table = Table(summary_doc.body).to_pandas().set_index("stock_id")

        # assess alerts per time and area
        obs = get_obs_log(self._observation_time_min, self._observation_time_max)
        obs["ddf"] = obs["observation_reason"].str.startswith("ddf")
        science_obs = obs[obs.science]

        # associate observation to alert
        for i, r in latest_times.iterrows():
            obs_time_mask = (r["latest_mjd"] >= science_obs["obs_start_mjd"]) & (
                r["latest_mjd"] <= science_obs["obs_end_mjd"]
            )
            assert sum(obs_time_mask) == 1, f"{sum(obs_time_mask)} observations found!"
            obs_id = obs_time_mask.index[obs_time_mask][0]
            latest_times.loc[i, "ddf"] = science_obs.loc[obs_id, "ddf"]
            latest_times.loc[i, "night"] = science_obs.loc[obs_id, "dayObs"]

        # area per night
        passed_stocks = summary_table.index[summary_table.passed.astype(bool)]
        passed_latest_times = latest_times[latest_times["stock"].isin(passed_stocks)]
        per_night_info = {}
        for n in science_obs.dayObs.unique():
            nn = [
                ((science_obs["dayObs"] == n) & m).sum() * 9.6
                for m in [science_obs.ddf, ~science_obs.ddf]
            ] + list(
                np.array(
                    [
                        (
                            ((passed_latest_times["night"] == n) & m).sum(),
                            len(
                                passed_latest_times.loc[
                                    (passed_latest_times["night"] == n) & m, "stock"
                                ].unique()
                            ),
                        )
                        for m in [passed_latest_times.ddf, ~passed_latest_times.ddf]
                    ]
                ).flatten()
            )
            per_night_info[n] = np.array(nn).flatten()
        per_night_info_df = pd.DataFrame.from_dict(
            per_night_info,
            columns=[
                "ddf_area",
                "non_ddf_area",
                "ddf_alerts",
                "ddf_objects",
                "non_ddf_alerts",
                "non_ddf_objects",
            ],
            orient="index",
        )
        for k in ["", "non_"]:
            for kk in ["alerts", "objects"]:
                per_night_info_df[f"{k}ddf_{kk}_per_area"] = (
                    per_night_info_df[f"{k}ddf_{kk}"]
                    / per_night_info_df[f"{k}ddf_area"]
                )

        night_dates = pd.to_datetime(per_night_info_df.index, format="%Y%m%d")

        for kk in ["", "_per_area"]:
            for k in ["alerts", "objects"]:
                fig, ax = plt.subplots()
                ax.bar(
                    night_dates,
                    per_night_info_df[f"non_ddf_{k}{kk}"].to_list(),
                    width=1,
                    label="non DDF",
                )
                ax.bar(
                    night_dates,
                    per_night_info_df[f"ddf_{k}{kk}"].to_list(),
                    width=1,
                    label="DDF",
                    bottom=per_night_info_df[f"non_ddf_{k}{kk}"].to_list(),
                )
                label = " per deg$^{2}$" if kk == "_per_area" else ""
                ax.set_ylabel(k.capitalize() + label)
                ax.legend()
                ax.tick_params("x", rotation=60, rotation_mode="xtick")
                fig.tight_layout()
                fig.savefig(self._out_dir / f"{k}{kk}_obs_hist.pdf")
                plt.close()
