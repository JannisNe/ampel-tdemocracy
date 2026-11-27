import numpy as np

from ampel.lsst.alert.load.ParquetAlertLoader import ParquetAlertLoader
from ampel.tdemocracy.util.mean_position import calculate_mean_position


def test_calculate_mean_position(data_dir):
    input_data = data_dir / "lsst-alerts-2026-11-08--2026-11-09-r0.8.parquet"

    for a in ParquetAlertLoader(path=str(input_data)):
        sources = [*(a.pop("prvDiaSources") or []), a["diaSource"]]
        ra = [b["ra"] for b in sources]
        dec = [b["dec"] for b in sources]
        ra_err = [b["raErr"] for b in sources]
        dec_err = [b["decErr"] for b in sources]
        cov = [b["ra_dec_Cov"] for b in sources]
        mean_pos = calculate_mean_position(ra, dec, ra_err, dec_err, cov)

        obj = a["diaObject"]
        if obj is None:
            continue
        for v, k in zip(
            mean_pos, ["ra", "dec", "raErr", "decErr", "ra_dec_Cov"], strict=False
        ):
            np.testing.assert_allclose(obj[k], v, atol=3e-10, rtol=1e-6)
