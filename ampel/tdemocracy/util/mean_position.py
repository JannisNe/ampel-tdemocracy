from collections.abc import Sequence

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord


def calculate_mean_position(
    ra: Sequence[float],
    dec: Sequence[float],
    ra_err: Sequence[float],
    dec_err: Sequence[float],
    ra_dec_cov: Sequence[float],
) -> tuple[float, float, float, float, float]:
    #   mirror what the Rubin pipeline does here:
    #   https://github.com/lsst/meas_base/blob/a44f29b7aada396c2c0e610bc5c534893687968c/python/lsst/meas/base/diaCalculationPlugins.py#L578-L702
    #   i.e. take the errors and covariances into account when weighting positions,
    #   and inflate errors such that chi2/DoF = 1.

    coords = SkyCoord(
        *np.array(list(zip(ra, dec, strict=False))).T,
        unit="deg",
    )

    n_src = len(ra)

    s = np.zeros(3)
    c = np.zeros(3)
    for p in coords.represent_as("cartesian"):
        a = np.array(p.get_xyz().value) - c
        t = s + a
        c = (t - s) - a
        s = t
    s /= len(coords)
    unweighted_mean_pos = SkyCoord(*s, representation_type="cartesian")
    unweighted_mean_pos.representation_type = "spherical"

    ra_err = np.array(ra_err)
    dec_err = np.array(dec_err)
    cov = np.array(ra_dec_cov)
    finite_diag = (np.isfinite(ra_err) & (ra_err > 0)) & (
        np.isfinite(dec_err) & (dec_err > 0)
    )
    n_diag = int(finite_diag.sum())

    # Tangent-plane offsets from the unweighted mean reference,
    # in degrees (arc-length east, north).
    offsets = unweighted_mean_pos.spherical_offsets_to(coords)
    offsets = np.array([o.to_value("deg") for o in offsets]).T * u.deg

    ave_coord = unweighted_mean_pos
    var_ra = np.nan
    var_dec = np.nan
    ra_dec_cov = np.nan

    if n_diag >= 1:
        # Weighted-mean path: include only sources with finite
        # per-source coordinate errors.
        idx = np.where(finite_diag)[0]
        sigma_ra_sq = ra_err[idx] ** 2
        sigma_dec_sq = dec_err[idx] ** 2
        # Use full 2x2 weights only when every included source
        # has a finite ra_dec_Cov; otherwise use diagonal weights
        # for all of them and emit NaN for the output covariance.
        have_full_cov = bool(np.isfinite(cov[idx]).all())

        C = np.zeros((n_diag, 2, 2), dtype=np.float64)
        C[:, 0, 0] = sigma_ra_sq
        C[:, 1, 1] = sigma_dec_sq
        if have_full_cov:
            C[:, 0, 1] = cov[idx]
            C[:, 1, 0] = cov[idx]
        try:
            W = np.linalg.inv(C)
        except np.linalg.LinAlgError:
            # Singular per-source covariance: drop off-diagonal
            # and retry with diagonal weights only.
            have_full_cov = False
            C[:, 0, 1] = 0.0
            C[:, 1, 0] = 0.0
            W = np.linalg.inv(C)

        W_sum = W.sum(axis=0)
        C_formal = np.linalg.inv(W_sum)

        # Weighted-mean tangent-plane offset from the unweighted
        # reference: mu_offset = (sum W_i)^-1 (sum W_i r_i).  Then
        # apply that offset to the unweighted mean to get the
        # weighted spherical mean.
        mu_offset = (
            C_formal @ np.einsum("nij,nj->i", W, offsets.to_value("deg")[idx]) * u.deg
        )
        ave_coord = unweighted_mean_pos.spherical_offsets_by(*mu_offset)

        var_ra_formal = float(C_formal[0, 0])
        var_dec_formal = float(C_formal[1, 1])
        cov_formal = float(C_formal[0, 1]) if have_full_cov else np.nan

        if n_diag == 1:
            # Single included source: pass its own 2x2 covariance through.
            var_ra = var_ra_formal
            var_dec = var_dec_formal
            ra_dec_cov = cov_formal
        else:
            # Inflate the variance if the reduced chi**2 fit of the
            # diaSource coordinates is greater than 1, to account for
            # scatter.
            residuals = (offsets[idx] - mu_offset).to_value("deg")
            if have_full_cov:
                # Vectorized Σₙ rₙᵀ Wₙ rₙ (r = residuals).
                chi2_val = float(np.einsum("ni,nij,nj->", residuals, W, residuals))
            else:
                chi2_val = float(
                    np.sum(
                        residuals[:, 0] ** 2 / sigma_ra_sq
                        + residuals[:, 1] ** 2 / sigma_dec_sq
                    )
                )
            dof = 2 * (n_diag - 1)
            scale = max(1.0, chi2_val / dof)
            var_ra = var_ra_formal * scale
            var_dec = var_dec_formal * scale
            ra_dec_cov = cov_formal * scale if np.isfinite(cov_formal) else np.nan
    # No source has finite per-source coordinate errors.  Fall
    # back to the unweighted mean position plus the empirical
    # SEM (when N >= 2), and warn that the per-source errors
    # were not usable.
    elif n_src >= 2:
        sample_cov = np.cov(offsets, rowvar=False, ddof=1)
        sem_cov = sample_cov / n_src
        var_ra = float(sem_cov[0, 0])
        var_dec = float(sem_cov[1, 1])
        ra_dec_cov = float(sem_cov[0, 1])
        # else: nSrc == 1 with no error -- outputs stay NaN.

    return (
        ave_coord.ra.to_value("deg"),
        ave_coord.dec.to_value("deg"),
        float(np.sqrt(var_ra)) if np.isfinite(var_ra) else np.nan,
        float(np.sqrt(var_dec)) if np.isfinite(var_dec) else np.nan,
        ra_dec_cov,
    )
