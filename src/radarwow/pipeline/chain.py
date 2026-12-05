"""The radar-wow chain from raw NEXRAD volumes to hourly rain totals on a 1 km grid.

Per volume: melting layer from QVPs (tracked, with the HRRR 0 C height as prior) -> brightband VPR correction
(Zhang & Qi 2010) -> for the lowest ``n_tilts`` tilts: beam blockage and NEXRAD dB correction (Bech et al. 2003,
Fulton et al. 1998; optional), KDP (Vulpiani et al. 2012), ZPHI attenuation with drop-size-adaptive alpha
(Wang et al. 2019), synthetic rain rate (Zhang et al. 2020) -> hybrid scan (lowest tilt < 50 % blocked) ->
1 km Cartesian grid. Hourly totals follow storm motion (Anagnostou & Krajewski 1999).

This is the configuration verified in radarwow-verify notebooks 01-06. Sources: NEXRAD (S band, US; 0 C height from
HRRR), the Finnish Meteorological Institute (C band, ODIM HDF5) and IDEAM Colombia (C band, IRIS one sweep per file);
outside the US the 0 C prior comes from pressure-level temperatures (`radarwow.verify.pressure_level_freezing_level`,
falling back to the 2 m temperature where the archive has none). The drop-size-adaptive alpha is an S-band method; other bands use the band
default alpha and PHIDP-span rule. Rates are 0 where there is no echo and
NaN where no tilt gives a valid rain estimate (above the melting layer, or blocked on every tilt).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import xarray as xr


def hourly_totals(site: str, start, end, cache_dir: str | None = None, n_tilts: int = 3, blockage: bool = True,
                  max_km: float = 150.0, res_km: float = 1.0, min_valid_minutes: float = 48.0, source: str = "nexrad",
                  rate: str = "synthetic", beamwidth_deg: float | None = None, clutter_map=None, qc: bool = False) -> xr.Dataset:
    """Hourly rain (mm) for every full hour in [start, end) from NEXRAD ``site``; cached as netCDF in ``cache_dir``.

    ``source``: "nexrad", "fmi", "ideam" (Colombia, IRIS one sweep per file), "mosdac" (ISRO radars, e.g. site
    "TERLS"; needs a MOSDAC login) "dwd" (German radars, e.g. "fld", from files harvested with radarwow-verify/scripts/dwd_fetch.py) or "opera" (any of the ~150 OPERA radars, e.g. "nldhl", from files of the OPERA
    open archive already in ``cache_dir``/opera; volumes without PHIDP fall back to Z-R, counted in the attributes); ``rate``: "synthetic" or "marshall_palmer".
    ``clutter_map``: a `radarwow.qc.ClutterMap` (or the path of a saved one) masked out of every volume first.
    ``qc``: also remove interference spikes, thin radial lines (emitters, sun) and speckle from every sweep
    (`radarwow.mosaic.default_qc`); recommended for networks whose volumes come without dual-pol QC (OPERA).
    Returns a Dataset with RAIN (time, y, x), coordinates x/y (km east/north of the radar) and lat/lon, and the
    per-volume ALPHA used for R(A); attrs hold the radar position.
    """
    from radarwow.attenuation import Testud2000ZPHI
    from radarwow.classification import MeltingLayerTracker, melting_layer_from_volume
    from radarwow.core import dwd_files, fmi_aws_files, ideam_aws_files, load_band, mosdac_files, nexrad_aws_files, open_volume, opera_files
    from radarwow.estimation import (ADAPTIVE_MIN_DPHI, Bech2003BeamBlockage, SyntheticRainRate, ZDRSlopeAlpha, ZhangQi2010VPR,
                                     ZRRelation, advection_accumulate, below_melting_layer, copernicus_dem, fulton1998_correction_db,
                                     hybrid_scan, polar_to_cartesian, to_fixed_azimuths, unique_tilts)
    from radarwow.estimation.vpr import beam_height_km
    from radarwow.kdp import Vulpiani2012KDP
    from radarwow.verify import hrrr_freezing_level, pressure_level_freezing_level

    band = {"nexrad": "S", "fmi": "C", "ideam": "C", "mosdac": "S" if site in ("Cherrapunji", "SHAR") else "C", "opera": None, "dwd": "C"}[source]
    beamwidth_deg = beamwidth_deg or {"nexrad": 0.95, "fmi": 1.0, "ideam": 1.0, "mosdac": 1.0, "opera": 1.0, "dwd": 1.0}[source]
    find = {"nexrad": nexrad_aws_files, "fmi": fmi_aws_files, "ideam": ideam_aws_files, "mosdac": mosdac_files,
            "opera": lambda s, a, b, cache_dir=None: opera_files(s, a, b, root=cache_dir),
            "dwd": lambda s, a, b, cache_dir=None: dwd_files(s, a, b, root=cache_dir)}[source]
    fz_model = hrrr_freezing_level if source == "nexrad" else pressure_level_freezing_level

    if isinstance(clutter_map, (str, os.PathLike)):
        from radarwow.qc import ClutterMap

        clutter_map = ClutterMap.load(str(clutter_map))
    start, end = pd.Timestamp(start).floor("h"), pd.Timestamp(end).ceil("h")
    cache_dir = cache_dir or os.path.expanduser("~/.cache/radarwow")
    out_nc = os.path.join(cache_dir, "pipeline", f"{site}_{start:%Y%m%d%H}_{end:%Y%m%d%H}_t{n_tilts}{'b' if blockage else ''}{'c' if clutter_map is not None else ''}{'q' if qc else ''}_{rate}_v2.nc")
    if os.path.exists(out_nc):
        return xr.open_dataset(out_nc).load()

    files = find(site, start - pd.Timedelta(minutes=15), end + pd.Timedelta(minutes=5), cache_dir=f"{cache_dir}/{source}")
    dt0 = open_volume(files[0][1], band=band)
    band = band or dt0.attrs.get("radarwow_band") or "C"  # OPERA: band from the data (wavelength in the ODIM files)
    lat0, lon0, alt = (float(dt0[k].values) for k in ("latitude", "longitude", "altitude"))
    bb = (Bech2003BeamBlockage(dem=copernicus_dem(lat0, lon0, max_km + 10, f"{cache_dir}/dem"), site=(lat0, lon0, alt),
                               beamwidth_deg=beamwidth_deg) if blockage else None)
    band_cfg = load_band(band)
    tracker, alpha_est, fz_cache = MeltingLayerTracker(), ZDRSlopeAlpha(), {}
    zr_fallback = 0  # volumes without PHIDP (many OPERA countries send reflectivity only): rate from Z-R
    scans, alphas = [], []
    grid, height, blk = None, None, None
    for t, f in files:
        try:
            dt = open_volume(f, band=band)
        except Exception:  # noqa: BLE001 - damaged archive file
            continue
        if clutter_map is not None:
            dt = clutter_map.apply_volume(dt)
        if qc:
            from radarwow.mosaic import default_qc

            attrs = dict(dt.attrs)
            dt = xr.DataTree.from_dict({"/": dt.to_dataset(), **{n: (default_qc(c.to_dataset(), band=band) if n.startswith("sweep") else c.to_dataset())
                                                                 for n, c in dt.children.items()}})
            dt.attrs.update(attrs)
        hr = pd.Timestamp(t).round("h")
        if hr not in fz_cache:
            fz_cache[hr] = ((hrrr_freezing_level(hr, lat0, lon0, f"{cache_dir}/hrrr", max_km) if source == "nexrad"
                             else fz_model(hr, lat0, lon0, f"{cache_dir}/openmeteo")) - alt) / 1e3
        ml, _ = melting_layer_from_volume(dt)
        use, _ = tracker.update(t, ml, prior_top_km=fz_cache[hr])
        mlb = use.bottom_km if use else fz_cache[hr] - 0.5
        vdt = ZhangQi2010VPR(freezing_level_km=fz_cache[hr])(dt)
        fields, cbbs, heights = [], [], []
        for i, (el, name) in enumerate(unique_tilts(vdt)[:n_tilts]):
            ds = vdt[name].to_dataset()
            ds = ds.isel(range=ds["range"].values <= (max_km + 2) * 1e3)
            if bb is not None:
                ds = bb(ds, band=band)
                cbb = ds["CBB"].values
                corr = fulton1998_correction_db(cbb)
            else:
                cbb, corr = np.zeros(ds["DBZH"].shape), np.zeros(ds["DBZH"].shape)
            below = below_melting_layer(ds, ml_bottom_km=mlb)
            if i == 0:
                if band == "S" and "ZDR" in ds:
                    alpha, _ = alpha_est.update(t, ds, mask=below & (cbb < 0.1))
                else:
                    alpha = band_cfg["zphi_alpha"]
                alphas.append((pd.Timestamp(t), alpha))
            dsc = ds.assign(DBZH=ds["DBZH_VPR"] + np.nan_to_num(corr))
            no_phase = "PHIDP" not in dsc or not np.isfinite(dsc["PHIDP"].values).any()
            if i == 0 and no_phase and rate != "marshall_palmer":
                zr_fallback += 1
            if rate == "marshall_palmer" or no_phase:
                r = ZRRelation(preset="marshall_palmer", z_max_dbz=53)(dsc, band=band)["RATE_Z"]
            else:
                cfg = band_cfg.override(zphi_alpha=alpha, ra_min_dphi=ADAPTIVE_MIN_DPHI) if band == "S" else band_cfg
                r = SyntheticRainRate(temperature_c=15)(Testud2000ZPHI()(Vulpiani2012KDP()(dsc, band=band), band=cfg), band=cfg)["RATE"]
            r = r.copy(data=np.where(below & np.isfinite(corr), np.nan_to_num(r.values), np.nan))
            cart = polar_to_cartesian(to_fixed_azimuths(r), el, max_km=max_km, res_km=res_km)
            grid = cart if grid is None else grid
            fields.append(cart.values)
            cbbs.append(polar_to_cartesian(to_fixed_azimuths(r.copy(data=cbb)), el, max_km=max_km, res_km=res_km).values)
            if height is None:
                hb = np.broadcast_to(beam_height_km(ds["range"].values, el), r.shape)
                heights.append(polar_to_cartesian(to_fixed_azimuths(r.copy(data=hb)), el, max_km=max_km, res_km=res_km).values)
        field, idx = hybrid_scan(list(zip(fields, cbbs)))
        if height is None:  # beam height and blockage of the tilt the hybrid scan uses (from the first volume)
            pick = lambda arrs: np.choose(np.clip(idx, 0, None), arrs, mode="clip")  # noqa: E731
            height = np.where(idx >= 0, pick(heights), np.nan)
            blk = np.where(idx >= 0, pick(cbbs), np.nan)
        scans.append((t, grid.copy(data=field.astype("float32"))))
    hours = pd.date_range(start, end, freq="h")[:-1]
    rain = []
    for h in hours:
        acc = advection_accumulate(scans, h, h + pd.Timedelta(hours=1))
        rain.append(np.where(acc["VALID_MINUTES"].values >= min_valid_minutes, acc["ACCUM"].values, np.nan))
    xx, yy = np.meshgrid(grid["x"].values, grid["y"].values)
    rain_ds = xr.Dataset(
        {"RAIN": (("time", "y", "x"), np.array(rain, dtype="float32"), {"units": "mm", "long_name": "rain in the hour starting at time"}),
         "ALPHA": (("volume_time",), np.array([a for _, a in alphas], dtype="float32")),
         "HEIGHT": (("y", "x"), height.astype("float32"), {"units": "km", "long_name": "beam-centre height above the radar of the tilt used"}),
         "BLOCKAGE": (("y", "x"), blk.astype("float32"), {"long_name": "cumulative beam blockage fraction of the tilt used"})},
        coords={"time": hours, "y": grid["y"].values, "x": grid["x"].values, "volume_time": [t for t, _ in alphas],
                "lat": (("y", "x"), lat0 + yy / 111.2), "lon": (("y", "x"), lon0 + xx / (111.2 * np.cos(np.deg2rad(lat0))))},
        attrs={"site": site, "source": source, "band": band, "rate": rate, "radar_lat": lat0, "radar_lon": lon0, "radar_alt_m": alt, "n_tilts": n_tilts, "blockage": int(blockage),
               "chain": "QVP ML -> VPR -> blockage/hybrid scan -> KDP -> ZPHI (adaptive alpha) -> synthetic rate -> advection totals",
               "zr_fallback_volumes": zr_fallback, "volumes": len(alphas)})
    os.makedirs(os.path.dirname(out_nc), exist_ok=True)
    rain_ds.to_netcdf(out_nc)
    return rain_ds
