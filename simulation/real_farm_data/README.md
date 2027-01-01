# Data for the real-farm calculations

Downloaded 1 January 2027.

| Data | Source | Licence |
|---|---|---|
| Block Island and Beethoven positions, hub heights, rotors | [US Wind Turbine Database](https://energy.usgs.gov/uswtdb/) (USGS, LBNL, ACP) | public domain |
| Middelgrunden positions | © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) | ODbL 1.0 (share changes under the same licence) |
| `*_wind.csv.gz`: hourly wind, 2023 to 2025, UTC | [Open-Meteo.com](https://open-meteo.com/) historical weather, based on ECMWF/Copernicus ERA5 reanalysis | CC BY 4.0 |

- **Wind is modelled, not measured at the turbine.** Each value covers a grid cell of roughly 10 to
  30 km. The Middelgrunden cell is centred about 7 km away, partly over land, so it may read low.
- Average wind is given at 10 m and 100 m; gusts only at 10 m. Directions are where wind comes from.
- Middelgrunden's hub height (64 m) and rotor (76 m) are commonly quoted figures, not from the
  source. They add up to the 102 m tip height in OpenStreetMap.
