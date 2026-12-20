# SCAI Weekly: Sandwich Club Activity Index (Italy)

Every Monday: two scores and one nowcast for Italian industrial activity, from 8 open data signals.

| # | Signal | Group | What it measures | Provider | Sign |
|---|--------|-------|------------------|----------|------|
| 1 | POWER  | Now  | Electricity demand, Italy | ENTSO-E actual total load | + |
| 2 | GAS    | Now  | Gas to large industry (no power plants, no cities) | ENTSOG point FNC-00005 | + |
| 3 | NO2    | Now  | Air pollution over 6 industrial districts | Sentinel-5P via Copernicus | + |
| 4 | HEAT   | Now  | Night-time heat at 5 big plants (steel, refining) | NASA FIRMS VIIRS 375 m | + |
| 5 | PORTS  | Now  | Import + export volume, 8 largest ports | IMF PortWatch | + |
| 6 | PRICE  | Lead | Wholesale power price, North Italy (set by gas) | ENTSO-E day-ahead | − |
| 7 | STRESS | Lead | Financial stress, Italy | ECB CISS | − |
| 8 | CURVE  | Lead | Yield curve 10y − 3m | ECB | + |

- **SCAI-Now**: activity now versus its own normal, in standard deviations (display = 50 + 10 × score).
- **SCAI-Lead**: signals that should move first. It keeps the name only if it passes the lead test.
- **IP nowcast**: industrial production y/y = a + b × Now. Two parameters, tested out of sample against "same as last published".

GDP, ESI and industrial production are never inputs. They are only used to check the score.

## Run
```bash
pip install -r requirements.txt
export ENTSOE_TOKEN=...                                  # free: transparency.entsoe.eu
export CDSE_CLIENT_ID=... CDSE_CLIENT_SECRET=...         # free: dataspace.copernicus.eu
export FIRMS_MAP_KEY=...                                 # free: firms.modaps.eosdis.nasa.gov/api
python scai_weekly.py                                    # or run cell by cell (# %%) in VS Code / Jupyter
```
Raw downloads are cached in `./data_raw/` with a `fetched_utc` stamp. `SCAI_OFFLINE=1` runs from the cache only. A failed download or an unverified ID halts the run and names the source.

The first run freezes the base to `output/base_params_v2.json`. Commit that file and `output/scai_publication_log.csv`, which is append-only.

## Reading the code
One file, 28 cells, top to bottom. Each cell prints a table or a chart. The whole index is the function `build_scores` (6 lines): weekly → y/y (weather-adjusted) → 4-week mean → z-score → equal-weight average → rescale.

## Deliberately not included
- Parking-lot car counts: they need commercial imagery under 1 m. Free Sentinel-2 is 10 m and cannot see cars.
- EU carbon auctions: an EU-wide policy price, not Italian activity.
- Eurostat imports: 6–8 weeks late. PORTS already measures trade weekly.
