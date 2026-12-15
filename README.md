# SCAI Weekly: Sandwich Club Activity Index (Italy)

Two weekly scores, published every Monday, from 7 fixed open sources:

- **SCAI-Now**: POWER (ENTSO-E load), GAS (ENTSOG industrial consumers), NO2 (Sentinel-5P over 6 industrial AOIs), PORTS (IMF PortWatch, 8 ports)
- **SCAI-Lead**: SHIPS (Suez + Gibraltar transits), STRESS (ECB CISS Italy, sign -), CURVE (ECB AAA 10y-3m)

This is not a GDP nowcast. GDP, ESI and industrial production are used only for validation.

## Run
```bash
pip install -r requirements.txt
export ENTSOE_TOKEN=...            # ENTSO-E Transparency API token
export CDSE_CLIENT_ID=...          # Copernicus Data Space OAuth client
export CDSE_CLIENT_SECRET=...
python scai_weekly.py              # or open in VS Code / Jupyter: cells are marked "# %%"
```
The first run downloads to `./data_raw/` (one CSV per source, with a `fetched_utc` stamp). A second run within 20 h, or any run with `SCAI_OFFLINE=1`, reads only the cache. If a source fails or an ID does not verify, the run halts and names the source.

The first run freezes the base parameters to `output/base_params_v1.json` (BASE_VERSION). Keep that file and `output/scai_publication_log.csv` under version control: the log is append-only.

## Outputs (`./output`)
`scai_weekly.csv`, `scai_publication_log.csv`, `validation_scorecard.csv`, `data_catalog.csv`, `chart_a_now_lead.png`, `chart_b_contributions.png`, `chart_c_ccf.png`.

## Known constraints
- The ENTSOG API serves only the last 5 years, so GAS, and with it SCAI-Now, starts in Dec 2021, with y/y from Dec 2022. The cache keeps older rows once downloaded.
- The Open-Meteo free tier is non-commercial. Copernicus processing quotas apply to NO2.
