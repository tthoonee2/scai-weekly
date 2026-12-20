# %% [markdown]
# # SCAI Weekly: Sandwich Club Activity Index (Italy)
#
# **What it does.** Every Monday it turns 8 open data signals into two scores and one nowcast:
# - **SCAI-Now**: how strong Italian industrial activity is now, versus its own normal (in standard deviations).
# - **SCAI-Lead**: signals that tend to move before activity (financial stress, yield curve, energy prices).
# - **IP nowcast**: Italy's industrial production y/y for the latest month, about 4 weeks before Istat/Eurostat publish it.
#
# **How to read the code.** Each cell does one step and ends by printing a table or drawing a chart.
# There are no classes and no hidden state: every function takes inputs and returns outputs.
# GDP, ESI and industrial production are never inputs. They are only used to check the score.
#
# | # | Signal  | Group | What it measures                                   | Provider                      | Sign |
# |---|---------|-------|----------------------------------------------------|-------------------------------|------|
# | 1 | POWER   | Now   | Electricity demand, Italy                          | ENTSO-E actual total load     |  +   |
# | 2 | GAS     | Now   | Gas burned by large industry (no power plants)     | ENTSOG point FNC-00005        |  +   |
# | 3 | NO2     | Now   | Air pollution over 6 industrial districts          | Sentinel-5P via Copernicus    |  +   |
# | 4 | HEAT    | Now   | Night-time heat from 5 big plants (steel, refining)| NASA FIRMS VIIRS 375 m        |  +   |
# | 5 | PORTS   | Now   | Import + export volume, 8 largest ports            | IMF PortWatch                 |  +   |
# | 6 | PRICE   | Lead  | Wholesale power price, North Italy (gas-driven)    | ENTSO-E day-ahead prices      |  -   |
# | 7 | STRESS  | Lead  | Financial stress, Italy                            | ECB CISS                      |  -   |
# | 8 | CURVE   | Lead  | Yield curve slope 10y - 3m (euro area AAA)         | ECB yield curves              |  +   |
#
# Credentials (environment variables): ENTSOE_TOKEN (POWER, PRICE), CDSE_CLIENT_ID + CDSE_CLIENT_SECRET (NO2),
# FIRMS_MAP_KEY (HEAT). All are free. Put them in .env (copy .env.example). SCAI_OFFLINE=1 runs from ./data_raw only.

# %% 1. SETTINGS (everything you might want to change is here)
import os, io, json, math, time, datetime as dt
import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
import matplotlib
import matplotlib.pyplot as plt
from xml.etree import ElementTree as ET

def load_env_file(path=".env"):
    """Read KEY=value lines from .env into the environment. Variables already set in the shell win."""
    if os.path.exists(path):
        for line in open(path):
            key, sep, value = line.strip().partition("=")
            value = value.strip().strip('"').strip("'")
            if sep and key and value and not key.startswith("#"):      # blank placeholders are ignored
                os.environ.setdefault(key.strip(), value)

load_env_file()      # keys live in .env (see .env.example), never in this file
TODAY = pd.Timestamp(os.environ.get("SCAI_TODAY", dt.date.today().isoformat()))
RELEASE = TODAY - pd.Timedelta(days=TODAY.weekday())      # the Monday we publish for
START = "2018-01-01"                                       # first date we download
RAW_DIR, OUT_DIR = "./data_raw", "./output"
OFFLINE = os.environ.get("SCAI_OFFLINE", "0") == "1"
CACHE_HOURS = 20                                           # re-runs on the same day use the cache

BASE_VERSION = "v2"                                        # bump when the base is re-estimated (max once a year)
LAUNCH = pd.Timestamp("2026-12-14")                        # base parameters are estimated with data known at this Monday
PARAMS_FILE = f"{OUT_DIR}/base_params_{BASE_VERSION}.json"
COVID = (pd.Timestamp("2020-03-01"), pd.Timestamp("2022-03-31"))   # excluded from the base: y/y effects distort it
ALT_BASE_START = pd.Timestamp("2023-01-01")                # robustness check only

HDD_BASE, CDD_BASE = 18.0, 22.0                            # heating / cooling degree-day thresholds (C)
SMOOTH_WEEKS = 4
SMOOTH_MIN_WEEKS = 3      # a 4-week mean needs >=3 real weeks (a cloudy week for NO2/HEAT should not blank a month)
STALE_DAYS = 45           # halt if a source has nothing newer than this

# One row per signal. lag = publication delay in days. how = weekly aggregation.
# tf: "logyoy" = 52-week log change; "level" = the level itself (used where a log change makes no sense).
SIGNALS = pd.DataFrame([
    # name     group   lag sign  how      min_days tf        weather_adjust
    ("POWER",  "now",   2, +1, "mean",   7, "logyoy", True),
    ("GAS",    "now",   3, +1, "sum",    7, "logyoy", True),
    ("NO2",    "now",  10, +1, "median", 3, "logyoy", True),
    ("HEAT",   "now",   5, +1, "median", 2, "logyoy", False),
    ("PORTS",  "now",  10, +1, "sum",    7, "logyoy", False),
    ("PRICE",  "lead",  1, -1, "mean",   7, "logyoy", False),
    ("STRESS", "lead",  2, -1, "mean",   3, "level",  False),  # CISS is a bounded 0-1 index: its level is the signal
    ("CURVE",  "lead",  2, +1, "mean",   3, "level",  False),  # spread can be negative (no log); theory is about the level
], columns=["name", "group", "lag", "sign", "how", "min_days", "tf", "weather_adjust"]).set_index("name")
NOW = list(SIGNALS.index[SIGNALS.group == "now"])
LEAD = list(SIGNALS.index[SIGNALS.group == "lead"])
WEATHER_LAG = 5
assert len(SIGNALS) <= 8, "keep it to 8 signals: more signals = more overfitting"

# Validation thresholds: fixed BEFORE looking at any result.
THRESH = {"a_pearson": 0.5, "b_direction": 0.60, "c_corr": 0.4, "e_corr": 0.3, "f_pc1": 0.9, "h_rmse_ratio": 1.0}
BANDS = [(1.0, "strong"), (0.5, "above norm"), (-0.5, "normal"), (-1.0, "below norm"), (-np.inf, "weak")]

# Fixed provider IDs (verified at runtime, never trusted from memory)
ENTSOE_IT = "10YIT-GRTN-----B"           # Italy, total load
ENTSOE_IT_NORTH = "10Y1001A1001A73I"     # North bidding zone: most of Italian industry, price set by gas plants
ENTSOG_POINT = ("IT-TSO-0001", "FNC-00005", "exit", "Industrial Consumers (IT)")
PORTWATCH = "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services"
PORTS = {"port387": "Genova", "port622": "La Spezia", "port1318": "Trieste", "port395": "Gioia Tauro",
         "port655": "Livorno", "port1005": "Venezia", "port1275": "Taranto", "port795": "Napoli"}
ECB_CISS = "CISS/D.IT.Z0Z.4F.EC.SS_CIN.IDX"
ECB_10Y, ECB_3M = "YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y", "YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_3M"
MILAN = (45.4642, 9.1900)

# NO2 districts: centre (lat, lon); box = +/-0.12 lat, +/-0.15 lon (~27 x 24 km, under the 30 x 30 km cap)
NO2_SITES = {"Lombardy_belt": (45.57, 9.42), "Veneto": (45.48, 11.70), "Emilia": (44.60, 10.85),
             "Porto_Marghera": (45.45, 12.24), "Taranto": (40.50, 17.20), "Priolo_Augusta": (37.17, 15.17)}
NO2_BOX, NO2_MIN_QA, NO2_MIN_COVER, NO2_MIN_SITES = (0.12, 0.15), 76, 0.5, 4   # minQa 76 = qa_value > 0.75
# HEAT plants: the 5 largest persistent industrial heat sources in Italy (steel + refineries); box +/-0.05 deg (~10 km)
HEAT_SITES = {"Taranto_steel": (40.50, 17.19), "Priolo_refining": (37.16, 15.18), "Sarroch_refinery": (39.07, 9.02),
              "Milazzo_refinery": (38.22, 15.27), "Sannazzaro_refinery": (45.09, 8.89)}
HEAT_BOX, HEAT_MIN_SITES = 0.05, 3
REF_YEAR = 2019            # each site's average 2019 level is its fixed reference, so sites can be averaged

EUROSTAT = {"GDP": ("namq_10_gdp", dict(geo="IT", na_item="B1GQ", unit="CLV_PCH_SM", s_adj="SCA", freq="Q")),
            "ESI": ("ei_bssi_m_r2", dict(geo="IT", indic="BS-ESI-I", s_adj="SA", freq="M")),
            "IP":  ("sts_inpr_m", dict(geo="IT", indic_bt="PRD", nace_r2="B-D", s_adj="CA", unit="PCH_SM", freq="M"))}

SETTINGS = dict(smooth=SMOOTH_WEEKS, now=NOW, lead=LEAD, base_excl=COVID, base_start=None)
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
print(f"Release {RELEASE.date()} | base {BASE_VERSION} | offline={OFFLINE}")
print(SIGNALS)

# %% 2. PRE-FLIGHT: are the credentials there? (fail early with one clear list)
CREDENTIALS = {"ENTSOE_TOKEN": "POWER, PRICE", "CDSE_CLIENT_ID": "NO2", "CDSE_CLIENT_SECRET": "NO2", "FIRMS_MAP_KEY": "HEAT"}
missing = {k: v for k, v in CREDENTIALS.items() if not os.environ.get(k)}
print(pd.DataFrame({"needed_for": CREDENTIALS, "set": {k: k not in missing for k in CREDENTIALS}}))
if missing and not OFFLINE:
    raise RuntimeError(f"HALT: missing credentials {list(missing)} (needed for {sorted(set(missing.values()))})")

# %% 3. SMALL TOOLBOX: stop with a named error, download once, keep a timestamped copy
def halt(source, message):
    raise RuntimeError(f"HALT [{source}]: {message}")

def http_get(url, source, **kw):
    for attempt in range(4):              # retry only "busy" answers (429/503); anything else halts at once
        r = requests.get(url, timeout=120, **kw)
        if r.status_code not in (429, 503):
            break
        time.sleep(20 * (attempt + 1))
    if r.status_code != 200:
        halt(source, f"HTTP {r.status_code} from {url.split('?')[0]}: {r.text[:200]}")
    return r

def now_utc():
    return pd.Timestamp.now("UTC").tz_localize(None).isoformat(timespec="seconds")

def cached(name, download):
    """Read ./data_raw/<name>.csv if fresh (or offline); otherwise download, merge with the old copy and save.
    Merging keeps rows a provider has dropped (ENTSOG only serves 5 years); new values win on overlap."""
    path = f"{RAW_DIR}/{name}.csv"
    if os.path.exists(path):
        old = pd.read_csv(path, parse_dates=["date"])
        age_h = (pd.Timestamp(now_utc()) - pd.Timestamp(old["fetched_utc"].iloc[0])).total_seconds() / 3600
        if OFFLINE or age_h < CACHE_HOURS:
            return old
    elif OFFLINE:
        halt(name, f"offline and no cached file {path}")
    try:
        new = download()
    except RuntimeError:
        raise
    except Exception as e:
        halt(name, f"download failed: {type(e).__name__}: {e}")
    if new is None or new.empty:
        halt(name, "download returned no rows")
    keys = [c for c in ["date", "site"] if c in new.columns]
    if os.path.exists(path):
        new = pd.concat([pd.read_csv(path, parse_dates=["date"]).drop(columns="fetched_utc"), new])
        new = new.drop_duplicates(keys, keep="last")
    new = new.sort_values(keys).reset_index(drop=True)
    new["fetched_utc"] = now_utc()
    new.to_csv(path, index=False)
    return pd.read_csv(path, parse_dates=["date"])

def periods(start, end, months):
    edges = list(pd.date_range(start, end, freq=f"{months}MS")) + [pd.Timestamp(end)]
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if a < b]

def box(lat, lon, dlat, dlon):
    return [lon - dlon, lat - dlat, lon + dlon, lat + dlat]          # west, south, east, north

def describe(name, s):
    s = s.dropna()
    return dict(signal=name, first=s.index.min().date(), last=s.index.max().date(), days=len(s))

DAILY, LOADERS = {}, {}      # DAILY[name] = clean daily data used downstream; LOADERS = how to rebuild it
print(pd.DataFrame({"raw_dir": [RAW_DIR], "cache_hours": [CACHE_HOURS]}))

# %% 4. SIGNAL 1+6: POWER (load) and PRICE (day-ahead price) from ENTSO-E
def entsoe_daily(doc_type, area, value_tag, source):
    """Download one ENTSO-E series year by year and return the daily average (Rome calendar day)."""
    token = os.environ.get("ENTSOE_TOKEN") or halt(source, "ENTSOE_TOKEN not set")
    domain = "outBiddingZone_Domain" if doc_type == "A65" else "in_Domain"
    extra = "&processType=A16" if doc_type == "A65" else f"&out_Domain={area}"
    rows = []
    for a, b in periods(START, TODAY.normalize(), 12):
        url = (f"https://web-api.tp.entsoe.eu/api?securityToken={token}&documentType={doc_type}{extra}"
               f"&{domain}={area}&periodStart={a:%Y%m%d}0000&periodEnd={b:%Y%m%d}0000")
        root = ET.fromstring(requests.get(url, timeout=120).text)
        ns = {"n": root.tag.split("}")[0].strip("{")}
        if "Acknowledgement" in root.tag:
            halt(source, f"ENTSO-E returned no data for {a.date()}: {root.findtext('.//n:Reason/n:text', namespaces=ns)}")
        got_area = root.findtext(f".//n:{domain}.mRID", namespaces=ns)
        if got_area != area:
            halt(source, f"area did not verify: asked {area}, got {got_area}")
        for period in root.iterfind(".//n:Period", ns):
            t0 = pd.Timestamp(period.findtext("n:timeInterval/n:start", namespaces=ns))
            step = pd.Timedelta(period.findtext("n:resolution", namespaces=ns)[2:].lower().replace("m", "min"))
            for p in period.iterfind("n:Point", ns):
                rows.append((t0 + (int(p.findtext("n:position", namespaces=ns)) - 1) * step,
                             float(p.findtext(f"n:{value_tag}", namespaces=ns))))
    d = pd.DataFrame(rows, columns=["ts", "value"]).drop_duplicates("ts")
    d["date"] = d["ts"].dt.tz_convert("Europe/Rome").dt.tz_localize(None).dt.normalize()
    daily = d.groupby("date")["value"].agg(["mean", "count"])
    typical = daily["count"].rolling(30, min_periods=1).median()
    daily = daily[daily["count"] >= 0.9 * typical]          # drop days with >10% of intervals missing
    return daily[["mean"]].rename(columns={"mean": "value"}).reset_index()

LOADERS["POWER"] = lambda: cached("power", lambda: entsoe_daily("A65", ENTSOE_IT, "quantity", "POWER")).set_index("date")["value"]
# A daily average price <= 0 cannot be logged, so that day is dropped (very rare in Italy).
LOADERS["PRICE"] = lambda: cached("price", lambda: entsoe_daily("A44", ENTSOE_IT_NORTH, "price.amount", "PRICE")).set_index("date")["value"].pipe(lambda s: s.where(s > 0))
DAILY["POWER"], DAILY["PRICE"] = LOADERS["POWER"](), LOADERS["PRICE"]()
print(pd.DataFrame([describe("POWER (MW)", DAILY["POWER"]), describe("PRICE (EUR/MWh)", DAILY["PRICE"])]))

# %% 5. SIGNAL 2: GAS to large industry (ENTSOG, excludes power plants and city distribution)
def download_gas():
    op, point, direction, label = ENTSOG_POINT
    check = http_get(f"https://transparency.entsog.eu/api/v1/operatorpointdirections?pointKey={point}"
                     f"&operatorKey={op}&directionKey={direction}&limit=10", "GAS").json()
    labels = {r["pointLabel"] for r in check.get("operatorpointdirections", [])}
    if label not in labels:
        halt("GAS", f"point {point} did not verify: expected '{label}', got {labels}")
    start = max(pd.Timestamp(START), TODAY.normalize() - pd.DateOffset(years=5) + pd.Timedelta(days=7))  # API keeps 5 years
    parts = []
    for a, b in periods(start, TODAY.normalize(), 12):
        js = http_get(f"https://transparency.entsog.eu/api/v1/operationalData?pointDirection={op}{point}{direction}"
                      f"&indicator=Physical%20Flow&periodType=day&timezone=CET&from={a:%Y-%m-%d}&to={b:%Y-%m-%d}&limit=-1",
                      "GAS").json()
        parts.append(pd.DataFrame(js.get("operationalData", [])))
    d = pd.concat(parts)
    if set(d["pointLabel"]) != {label} or set(d["unit"]) != {"kWh/d"}:
        halt("GAS", "rows returned are not the verified point / unit")
    d["date"] = pd.to_datetime(d["periodFrom"].str[:10])
    d = d.drop_duplicates("date", keep="last")
    return pd.DataFrame({"date": d["date"], "value": d["value"].astype(float) / 1e6, "status": d["flowStatus"]})  # GWh/day

LOADERS["GAS"] = lambda: cached("gas", download_gas).set_index("date")["value"]
DAILY["GAS"] = LOADERS["GAS"]()
print(pd.DataFrame([describe("GAS (GWh/day)", DAILY["GAS"])]))

# %% 6. SIGNAL 3: NO2 over industrial districts (Sentinel-5P OFFL, statistics computed by Copernicus, no images downloaded)
NO2_SCRIPT = """//VERSION=3
function setup(){return {input:[{bands:["NO2","dataMask"]}],
 output:[{id:"no2",bands:1,sampleType:"FLOAT32"},{id:"dataMask",bands:1}]};}
function evaluatePixel(s){return {no2:[s.NO2],dataMask:[s.dataMask]};}"""

def copernicus_token():
    cid, secret = os.environ.get("CDSE_CLIENT_ID"), os.environ.get("CDSE_CLIENT_SECRET")
    if not cid or not secret:
        halt("NO2", "CDSE_CLIENT_ID / CDSE_CLIENT_SECRET not set")
    r = requests.post("https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token",
                      data={"grant_type": "client_credentials", "client_id": cid, "client_secret": secret}, timeout=120)
    return r.json()["access_token"] if r.status_code == 200 else halt("NO2", f"login failed HTTP {r.status_code}")

def no2_daily_stats(bbox, a, b):
    body = {"input": {"bounds": {"bbox": bbox, "properties": {"crs": "http://www.opengis.net/def/crs/EPSG/0/4326"}},
                      "data": [{"type": "sentinel-5p-l2", "dataFilter": {"timeliness": "OFFL"},
                                "processing": {"minQa": NO2_MIN_QA}}]},
            "aggregation": {"timeRange": {"from": f"{a:%Y-%m-%d}T00:00:00Z", "to": f"{b:%Y-%m-%d}T00:00:00Z"},
                            "aggregationInterval": {"of": "P1D"}, "evalscript": NO2_SCRIPT, "resx": 0.05, "resy": 0.05},
            "calculations": {"default": {}}}
    r = requests.post("https://sh.dataspace.copernicus.eu/api/v1/statistics", json=body, timeout=360,
                      headers={"Authorization": f"Bearer {copernicus_token()}"})
    if r.status_code != 200:
        halt("NO2", f"statistics HTTP {r.status_code} (quota?): {r.text[:200]}")
    return r.json().get("data", [])

def download_no2():
    rows = []
    for site, (lat, lon) in NO2_SITES.items():
        bbox = box(lat, lon, *NO2_BOX)
        assert 2 * NO2_BOX[0] * 111 <= 30 and 2 * NO2_BOX[1] * 111 * math.cos(math.radians(lat)) <= 30, "box > 30 km"
        for a, b in periods(START, TODAY.normalize(), 6):
            for day in no2_daily_stats(bbox, a, b):
                st = day["outputs"]["no2"]["bands"]["B0"]["stats"]
                n, empty = st.get("sampleCount", 0), st.get("noDataCount", 0)
                rows.append((day["interval"]["from"][:10], site, st.get("mean"), (n - empty) / n if n else 0.0))
    d = pd.DataFrame(rows, columns=["date", "site", "value", "cover"])
    d["date"] = pd.to_datetime(d["date"])
    return d

def no2_table(raw):
    """date x site table of usable days: enough clear pixels and a positive column (<= 0 is retrieval noise)."""
    ok = raw[(raw["cover"] >= NO2_MIN_COVER) & (raw["value"] > 0)]
    return ok.pivot_table(index="date", columns="site", values="value").reindex(columns=list(NO2_SITES))

LOADERS["NO2"] = lambda: no2_table(cached("no2", download_no2))
DAILY["NO2"] = LOADERS["NO2"]()
print(pd.DataFrame([describe(s, DAILY["NO2"][s]) for s in NO2_SITES]))

# %% 7. SIGNAL 4: HEAT from big plants (NASA FIRMS, VIIRS 375 m night-time hot spots)
# Why night only: daytime detections mix in sunlight glint and farm fires; industrial flares/furnaces burn all night.
# Why it is useful: fire radiative power (MW) at steelworks and refinery flares moves with throughput.
def firms_source_end(key, product):
    r = http_get(f"https://firms.modaps.eosdis.nasa.gov/api/data_availability/csv/{key}/{product}", "HEAT")
    t = pd.read_csv(io.StringIO(r.text))
    if t.empty or product not in set(t["data_id"]):
        halt("HEAT", f"FIRMS product {product} did not verify")
    return pd.Timestamp(t.loc[t["data_id"] == product, "max_date"].iloc[0])

def download_heat():
    key = os.environ.get("FIRMS_MAP_KEY") or halt("HEAT", "FIRMS_MAP_KEY not set")
    sp_end = firms_source_end(key, "VIIRS_SNPP_SP")           # science-quality archive ends here; near-real-time after
    italy = "6.5,36.5,18.6,47.1"
    parts, day = [], pd.Timestamp(START)
    while day <= TODAY.normalize():
        product = "VIIRS_SNPP_SP" if day <= sp_end else "VIIRS_SNPP_NRT"
        r = http_get(f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{product}/{italy}/5/{day:%Y-%m-%d}", "HEAT")
        if r.text.strip() and not r.text.startswith("acq_date"):
            halt("HEAT", f"FIRMS error: {r.text[:150]}")
        parts.append(pd.read_csv(io.StringIO(r.text)))
        day += pd.Timedelta(days=5)
    hot = pd.concat(parts)
    hot = hot[hot["daynight"] == "N"]
    rows = []
    for site, (lat, lon) in HEAT_SITES.items():
        inside = hot[(hot["latitude"].sub(lat).abs() <= HEAT_BOX) & (hot["longitude"].sub(lon).abs() <= HEAT_BOX)]
        frp = inside.groupby("acq_date")["frp"].sum()
        rows += [(d, site, v) for d, v in frp.items()]
    d = pd.DataFrame(rows, columns=["date", "site", "value"])
    d["date"] = pd.to_datetime(d["date"])
    return d

def heat_table(raw):
    """date x site table of night FRP (MW). A day with no detection is missing (could be cloud), not zero."""
    return raw.pivot_table(index="date", columns="site", values="value").reindex(columns=list(HEAT_SITES))

LOADERS["HEAT"] = lambda: heat_table(cached("heat", download_heat))
DAILY["HEAT"] = LOADERS["HEAT"]()
print(pd.DataFrame([describe(s, DAILY["HEAT"][s]) for s in HEAT_SITES]))

# %% 8. SIGNAL 5: PORTS, import + export volume at the 8 largest Italian ports (IMF PortWatch)
def portwatch_query(layer, where, fields):
    rows, offset = [], 0
    while True:
        js = http_get(f"{PORTWATCH}/{layer}/FeatureServer/0/query", "PORTS", params={
            "where": where, "outFields": fields, "orderByFields": "ObjectId",
            "resultOffset": offset, "resultRecordCount": 1000, "f": "json"}).json()
        if "error" in js:
            halt("PORTS", f"PortWatch error {js['error']}")
        page = [f["attributes"] for f in js.get("features", [])]
        rows += page
        offset += len(page)
        if not page or not js.get("exceededTransferLimit"):
            return pd.DataFrame(rows)

def download_ports():
    ids = "portid IN (" + ",".join(f"'{p}'" for p in PORTS) + ")"
    names = portwatch_query("PortWatch_ports_database", ids, "portid,portname").set_index("portid")["portname"]
    wrong = {p: names.get(p) for p, n in PORTS.items() if n.lower() not in str(names.get(p, "")).lower()}
    if wrong:
        halt("PORTS", f"port IDs did not verify: {wrong}")
    d = portwatch_query("Daily_Ports_Data", f"{ids} AND date >= '{START}'", "date,portid,import,export")
    return pd.DataFrame({"date": pd.to_datetime(d["date"]), "site": d["portid"], "value": d["import"] + d["export"]})

def ports_daily(raw):
    """Daily total over the 8 ports; a day with any port missing is left empty (no partial sums)."""
    table = raw.pivot_table(index="date", columns="site", values="value").reindex(columns=list(PORTS))
    return table.sum(axis=1, min_count=len(PORTS))

LOADERS["PORTS"] = lambda: ports_daily(cached("ports", download_ports))
DAILY["PORTS"] = LOADERS["PORTS"]()
print(pd.DataFrame([describe("PORTS (tonnes/day)", DAILY["PORTS"])]))

# %% 9. SIGNAL 7+8: STRESS (CISS Italy) and CURVE (10y - 3m), ECB Data Portal
def ecb(key, source, must_contain):
    r = http_get(f"https://data-api.ecb.europa.eu/service/data/{key}?format=csvdata&startPeriod={START}", source)
    d = pd.read_csv(io.StringIO(r.text))
    title = str(d["TITLE_COMPL"].iloc[0]) if len(d) else ""
    if d.empty or d["KEY"].iloc[0] != key.replace("/", ".") or not all(w.lower() in title.lower() for w in must_contain):
        halt(source, f"series {key} did not verify (title: {title[:80]})")
    d = d.dropna(subset=["OBS_VALUE"])
    return pd.Series(d["OBS_VALUE"].values, index=pd.to_datetime(d["TIME_PERIOD"]))

def download_curve():
    spread = (ecb(ECB_10Y, "CURVE", ["Euro area", "triple A"]) - ecb(ECB_3M, "CURVE", ["Euro area", "triple A"])).dropna()
    return pd.DataFrame({"date": spread.index, "value": spread.values})

LOADERS["STRESS"] = lambda: cached("stress", lambda: ecb(ECB_CISS, "STRESS", ["Italy", "CISS"]).rename("value").rename_axis("date").reset_index()).set_index("date")["value"]
LOADERS["CURVE"] = lambda: cached("curve", download_curve).set_index("date")["value"]
DAILY["STRESS"], DAILY["CURVE"] = LOADERS["STRESS"](), LOADERS["CURVE"]()
print(pd.DataFrame([describe("STRESS (0-1)", DAILY["STRESS"]), describe("CURVE (pp)", DAILY["CURVE"])]))

# %% 10. CONTROL: Milan temperature (Open-Meteo ERA5), used only to remove weather from POWER, GAS, NO2
def download_temp():
    js = http_get(f"https://archive-api.open-meteo.com/v1/archive?latitude={MILAN[0]}&longitude={MILAN[1]}"
                  f"&start_date={START}&end_date={(TODAY - pd.Timedelta(days=2)).date()}"
                  "&daily=temperature_2m_mean&models=era5&timezone=Europe%2FRome", "TEMP").json()
    if js.get("error"):
        halt("TEMP", js.get("reason"))
    return pd.DataFrame({"date": pd.to_datetime(js["daily"]["time"]), "value": js["daily"]["temperature_2m_mean"]}).dropna()

LOADERS["TEMP"] = lambda: cached("temp", download_temp).set_index("date")["value"]
DAILY["TEMP"] = LOADERS["TEMP"]()
print(pd.DataFrame([describe("TEMP (C)", DAILY["TEMP"])]))

# %% 11. VALIDATION ONLY: GDP, ESI, industrial production (Eurostat). These never enter the score.
def download_eurostat(name):
    code, filters = EUROSTAT[name]
    js = http_get(f"https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{code}", name, params=filters).json()
    for dim, val in filters.items():
        if list(js["dimension"][dim]["category"]["index"]) != [val]:
            halt(name, f"{code}: dimension {dim} did not verify")
    when = {v: k for k, v in js["dimension"]["time"]["category"]["index"].items()}
    obs = {when[int(i)]: v for i, v in js["value"].items()}
    return pd.DataFrame({"date": pd.PeriodIndex(list(obs), freq=filters["freq"]).to_timestamp(), "value": list(obs.values())})

CHECK = {n: cached(n.lower(), lambda n=n: download_eurostat(n)).set_index("date")["value"] for n in EUROSTAT}
assert not set(CHECK) & set(SIGNALS.index), "validation series must not be signals"
print(pd.DataFrame([describe(n, s) for n, s in CHECK.items()]))

# %% 12. DATA CHECK: dates, frequency, freshness (assert sorted, no duplicates, last observation in window)
rows = []
for name, d in DAILY.items():
    idx = d.index
    assert idx.is_monotonic_increasing and not idx.duplicated().any(), f"{name}: unsorted or duplicate dates"
    last = (d.dropna(how="all") if isinstance(d, pd.DataFrame) else d.dropna()).index.max()
    lag = WEATHER_LAG if name == "TEMP" else SIGNALS.loc[name, "lag"]
    if (RELEASE - last).days > STALE_DAYS:
        halt(name, f"last observation {last.date()} is more than {STALE_DAYS} days before {RELEASE.date()}")
    rows.append(dict(series=name, first=idx.min().date(), last=last.date(), frequency="daily", lag_days=lag))
print(pd.DataFrame(rows).set_index("series"))

# %% 13. DATA CATALOG (who, what, licence)
CATALOG = pd.DataFrame([
    ("POWER", f"ENTSO-E A65/A16 {ENTSOE_IT}", "daily", "2d", "+", "Electricity use tracks factory and office activity", "ENTSO-E: free reuse, attribution", "Actual Total Load"),
    ("GAS", "ENTSOG IT-TSO-0001 FNC-00005 exit, Physical Flow", "daily", "3d", "+", "Gas to large industry only (power plants = FNC-00006, cities = DIS-00005, excluded)", "ENTSOG: free reuse, attribution", "provisional, revised"),
    ("NO2", f"Copernicus CDSE Statistical API, S5P L2 NO2 OFFL, minQa {NO2_MIN_QA}", "daily->weekly median", "10d", "+", "Combustion over 6 industrial districts", "Copernicus free & open; CDSE QUOTAS apply", "S5P OFFL v1/v2 as served"),
    ("HEAT", "NASA FIRMS VIIRS_SNPP_SP + VIIRS_SNPP_NRT, night FRP, 5 plants", "daily->weekly median", "5d", "+", "Furnace/flare heat at steel and refining plants", "NASA open data, no restriction, attribution requested", "SP archive + NRT recent"),
    ("PORTS", "IMF PortWatch Daily_Ports_Data import+export, 8 ports", "daily->weekly sum", "10d", "+", "Goods trade through Italy's main ports", "IMF PortWatch: attribution; check terms for commercial use", "AIS estimates, re-estimated"),
    ("PRICE", f"ENTSO-E A44 day-ahead price {ENTSOE_IT_NORTH}", "daily", "1d", "-", "Energy cost shock for energy-intensive industry; gas sets the Italian marginal price", "ENTSO-E: free reuse, attribution", "day-ahead"),
    ("STRESS", f"ECB {ECB_CISS}", "daily", "2d", "-", "Financial stress tightens credit, leads by quarters", "ECB: free reuse, attribution", "New CISS"),
    ("CURVE", f"ECB {ECB_10Y} - {ECB_3M}", "daily", "2d", "+", "Term spread predicts growth (Estrella-Mishkin)", "ECB: free reuse, attribution", "Svensson AAA"),
    ("TEMP", f"Open-Meteo ERA5 temperature_2m_mean {MILAN}", "daily", f"{WEATHER_LAG}d", "control", "Weather adjustment only", "Open-Meteo free tier = NON-COMMERCIAL; ERA5 Copernicus licence", "ERA5T then final ERA5"),
    ("GDP", "Eurostat namq_10_gdp B1GQ CLV_PCH_SM SCA IT", "quarterly", "30-60d", "check", "Validation only", "Eurostat: free reuse", "as served"),
    ("ESI", "Eurostat ei_bssi_m_r2 BS-ESI-I SA IT", "monthly", "0d", "check", "Validation only", "Eurostat: free reuse", "as served"),
    ("IP", "Eurostat sts_inpr_m PRD B-D CA PCH_SM IT", "monthly", "40d", "target", "Validation + nowcast target, never an input", "Eurostat: free reuse", "as served"),
], columns=["name", "provider_id", "frequency", "publication_lag", "sign", "rationale", "licence", "product_version"])
CATALOG.to_csv(f"{OUT_DIR}/data_catalog.csv", index=False)
print(CATALOG[["name", "provider_id", "sign", "licence"]].to_string(index=False))

# %% 14. STEP 1: DAILY -> WEEKLY, using only what was known at the release (as-known rule)
def week_start(dates):
    return dates - pd.to_timedelta(dates.weekday, unit="D")

def all_weeks(release):
    return pd.date_range(week_start(pd.DatetimeIndex([START]))[0], release, freq="W-MON")

def to_weekly(daily, lag, release, how, min_days):
    """A day counts only if day + lag <= release. A week (Mon-Sun) counts only once its Sunday is known,
    and only if it has at least `min_days` usable days. Nothing is filled in."""
    d = daily[daily.index + pd.Timedelta(days=lag) <= release].dropna()
    groups = d.groupby(week_start(d.index))
    weekly = groups.agg(how).where(groups.count() >= min_days).reindex(all_weeks(release))
    weekly[weekly.index + pd.Timedelta(days=6 + lag) > release] = np.nan
    return weekly

def sites_to_weekly(table, lag, release, min_days, min_sites, reference):
    """For NO2 and HEAT: weekly median per site, in logs, minus the site's fixed 2019 level, then averaged over
    sites. Subtracting each site's own reference stops a big site dropping out (clouds) from moving the average."""
    logs = pd.DataFrame({s: np.log(to_weekly(table[s], lag, release, "median", min_days)) for s in table.columns})
    if reference is None:
        return logs
    gap = logs - pd.Series(reference)
    return gap.mean(axis=1).where(gap.notna().sum(axis=1) >= min_sites)

def site_references(daily, release):
    """Average 2019 log level per site (frozen with the base)."""
    out = {}
    for name, min_sites in [("NO2", NO2_MIN_SITES), ("HEAT", HEAT_MIN_SITES)]:
        sig = SIGNALS.loc[name]
        logs = sites_to_weekly(daily[name], sig.lag, release, sig.min_days, min_sites, None)
        out[name] = logs[logs.index.year == REF_YEAR].mean().to_dict()
    return out

def weekly_table(daily, release, references):
    """One column per signal: log weekly level (or plain level for STRESS/CURVE)."""
    cols = {}
    for name, sig in SIGNALS.iterrows():
        if name in ("NO2", "HEAT"):
            min_sites = NO2_MIN_SITES if name == "NO2" else HEAT_MIN_SITES
            cols[name] = sites_to_weekly(daily[name], sig.lag, release, sig.min_days, min_sites, references[name])
        else:
            w = to_weekly(daily[name], sig.lag, release, sig.how, sig.min_days)
            cols[name] = np.log(w.where(w > 0)) if sig.tf == "logyoy" else w
    return pd.DataFrame(cols)

def italian_holidays(years):
    def easter(y):    # Gauss/Butcher algorithm
        a, b, c = y % 19, y // 100, y % 100
        h = (19 * a + b - b // 4 - (8 * b + 13) // 25 + 15) % 30
        l = (32 + 2 * (b % 4) + 2 * (c // 4) - h - c % 4) % 7
        m = (a + 11 * h + 19 * l) // 433
        month = (h + l - 7 * m + 90) // 25
        return pd.Timestamp(y, month, (h + l - 7 * m + 33 * month + 19) % 32)
    fixed = ["01-01", "01-06", "04-25", "05-01", "06-02", "08-15", "11-01", "12-08", "12-25", "12-26"]
    return pd.DatetimeIndex([pd.Timestamp(f"{y}-{md}") for y in years for md in fixed] +
                            [easter(y) + pd.Timedelta(days=1) for y in years])

def weather_table(daily, release):
    """Weekly heating degree days, cooling degree days and Italian working days."""
    t = daily["TEMP"]
    weeks = all_weeks(release)
    days = pd.date_range(weeks.min(), weeks.max() + pd.Timedelta(days=6))
    working = pd.Series((days.weekday < 5) & ~days.isin(italian_holidays(range(days.year.min(), days.year.max() + 1))),
                        index=days).astype(float)
    return pd.DataFrame({"HDD": to_weekly((HDD_BASE - t).clip(lower=0), WEATHER_LAG, release, "sum", 7),
                         "CDD": to_weekly((t - CDD_BASE).clip(lower=0), WEATHER_LAG, release, "sum", 7),
                         "WORKDAYS": working.groupby(week_start(working.index)).sum().reindex(weeks)})

REFS_PREVIEW = site_references(DAILY, RELEASE)
W_PREVIEW = weekly_table(DAILY, RELEASE, REFS_PREVIEW)
print(W_PREVIEW.dropna(how="all").tail(6).round(3))
print(weather_table(DAILY, RELEASE).dropna().tail(3))

# %% 15. STEP 2-4: y/y change, weather & calendar adjustment, smoothing, z-scores
def in_base(dates, settings):
    keep = ~((dates >= settings["base_excl"][0]) & (dates <= settings["base_excl"][1]))
    if settings.get("base_start") is not None:
        keep &= dates >= settings["base_start"]
    return keep

def yoy(weekly, weather, betas):
    """52-week change. For POWER, GAS, NO2 we also remove the part explained by weather and working days:
    change - beta * (change in HDD, CDD, working days). Same as regressing log level on those drivers and
    keeping the residual, but estimated on changes so trend and season do not fake the fit."""
    change = weekly - weekly.shift(52)
    weather_change = weather - weather.shift(52)
    for name, sig in SIGNALS.iterrows():
        if sig.tf == "level":
            change[name] = weekly[name]
        elif sig.weather_adjust and betas is not None:
            change[name] = change[name] - weather_change[list(betas[name])].mul(pd.Series(betas[name])).sum(axis=1, min_count=3)
    return change

def fit_weather(weekly, weather, settings):
    change, weather_change = weekly - weekly.shift(52), weather - weather.shift(52)
    betas, table = {}, []
    for name in SIGNALS.index[SIGNALS.weather_adjust]:
        data = pd.concat([change[name], weather_change], axis=1).dropna()
        data = data[in_base(data.index, settings)]
        fit = sm.OLS(data[name], sm.add_constant(data[["HDD", "CDD", "WORKDAYS"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 8})
        betas[name] = fit.params[["HDD", "CDD", "WORKDAYS"]].to_dict()
        table.append({"signal": name, "weeks": int(fit.nobs), "R2": round(fit.rsquared, 2),
                      **{f"beta_{k}": round(v, 4) for k, v in betas[name].items()},
                      **{f"t_{k}": round(fit.tvalues[k], 1) for k in ["HDD", "CDD", "WORKDAYS"]}})
    return betas, pd.DataFrame(table)

def smooth(x, weeks):
    """Trailing mean over `weeks`, allowing one gap inside the window, but never at the current week:
    otherwise the newest value would be revised by the method when that week's data arrives."""
    return x.rolling(weeks, min_periods=min(weeks, SMOOTH_MIN_WEEKS)).mean().where(x.notna())

def composite(z, members):
    """Equal-weight average, only in weeks where every member is present (no fill)."""
    return z[members].mean(axis=1).where(z[members].notna().all(axis=1))

def estimate_base(daily, release, settings):
    """Everything that is FROZEN at launch: site references, weather betas, mean/std of each signal and
    of each composite (the composite is re-scaled because averaging correlated signals shrinks its spread)."""
    refs = site_references(daily, release)
    weekly, weather = weekly_table(daily, release, refs), weather_table(daily, release)
    betas, beta_table = fit_weather(weekly, weather, settings)
    x = smooth(yoy(weekly, weather, betas), settings["smooth"])
    base = x[in_base(x.index, settings)]
    mean, std = base.mean(), base.std()
    z = (x - mean) / std * SIGNALS["sign"]
    groups = {}
    for g in ["now", "lead"]:
        c = composite(z, settings[g])
        cb = c[in_base(c.index, settings)]
        groups[g] = {"mean": cb.mean(), "std": cb.std(), "weeks": int(cb.notna().sum())}
    params = {"base_version": BASE_VERSION, "launch": str(release.date()), "refs": refs, "betas": betas,
              "mean": mean.to_dict(), "std": std.to_dict(), "groups": groups}
    return params, beta_table

def build_scores(daily, release, params, settings):
    """The whole index in 6 lines: weekly -> y/y (weather-adjusted) -> smooth -> z -> composite -> rescale."""
    weekly, weather = weekly_table(daily, release, params["refs"]), weather_table(daily, release)
    x = smooth(yoy(weekly, weather, params["betas"]), settings["smooth"])
    z = (x - pd.Series(params["mean"])) / pd.Series(params["std"]) * SIGNALS["sign"]
    out = z.add_prefix("z_")
    for g in ["now", "lead"]:
        out[g] = (composite(z, settings[g]) - params["groups"][g]["mean"]) / params["groups"][g]["std"]
        out[f"coverage_{g}"] = z[settings[g]].notna().sum(axis=1).astype(str) + f"/{len(settings[g])}"
    return out

print(pd.DataFrame({"function": ["to_weekly", "yoy", "smooth", "composite", "build_scores"],
                    "role": ["as-known weekly", "52w change - weather", f"{SMOOTH_WEEKS}w mean", "equal weight", "full pipeline"]}))

# %% 16. FREEZE THE BASE (once, at launch) or load it
if os.path.exists(PARAMS_FILE):
    params = json.load(open(PARAMS_FILE))
    beta_table = pd.DataFrame([{"signal": k, **v} for k, v in params["betas"].items()])
    print(f"Loaded frozen base {PARAMS_FILE} (launch {params['launch']})")
else:
    params, beta_table = estimate_base(DAILY, LAUNCH, SETTINGS)
    json.dump(params, open(PARAMS_FILE, "w"), indent=1, default=float)
    print(f"Froze base parameters to {PARAMS_FILE}")
print(beta_table.to_string(index=False))
print(pd.DataFrame({"base_mean": params["mean"], "base_std": params["std"]}).round(4))
print(pd.DataFrame(params["groups"]).T)

# %% 17. THIS WEEK'S SCORES
def band(x):
    return "n/a" if pd.isna(x) else next(label for threshold, label in BANDS if x >= threshold)

def last_value(frame, col):
    s = frame[col].dropna()
    return (s.index[-1], s.iloc[-1]) if len(s) else (pd.NaT, np.nan)

scores = build_scores(DAILY, RELEASE, params, SETTINGS)
assert scores.index.is_monotonic_increasing and not scores.index.duplicated().any()
assert scores.dropna(how="all", subset=["now", "lead"]).index.max() + pd.Timedelta(days=6) <= RELEASE   # nothing from the future
scores["now_13w"] = scores["now"].rolling(13, min_periods=13).mean()
scores["display"] = (50 + 10 * scores["now"]).clip(0, 100)
scores["band"] = scores["now"].map(band)
scores["lead_band"] = scores["lead"].map(band)
week_now, now_score = last_value(scores, "now")
week_lead, lead_score = last_value(scores, "lead")
print(scores[["now", "now_13w", "lead", "band"] + [f"z_{s}" for s in SIGNALS.index]].dropna(subset=["now"]).tail(8).round(2).to_string())

# %% 18. VALIDATION a-c: does Now track GDP, ESI and IP? (COVID quarters/months excluded)
def outside_covid(start, end):
    return (end < COVID[0]) | (start > COVID[1])

def quarterly_vs_gdp(sc):
    q = sc["now"].groupby(sc.index.to_period("Q")).agg(["mean", "count"])
    q = q.loc[q["count"] >= 10, "mean"].rename("now")
    both = pd.concat([q, CHECK["GDP"].set_axis(CHECK["GDP"].index.to_period("Q")).rename("gdp_yoy")], axis=1).dropna()
    return both[outside_covid(both.index.start_time, both.index.end_time)], both

def monthly_vs_checks(sc):
    m = sc["now"].groupby(sc.index.to_period("M")).agg(["mean", "count"])
    m = m.loc[m["count"] >= 3, "mean"].rename("now")
    both = pd.concat([m, CHECK["ESI"].set_axis(CHECK["ESI"].index.to_period("M")).rename("esi"),
                      CHECK["IP"].set_axis(CHECK["IP"].index.to_period("M")).rename("ip_yoy")], axis=1).dropna(subset=["now"])
    return both[outside_covid(both.index.start_time, both.index.end_time)]

card = []
def record(test, metric, value, n, threshold=None, passed=None):
    card.append({"test": test, "metric": metric, "value": round(float(value), 3) if pd.notna(value) else np.nan, "n": int(n),
                 "threshold": threshold, "result": "review" if passed is None else ("PASS" if passed else "FAIL")})

Q, Q_all = quarterly_vs_gdp(scores)
pearson, spearman = Q["now"].corr(Q["gdp_yoy"]), Q["now"].corr(Q["gdp_yoy"], method="spearman")
record("a", "Quarterly Now vs GDP y/y, Pearson", pearson, len(Q), THRESH["a_pearson"], pearson >= THRESH["a_pearson"])
record("a", "Quarterly Now vs GDP y/y, Spearman", spearman, len(Q))
changes = Q_all.diff().dropna()
changes = changes[outside_covid((changes.index - 1).start_time, changes.index.end_time)]
agree = (np.sign(changes["now"]) == np.sign(changes["gdp_yoy"])).mean()
record("b", "Same direction as GDP y/y change", agree, len(changes), THRESH["b_direction"], agree >= THRESH["b_direction"])
M = monthly_vs_checks(scores)
c_esi, c_ip = M["now"].corr(M["esi"]), M["now"].corr(M["ip_yoy"])
c_ok = c_esi >= THRESH["c_corr"] and c_ip >= THRESH["c_corr"]
record("c", "Monthly Now vs ESI", c_esi, M["esi"].notna().sum(), THRESH["c_corr"], c_ok)
record("c", "Monthly Now vs IP y/y", c_ip, M["ip_yoy"].notna().sum(), THRESH["c_corr"], c_ok)
PUBLISH = bool(pearson >= THRESH["a_pearson"])
print(pd.DataFrame(card).to_string(index=False))

# %% 19. VALIDATION d: event check (for a human to read, no pass/fail)
for event, (a, b) in {"COVID lockdown Mar-Apr 2020": ("2020-02-03", "2020-05-25"),
                      "Energy-price shock 2022": ("2022-06-06", "2022-12-26")}.items():
    print(f"--- {event}")
    print(scores.loc[a:b, ["now", "lead"] + [f"z_{s}" for s in SIGNALS.index]].round(2).to_string())

# %% 20. VALIDATION e: does Lead actually lead Now? (13-week smoothed cross-correlation, lags 0-26 weeks)
def cross_corr(leader, follower):
    return pd.Series({k: leader.corr(follower.shift(-k)) for k in range(27)})     # corr(leader_t, follower_t+k)

r13 = lambda s: s.rolling(13, min_periods=13).mean()
CCF = pd.DataFrame({"LEAD": cross_corr(r13(scores["lead"]), r13(scores["now"]))})
for s in LEAD:
    CCF[s] = cross_corr(r13(scores[f"z_{s}"]), r13(scores["now"]))
n_ccf = int(pd.concat([r13(scores["lead"]), r13(scores["now"])], axis=1).dropna().shape[0])
peak_lag, peak_corr = int(CCF["LEAD"].idxmax()), CCF["LEAD"].max()
LEADS = peak_lag > 0 and peak_corr >= THRESH["e_corr"]
record("e", f"Lead vs Now peak at lag {peak_lag} weeks", peak_corr, n_ccf, THRESH["e_corr"], LEADS)
LEAD_LABEL = "SCAI-Lead" if LEADS else "SCAI-Lead (relabel: coincident)"
if not LEADS:
    print("Lead index does not lead; relabel as coincident")
print(pd.DataFrame({c: {"peak_lag_weeks": int(CCF[c].idxmax()), "peak_corr": round(CCF[c].max(), 3)} for c in CCF}))

# %% 21. VALIDATION f: robustness (drop one signal, PC1 vs equal weights, smoothing, other base window)
def variant(settings):
    p, _ = estimate_base(DAILY, LAUNCH, settings)
    v = build_scores(DAILY, RELEASE, p, settings)
    q, _ = quarterly_vs_gdp(v)
    return {"corr_with_main": scores["now"].corr(v["now"]), "gdp_pearson": q["now"].corr(q["gdp_yoy"]), "quarters": len(q)}

robust = {f"drop {s}": variant({**SETTINGS, "now": [m for m in NOW if m != s]}) for s in NOW}
robust.update({f"smooth {w}w": variant({**SETTINGS, "smooth": w}) for w in [2, 4, 8]})
robust[f"base from {ALT_BASE_START.date()}"] = variant({**SETTINGS, "base_start": ALT_BASE_START})
Z = scores[[f"z_{s}" for s in NOW]].dropna()
Zs = (Z - Z[in_base(Z.index, SETTINGS)].mean()) / Z[in_base(Z.index, SETTINGS)].std()
pc1 = Zs @ np.linalg.eigh(np.cov(Zs.T))[1][:, -1]                      # first principal component
pc1_corr = abs(pc1.corr(scores.loc[Z.index, "now"]))
robust["PC1 instead of equal weights"] = {"corr_with_main": pc1_corr, "gdp_pearson": np.nan, "quarters": np.nan}
record("f", "PC1 vs equal-weight Now", pc1_corr, len(Z), THRESH["f_pc1"], pc1_corr >= THRESH["f_pc1"])
if pc1_corr < THRESH["f_pc1"]:
    print("FLAG: equal weights and PC1 disagree (< 0.9)")
print(pd.DataFrame(robust).T.round(3))

# %% 22. THE NOWCAST: industrial production y/y from SCAI-Now (one slope, tested out-of-sample)
# Bridge: IP_yoy(month) = a + b * Now(month). Two parameters only: nothing to overfit.
# Out-of-sample: for each month t we fit on months whose IP was already published (t-2 and before)
# and compare with the naive forecast "same as the last published IP y/y".
def nowcast_table(sc):
    m = sc["now"].groupby(sc.index.to_period("M")).agg(["mean", "count"])
    m = m.loc[m["count"] >= 3, "mean"].rename("now")
    data = pd.concat([m, CHECK["IP"].set_axis(CHECK["IP"].index.to_period("M")).rename("ip_yoy")], axis=1)
    return data[outside_covid(data.index.start_time, data.index.end_time)]

NC = nowcast_table(scores)
rows = []
for t in NC.dropna().index[24:]:
    train = NC.dropna().loc[:t - 2]
    fit = sm.OLS(train["ip_yoy"], sm.add_constant(train["now"])).fit()
    pred = fit.params["const"] + fit.params["now"] * NC.loc[t, "now"]
    naive = NC["ip_yoy"].dropna().loc[:t - 2].iloc[-1]
    rows.append({"month": t, "actual": NC.loc[t, "ip_yoy"], "nowcast": pred, "naive": naive})
OOS = pd.DataFrame(rows).set_index("month")
rmse = lambda e: float(np.sqrt((e ** 2).mean())) if len(e) else np.nan
ratio = rmse(OOS["nowcast"] - OOS["actual"]) / rmse(OOS["naive"] - OOS["actual"]) if len(OOS) else np.nan
record("h", "Nowcast RMSE / naive RMSE (out-of-sample)", ratio, len(OOS), THRESH["h_rmse_ratio"], ratio < THRESH["h_rmse_ratio"])
full = sm.OLS(NC.dropna()["ip_yoy"], sm.add_constant(NC.dropna()["now"])).fit()
open_months = NC.index[NC["ip_yoy"].isna() & NC["now"].notna()]
NOWCAST = pd.DataFrame({"now": NC.loc[open_months, "now"],
                        "ip_yoy_nowcast": full.params["const"] + full.params["now"] * NC.loc[open_months, "now"],
                        "band_90pct": 1.64 * np.sqrt(full.scale)})
print(f"Bridge on {int(full.nobs)} months: IP y/y = {full.params['const']:.2f} + {full.params['now']:.2f} x Now  (R2 {full.rsquared:.2f})")
print(OOS.round(2).tail(6)); print(NOWCAST.round(2))

# %% 23. SCORECARD (g: if a fails, do not publish)
scorecard = pd.DataFrame(card)
scorecard.to_csv(f"{OUT_DIR}/validation_scorecard.csv", index=False)
print(scorecard.to_string(index=False))
if not PUBLISH:
    print("DO NOT PUBLISH: score does not track GDP")

# %% 24. WHAT MOVED THIS WEEK (news decomposition)
# Score = (mean of member z - mean) / std, so its weekly change splits exactly into
# (1/n) x (change in each member's z) / std.
prev = build_scores(DAILY, RELEASE - pd.Timedelta(days=7), params, SETTINGS)
w1, s1 = last_value(scores, "now")
w0, s0 = last_value(prev, "now")
contrib = pd.Series({s: (scores.loc[w1, f"z_{s}"] - prev.loc[w0, f"z_{s}"]) / len(NOW) / params["groups"]["now"]["std"] for s in NOW})
assert abs(contrib.sum() - (s1 - s0)) < 1e-9
print(contrib.round(3).to_frame("contribution").T, f"\nNow {s0:+.2f} (week {w0.date()}) -> {s1:+.2f} (week {w1.date()})")

# %% 25. SAVE: weekly file + append-only publication log
LOG = f"{OUT_DIR}/scai_publication_log.csv"
entry = {"release": str(RELEASE.date()), "run_utc": now_utc(), "base_version": BASE_VERSION,
         "week_now": str(week_now.date()), "now": round(now_score, 6), "band_now": band(now_score),
         "week_lead": str(week_lead.date()), "lead": round(lead_score, 6), "band_lead": band(lead_score),
         "display": round(float(np.clip(50 + 10 * now_score, 0, 100)), 2), "published": PUBLISH,
         **{f"z_{s}": round(scores.loc[week_now if s in NOW else week_lead, f"z_{s}"], 6) for s in SIGNALS.index}}
log = pd.read_csv(LOG) if os.path.exists(LOG) else pd.DataFrame()
already = len(log) and ((log["release"] == entry["release"]) & (log["now"].round(6) == entry["now"]) & (log["lead"].round(6) == entry["lead"])).any()
if not already:      # never overwrite: a changed re-run of the same Monday is a new row
    pd.DataFrame([entry]).to_csv(LOG, mode="a", header=not os.path.exists(LOG), index=False)
cols = ["now", "now_13w", "lead", "display", "band", "lead_band"] + [f"z_{s}" for s in SIGNALS.index] + ["coverage_now", "coverage_lead"]
weekly_out = scores[cols].dropna(how="all", subset=["now", "lead"]).assign(base_version=BASE_VERSION).rename_axis("week")
weekly_out.to_csv(f"{OUT_DIR}/scai_weekly.csv")
print(pd.read_csv(LOG).tail(3).to_string(index=False))

# %% 26. HEADLINE AND CHARTS
if PUBLISH:
    print(f"SCAI-Now {RELEASE.date()} (week of {week_now.date()}): {now_score:+.2f} SD [{band(now_score)}], "
          f"display {50 + 10 * now_score:.0f}, 13-week average {scores['now_13w'].dropna().iloc[-1]:+.2f}")
    print(f"{LEAD_LABEL} (week of {week_lead.date()}): {lead_score:+.2f} SD [{band(lead_score)}]")
    if len(NOWCAST):
        print(f"IP y/y nowcast {NOWCAST.index[-1]}: {NOWCAST['ip_yoy_nowcast'].iloc[-1]:+.1f}% (+/- {NOWCAST['band_90pct'].iloc[-1]:.1f})")

    fig, ax = plt.subplots(figsize=(11, 4.5))
    for lo, hi, colour in [(1, 9, "#d9f0d3"), (0.5, 1, "#eef7ea"), (-1, -0.5, "#fbe6e6"), (-9, -1, "#f6cccc")]:
        ax.axhspan(lo, hi, color=colour, lw=0)
    view = scores.loc["2020":]
    ax.plot(view.index, view["now"], color="#1f4e79", lw=1.6, label="SCAI-Now")
    ax.plot(view.index, view["lead"], color="#c55a11", lw=1.2, label=LEAD_LABEL)
    ax.axvspan(*COVID, color="grey", alpha=0.08, label="COVID (not in base)")
    ax.set_ylim(-4, 4); ax.set_ylabel("standard deviations")
    ax2 = ax.twinx()
    gdp = CHECK["GDP"].loc["2020":]
    ax2.plot(gdp.index + pd.Timedelta(days=45), gdp.values, "k--", lw=1, label="GDP y/y % (context)")
    ax2.set_ylabel("GDP y/y %")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8); ax.set_title("SCAI Weekly: Now and Lead")
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/chart_a_now_lead.png", dpi=150); plt.show()

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(contrib.index, contrib.values, color=["#2e7d32" if v >= 0 else "#c62828" for v in contrib.values])
    ax.axvline(0, color="k", lw=0.8); ax.set_title(f"Change in SCAI-Now vs last Monday: {s1 - s0:+.2f}")
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/chart_b_contributions.png", dpi=150); plt.show()
else:
    print("Headline output suppressed (test a failed).")

fig, ax = plt.subplots(figsize=(7, 3.5))
for c in CCF:
    ax.plot(CCF.index, CCF[c], lw=2.2 if c == "LEAD" else 1, label=c)
ax.axhline(THRESH["e_corr"], color="grey", ls=":"); ax.set_xlabel("k weeks: corr(Lead today, Now in k weeks)")
ax.legend(fontsize=8); ax.set_title("Lead-lag cross-correlation (13-week smoothed)")
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/chart_c_ccf.png", dpi=150); plt.show()

fig, ax = plt.subplots(figsize=(8, 3.5))
ip_view = NC["ip_yoy"].dropna()
ax.plot(ip_view.index.to_timestamp(), ip_view.values, "k-", lw=1.2, label="IP y/y (actual)")
if len(OOS):
    ax.plot(OOS.index.to_timestamp(), OOS["nowcast"], "o-", color="#1f4e79", ms=3, label="nowcast (out-of-sample)")
if len(NOWCAST):
    ax.errorbar(NOWCAST.index.to_timestamp(), NOWCAST["ip_yoy_nowcast"], yerr=NOWCAST["band_90pct"], fmt="s", color="#c55a11", label="open months")
ax.axhline(0, color="grey", lw=0.6); ax.legend(fontsize=8); ax.set_title("Industrial production y/y: nowcast vs actual")
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/chart_d_ip_nowcast.png", dpi=150); plt.show()

# %% 27. ACCEPTANCE TESTS
tests = []
# 1. Leakage: cut the data at a past Monday and re-run. The score there must equal the full-data run exactly.
R0 = RELEASE - pd.Timedelta(weeks=26)
cut = {k: v[v.index <= R0] for k, v in DAILY.items()}
s_cut, s_full = build_scores(cut, R0, params, SETTINGS), build_scores(DAILY, R0, params, SETTINGS)
wk0, v0 = last_value(s_cut, "now")
equal = pd.notna(v0) and v0 == s_full.loc[wk0, "now"] and v0 == scores.loc[wk0, "now"]
tests.append({"test": "1 leakage", "detail": f"R0={R0.date()} week={wk0.date()} cut={v0:.6f} full@R0={s_full.loc[wk0, 'now']:.6f} today={scores.loc[wk0, 'now']:.6f}" if pd.notna(v0) else "no score at R0",
              "result": "PASS" if equal else "FAIL"})
# 2. Offline: rebuilding every signal from the cache gives identical data.
OFFLINE, saved = True, OFFLINE
same = all(LOADERS[k]().equals(DAILY[k]) for k in LOADERS)
OFFLINE = saved
tests.append({"test": "2 offline", "detail": "all signals rebuilt from ./data_raw", "result": "PASS" if same else "FAIL"})
# 3. Halt: a wrong provider ID must stop the run with an error naming the source.
try:
    ENTSOG_POINT, real = ("IT-TSO-0001", "FNC-99999", "exit", "Industrial Consumers (IT)"), ENTSOG_POINT
    download_gas()
    tests.append({"test": "3 halt", "detail": "no error raised", "result": "FAIL"})
except RuntimeError as e:
    tests.append({"test": "3 halt", "detail": str(e)[:100], "result": "PASS" if "HALT [GAS]" in str(e) else "FAIL"})
finally:
    ENTSOG_POINT = real
# 4. Base stability: recompute every logged Monday with today's data. Any change must be traced to a
#    revised signal (late or revised data), never to the method.
checks = []
for _, row in pd.read_csv(LOG).drop_duplicates("release").iterrows():
    if row["base_version"] != BASE_VERSION:
        continue
    again = build_scores(DAILY, pd.Timestamp(row["release"]), params, SETTINGS)
    wk = pd.Timestamp(row["week_now"])
    moved = {s: round(again.loc[wk, f"z_{s}"] - row[f"z_{s}"], 4) for s in NOW if abs(again.loc[wk, f"z_{s}"] - row[f"z_{s}"]) > 1e-6}
    checks.append({"release": row["release"], "published": row["now"], "recomputed": round(again.loc[wk, "now"], 6), "revised": moved or "-"})
checks = pd.DataFrame(checks)
unexplained = checks[(abs(checks["published"] - checks["recomputed"]) > 1e-6) & (checks["revised"] == "-")] if len(checks) else checks
tests.append({"test": "4 base stability", "detail": f"{len(checks)} logged releases, {len(unexplained)} unexplained",
              "result": "PASS" if len(unexplained) == 0 else "FAIL"})
print(checks.to_string(index=False)); print(pd.DataFrame(tests).to_string(index=False))

# %% 28. LIMITATIONS
LIMITATIONS = [
    "Relative score: standard deviations versus each signal's own base, not an absolute level of health.",
    "Short base: ENTSOG serves 5 years, so GAS (and SCAI-Now) starts Dec 2021, y/y from Dec 2022; few quarters to validate.",
    "y/y base effects: an odd week a year ago moves today's score; the COVID window is kept out of the base for that reason.",
    "Equal weights are a judgement (see drop-one and PC1). The nowcast bridge has 2 parameters, re-fitted monthly.",
    "Services (~70% of GDP) are barely observed: energy, emissions, plant heat and goods trade are industry-heavy.",
    "HEAT covers 5 plants, mostly refineries + one steelworks: it measures heavy industry, and clouds hide detections.",
    "PortWatch re-estimates history; ENTSOG and ENTSO-E revise; published scores can be restated (and are logged).",
    "PRICE is ambiguous: a demand boom also raises prices. In Italy gas supply shocks dominate, hence sign minus.",
    "Weather from one point (Milan); ERA5T for recent days is later replaced by final ERA5.",
    "Term spread gave a false recession signal in 2022-24.",
    "Lead horizons differ: PRICE works within months, STRESS and CURVE over quarters; one Lead number mixes them.",
    "Not included on purpose: car counts in parking lots (needs <1 m commercial imagery; Sentinel-2 is 10 m),",
    "  EU carbon auctions (EU-wide policy price, not Italian activity), Eurostat imports (6-8 weeks late; PORTS covers trade).",
]
print("\n".join(f"- {line}" for line in LIMITATIONS))
