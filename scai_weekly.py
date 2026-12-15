# %% [markdown]
# # SCAI Weekly: Sandwich Club Activity Index (Italy)
# Two weekly scores from 7 fixed open sources. SCAI-Now (coincident) and
# SCAI-Lead (leading). It is NOT a GDP nowcast: GDP, ESI and IP are used only to
# validate. Run the cells top to bottom. A second run works offline from ./data_raw.
#
# Credentials (environment variables, never hard-coded):
#   ENTSOE_TOKEN                         ENTSO-E Transparency API token (POWER)
#   CDSE_CLIENT_ID / CDSE_CLIENT_SECRET  Copernicus Data Space OAuth client (NO2)
# Set SCAI_OFFLINE=1 to force cache-only.

# %% CONFIG
import os, io, json, math, datetime as dt
import numpy as np, pandas as pd, requests, matplotlib
matplotlib.use(os.environ.get("MPLBACKEND", matplotlib.get_backend()))
import matplotlib.pyplot as plt
import statsmodels.api as sm
from xml.etree import ElementTree as ET

TODAY = pd.Timestamp(os.environ.get("SCAI_TODAY", dt.date.today().isoformat()))
RELEASE = TODAY - pd.Timedelta(days=TODAY.weekday())   # latest Monday <= today
FETCH_START = "2018-01-01"            # PortWatch starts 2019-01; earlier is spare history
RAW_DIR, OUT_DIR = "./data_raw", "./output"
OFFLINE = os.environ.get("SCAI_OFFLINE", "0") == "1"
CACHE_MAX_AGE_H = 20                  # same-day re-runs read cache, no API calls
HTTP_TIMEOUT = 120

BASE_VERSION = "v1"
LAUNCH_RELEASE = pd.Timestamp("2026-12-14")   # base parameters frozen with data known at this Monday
PARAMS_FILE = f"{OUT_DIR}/base_params_{BASE_VERSION}.json"
COVID = (pd.Timestamp("2020-03-01"), pd.Timestamp("2022-03-31"))
ALT_BASE_START = pd.Timestamp("2023-01-01")   # robustness (iv): base = post-energy-shock weeks only

HDD_BASE, CDD_BASE = 18.0, 22.0
SMOOTH_WEEKS = 4
YOY_WEEKS = 52
NO2_MIN_VALID_DAYS = 3
NO2_MIN_DAY_COVERAGE = 0.5            # share of AOI pixels with a QA-passing retrieval for a "valid day"
NO2_MIN_AOIS = 4                      # composite needs >=4 of 6 AOIs so one cloudy box cannot drive it
NO2_MIN_QA = 76                       # Sentinel Hub minQa is in percent and inclusive -> 76 means qa_value > 0.75
NO2_REF_YEAR = 2019                   # per-AOI log level reference (frozen) so AOIs are comparable
MILAN = (45.4642, 9.1900)
STALE_DAYS = 45                       # halt if a source's last observation is older than this at release

BANDS = [(1.0, "strong"), (0.5, "above norm"), (-0.5, "normal"), (-1.0, "below norm"), (-np.inf, "weak")]

# Validation thresholds are fixed here BEFORE results are seen.
THRESH = {"a_pearson": 0.5, "b_direction": 0.60, "c_corr": 0.4, "e_corr": 0.3, "f_pc1": 0.9}

# source -> fixed provider IDs, lag (days), sign, weekly aggregation, transform, sub-index
SOURCES = {
    "POWER":  dict(lag=2,  sign=+1, how="mean",   tf="logyoy", sub="now",  wx=True,  min_obs=7),
    "GAS":    dict(lag=3,  sign=+1, how="sum",    tf="logyoy", sub="now",  wx=True,  min_obs=7),
    "NO2":    dict(lag=10, sign=+1, how="median", tf="logyoy", sub="now",  wx=True,  min_obs=NO2_MIN_VALID_DAYS),
    "PORTS":  dict(lag=10, sign=+1, how="sum",    tf="logyoy", sub="now",  wx=False, min_obs=7),
    "SHIPS":  dict(lag=10, sign=+1, how="sum",    tf="logyoy", sub="lead", wx=False, min_obs=7),
    # STRESS and CURVE use the LEVEL, not a log y/y change: the term spread goes negative
    # (log undefined) and the theory (Estrella-Mishkin; CISS regime literature) is about
    # the level of stress / slope, not its annual change.
    "STRESS": dict(lag=2,  sign=-1, how="mean",   tf="level",  sub="lead", wx=False, min_obs=3),
    "CURVE":  dict(lag=2,  sign=+1, how="mean",   tf="level",  sub="lead", wx=False, min_obs=3),
}
NOW_MEMBERS = [k for k, v in SOURCES.items() if v["sub"] == "now"]
LEAD_MEMBERS = [k for k, v in SOURCES.items() if v["sub"] == "lead"]
VALIDATION = ["GDP", "ESI", "IP"]
WEATHER_LAG = 5                       # ERA5T appears ~5 days behind real time

ENTSOE_AREA = "10YIT-GRTN-----B"      # Italy control area (Terna)
ENTSOG_POINT = ("IT-TSO-0001", "FNC-00005", "exit", "Industrial Consumers (IT)")
PW = "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services"
PORTS = {"port387": "Genova", "port622": "La Spezia", "port1318": "Trieste", "port395": "Gioia Tauro",
         "port655": "Livorno", "port1005": "Venezia", "port1275": "Taranto", "port795": "Napoli"}
CHOKEPOINTS = {"chokepoint1": "Suez Canal", "chokepoint8": "Gibraltar Strait"}
ECB_CISS = "CISS/D.IT.Z0Z.4F.EC.SS_CIN.IDX"
ECB_YC10, ECB_YC3M = "YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y", "YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_3M"
EUROSTAT = {
    "GDP": ("namq_10_gdp", dict(geo="IT", na_item="B1GQ", unit="CLV_PCH_SM", s_adj="SCA", freq="Q")),
    "ESI": ("ei_bssi_m_r2", dict(geo="IT", indic="BS-ESI-I", s_adj="SA", freq="M")),
    "IP":  ("sts_inpr_m", dict(geo="IT", indic_bt="PRD", nace_r2="B-D", s_adj="CA", unit="PCH_SM", freq="M")),
}
# NO2 AOIs: centre (lat, lon). Boxes are +/-0.12 deg lat x +/-0.15 deg lon (~27 x 24 km); size asserted below.
AOI_HALF = (0.12, 0.15)
AOIS = {"Lombardy_belt": (45.57, 9.42), "Veneto": (45.48, 11.70), "Emilia": (44.60, 10.85),
        "Porto_Marghera": (45.45, 12.24), "Taranto": (40.50, 17.20), "Priolo_Augusta": (37.17, 15.17)}

os.makedirs(RAW_DIR, exist_ok=True); os.makedirs(OUT_DIR, exist_ok=True)
cfg = dict(smooth=SMOOTH_WEEKS, members_now=NOW_MEMBERS, members_lead=LEAD_MEMBERS,
           base_excl=COVID, base_start=None)
print(pd.DataFrame(SOURCES).T.assign(release=RELEASE.date(), base=BASE_VERSION))

# %% HELPERS: halt, cache, HTTP
def halt(source, msg):
    """Stop the run and name the source. No substitution, no silent fill."""
    raise RuntimeError(f"HALT [{source}]: {msg}")

def cache_path(name):
    return f"{RAW_DIR}/{name}.csv"

def cached(name, fetch_fn, source):
    """Return cached raw data if fresh or offline. Otherwise download, stamp and save.
    Every raw file carries a fetched_utc column so the vintage is auditable."""
    p = cache_path(name)
    if os.path.exists(p):
        df = pd.read_csv(p, parse_dates=["date"])
        age_h = (pd.Timestamp.now("UTC").tz_localize(None) - pd.Timestamp(df["fetched_utc"].iloc[0])).total_seconds() / 3600
        if OFFLINE or age_h < CACHE_MAX_AGE_H:
            return df
    if OFFLINE:
        halt(source, f"offline mode and no cache at {p}")
    try:
        df = fetch_fn()
    except RuntimeError:
        raise
    except Exception as e:  # network / parse errors -> named halt
        halt(source, f"download failed: {type(e).__name__}: {e}")
    if df is None or df.empty:
        halt(source, "download returned no rows")
    keys = [c for c in df.columns if c in ("date", "key", "aoi")]
    if os.path.exists(p):   # merge: new vintage wins on overlap; rows the provider has rolled off (ENTSOG 5y window) are kept
        prev = pd.read_csv(p, parse_dates=["date"]).drop(columns="fetched_utc")
        df = pd.concat([prev, df]).drop_duplicates(keys, keep="last")
    df = df.sort_values(keys).reset_index(drop=True)
    df["fetched_utc"] = pd.Timestamp.now("UTC").tz_localize(None).isoformat(timespec="seconds")
    df.to_csv(p, index=False)
    return pd.read_csv(p, parse_dates=["date"])

def get(url, source, **kw):
    r = requests.get(url, timeout=HTTP_TIMEOUT, **kw)
    if r.status_code != 200:
        halt(source, f"HTTP {r.status_code} from {url.split('?')[0]}: {r.text[:300]}")
    return r

def year_chunks(start, end, months=12):
    edges = list(pd.date_range(start, end, freq=f"{months}MS")) + [pd.Timestamp(end)]
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if a < b]

print(pd.DataFrame({"raw_dir": [RAW_DIR], "offline": [OFFLINE], "cache_max_age_h": [CACHE_MAX_AGE_H]}))

# %% FETCH 1: POWER (ENTSO-E A65 actual total load, Italy)
def parse_entsoe(xml_text):
    """Daily mean MW (Europe/Rome calendar day). Works for PT15M and PT60M resolutions."""
    root = ET.fromstring(xml_text)
    ns = {"n": root.tag.split("}")[0].strip("{")}
    if "Acknowledgement" in root.tag:
        return None, root.findtext(".//n:Reason/n:text", default="?", namespaces=ns)
    area = root.findtext(".//n:outBiddingZone_Domain.mRID", namespaces=ns)
    rows = []
    for per in root.iterfind(".//n:Period", ns):
        t0 = pd.Timestamp(per.findtext("n:timeInterval/n:start", namespaces=ns))
        step = pd.Timedelta(per.findtext("n:resolution", namespaces=ns).replace("PT", "").lower().replace("m", "min").replace("h", "h"))
        for p in per.iterfind("n:Point", ns):
            rows.append((t0 + (int(p.findtext("n:position", namespaces=ns)) - 1) * step, float(p.findtext("n:quantity", namespaces=ns))))
    return (area, pd.DataFrame(rows, columns=["ts", "mw"])), None

def fetch_power():
    tok = os.environ.get("ENTSOE_TOKEN")
    if not tok:
        halt("POWER/ENTSO-E", "ENTSOE_TOKEN environment variable not set")
    parts = []
    for a, b in year_chunks(FETCH_START, TODAY.normalize()):
        url = (f"https://web-api.tp.entsoe.eu/api?securityToken={tok}&documentType=A65&processType=A16"
               f"&outBiddingZone_Domain={ENTSOE_AREA}&periodStart={a:%Y%m%d}0000&periodEnd={b:%Y%m%d}0000")
        r = requests.get(url, timeout=HTTP_TIMEOUT)
        res, err = parse_entsoe(r.text)
        if res is None:
            halt("POWER/ENTSO-E", f"API acknowledgement instead of data ({a.date()}): {err}")
        area, df = res
        if area != ENTSOE_AREA:
            halt("POWER/ENTSO-E", f"area ID did not verify: got {area}")
        parts.append(df)
    d = pd.concat(parts).drop_duplicates("ts")
    d["date"] = d["ts"].dt.tz_convert("Europe/Rome").dt.tz_localize(None).dt.normalize()
    g = d.groupby("date")["mw"].agg(["mean", "count"])
    full = g["count"].max()            # intervals per day differ (DST, 15-min switch): require >=90% of the day's mode
    exp = d.groupby("date")["ts"].apply(lambda s: s.diff().median()).map(lambda x: pd.Timedelta("1D") / x if pd.notna(x) else np.nan)
    ok = g["count"] >= 0.9 * exp.reindex(g.index).fillna(full)
    return g.loc[ok, ["mean"]].rename(columns={"mean": "value"}).reset_index()

# %% FETCH 2: GAS (ENTSOG, Snam point FNC-00005 'Industrial Consumers (IT)')
def verify_entsog_point():
    op, pt, direc, label = ENTSOG_POINT
    r = get(f"https://transparency.entsog.eu/api/v1/operatorpointdirections?pointKey={pt}&operatorKey={op}&directionKey={direc}&limit=10", "GAS/ENTSOG")
    rows = r.json().get("operatorpointdirections", [])
    labels = {x.get("pointLabel") for x in rows}
    if label not in labels:
        halt("GAS/ENTSOG", f"point {pt} did not verify: expected '{label}', got {labels or 'nothing'}")
    return rows[0].get("pointType")

def fetch_gas():
    ptype = verify_entsog_point()
    op, pt, direc, label = ENTSOG_POINT
    parts = []
    start = max(pd.Timestamp(FETCH_START), TODAY.normalize() - pd.DateOffset(years=5) + pd.Timedelta(days=7))  # API serves a rolling 5y window
    for a, b in year_chunks(start, TODAY.normalize()):
        url = (f"https://transparency.entsog.eu/api/v1/operationalData?pointDirection={op}{pt}{direc}"
               f"&indicator=Physical%20Flow&periodType=day&timezone=CET&from={a:%Y-%m-%d}&to={b:%Y-%m-%d}&limit=-1")
        js = get(url, "GAS/ENTSOG").json()
        parts.append(pd.DataFrame(js.get("operationalData", [])))
    d = pd.concat(parts)
    if d.empty or set(d["pointLabel"]) != {label}:
        halt("GAS/ENTSOG", "returned rows are not for the verified point")
    if set(d["unit"]) != {"kWh/d"}:
        halt("GAS/ENTSOG", f"unexpected unit {set(d['unit'])}")
    d["date"] = pd.to_datetime(d["periodFrom"].str[:10])
    d = d.drop_duplicates("date", keep="last")
    return pd.DataFrame({"date": d["date"], "value": d["value"].astype(float) / 1e6,   # GWh/d
                         "flow_status": d.get("flowStatus"), "point_type": ptype})

# %% FETCH 3: NO2 (Sentinel-5P TROPOMI OFFL via CDSE Statistical API, server-side AOI stats)
NO2_EVALSCRIPT = """//VERSION=3
function setup(){return {input:[{bands:["NO2","dataMask"]}],
 output:[{id:"no2",bands:1,sampleType:"FLOAT32"},{id:"dataMask",bands:1}]};}
function evaluatePixel(s){return {no2:[s.NO2],dataMask:[s.dataMask]};}"""

def aoi_bbox(lat, lon):
    dlat, dlon = AOI_HALF
    km_ns, km_ew = 2 * dlat * 111.0, 2 * dlon * 111.0 * math.cos(math.radians(lat))
    assert km_ns <= 30 and km_ew <= 30, f"AOI larger than 30x30 km at {lat},{lon}"
    return [lon - dlon, lat - dlat, lon + dlon, lat + dlat]

def cdse_token():
    cid, sec = os.environ.get("CDSE_CLIENT_ID"), os.environ.get("CDSE_CLIENT_SECRET")
    if not cid or not sec:
        halt("NO2/Copernicus", "CDSE_CLIENT_ID / CDSE_CLIENT_SECRET not set")
    r = requests.post("https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token",
                      data={"grant_type": "client_credentials", "client_id": cid, "client_secret": sec}, timeout=HTTP_TIMEOUT)
    if r.status_code != 200:
        halt("NO2/Copernicus", f"auth failed HTTP {r.status_code}: {r.text[:200]}")
    return r.json()["access_token"]

def no2_request(bbox, a, b, token):
    body = {"input": {"bounds": {"bbox": bbox, "properties": {"crs": "http://www.opengis.net/def/crs/EPSG/0/4326"}},
                      "data": [{"type": "sentinel-5p-l2", "dataFilter": {"timeliness": "OFFL"},
                                "processing": {"minQa": NO2_MIN_QA}}]},
            "aggregation": {"timeRange": {"from": f"{a:%Y-%m-%d}T00:00:00Z", "to": f"{b:%Y-%m-%d}T00:00:00Z"},
                            "aggregationInterval": {"of": "P1D"}, "evalscript": NO2_EVALSCRIPT, "resx": 0.05, "resy": 0.05},
            "calculations": {"default": {}}}
    r = requests.post("https://sh.dataspace.copernicus.eu/api/v1/statistics", json=body,
                      headers={"Authorization": f"Bearer {token}"}, timeout=HTTP_TIMEOUT * 3)
    if r.status_code != 200:
        halt("NO2/Copernicus", f"statistics HTTP {r.status_code} (quota?): {r.text[:300]}")
    return r.json().get("data", [])

def fetch_no2():
    rows = []
    for name, (lat, lon) in AOIS.items():
        for a, b in year_chunks(FETCH_START, TODAY.normalize(), months=6):
            for d in no2_request(aoi_bbox(lat, lon), a, b, cdse_token()):
                st = d["outputs"]["no2"]["bands"]["B0"]["stats"]
                n, nd = st.get("sampleCount", 0), st.get("noDataCount", 0)
                rows.append((d["interval"]["from"][:10], name, st.get("mean"), (n - nd) / n if n else 0.0))
    df = pd.DataFrame(rows, columns=["date", "aoi", "value", "coverage"])
    df["date"] = pd.to_datetime(df["date"])
    if df["value"].notna().sum() == 0:
        halt("NO2/Copernicus", "no valid NO2 statistics returned")
    return df

# %% FETCH 4-5: PORTS and SHIPS (IMF PortWatch, ArcGIS FeatureServer)
def verify_portwatch(layer, ids):
    where = "portid IN (" + ",".join(f"'{k}'" for k in ids) + ")"
    js = get(f"{PW}/{layer}/FeatureServer/0/query", "PortWatch", params={"where": where, "outFields": "portid,portname", "f": "json"}).json()
    got = {f["attributes"]["portid"]: f["attributes"]["portname"] for f in js.get("features", [])}
    bad = {k: (v, got.get(k)) for k, v in ids.items() if v.lower() not in str(got.get(k, "")).lower()}
    if bad:
        halt(f"PortWatch/{layer}", f"IDs did not verify (expected, got): {bad}")

def arcgis_all(layer, where, fields, source):
    rows, off = [], 0
    while True:
        js = get(f"{PW}/{layer}/FeatureServer/0/query", source, params={
            "where": where, "outFields": fields, "orderByFields": "ObjectId", "resultOffset": off,
            "resultRecordCount": 1000, "f": "json"}).json()
        if "error" in js:
            halt(source, f"ArcGIS error {js['error']}")
        feats = [f["attributes"] for f in js.get("features", [])]
        rows += feats; off += len(feats)
        if not feats or not js.get("exceededTransferLimit"):
            return pd.DataFrame(rows)

def fetch_ports():
    verify_portwatch("PortWatch_ports_database", PORTS)
    where = "portid IN (" + ",".join(f"'{k}'" for k in PORTS) + f") AND date >= '{FETCH_START}'"
    d = arcgis_all("Daily_Ports_Data", where, "date,portid,portname,import,export", "PORTS/PortWatch")
    return pd.DataFrame({"date": pd.to_datetime(d["date"]), "key": d["portid"],
                         "value": d["import"].astype(float) + d["export"].astype(float)})

def fetch_ships():
    verify_portwatch("PortWatch_chokepoints_database", CHOKEPOINTS)
    where = "portid IN (" + ",".join(f"'{k}'" for k in CHOKEPOINTS) + f") AND date >= '{FETCH_START}'"
    d = arcgis_all("Daily_Chokepoints_Data", where, "date,portid,portname,n_total", "SHIPS/PortWatch")
    return pd.DataFrame({"date": pd.to_datetime(d["date"]), "key": d["portid"], "value": d["n_total"].astype(float)})

# %% FETCH 6-7: STRESS and CURVE (ECB Data Portal)
def ecb_series(key, source, must_contain):
    r = get(f"https://data-api.ecb.europa.eu/service/data/{key}?format=csvdata&startPeriod={FETCH_START}", source)
    d = pd.read_csv(io.StringIO(r.text))
    if d.empty or d["KEY"].iloc[0] != key.replace("/", "."):
        halt(source, f"series {key} did not verify")
    title = str(d["TITLE_COMPL"].iloc[0])
    if not all(s.lower() in title.lower() for s in must_contain):
        halt(source, f"series {key} title does not match {must_contain}: {title[:120]}")
    d = d.dropna(subset=["OBS_VALUE"])
    return pd.Series(d["OBS_VALUE"].values, index=pd.to_datetime(d["TIME_PERIOD"]), name=key), title

def fetch_stress():
    s, _ = ecb_series(ECB_CISS, "STRESS/ECB", ["Italy", "CISS"])
    return pd.DataFrame({"date": s.index, "value": s.values})

def fetch_curve():
    s10, _ = ecb_series(ECB_YC10, "CURVE/ECB", ["Euro area", "Government bond"])
    s3, _ = ecb_series(ECB_YC3M, "CURVE/ECB", ["Euro area", "Government bond"])
    sp = (s10 - s3).dropna()
    return pd.DataFrame({"date": sp.index, "value": sp.values})

# %% FETCH CONTROL + VALIDATION: Open-Meteo ERA5 (Milan), Eurostat
def fetch_weather():
    end = (TODAY - pd.Timedelta(days=2)).date()
    r = get(f"https://archive-api.open-meteo.com/v1/archive?latitude={MILAN[0]}&longitude={MILAN[1]}"
            f"&start_date={FETCH_START}&end_date={end}&daily=temperature_2m_mean&models=era5&timezone=Europe%2FRome",
            "WEATHER/Open-Meteo")
    js = r.json()
    if js.get("error"):
        halt("WEATHER/Open-Meteo", js.get("reason"))
    return pd.DataFrame({"date": pd.to_datetime(js["daily"]["time"]), "value": js["daily"]["temperature_2m_mean"]}).dropna()

def fetch_eurostat(name):
    code, flt = EUROSTAT[name]
    r = get(f"https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{code}", f"{name}/Eurostat", params=flt)
    js = r.json()
    for dim, val in flt.items():   # verify every filter dimension came back as a single requested code
        cats = js["dimension"][dim]["category"]["index"]
        if list(cats) != [val]:
            halt(f"{name}/Eurostat", f"{code} dimension {dim} did not verify: {list(cats)[:5]}")
    times = {v: k for k, v in js["dimension"]["time"]["category"]["index"].items()}
    vals = {times[int(i)]: v for i, v in js["value"].items()}
    idx = pd.PeriodIndex(list(vals), freq=flt["freq"]).to_timestamp()
    return pd.DataFrame({"date": idx, "value": list(vals.values())})

# %% LOAD ALL SOURCES (halt if any fails; collect all failures first so one run names them all)
FETCHERS = {"POWER": fetch_power, "GAS": fetch_gas, "NO2": fetch_no2, "PORTS": fetch_ports, "SHIPS": fetch_ships,
            "STRESS": fetch_stress, "CURVE": fetch_curve, "WEATHER": fetch_weather,
            "GDP": lambda: fetch_eurostat("GDP"), "ESI": lambda: fetch_eurostat("ESI"), "IP": lambda: fetch_eurostat("IP")}

def load_all(fetchers):
    raw, errors = {}, []
    for name, fn in fetchers.items():
        try:
            raw[name] = cached(name.lower(), fn, name)
        except RuntimeError as e:
            errors.append(str(e))
    if errors:
        raise RuntimeError("Run halted. Failing sources:\n  " + "\n  ".join(errors))
    return raw

raw = load_all(FETCHERS)

def series_summary(raw):
    out = []
    for k, d in raw.items():
        dd = d["date"].drop_duplicates().sort_values()
        step = dd.diff().median()
        freq = "daily" if step <= pd.Timedelta("1D") else ("monthly" if step < pd.Timedelta("40D") else "quarterly")
        lag = SOURCES.get(k, {}).get("lag", WEATHER_LAG if k == "WEATHER" else None)
        out.append(dict(series=k, first=dd.iloc[0].date(), last=dd.iloc[-1].date(), freq=freq, rows=len(d),
                        lag_d=lag, fetched_utc=d["fetched_utc"].iloc[0]))
    return pd.DataFrame(out).set_index("series")

summary = series_summary(raw)
for k in list(SOURCES) + ["WEATHER"]:   # last observation must be inside the window: known by release, not stale
    last = pd.Timestamp(summary.loc[k, "last"])
    if (RELEASE - last).days > STALE_DAYS:
        halt(k, f"last observation {last.date()} older than {STALE_DAYS} days at release {RELEASE.date()}")
print(summary)

# %% DATA CATALOG
CATALOG = [
    ("POWER", f"ENTSO-E Transparency A65/A16 {ENTSOE_AREA}", "daily (from 15/60-min)", "2d", "+",
     "Electricity demand tracks industrial and commercial activity", "ENTSO-E T&C: free reuse with attribution", "Actual Total Load, as served"),
    ("GAS", f"ENTSOG {ENTSOG_POINT[0]}{ENTSOG_POINT[1]}{ENTSOG_POINT[2]} Physical Flow", "daily (gas day)", "3d", "+",
     "Gas to large industry on the transmission grid; excludes thermal plants (FNC-00006) and distribution (DIS-00005)",
     "ENTSOG Transparency Platform: free reuse with attribution", "provisional values revised later"),
    ("NO2", f"Copernicus CDSE Statistical API, sentinel-5p-l2 NO2 OFFL, minQa={NO2_MIN_QA}, 6 AOIs", "daily -> weekly median", "10d", "+",
     "Tropospheric NO2 over industrial clusters proxies combustion/industrial output",
     "Copernicus free & open; CDSE processing-unit/request QUOTAS apply", "S5P L2 OFFL (processor v1.x/v2.x mix as served)"),
    ("PORTS", f"IMF PortWatch Daily_Ports_Data import+export, {','.join(PORTS)}", "daily -> weekly sum", "10d", "+",
     "Trade volumes through the 8 largest Italian ports", "IMF PortWatch terms: attribution, non-commercial caveats", "AIS-based estimates, history re-estimated"),
    ("SHIPS", f"IMF PortWatch Daily_Chokepoints_Data n_total, {','.join(CHOKEPOINTS)}", "daily -> weekly sum", "10d", "+",
     "Mediterranean-bound transits lead Italian port arrivals by 1-3 weeks", "IMF PortWatch terms (same provider as PORTS)", "AIS-based estimates, history re-estimated"),
    ("STRESS", f"ECB Data Portal {ECB_CISS}", "daily (business)", "2d", "-",
     "Financial stress tightens credit and leads activity by quarters", "ECB: free reuse with source attribution", "New CISS"),
    ("CURVE", f"ECB Data Portal {ECB_YC10} minus {ECB_YC3M}", "daily (business)", "2d", "+",
     "Term spread predicts growth/recessions (Estrella-Mishkin); AAA euro-area curve", "ECB: free reuse with source attribution", "Svensson AAA curve"),
    ("WEATHER", f"Open-Meteo archive ERA5 temperature_2m_mean {MILAN}", "daily", f"{WEATHER_LAG}d", "control",
     "Weather adjustment of POWER, GAS, NO2 only; never a signal",
     "Open-Meteo free tier is NON-COMMERCIAL only (CC BY 4.0 data; commercial use needs a paid plan); ERA5 Copernicus licence", "ERA5T recent days, final ERA5 later"),
    ("GDP", "Eurostat namq_10_gdp B1GQ CLV_PCH_SM SCA IT", "quarterly", "~30-60d", "validation", "Validation only", "Eurostat: free reuse with attribution", "as served"),
    ("ESI", "Eurostat ei_bssi_m_r2 BS-ESI-I SA IT", "monthly", "~0d", "validation", "Validation only", "Eurostat: free reuse with attribution", "as served"),
    ("IP", "Eurostat sts_inpr_m PRD B-D CA PCH_SM IT", "monthly", "~40d", "validation", "Validation only", "Eurostat: free reuse with attribution", "as served"),
]
catalog = pd.DataFrame(CATALOG, columns=["name", "provider_id", "frequency", "publication_lag", "sign", "rationale", "licence", "product_version"])
catalog.to_csv(f"{OUT_DIR}/data_catalog.csv", index=False)
print(catalog[["name", "provider_id", "frequency", "publication_lag", "sign"]].to_string(index=False))

# %% CALENDAR: Italian public holidays and working days per ISO week
def easter(y):
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 19 * l) // 433
    return pd.Timestamp(y, (h + l - 7 * m + 90) // 25, (h + l - 7 * m + 33 * ((h + l - 7 * m + 90) // 25) + 19) % 32)

def it_holidays(years):
    fixed = ["01-01", "01-06", "04-25", "05-01", "06-02", "08-15", "11-01", "12-08", "12-25", "12-26"]
    hol = [pd.Timestamp(f"{y}-{md}") for y in years for md in fixed]
    hol += [easter(y) + pd.Timedelta(days=1) for y in years]   # Easter Monday
    return pd.DatetimeIndex(sorted(hol))

def weekly_workdays(weeks):
    days = pd.date_range(weeks.min(), weeks.max() + pd.Timedelta(days=6))
    hol = it_holidays(range(days.year.min(), days.year.max() + 1))
    work = pd.Series(((days.weekday < 5) & ~days.isin(hol)).astype(float), index=days)
    return work.groupby(work.index - pd.to_timedelta(work.index.weekday, unit="D")).sum().reindex(weeks)

print(pd.DataFrame({"holidays_2026": it_holidays([2026]).strftime("%d-%b")}).T)

# %% WEEKLY AGGREGATION UNDER THE AS-KNOWN RULE
def monday(idx):
    return idx - pd.to_timedelta(idx.weekday, unit="D")

def week_index(R):
    return pd.date_range(pd.Timestamp(FETCH_START) - pd.Timedelta(days=pd.Timestamp(FETCH_START).weekday()), R, freq="W-MON")

def known(df, lag, R):
    """As-known rule: observation usable at release R only if date + lag <= R."""
    return df[df["date"] + pd.Timedelta(days=lag) <= R]

def to_weekly(daily, lag, R, how, min_obs):
    """daily: Series indexed by date. A week (Mon-Sun) exists only once its Sunday + lag <= R,
    so a partial week is never published and later revised by construction."""
    g = daily.dropna().groupby(monday(daily.dropna().index))
    w = g.agg(how).where(g.count() >= min_obs)
    weeks = week_index(R)
    w = w.reindex(weeks)
    w[weeks + pd.Timedelta(days=6 + lag) > R] = np.nan
    return w

def daily_panel(df, keys):
    """Long (date,key,value) -> daily total, NaN on any day where a member is missing (no fill)."""
    p = df.pivot_table(index="date", columns="key", values="value", aggfunc="last").reindex(columns=list(keys))
    return p.sum(axis=1, min_count=len(keys))

def weekly_no2(df, R, ref):
    """Per AOI: weekly median of valid days (coverage >= threshold, value > 0), NaN if < 3 days.
    Composite = mean over AOIs of log(median) minus the AOI's frozen reference log level."""
    d = known(df, SOURCES["NO2"]["lag"], R)
    d = d[(d["coverage"] >= NO2_MIN_DAY_COVERAGE) & (d["value"] > 0)]   # <=0 column means are noise, not emissions
    cols = {}
    for aoi in AOIS:
        s = d[d["aoi"] == aoi].set_index("date")["value"]
        cols[aoi] = np.log(to_weekly(s, SOURCES["NO2"]["lag"], R, "median", NO2_MIN_VALID_DAYS))
    W = pd.DataFrame(cols)
    if ref is None:
        return W
    dev = W - pd.Series(ref)
    return dev.mean(axis=1).where(dev.notna().sum(axis=1) >= NO2_MIN_AOIS)

def weekly_inputs(raw, R, no2_ref):
    """Log weekly level for log series, plain level for STRESS/CURVE; plus weather regressors."""
    out = {}
    for k in ["POWER", "GAS", "STRESS", "CURVE"]:
        s = known(raw[k], SOURCES[k]["lag"], R).set_index("date")["value"]
        out[k] = to_weekly(s, SOURCES[k]["lag"], R, SOURCES[k]["how"], SOURCES[k]["min_obs"])
    for k, keys in [("PORTS", PORTS), ("SHIPS", CHOKEPOINTS)]:
        s = daily_panel(known(raw[k], SOURCES[k]["lag"], R), keys)
        out[k] = to_weekly(s, SOURCES[k]["lag"], R, "sum", 7)
    for k in ["POWER", "GAS", "PORTS", "SHIPS"]:
        out[k] = np.log(out[k].where(out[k] > 0))
    out["NO2"] = weekly_no2(raw["NO2"], R, no2_ref)
    t = known(raw["WEATHER"], WEATHER_LAG, R).set_index("date")["value"]
    X = pd.DataFrame({"HDD": to_weekly((HDD_BASE - t).clip(lower=0), WEATHER_LAG, R, "sum", 7),
                      "CDD": to_weekly((t - CDD_BASE).clip(lower=0), WEATHER_LAG, R, "sum", 7)})
    X["WD"] = weekly_workdays(X.index)
    return pd.DataFrame(out)[list(SOURCES)], X

# %% TRANSFORM, WEATHER/CALENDAR ADJUSTMENT, STANDARDISATION
def in_base(idx, cfg):
    m = ~((idx >= cfg["base_excl"][0]) & (idx <= cfg["base_excl"][1]))
    if cfg.get("base_start") is not None:
        m &= idx >= cfg["base_start"]
    return m

def yoy_adjusted(Y, X, betas):
    """52-week log difference minus the weather/calendar effect.
    Regressing log y on (HDD, CDD, WD) and taking the residual, then differencing,
    equals dy - beta'dX; we ESTIMATE beta on the differenced data because the
    level regression is dominated by trend and seasonality (spurious fit)."""
    dY = Y - Y.shift(YOY_WEEKS)
    dX = X - X.shift(YOY_WEEKS)
    out = dY.copy()
    for k, v in SOURCES.items():
        if v["tf"] == "level":
            out[k] = Y[k]
        elif v["wx"] and betas is not None:
            b = betas[k]
            out[k] = dY[k] - (dX["HDD"] * b["HDD"] + dX["CDD"] * b["CDD"] + dX["WD"] * b["WD"])
    return out

def smooth(x, n):
    return x.rolling(n, min_periods=n).mean()   # strict: no partial windows, no fill

def estimate_betas(Y, X, cfg):
    dY, dX = Y - Y.shift(YOY_WEEKS), X - X.shift(YOY_WEEKS)
    betas, rows = {}, []
    for k in [k for k, v in SOURCES.items() if v["wx"]]:
        d = pd.concat([dY[k], dX], axis=1).dropna()
        d = d[in_base(d.index, cfg)]
        fit = sm.OLS(d[k], sm.add_constant(d[["HDD", "CDD", "WD"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 8})
        betas[k] = fit.params[["HDD", "CDD", "WD"]].to_dict()
        rows.append(dict(series=k, n=int(fit.nobs), r2=round(fit.rsquared, 3), **{f"b_{c}": round(fit.params[c], 5) for c in ["HDD", "CDD", "WD"]},
                         **{f"t_{c}": round(fit.tvalues[c], 2) for c in ["HDD", "CDD", "WD"]}))
    return betas, (pd.DataFrame(rows).set_index("series") if rows else pd.DataFrame())

def estimate_params(raw, R, cfg):
    """Everything frozen at launch: NO2 AOI reference, weather betas, per-series and sub-index base mean/std."""
    W_aoi = weekly_no2(raw["NO2"], R, None)
    no2_ref = W_aoi[W_aoi.index.year == NO2_REF_YEAR].mean().to_dict()
    Y, X = weekly_inputs(raw, R, no2_ref)
    betas, beta_tab = estimate_betas(Y, X, cfg)
    x = smooth(yoy_adjusted(Y, X, betas), cfg["smooth"])
    xb = x[in_base(x.index, cfg)]
    mu, sd = xb.mean().to_dict(), xb.std().to_dict()
    z = (x - pd.Series(mu)) / pd.Series(sd) * pd.Series({k: v["sign"] for k, v in SOURCES.items()})
    sub = {}
    for s, mem in [("now", cfg["members_now"]), ("lead", cfg["members_lead"])]:
        m = z[mem].mean(axis=1).where(z[mem].notna().all(axis=1))
        mb = m[in_base(m.index, cfg)]
        sub[s] = dict(mean=mb.mean(), std=mb.std(), n=int(mb.notna().sum()))
    return dict(base_version=BASE_VERSION, launch=str(R.date()), no2_ref=no2_ref, betas=betas, mu=mu, sd=sd, sub=sub,
                cfg=dict(smooth=cfg["smooth"], members_now=cfg["members_now"], members_lead=cfg["members_lead"])), beta_tab

def compute_scores(raw, R, params, cfg):
    """Pure function of (inputs as known at R, frozen params). Validation series cannot enter."""
    assert not set(VALIDATION) & set(k for k in raw if k in SOURCES), "validation series in inputs"
    Y, X = weekly_inputs(raw, R, params["no2_ref"])
    x = smooth(yoy_adjusted(Y, X, params["betas"]), cfg["smooth"])
    z = (x - pd.Series(params["mu"])) / pd.Series(params["sd"]) * pd.Series({k: v["sign"] for k, v in SOURCES.items()})
    out = z.add_prefix("z_")
    for s, mem in [("now", cfg["members_now"]), ("lead", cfg["members_lead"])]:
        m = z[mem].mean(axis=1).where(z[mem].notna().all(axis=1))
        out[s] = (m - params["sub"][s]["mean"]) / params["sub"][s]["std"]
        out[f"cov_{s}"] = z[mem].notna().sum(axis=1).astype(str) + f"/{len(mem)}"
    assert not any(c.startswith(("z_GDP", "z_ESI", "z_IP")) for c in out.columns)
    return out

# %% FREEZE / LOAD BASE PARAMETERS (BASE_VERSION)
if os.path.exists(PARAMS_FILE):
    params = json.load(open(PARAMS_FILE))
    beta_tab = pd.DataFrame(params["betas"]).T
    print(f"Loaded frozen base parameters {PARAMS_FILE} (launch {params['launch']})")
else:
    params, beta_tab = estimate_params(raw, LAUNCH_RELEASE, cfg)
    json.dump(params, open(PARAMS_FILE, "w"), indent=1, default=float)
    print(f"Froze base parameters to {PARAMS_FILE}")
print(beta_tab)
print(pd.DataFrame({"base_mean": params["mu"], "base_std": params["sd"]}).round(4))
print(pd.DataFrame(params["sub"]).T)

# %% SCORES AS KNOWN AT THIS RELEASE
def band(x):
    if pd.isna(x):
        return "n/a"
    return next(lbl for th, lbl in BANDS if x >= th)

def latest(scores, col):
    s = scores[col].dropna()
    return (s.index[-1], s.iloc[-1]) if len(s) else (pd.NaT, np.nan)

scores = compute_scores(raw, RELEASE, params, cfg)
assert scores.index.is_monotonic_increasing and not scores.index.duplicated().any()
assert scores.dropna(how="all", subset=["now", "lead"]).index.max() + pd.Timedelta(days=6) <= RELEASE
scores["now_13w"] = scores["now"].rolling(13, min_periods=13).mean()
scores["display"] = (50 + 10 * scores["now"]).clip(0, 100)
scores["band"] = scores["now"].map(band)
scores["lead_band"] = scores["lead"].map(band)
scores["base_version"] = BASE_VERSION
wk_now, now_val = latest(scores, "now")
wk_lead, lead_val = latest(scores, "lead")
print(scores.dropna(subset=["now"]).tail(8).round(2).to_string())

# %% VALIDATION SERIES: quarterly / monthly alignment
def ex_covid(idx_start, idx_end):
    return (idx_end < COVID[0]) | (idx_start > COVID[1])

def quarterly(scores, raw):
    q = scores["now"].groupby(scores.index.to_period("Q")).agg(["mean", "count"])
    q = q[q["count"] >= 10]["mean"].rename("now")          # need most of the quarter observed
    g = raw["GDP"].set_index(raw["GDP"]["date"].dt.to_period("Q"))["value"].rename("gdp_yoy")
    d = pd.concat([q, g], axis=1).dropna()
    keep = ex_covid(d.index.start_time, d.index.end_time)
    return d[keep], d

def monthly(scores, raw):
    m = scores["now"].groupby(scores.index.to_period("M")).mean().rename("now")
    e = raw["ESI"].set_index(raw["ESI"]["date"].dt.to_period("M"))["value"].rename("esi")
    ip = raw["IP"].set_index(raw["IP"]["date"].dt.to_period("M"))["value"].rename("ip_yoy")
    d = pd.concat([m, e, ip], axis=1).dropna(subset=["now"])
    return d[ex_covid(d.index.start_time, d.index.end_time)]

Q, Q_all = quarterly(scores, raw)
M = monthly(scores, raw)
print(Q.round(2).tail(8)); print(M.round(2).tail(6))

# %% SCORECARD a-c
card = []
def add(test, metric, value, n, threshold=None, passed=None):
    card.append(dict(test=test, metric=metric, value=round(float(value), 3) if pd.notna(value) else np.nan, n=int(n),
                     threshold=threshold, result=("PASS" if passed else "FAIL") if passed is not None else "review"))

pa = Q["now"].corr(Q["gdp_yoy"]); sp = Q["now"].corr(Q["gdp_yoy"], method="spearman")
add("a", "Pearson quarterly Now vs GDP y/y (ex-COVID)", pa, len(Q), THRESH["a_pearson"], pa >= THRESH["a_pearson"])
add("a", "Spearman quarterly Now vs GDP y/y (ex-COVID)", sp, len(Q))
dq = Q_all.diff().dropna()
dq = dq[ex_covid((dq.index - 1).start_time, dq.index.end_time)]   # both quarters of each change outside COVID
agree = (np.sign(dq["now"]) == np.sign(dq["gdp_yoy"])).mean()
add("b", "Direction agreement dNow vs dGDP y/y (ex-COVID)", agree, len(dq), THRESH["b_direction"], agree >= THRESH["b_direction"])
mm_e, mm_i = M.dropna(subset=["esi"]), M.dropna(subset=["ip_yoy"])
ce, ci = mm_e["now"].corr(mm_e["esi"]), mm_i["now"].corr(mm_i["ip_yoy"])
c_pass = (ce >= THRESH["c_corr"]) and (ci >= THRESH["c_corr"])
add("c", "Monthly Now vs ESI (ex-COVID)", ce, len(mm_e), THRESH["c_corr"], c_pass)
add("c", "Monthly Now vs IP y/y (ex-COVID)", ci, len(mm_i), THRESH["c_corr"], c_pass)
PUBLISH = bool(pa >= THRESH["a_pearson"])
print(pd.DataFrame(card).to_string(index=False))

# %% SCORECARD d: event check (human review, no pass/fail)
for name, (a, b) in {"COVID lockdown Mar-Apr 2020": ("2020-02-03", "2020-05-25"),
                     "Energy-price shock 2022": ("2022-06-06", "2022-12-26")}.items():
    print(f"--- {name}")
    print(scores.loc[a:b, ["now", "lead"] + [f"z_{k}" for k in SOURCES]].round(2).to_string())

# %% SCORECARD e: lead test (cross-correlation, 13-week smoothing)
def ccf(lead, now, lags=range(0, 27)):
    return pd.Series({k: lead.corr(now.shift(-k)) for k in lags})   # corr(lead_t, now_{t+k})

sm13 = lambda s: s.rolling(13, min_periods=13).mean()
CCF = pd.DataFrame({"LEAD": ccf(sm13(scores["lead"]), sm13(scores["now"]))})
for k in LEAD_MEMBERS:
    CCF[k] = ccf(sm13(scores[f"z_{k}"]), sm13(scores["now"]))
n_ccf = int(pd.concat([sm13(scores["lead"]), sm13(scores["now"])], axis=1).dropna().shape[0])
peak_lag, peak_r = int(CCF["LEAD"].idxmax()), CCF["LEAD"].max()
LEADS = (peak_lag > 0) and (peak_r >= THRESH["e_corr"])
add("e", f"Lead peak CCF at lag {peak_lag}w", peak_r, n_ccf, THRESH["e_corr"], LEADS)
LEAD_LABEL = "SCAI-Lead" if LEADS else "SCAI-Lead (relabel: coincident)"
if not LEADS:
    print("Lead index does not lead; relabel as coincident")
print(pd.DataFrame({c: [int(CCF[c].idxmax()), round(CCF[c].max(), 3)] for c in CCF}, index=["peak_lag_w", "peak_corr"]))

# %% SCORECARD f: robustness
def score_variant(raw, cfg_v, refit=True):
    p = estimate_params(raw, LAUNCH_RELEASE, cfg_v)[0] if refit else params
    return compute_scores(raw, RELEASE, p, cfg_v)

def gdp_pearson(sc):
    q, _ = quarterly(sc, raw)
    return q["now"].corr(q["gdp_yoy"]), len(q)

rob = []
for k in NOW_MEMBERS:
    v = score_variant(raw, {**cfg, "members_now": [m for m in NOW_MEMBERS if m != k]})
    r, n = gdp_pearson(v)
    rob.append(dict(variant=f"drop {k}", corr_with_base=scores["now"].corr(v["now"]), gdp_pearson=r, n_q=n))
Z = scores[[f"z_{k}" for k in NOW_MEMBERS]].dropna()
Zb = Z[in_base(Z.index, cfg)]
evals, evecs = np.linalg.eigh(np.cov(((Z - Zb.mean()) / Zb.std()).T))
pc1 = ((Z - Zb.mean()) / Zb.std()) @ evecs[:, -1]
pc1_corr = abs(pc1.corr(scores.loc[Z.index, "now"]))
rob.append(dict(variant="PC1 vs equal weight", corr_with_base=pc1_corr, gdp_pearson=np.nan, n_q=len(Z),
                flag="LOW (<0.9)" if pc1_corr < THRESH["f_pc1"] else ""))
for s in [2, 4, 8]:
    v = score_variant(raw, {**cfg, "smooth": s})
    r, n = gdp_pearson(v)
    rob.append(dict(variant=f"smooth {s}w", corr_with_base=scores["now"].corr(v["now"]), gdp_pearson=r, n_q=n))
v = score_variant(raw, {**cfg, "base_start": ALT_BASE_START})
r, n = gdp_pearson(v)
rob.append(dict(variant=f"base from {ALT_BASE_START.date()}", corr_with_base=scores["now"].corr(v["now"]), gdp_pearson=r, n_q=n))
rob = pd.DataFrame(rob)
add("f", "PC1 vs equal-weight Now", pc1_corr, len(Z), THRESH["f_pc1"], pc1_corr >= THRESH["f_pc1"])
print(rob.round(3).to_string(index=False))

# %% SCORECARD g + save scorecard
scorecard = pd.DataFrame(card)
scorecard.to_csv(f"{OUT_DIR}/validation_scorecard.csv", index=False)
print(scorecard.to_string(index=False))
if not PUBLISH:
    print("DO NOT PUBLISH: score does not track GDP")

# %% NEWS DECOMPOSITION vs last Monday
def news(raw, R, params, cfg):
    """d score = sum_i (1/n) * d z_i / sd_sub. Exact because the score is linear in member z."""
    prev = compute_scores(raw, R - pd.Timedelta(days=7), params, cfg)
    w1, s1 = latest(scores, "now"); w0, s0 = latest(prev, "now")
    n, sd = len(cfg["members_now"]), params["sub"]["now"]["std"]
    rows = {k: (scores.loc[w1, f"z_{k}"] - prev.loc[w0, f"z_{k}"]) / n / sd for k in cfg["members_now"]}
    d = pd.Series(rows, name="contribution")
    assert abs(d.sum() - (s1 - s0)) < 1e-9
    return d, (w0, s0, w1, s1)

contrib, (w0, s0, w1, s1) = news(raw, RELEASE, params, cfg)
print(pd.DataFrame({"contribution": contrib.round(3)}).T, f"\nNow {s0:.2f} (wk {w0.date()}) -> {s1:.2f} (wk {w1.date()})")

# %% PUBLICATION LOG (append-only) + scai_weekly.csv
LOG = f"{OUT_DIR}/scai_publication_log.csv"
def log_row():
    return dict(release=str(RELEASE.date()), run_utc=pd.Timestamp.now("UTC").tz_localize(None).isoformat(timespec="seconds"),
                base_version=BASE_VERSION, week_now=str(wk_now.date()), now=round(now_val, 6), band_now=band(now_val),
                week_lead=str(wk_lead.date()), lead=round(lead_val, 6), band_lead=band(lead_val),
                display=round(float(np.clip(50 + 10 * now_val, 0, 100)), 2), published=PUBLISH,
                **{f"z_{k}": round(scores.loc[wk_now if SOURCES[k]["sub"] == "now" else wk_lead, f"z_{k}"], 6) for k in SOURCES})

row = log_row()
old = pd.read_csv(LOG) if os.path.exists(LOG) else pd.DataFrame()
same = (not old.empty) and ((old["release"] == row["release"]) & (old["now"].round(6) == row["now"]) & (old["lead"].round(6) == row["lead"])).any()
if not same:   # append only; a changed re-run of the same release is appended as a new row, never overwritten
    pd.DataFrame([row]).to_csv(LOG, mode="a", header=not os.path.exists(LOG), index=False)
out_cols = ["now", "now_13w", "lead", "display", "band", "lead_band"] + [f"z_{k}" for k in SOURCES] + ["cov_now", "cov_lead", "base_version"]
weekly_out = scores[out_cols].dropna(how="all", subset=["now", "lead"])
weekly_out.index.name = "week"
weekly_out.to_csv(f"{OUT_DIR}/scai_weekly.csv")
print(pd.read_csv(LOG).tail(3).to_string(index=False))

# %% HEADLINE + CHARTS
if PUBLISH:
    print(f"SCAI-Now {RELEASE.date()} (week of {wk_now.date()}): {now_val:+.2f} SD [{band(now_val)}], display {50 + 10 * now_val:.0f}, "
          f"13w avg {scores['now_13w'].dropna().iloc[-1]:+.2f}")
    print(f"{LEAD_LABEL} (week of {wk_lead.date()}): {lead_val:+.2f} SD [{band(lead_val)}]")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for lo, hi, c in [(1, 9, "#d9f0d3"), (0.5, 1, "#eef7ea"), (-1, -0.5, "#fbe6e6"), (-9, -1, "#f6cccc")]:
        ax.axhspan(lo, hi, color=c, lw=0)
    s = scores.loc["2020":]
    ax.plot(s.index, s["now"], color="#1f4e79", lw=1.6, label="SCAI-Now")
    ax.plot(s.index, s["lead"], color="#c55a11", lw=1.2, label=LEAD_LABEL)
    ax.set_ylim(-4, 4); ax.set_ylabel("SD vs base"); ax.axvspan(*COVID, color="grey", alpha=0.08, label="COVID (excluded from base)")
    ax2 = ax.twinx()
    g = raw["GDP"].set_index("date")["value"].loc["2020":]
    ax2.plot(g.index + pd.offsets.QuarterEnd(0) - pd.Timedelta(days=45), g.values, "k--", lw=1, label="GDP y/y % (context)")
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
ax.axhline(THRESH["e_corr"], color="grey", ls=":"); ax.set_xlabel("lag k (weeks): corr(Lead_t, Now_t+k)")
ax.legend(fontsize=8); ax.set_title("Lead-lag cross-correlation (13w smoothed)")
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/chart_c_ccf.png", dpi=150); plt.show()

# %% ACCEPTANCE TESTS
tests = []
# 1. Leakage: truncate raw data at a past Monday; the score at that Monday must equal the full run exactly.
R0 = RELEASE - pd.Timedelta(weeks=26)
trunc = {k: (d[d["date"] <= R0] if k in SOURCES or k == "WEATHER" else d) for k, d in raw.items()}
s_tr = compute_scores(trunc, R0, params, cfg)
s_fu = compute_scores(raw, R0, params, cfg)
wk0, v_tr = latest(s_tr, "now")
same_rel = np.isclose(v_tr, s_fu.loc[wk0, "now"], rtol=0, atol=0)
same_hist = np.isclose(v_tr, scores.loc[wk0, "now"], rtol=0, atol=0)   # a week's value is final once known
tests.append(dict(test="1 leakage", detail=f"R0={R0.date()} wk={wk0.date()} trunc={v_tr:.6f} full@R0={s_fu.loc[wk0,'now']:.6f} full@today={scores.loc[wk0,'now']:.6f}",
                  result="PASS" if same_rel and same_hist else "FAIL"))
# 2. Offline: a cache-only reload returns identical raw data.
OFFLINE_SAVED, OFFLINE = OFFLINE, True
raw_off = load_all(FETCHERS)
OFFLINE = OFFLINE_SAVED
ok = all(raw_off[k].drop(columns="fetched_utc").equals(raw[k].drop(columns="fetched_utc")) for k in raw)
tests.append(dict(test="2 offline", detail="cache-only reload identical", result="PASS" if ok else "FAIL"))
# 3. Halt: a source with a wrong ID must stop the run with a named error.
def broken_gas():
    global ENTSOG_POINT
    saved, ENTSOG_POINT = ENTSOG_POINT, ("IT-TSO-0001", "FNC-99999", "exit", "Industrial Consumers (IT)")
    try:
        return fetch_gas()
    finally:
        ENTSOG_POINT = saved
try:
    OFFLINE_SAVED, OFFLINE = OFFLINE, False
    cached("halt_test_gas", broken_gas, "GAS")
    tests.append(dict(test="3 halt", detail="no error raised", result="FAIL"))
except RuntimeError as e:
    tests.append(dict(test="3 halt", detail=str(e)[:110], result="PASS" if "HALT [GAS" in str(e) else "FAIL"))
finally:
    OFFLINE = OFFLINE_SAVED
    if os.path.exists(cache_path("halt_test_gas")):
        os.remove(cache_path("halt_test_gas"))
# 4. Base stability: re-computing each logged release with today's data and frozen params must
#    reproduce the published score; any difference is reported per source as late/revised data.
log = pd.read_csv(LOG)
diffs = []
for _, r in log.drop_duplicates("release", keep="first").iterrows():
    Rr = pd.Timestamp(r["release"])
    if r["base_version"] != BASE_VERSION:
        continue
    sc = compute_scores(raw, Rr, params, cfg)
    wn = pd.Timestamp(r["week_now"])
    d = {k: sc.loc[wn, f"z_{k}"] - r[f"z_{k}"] for k in NOW_MEMBERS if wn in sc.index}
    moved = {k: round(v, 4) for k, v in d.items() if abs(v) > 1e-6}
    diffs.append(dict(release=r["release"], published=r["now"], recomputed=round(sc.loc[wn, "now"], 6), revised_sources=moved or "-"))
diffs = pd.DataFrame(diffs)
unexplained = diffs[(abs(diffs["published"] - diffs["recomputed"]) > 1e-6) & (diffs["revised_sources"] == "-")] if len(diffs) else diffs
tests.append(dict(test="4 base stability", detail=f"{len(diffs)} logged releases; {len(unexplained)} unexplained changes",
                  result="PASS" if len(unexplained) == 0 else "FAIL"))
print(diffs.to_string(index=False)); print(pd.DataFrame(tests).to_string(index=False))

# %% LIMITATIONS
LIMITATIONS = [
    "Relative score: SD units versus the series' own base window, not an absolute level of economic health.",
    "Short base window: PortWatch starts 2019, so y/y history starts 2020 and the ex-COVID base is ~5 years.",
    "y/y base effects: a weak/strong week a year ago moves today's score; COVID window excluded from the base for this reason.",
    "Equal weights are a judgement, not estimated; see the drop-one and PC1 checks.",
    "Services (~70% of GDP) are barely observed: inputs are energy, industry emissions and goods trade.",
    "PortWatch re-estimates history; PORTS (Now) and SHIPS (Lead) share one provider and its AIS methodology.",
    "ENTSOG API serves only a rolling 5 years: GAS (and so SCAI-Now) history starts ~Dec 2021, y/y from ~Dec 2022; cache accumulates history from launch.",
    "ENTSOG provisional flows are revised; ENTSO-E load is revised; published scores can be restated (logged).",
    "Weather uses ERA5T for recent days, later replaced by final ERA5; one station-equivalent point (Milan).",
    "Term spread gave a false recession signal in 2022-24 (inversion without recession).",
    "Lead horizons differ: SHIPS leads by weeks, STRESS and CURVE by quarters; one Lead number mixes horizons.",
    "STRESS and CURVE enter as levels, not 52-week log differences (log of a negative spread is undefined).",
    "Venice = PortWatch port1005 (Lido-Venezia); Malamocco (port1006) is not included.",
]
print("\n".join(f"- {l}" for l in LIMITATIONS))
