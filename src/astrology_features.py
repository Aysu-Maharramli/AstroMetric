import os
import json
import itertools
import numpy as np
import pandas as pd
from tqdm import tqdm
from datetime import timezone
from dateutil import parser

from astropy.time import Time
from astropy.coordinates import (
    EarthLocation,
    get_body,
    SkyCoord,
    GeocentricTrueEcliptic
)
import astropy.units as u
from sklearn.preprocessing import StandardScaler

# ------------------------------
# Load data
# ------------------------------

os.chdir("/Users/aysumeherremli/Desktop/Projects/AstroMetric")
df = pd.read_csv("data/processed/astrometric_merged.csv")

# ------------------------------
# 1. Parse birth info
# ------------------------------

def parse_birth(row):
    try:
        data = json.loads(row)
        std_time = data.get("StdTime", "").strip()
        if not std_time:
            raise ValueError("Missing StdTime")

        dt_local = parser.parse(std_time, dayfirst=True)
        dt_utc = dt_local.astimezone(timezone.utc)
        offset_hrs = dt_local.utcoffset().total_seconds() / 3600

        loc = data.get("Location", {})
        loc_name = loc.get("Name", "")
        country = loc_name.split(",")[-1].strip() if "," in loc_name else None

        return pd.Series({
            "birth_year_local": dt_local.year,
            "birth_month_local": dt_local.month,
            "birth_day_local": dt_local.day,
            "birth_hour_local": dt_local.hour,
            "birth_minute_local": dt_local.minute,

            "birth_year": dt_utc.year,
            "birth_month": dt_utc.month,
            "birth_day": dt_utc.day,
            "birth_hour_utc": dt_utc.hour,
            "birth_minute_utc": dt_utc.minute,

            "timezone_offset_hr": offset_hrs,
            "longitude": loc.get("Longitude"),
            "latitude": loc.get("Latitude"),
            "country": country,
            "location": loc_name
        })
    except:
        return pd.Series({
            "birth_year_local": None, "birth_month_local": None, "birth_day_local": None,
            "birth_hour_local": None, "birth_minute_local": None,
            "birth_year": None, "birth_month": None, "birth_day": None,
            "birth_hour_utc": None, "birth_minute_utc": None,
            "timezone_offset_hr": None, "longitude": None, "latitude": None,
            "country": None, "location": None
        })

astro_df = df["birth_info"].apply(parse_birth)
df = pd.concat([df, astro_df], axis=1)

# ------------------------------
# 2. Helper functions
# ------------------------------

ZODIAC = ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo",
          "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces"]

def longitude_to_zodiac(lon_deg):
    return ZODIAC[int((lon_deg % 360) // 30)]

# ------------------------------
# 3. Ascendant
# ------------------------------

def compute_ascendant(row):
    try:
        if pd.isna(row.latitude) or pd.isna(row.longitude):
            return None

        dt = Time(f"{row.birth_year}-{row.birth_month:02d}-{row.birth_day:02d} "
                  f"{row.birth_hour_utc:02d}:{row.birth_minute_utc:02d}:00", scale="utc")

        loc = EarthLocation(lat=row.latitude * u.deg, lon=row.longitude * u.deg)
        lst = dt.sidereal_time("mean", longitude=loc.lon).deg

        eps = np.radians(23.4367)
        phi = np.radians(row.latitude)
        lst_rad = np.radians(lst)

        asc_rad = np.arctan2(
            -np.cos(lst_rad),
            np.sin(lst_rad) * np.cos(eps) + np.tan(phi) * np.sin(eps)
        )
        asc_deg = (np.degrees(asc_rad) + 180) % 360

        return longitude_to_zodiac(asc_deg)
    except:
        return None

tqdm.pandas()
df["ascendant_sign"] = df.progress_apply(compute_ascendant, axis=1)

# ------------------------------
# 4. Planetary Longitudes
# ------------------------------

PLANETS = ["sun", "moon", "mercury", "venus", "mars", "jupiter", "saturn", "uranus", "neptune"]

def planet_longitude(body, t):
    coord = get_body(body, t)
    ecl = coord.transform_to(GeocentricTrueEcliptic(obstime=t))
    return ecl.lon.deg % 360

def planetary_placements(row):
    try:
        if pd.isna(row.birth_year):
            return pd.Series({f"{p}_lon": None for p in PLANETS} |
                             {f"{p}_sign": None for p in PLANETS})

        t = Time(f"{row.birth_year}-{row.birth_month:02d}-{row.birth_day:02d} "
                 f"{row.birth_hour_utc:02d}:{row.birth_minute_utc:02d}:00", scale="utc")

        result = {}
        for p in PLANETS:
            lon = planet_longitude(p, t)
            result[f"{p}_lon"] = lon
            result[f"{p}_sign"] = longitude_to_zodiac(lon)
        return pd.Series(result)
    except:
        return pd.Series({f"{p}_lon": None for p in PLANETS} |
                         {f"{p}_sign": None for p in PLANETS})

planet_df = df.progress_apply(planetary_placements, axis=1)
df = pd.concat([df, planet_df], axis=1)

# ------------------------------
# 5. Aspects (using cached longitudes)
# ------------------------------

ASPECTS = {"conjunction": 0, "sextile": 60, "square": 90, "trine": 120, "opposition": 180}
ORB = 8

def aspect_diff(a, b):
    diff = abs(a - b) % 360
    return min(diff, 360 - diff)

def detect_aspect(a, b):
    d = aspect_diff(a, b)
    for name, angle in ASPECTS.items():
        if abs(d - angle) <= ORB:
            return name
    return None

def planetary_aspects(row):
    try:
        longitudes = {col.replace("_lon", ""): row[col] 
                      for col in row.index if col.endswith("_lon") and pd.notna(row[col])}

        aspects = []
        for p1, p2 in itertools.combinations(longitudes.keys(), 2):
            asp = detect_aspect(longitudes[p1], longitudes[p2])
            if asp:
                aspects.append(f"{p1}-{p2}:{asp}")
        return "; ".join(aspects)
    except:
        return None

df["major_aspects"] = df.progress_apply(planetary_aspects, axis=1)

# ------------------------------
# 6. Equal Houses
# ------------------------------

def compute_houses(row):
    try:
        if pd.isna(row.ascendant_sign):
            return pd.Series({f"house_{i}": None for i in range(1, 13)})

        asc_index = ZODIAC.index(row.ascendant_sign)
        asc_lon = asc_index * 30

        return pd.Series({
            f"house_{i}": (asc_lon + 30 * (i - 1)) % 360
            for i in range(1, 13)
        })
    except:
        return pd.Series({f"house_{i}": None for i in range(1, 13)})

house_df = df.progress_apply(compute_houses, axis=1)
df = pd.concat([df, house_df], axis=1)

# ------------------------------
# 7. Aspect stats
# ------------------------------

df["aspect_harmony"] = df["major_aspects"].str.count("trine") + df["major_aspects"].str.count("sextile")
df["aspect_tension"] = df["major_aspects"].str.count("square") + df["major_aspects"].str.count("opposition")
df["aspect_total"] = df["major_aspects"].str.count(":")
df["aspect_balance"] = df["aspect_harmony"] - df["aspect_tension"]

# ------------------------------
# 8. Element ratios
# ------------------------------

fire = ["Aries", "Leo", "Sagittarius"]
earth = ["Taurus", "Virgo", "Capricorn"]
air = ["Gemini", "Libra", "Aquarius"]
water = ["Cancer", "Scorpio", "Pisces"]

df["fire_element"] = df[["sun_sign", "moon_sign", "ascendant_sign"]].isin(fire).sum(axis=1)
df["earth_element"] = df[["sun_sign", "moon_sign", "ascendant_sign"]].isin(earth).sum(axis=1)
df["air_element"] = df[["sun_sign", "moon_sign", "ascendant_sign"]].isin(air).sum(axis=1)
df["water_element"] = df[["sun_sign", "moon_sign", "ascendant_sign"]].isin(water).sum(axis=1)

df["fire_ratio"] = df["fire_element"] / 3
df["earth_ratio"] = df["earth_element"] / 3
df["air_ratio"] = df["air_element"] / 3
df["water_ratio"] = df["water_element"] / 3

# ------------------------------
# 9. Extra features
# ------------------------------

df["hemisphere"] = df["latitude"].apply(lambda x: "Northern" if pd.notna(x) and x > 0
                                        else ("Southern" if pd.notna(x) else None))

df["birth_period"] = pd.cut(
    df["birth_hour_local"].fillna(-1),
    bins=[-1, 6, 12, 18, 24],
    labels=["Night", "Morning", "Afternoon", "Evening"]
)

# ------------------------------
# 10. Save
# ------------------------------

df.to_csv("data/processed/astrometric_features.csv", index=False)
print(df.shape)
print(f"Feature-engineered dataset saved: {df.shape[0]} rows, {df.shape[1]} columns")    