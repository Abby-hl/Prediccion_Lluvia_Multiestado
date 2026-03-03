# scripts/build_dataset.py
import os
import re
import glob
import unicodedata
import pandas as pd
import numpy as np
from io import StringIO

# =========================
# CONFIG
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))

DATA_RAW_DIR = os.path.join(PROJECT_DIR, "data_raw")
DATA_PROCESSED_DIR = os.path.join(PROJECT_DIR, "data_processed")

START_DATE = "2011-01-01"
END_DATE   = "2021-12-31"

OUT_PATH = os.path.join(DATA_PROCESSED_DIR, "dataset_multiestado.csv")

# Guadalajara -> JALISCO
TARGET_ESTADOS = {
    "MICHOACAN",
    "VERACRUZ",
    "JALISCO",
    "NUEVO LEON",
    "BAJA CALIFORNIA",
    "SONORA",
    "CHIHUAHUA",
    "CHIAPAS",
    "OAXACA",
}

# =========================
# HELPERS
# =========================
def strip_accents(s: str) -> str:
    if s is None:
        return ""
    s = str(s)
    return "".join(
        c for c in unicodedata.normalize("NFKD", s)
        if not unicodedata.combining(c)
    )

def temporada_por_mes(m: int) -> str:
    if m in (12, 1, 2): return "invierno"
    if m in (3, 4, 5):  return "primavera"
    if m in (6, 7, 8):  return "verano"
    return "otono"

def categoria_lluvia(x: float) -> str:
    if pd.isna(x): return "desconocida"
    if x == 0: return "sin_lluvia"
    if x < 5: return "baja"
    if x < 20: return "media"
    return "alta"

def minmax_norm(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    mn, mx = s.min(skipna=True), s.max(skipna=True)
    if pd.isna(mn) or pd.isna(mx) or mx == mn:
        return pd.Series([np.nan] * len(s), index=s.index)
    return (s - mn) / (mx - mn)

def normaliza_estado(s: str) -> str | None:
    """Normaliza nombres de estado (acentos, variantes y alias comunes)."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return None

    s0 = strip_accents(str(s)).upper().strip()
    s0 = re.sub(r"\s+", " ", s0)

    # CDMX / DF
    if s0 in ("DISTRITO FEDERAL", "D.F.", "DF", "CIUDAD DE MEXICO", "CDMX", "MEXICO D F"):
        return "CIUDAD DE MEXICO"

    # Guadalajara realmente es ciudad -> Jalisco
    if "GUADALAJARA" in s0:
        return "JALISCO"

    # Estados objetivo + variantes
    if "MICHOACAN" in s0: return "MICHOACAN"
    if "VERACRUZ" in s0: return "VERACRUZ"
    if "NUEVO LEON" in s0: return "NUEVO LEON"
    if "CHIHUAHUA" in s0: return "CHIHUAHUA"
    if "CHIAPAS" in s0: return "CHIAPAS"
    if "OAXACA" in s0: return "OAXACA"
    if "JALISCO" in s0: return "JALISCO"
    if "SONORA" in s0: return "SONORA"

    # Baja California
    if "BAJA CALIFORNIA SUR" in s0: return "BAJA CALIFORNIA SUR"
    if "BAJA CALIFORNIA" in s0: return "BAJA CALIFORNIA"

    return s0

def parse_station_header(lines: list[str]) -> dict:
    text = "\n".join(lines[:400])

    m_est = re.search(r"ESTACI[ÓO]N\s*:\s*(\d+)", text, re.IGNORECASE)
    m_edo = re.search(r"ESTADO\s*:\s*([A-ZÁÉÍÓÚÑ .]+)", text, re.IGNORECASE)
    m_nom = re.search(r"NOMBRE\s*:\s*(.+)", text, re.IGNORECASE)

    return {
        "id_estacion": m_est.group(1).strip() if m_est else None,
        "estado": normaliza_estado(m_edo.group(1)) if m_edo else None,
        "nombre_estacion": m_nom.group(1).strip() if m_nom else None,
    }

# =========================
# LECTURA DIARIOS dia*.txt
# =========================
def parse_diario_txt(path: str) -> pd.DataFrame:
    with open(path, "r", encoding="latin-1", errors="ignore") as f:
        lines = f.read().splitlines()

    meta = parse_station_header(lines)

    # Fallback id desde el nombre del archivo: dia30166.txt -> 30166
    if not meta["id_estacion"]:
        m = re.search(r"dia(\d+)", os.path.basename(path), re.IGNORECASE)
        if m:
            meta["id_estacion"] = m.group(1)

    start_idx = None
    for i, ln in enumerate(lines):
        up = ln.upper()
        if ("FECHA" in up) and ("PRECIP" in up):
            start_idx = i
            break
    if start_idx is None:
        raise ValueError("No encontré encabezado FECHA/PRECIP")

    table_text = "\n".join(lines[start_idx:])
    df = pd.read_csv(StringIO(table_text), sep=r"\s+", engine="python")
    df.columns = [c.strip().upper() for c in df.columns]

    df["FECHA"] = pd.to_datetime(df["FECHA"], format="%Y-%m-%d", errors="coerce")
    df = df.dropna(subset=["FECHA"])

    for col in df.columns:
        if col == "FECHA":
            continue
        df[col] = df[col].replace(["NULO", "NUL0", "NULL", ""], np.nan)
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["id_estacion"] = str(meta["id_estacion"]).strip() if meta["id_estacion"] else None
    df["estado"] = meta["estado"]
    df["nombre_estacion"] = meta["nombre_estacion"]
    return df

# =========================
# LECTURA NORMALES nor*.txt
# =========================
def parse_normales_txt(path: str) -> pd.DataFrame | None:
    with open(path, "r", encoding="latin-1", errors="ignore") as f:
        lines = f.read().splitlines()

    meta = parse_station_header(lines)

    if not meta["id_estacion"]:
        nums = re.findall(r"\d+", os.path.basename(path))
        if nums:
            meta["id_estacion"] = nums[-1]

    if not meta["id_estacion"]:
        return None

    meses_map = {"ENE":1,"FEB":2,"MAR":3,"ABR":4,"MAY":5,"JUN":6,"JUL":7,"AGO":8,"SEP":9,"OCT":10,"NOV":11,"DIC":12}
    meses_keys = list(meses_map.keys())

    def extraer_fila_normal(seccion_nombre: str) -> list[float] | None:
        idx = None
        for i, ln in enumerate(lines):
            if strip_accents(seccion_nombre).upper() in strip_accents(ln).upper():
                idx = i
                break
        if idx is None:
            return None

        for j in range(idx, min(idx + 220, len(lines))):
            ln = lines[j].strip()
            if strip_accents(ln).upper().startswith("NORMAL"):
                nums = re.findall(r"[-+]?\d+(?:\.\d+)?", ln)
                if len(nums) >= 12:
                    return [float(x) for x in nums[:12]]
        return None

    tmax = extraer_fila_normal("TEMPERATURA MAXIMA")
    tmin = extraer_fila_normal("TEMPERATURA MINIMA")
    prcp = extraer_fila_normal("PRECIPITACION")

    if (tmax is None) and (tmin is None) and (prcp is None):
        return None

    rows = []
    for i, mkey in enumerate(meses_keys):
        rows.append({
            "id_estacion": str(meta["id_estacion"]).strip(),
            "mes": meses_map[mkey],
            "temp_max_norm": tmax[i] if tmax is not None else np.nan,
            "temp_min_norm": tmin[i] if tmin is not None else np.nan,
            "precipitacion_norm": prcp[i] if prcp is not None else np.nan,
        })

    return pd.DataFrame(rows)

# =========================
# LECTURA RADIACIÓN NASA POWER (MULTI-CSV)
# =========================
def estado_desde_nombre_radiacion(filename: str) -> str | None:
    base = os.path.basename(filename).lower()
    m = re.search(r"radiacion_([a-z0-9_]+)_\d{4}_\d{4}\.csv", base)
    if not m:
        return None
    token = m.group(1).replace("_", " ")
    return normaliza_estado(token)

def load_radiacion_power_multi() -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(DATA_RAW_DIR, "radiacion_*_2011_2021.csv")))
    if not files:
        print("[WARN] No encontré radiacion_*_2011_2021.csv, sigo sin radiación.")
        return pd.DataFrame(columns=["fecha", "estado", "radiacion_solar"])

    frames = []
    for fp in files:
        edo = estado_desde_nombre_radiacion(fp)
        if edo is None:
            print(f"[WARN] No pude inferir estado desde {os.path.basename(fp)} (me lo salto).")
            continue

        if edo not in TARGET_ESTADOS:
            continue

        r = pd.read_csv(fp)
        r.columns = [c.strip().upper().replace("\ufeff", "") for c in r.columns]

        required = {"YEAR", "DOY", "ALLSKY_SFC_SW_DWN"}
        if not required.issubset(set(r.columns)):
            print(f"[WARN] {os.path.basename(fp)} no trae {required}, columnas={list(r.columns)} (me lo salto).")
            continue

        r["YEAR"] = pd.to_numeric(r["YEAR"], errors="coerce")
        r["DOY"] = pd.to_numeric(r["DOY"], errors="coerce")
        r["ALLSKY_SFC_SW_DWN"] = pd.to_numeric(r["ALLSKY_SFC_SW_DWN"], errors="coerce")
        r = r.dropna(subset=["YEAR", "DOY"])

        r["fecha"] = pd.to_datetime(
            r["YEAR"].astype(int).astype(str) + r["DOY"].astype(int).astype(str),
            format="%Y%j",
            errors="coerce"
        )

        r["estado"] = edo
        r["radiacion_solar"] = r["ALLSKY_SFC_SW_DWN"]

        frames.append(r[["fecha", "estado", "radiacion_solar"]].dropna(subset=["fecha"]))

    if not frames:
        print("[WARN] No pude cargar ninguna radiación válida.")
        return pd.DataFrame(columns=["fecha", "estado", "radiacion_solar"])

    rad = pd.concat(frames, ignore_index=True)
    rad = rad.groupby(["fecha", "estado"], as_index=False).mean(numeric_only=True)
    return rad

# =========================
# CONTAMINANTES (emisiones_nacionales.csv) -> POR ESTADO
# =========================
def load_contaminantes_emisiones_por_estado() -> pd.DataFrame:
    fp = os.path.join(DATA_RAW_DIR, "emisiones_nacionales.csv")
    if not os.path.exists(fp):
        print("[WARN] No encontré emisiones_nacionales.csv, sigo sin contaminantes.")
        return pd.DataFrame(columns=["estado"])

    em = pd.read_csv(fp)
    em.columns = [c.strip() for c in em.columns]

    if "Entidad_federativa" not in em.columns:
        posibles = [c for c in em.columns if strip_accents(c).lower().startswith("entidad")]
        if posibles:
            em = em.rename(columns={posibles[0]: "Entidad_federativa"})
        else:
            print("[WARN] No encontré columna Entidad_federativa en emisiones_nacionales.csv")
            return pd.DataFrame(columns=["estado"])

    em["estado"] = em["Entidad_federativa"].apply(normaliza_estado)
    em = em[em["estado"].isin(TARGET_ESTADOS)].copy()

    # columnas según tu archivo
    col_map = {
        "SO_2": "so2",
        "CO": "co",
        "NOx": "nox",
        "COV": "cov",
        "PM_010": "pm10",
        "PM_2_5": "pm25",
        "NH_3": "nh3",
    }

    presentes = {k: v for k, v in col_map.items() if k in em.columns}
    if not presentes:
        print("[WARN] No detecté columnas de contaminantes esperadas en emisiones_nacionales.csv.")
        return pd.DataFrame(columns=["estado"])

    for col in presentes.keys():
        em[col] = pd.to_numeric(em[col], errors="coerce")

    # suma por estado (perfil total estatal)
    agg_dict = {col: "sum" for col in presentes.keys()}
    em_state = em.groupby("estado", as_index=False).agg(agg_dict)

    # renombre final
    em_state = em_state.rename(columns=presentes)
    return em_state

# =========================
# MAIN
# =========================
def main():
    os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)

    # 1) Diarios
    diarios = sorted(glob.glob(os.path.join(DATA_RAW_DIR, "dia*")))
    if not diarios:
        raise FileNotFoundError("No encontré archivos dia* en data_raw")

    df_list = []
    for p in diarios:
        try:
            df_list.append(parse_diario_txt(p))
        except Exception as e:
            print(f"[WARN] No pude leer {os.path.basename(p)}: {e}")

    if not df_list:
        raise RuntimeError("No pude leer ningún dia*.txt (todos fallaron).")

    df = pd.concat(df_list, ignore_index=True)

    # rango 2011-2021
    df = df[(df["FECHA"] >= START_DATE) & (df["FECHA"] <= END_DATE)].copy()

    # renombres base
    rename_map = {"FECHA":"fecha", "PRECIP":"precipitacion", "TMAX":"temp_max", "TMIN":"temp_min", "EVAP":"evap"}
    for k, v in rename_map.items():
        if k in df.columns:
            df = df.rename(columns={k: v})

    df["id_estacion"] = df["id_estacion"].astype(str).str.strip()
    df["estado"] = df["estado"].apply(normaliza_estado)

    # ✅ Filtra SOLO estados objetivo
    df = df[df["estado"].isin(TARGET_ESTADOS)].copy()

    df["mes"] = df["fecha"].dt.month.astype(int)
    df["precipitacion"] = pd.to_numeric(df["precipitacion"], errors="coerce")
    df["temp_max"] = pd.to_numeric(df.get("temp_max"), errors="coerce")
    df["temp_min"] = pd.to_numeric(df.get("temp_min"), errors="coerce")

    # 2) Normales
    normales_files = sorted(glob.glob(os.path.join(DATA_RAW_DIR, "nor*")))
    nor_list = []
    for p in normales_files:
        try:
            n = parse_normales_txt(p)
            if n is not None and len(n) > 0:
                nor_list.append(n)
        except Exception as e:
            print(f"[WARN] No pude leer normales {os.path.basename(p)}: {e}")

    if nor_list:
        nor = pd.concat(nor_list, ignore_index=True)
        nor["id_estacion"] = nor["id_estacion"].astype(str).str.strip()
        nor["mes"] = nor["mes"].astype(int)
        nor = nor.groupby(["id_estacion","mes"], as_index=False).mean(numeric_only=True)
        df = df.merge(nor, on=["id_estacion","mes"], how="left")
    else:
        df["temp_max_norm"] = np.nan
        df["temp_min_norm"] = np.nan
        df["precipitacion_norm"] = np.nan

    # 3) Fallback por estación+mes si faltan normales
    if df["precipitacion_norm"].isna().mean() > 0.50:
        fb_pr = df.groupby(["id_estacion","mes"], as_index=False).agg(
            precipitacion_norm=("precipitacion","mean")
        )
        df = df.drop(columns=["precipitacion_norm"]).merge(fb_pr, on=["id_estacion","mes"], how="left")

    if df["temp_max_norm"].isna().mean() > 0.50:
        fb_tmax = df.groupby(["id_estacion","mes"], as_index=False).agg(
            temp_max_norm=("temp_max","mean")
        )
        df = df.drop(columns=["temp_max_norm"]).merge(fb_tmax, on=["id_estacion","mes"], how="left")

    if df["temp_min_norm"].isna().mean() > 0.50:
        fb_tmin = df.groupby(["id_estacion","mes"], as_index=False).agg(
            temp_min_norm=("temp_min","mean")
        )
        df = df.drop(columns=["temp_min_norm"]).merge(fb_tmin, on=["id_estacion","mes"], how="left")

    # 4) Radiación (merge por fecha + estado)
    rad = load_radiacion_power_multi()
    if len(rad) > 0:
        df = df.merge(rad, on=["fecha", "estado"], how="left")
    else:
        df["radiacion_solar"] = np.nan

    # 5) ✅ Contaminantes (merge por estado)
    cont = load_contaminantes_emisiones_por_estado()
    if len(cont) > 0:
        df = df.merge(cont, on="estado", how="left")
    else:
        print("[WARN] No se pudieron integrar contaminantes (contaminantes vacío).")

    # 6) Features
    df["temporada"] = df["mes"].apply(temporada_por_mes)
    df["lluvia_binaria"] = (df["precipitacion"].fillna(0) > 0).astype(int)
    df["categoria"] = df["precipitacion"].apply(categoria_lluvia)
    df["radiacion_solar_norm"] = minmax_norm(df["radiacion_solar"])

    # Normaliza contaminantes si existen
    cont_cols = [c for c in ["so2","co","nox","cov","pm10","pm25","nh3"] if c in df.columns]
    for c in cont_cols:
        df[f"{c}_norm"] = minmax_norm(df[c])

    # 7) Dataset final
    base_cols = [
        "fecha",
        "temporada",
        "categoria",
        "id_estacion",
        "precipitacion_norm",
        "temp_max_norm",
        "temp_min_norm",
        "radiacion_solar_norm",
        "lluvia_binaria",
        "estado",
    ]
    extra_cols = [f"{c}_norm" for c in cont_cols]

    out_cols = base_cols + extra_cols
    out = df[out_cols].copy()

    out.to_csv(OUT_PATH, index=False, encoding="utf-8")

    print(f"✅ Dataset listo: {OUT_PATH}")
    print(f"Filas: {len(out):,} | Estaciones: {out['id_estacion'].nunique()} | Estados: {out['estado'].nunique()}")
    print("\nEstados en el dataset:")
    print(sorted(out["estado"].dropna().unique().tolist()))

    print("\n--- % NaN por columna ---")
    print((out.isna().mean() * 100).round(2))

    if extra_cols:
        print("\n✅ Contaminantes agregados (normalizados):")
        print(extra_cols)
    else:
        print("\n⚠️ No se agregaron contaminantes (no detectados o no presentes).")

if __name__ == "__main__":
    main()