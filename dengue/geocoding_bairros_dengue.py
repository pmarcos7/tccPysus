import pandas as pd
from geopy.extra.rate_limiter import RateLimiter
from geopy.geocoders import Nominatim
from tqdm import tqdm

from utils import GOLD_DIR, CACHE_DIR, carregar_json_cache, salvar_json_cache


def geocodificar_localidades() -> None:
    caminho_gold = GOLD_DIR / "gold_dengue_rmc.parquet"
    if not caminho_gold.exists():
        raise FileNotFoundError(
            f"Arquivo {caminho_gold} não encontrado. Rode data_pipeline_dengue.py primeiro."
        )

    df = pd.read_parquet(caminho_gold)

    cache_path = CACHE_DIR / "geocoding_dengue_rmc.json"
    cache_geo = carregar_json_cache(cache_path)

    geolocator = Nominatim(user_agent="tcc_dengue_rmc_heatmap")
    geocode = RateLimiter(geolocator.geocode, min_delay_seconds=1.1)

    # 1) Geocodificação dos 20 municípios da RMC
    municipios = df["MUNICIPIO_RES"].dropna().unique()
    for mun in tqdm(municipios, desc="Geocodificando municípios RMC"):
        chave = f"MUN::{mun}"
        if chave in cache_geo:
            continue
        loc = geocode(f"{mun}, São Paulo, Brasil")
        cache_geo[chave] = {"lat": loc.latitude, "lon": loc.longitude} if loc else None

    # 2) Geocodificação dos bairros de Campinas
    bairros = df["BAIRRO_CAMPINAS"].dropna().unique()
    for bairro in tqdm(bairros, desc="Geocodificando bairros de Campinas"):
        chave = f"BAIRRO::{bairro}"
        if chave in cache_geo:
            continue
        loc = geocode(f"{bairro}, Campinas, São Paulo, Brasil")
        # Bounding box da região de Campinas para evitar coordenadas fora do município
        if loc and (-23.15 <= loc.latitude <= -22.65) and (-47.35 <= loc.longitude <= -46.80):
            cache_geo[chave] = {"lat": loc.latitude, "lon": loc.longitude}
        else:
            cache_geo[chave] = None

    salvar_json_cache(cache_path, cache_geo)

    df["LAT_MUN"] = df["MUNICIPIO_RES"].map(lambda m: (cache_geo.get(f"MUN::{m}") or {}).get("lat"))
    df["LON_MUN"] = df["MUNICIPIO_RES"].map(lambda m: (cache_geo.get(f"MUN::{m}") or {}).get("lon"))

    df["LAT_BAIRRO"] = df["BAIRRO_CAMPINAS"].map(lambda b: (cache_geo.get(f"BAIRRO::{b}") or {}).get("lat"))
    df["LON_BAIRRO"] = df["BAIRRO_CAMPINAS"].map(lambda b: (cache_geo.get(f"BAIRRO::{b}") or {}).get("lon"))

    saida = GOLD_DIR / "gold_dengue_rmc_geo.parquet"
    df.to_parquet(saida, index=False)
    print(f"[Geocoding] Base georreferenciada salva em {saida}.")


if __name__ == "__main__":
    geocodificar_localidades()