import gc
import time
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
import requests
from tqdm import tqdm

from utils import (
    RAW_DIR, SILVER_DIR, GOLD_DIR, CACHE_DIR,
    CIDS_DENGUE, limpar_cep, obter_codigos_rmc_ibge,
    carregar_json_cache, salvar_json_cache,
)

COLUNAS_SIH = [
    "N_AIH", "MUNIC_RES", "MUNIC_MOV", "CEP",
    "DIAG_PRINC", "DT_INTER", "IDADE", "SEXO",
    "CAR_INT", "DIAS_PERM", "MORTE", "UTI_MES_TO",
]


def executar_camada_silver() -> Path:
    """Ingere os Parquets mensais do SIH/SUS em lotes, filtra RMC + Dengue e deduplica."""
    mapa_rmc = obter_codigos_rmc_ibge()
    codigos_rmc = set(mapa_rmc.keys())

    arquivos = sorted(RAW_DIR.glob("*.parquet"))
    if not arquivos:
        raise FileNotFoundError(
            f"Nenhum arquivo .parquet encontrado em {RAW_DIR}. "
            "Verifique o caminho de RAW_DIR no dengue/utils.py."
        )

    lotes = []
    for arq in tqdm(arquivos, desc="Camada Silver (Dengue RMC)"):
        schema_cols = set(pq.read_schema(arq).names)
        cols_disponiveis = [c for c in COLUNAS_SIH if c in schema_cols]

        df = pq.read_table(arq, columns=cols_disponiveis).to_pandas()

        df["MUNIC_RES"] = df["MUNIC_RES"].astype(str).str.strip().str[:6]
        df["MUNIC_MOV"] = df["MUNIC_MOV"].astype(str).str.strip().str[:6]
        df["DIAG_PRINC"] = df["DIAG_PRINC"].astype(str).str.strip().str.upper()

        mask_rmc = df["MUNIC_RES"].isin(codigos_rmc)
        mask_dengue = df["DIAG_PRINC"].str.startswith(CIDS_DENGUE)
        df_filtrado = df.loc[mask_rmc & mask_dengue].copy()

        if not df_filtrado.empty:
            lotes.append(df_filtrado)

        del df, df_filtrado
        gc.collect()

    df_silver = pd.concat(lotes, ignore_index=True) if lotes else pd.DataFrame(columns=COLUNAS_SIH)

    # Deduplicação por N_AIH e limpeza de permanência
    df_silver["N_AIH"] = df_silver["N_AIH"].astype(str).str.strip()
    df_silver = df_silver.drop_duplicates(subset=["N_AIH"]).reset_index(drop=True)

    df_silver["DIAS_PERM"] = pd.to_numeric(df_silver["DIAS_PERM"], errors="coerce")
    df_silver = df_silver[df_silver["DIAS_PERM"].between(0, 60)].copy()

    saida = SILVER_DIR / "silver_dengue_rmc.parquet"
    df_silver.to_parquet(saida, index=False)
    print(f"[Silver] Salvo em {saida} ({len(df_silver):,} internações por Dengue).")
    return saida


def consultar_bairro_viacep(cep: str, cache: dict) -> str | None:
    """Consulta bairro via ViaCEP com cache local e resiliência a falhas."""
    if not isinstance(cep, str) or len(cep) != 8:
        return None
    if cep in cache:
        return cache[cep]

    try:
        resp = requests.get(f"https://viacep.com.br/ws/{cep}/json/", timeout=5)
        if resp.status_code == 200:
            bairro = resp.json().get("bairro") or None
            cache[cep] = bairro
            time.sleep(0.15)
            return bairro
    except Exception:
        return None
    return None


def executar_camada_gold(caminho_silver: Path) -> Path:
    """Enriquece com nomes IBGE, bairros ViaCEP (Campinas) e features temporais."""
    df = pd.read_parquet(caminho_silver)
    mapa_rmc = obter_codigos_rmc_ibge()

    df["MUNICIPIO_RES"] = df["MUNIC_RES"].map(mapa_rmc)
    df["MUNICIPIO_MOV"] = df["MUNIC_MOV"].map(mapa_rmc).fillna("Fora da RMC")
    df["ATENDIDO_FORA"] = df["MUNIC_RES"] != df["MUNIC_MOV"]

    df["TIPO_DENGUE"] = df["DIAG_PRINC"].apply(
        lambda x: "Dengue Grave / Hemorrágica (A91)" if str(x).startswith("A91") else "Dengue Clássica (A90)"
    )

    df["DT_INTER"] = pd.to_datetime(df["DT_INTER"].astype(str), format="%Y%m%d", errors="coerce")
    df["ANO"] = df["DT_INTER"].dt.year
    df["MES"] = df["DT_INTER"].dt.month
    df["ANO_MES"] = df["DT_INTER"].dt.to_period("M").astype(str)
    df["PERIODO_EPIDEMIOLOGICO"] = df["MES"].apply(
        lambda m: "Alta Transmissão (Jan-Mai)" if m in (1, 2, 3, 4, 5) else "Baixa Transmissão (Jun-Dez)"
    )

    df["USOU_UTI"] = pd.to_numeric(df.get("UTI_MES_TO", 0), errors="coerce").fillna(0) > 0
    df["OBITO"] = pd.to_numeric(df.get("MORTE", 0), errors="coerce").fillna(0) == 1

    # Limpeza de CEP vetorizada + enriquecimento de bairros em Campinas via ViaCEP
    df["CEP_LIMPO"] = limpar_cep(df["CEP"])

    cache_cep_path = CACHE_DIR / "viacep_campinas.json"
    cache_cep = carregar_json_cache(cache_cep_path)

    mask_cps = df["MUNICIPIO_RES"] == "Campinas"
    ceps_unicos = df.loc[mask_cps, "CEP_LIMPO"].dropna().unique()

    for cep in tqdm(ceps_unicos, desc="Enriquecendo bairros de Campinas (ViaCEP)"):
        consultar_bairro_viacep(cep, cache_cep)

    salvar_json_cache(cache_cep_path, cache_cep)

    df["BAIRRO_CAMPINAS"] = None
    df.loc[mask_cps, "BAIRRO_CAMPINAS"] = df.loc[mask_cps, "CEP_LIMPO"].map(cache_cep)

    saida = GOLD_DIR / "gold_dengue_rmc.parquet"
    df.to_parquet(saida, index=False)
    print(f"[Gold] Salvo em {saida} ({len(df):,} registros enriquecidos).")
    return saida


if __name__ == "__main__":
    silver = executar_camada_silver()
    executar_camada_gold(silver)