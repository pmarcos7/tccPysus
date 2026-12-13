import gc
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
import pysus

from utils import GOLD_DIR, obter_codigos_rmc_ibge

ANOS = [2022, 2023, 2024, 2025, 2026]

COLUNAS_SINAN = [
    "DT_NOTIFIC", "NU_ANO", "ID_MN_RESI", "ID_MUNICIP",
    "CLASSI_FIN", "HOSPITALIZ", "EVOLUCAO", "CS_SEXO",
]

MAPA_CLASSIFICACAO = {
    "10": "Dengue",
    "11": "Dengue com Sinais de Alarme",
    "12": "Dengue Grave",
    "5": "Descartado",
    "8": "Inconclusivo",
}


def _extrair_caminhos(file_bag) -> list[Path]:
    """Extrai os caminhos locais dos arquivos baixados do FileBag do PySUS 2.12."""
    caminhos = []
    itens = file_bag if isinstance(file_bag, (list, tuple)) else list(file_bag)
    for item in itens:
        p = Path(str(getattr(item, "path", item)))
        if p.exists():
            caminhos.append(p)
    return caminhos


def processar_sinan_rmc():
    mapa_rmc = obter_codigos_rmc_ibge()
    codigos_rmc = set(mapa_rmc.keys())

    lotes = []

    for ano in ANOS:
        print(f"[SINAN] Buscando Dengue {ano}...")
        try:
            bag = pysus.ftp.sinan("DENG", year=ano)
        except Exception as e:
            print(f"[SINAN] {ano} indisponível ou erro ao baixar: {e}")
            continue

        caminhos = _extrair_caminhos(bag)
        if not caminhos:
            print(f"[SINAN] Nenhum arquivo retornado para {ano}.")
            continue

        for caminho in caminhos:
            schema_cols = set(pq.read_schema(caminho).names)
            cols = [c for c in COLUNAS_SINAN if c in schema_cols]

            df = pq.read_table(caminho, columns=cols).to_pandas()
            df["ID_MN_RESI"] = df["ID_MN_RESI"].astype(str).str.strip().str[:6]

            df_rmc = df[df["ID_MN_RESI"].isin(codigos_rmc)].copy()
            if not df_rmc.empty:
                lotes.append(df_rmc)

            del df, df_rmc
            gc.collect()

    if not lotes:
        raise RuntimeError("Nenhum registro da RMC encontrado no SINAN.")

    df_final = pd.concat(lotes, ignore_index=True)

    df_final["MUNICIPIO_RES"] = df_final["ID_MN_RESI"].map(mapa_rmc)
    df_final["DT_NOTIFIC"] = pd.to_datetime(df_final["DT_NOTIFIC"], errors="coerce")
    df_final["ANO"] = df_final["DT_NOTIFIC"].dt.year
    df_final["MES"] = df_final["DT_NOTIFIC"].dt.month

    classi_str = df_final["CLASSI_FIN"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    df_final["CLASSIFICACAO"] = classi_str.map(MAPA_CLASSIFICACAO).fillna("Em investigação / Outros")

    hosp_str = df_final["HOSPITALIZ"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    df_final["HOSPITALIZADO"] = hosp_str == "1"

    evol_str = df_final["EVOLUCAO"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    df_final["OBITO_DENGUE"] = evol_str == "2"

    saida = GOLD_DIR / "gold_sinan_dengue_rmc.parquet"
    df_final.to_parquet(saida, index=False)
    print(f"[SINAN] Salvo em {saida} ({len(df_final):,} notificações na RMC).")


if __name__ == "__main__":
    processar_sinan_rmc()