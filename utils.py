# dengue/utils.py
import json
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import requests

# Caminhos apontando para a raiz TCCPYSUS/data/
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"       # ajuste se seus parquets estiverem em outra subpasta
SILVER_DIR = BASE_DIR / "data" / "silver"
GOLD_DIR = BASE_DIR / "data" / "gold"
CACHE_DIR = BASE_DIR / "data" / "cache"

for d in (SILVER_DIR, GOLD_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

CIDS_DENGUE = ("A90", "A91")

MUNICIPIOS_RMC_NOMES = (
    'Americana', 'Artur Nogueira', 'Campinas', 'Cosmópolis',
    'Engenheiro Coelho', 'Holambra', 'Hortolândia', 'Indaiatuba',
    'Itatiba', 'Jaguariúna', 'Monte Mor', 'Morungaba', 'Nova Odessa',
    'Paulínia', 'Pedreira', "Santa Bárbara D'Oeste",
    'Santo Antônio de Posse', 'Sumaré', 'Valinhos', 'Vinhedo',
)


def normalizar_nome(s):
    if not isinstance(s, str):
        return ''
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode('ascii')
    return s.upper().strip()


MUNICIPIOS_RMC_NORMALIZADOS = frozenset(
    normalizar_nome(nome) for nome in MUNICIPIOS_RMC_NOMES
)


def limpar_cep(serie_cep):
    s = serie_cep.copy()
    if pd.api.types.is_float_dtype(s):
        s = s.astype('Int64')
    s = s.astype(str).str.replace(r'\.0$', '', regex=True)
    s = s.str.replace(r'[^0-9]', '', regex=True).str.zfill(8)
    invalidos = {'00000000', '99999999', '11111111'}
    s = s.where(~s.isin(invalidos) & (s.str.len() == 8), np.nan)
    return s


def carregar_json_cache(caminho: Path) -> dict:
    if caminho.exists():
        with open(caminho, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def salvar_json_cache(caminho: Path, dados: dict) -> None:
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=2)


def obter_codigos_rmc_ibge() -> dict[str, str]:
    """Retorna {codigo_6_digitos: nome_municipio} para os 20 municípios da RMC."""
    cache_path = CACHE_DIR / "ibge_rmc.json"
    if cache_path.exists():
        mapa = carregar_json_cache(cache_path)
        if len(mapa) == 20:
            return mapa

    url = "https://servicodados.ibge.gov.br/api/v1/localidades/estados/SP/municipios"
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()

    mapa_rmc = {}
    for item in resp.json():
        nome_ibge = item["nome"]
        if normalizar_nome(nome_ibge) in MUNICIPIOS_RMC_NORMALIZADOS:
            mapa_rmc[str(item["id"])[:6]] = nome_ibge

    if len(mapa_rmc) != 20:
        raise RuntimeError(f"Esperados 20 municípios da RMC, encontrados {len(mapa_rmc)}.")

    salvar_json_cache(cache_path, mapa_rmc)
    return mapa_rmc


def classificar_faixa_etaria(idade):
    """Classifica a idade nas mesmas faixas usadas pelos modelos do projeto."""
    try:
        idade = float(idade)
    except (TypeError, ValueError):
        return "Adulto"
    if idade < 0:
        return "Adulto"
    if idade <= 11:
        return "Crianca"
    if idade <= 17:
        return "Adolescente"
    if idade <= 59:
        return "Adulto"
    return "Idoso"


def classificar_estacao(mes):
    """Classifica o mês como inverno ou outras no modelo sazonal."""
    try:
        mes = int(float(mes))
    except (TypeError, ValueError):
        return "Outras"
    return "Inverno" if mes in (6, 7, 8) else "Outras"


def subcategoria_cid_respiratorio(codigo_cid):
    """Agrupa códigos respiratórios CID-10 nas categorias usadas no projeto."""
    if codigo_cid is None:
        return "Outras Respiratorias"
    codigo = str(codigo_cid).strip().upper().replace(".", "")
    if not codigo:
        return "Outras Respiratorias"

    import re

    match = re.match(r"^([A-Z])(\d{2})", codigo)
    if not match:
        return "Outras Respiratorias"

    faixa_numero = int(match.group(2))
    letra = match.group(1)
    if letra != "J":
        return "Outras Respiratorias"
    if 9 <= faixa_numero <= 18:
        return "Influenza/Pneumonia"
    if 20 <= faixa_numero <= 22:
        return "IRA Aguda"
    if 0 <= faixa_numero <= 6:
        return "IRA Superior"
    if 40 <= faixa_numero <= 46:
        return "DPOC/Asma"
    return "Outras Respiratorias"