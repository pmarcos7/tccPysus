import time
import requests
import pandas as pd

PARQUET_PATH = "./TCC_Datasus/data/processed/gold_resp_eda.parquet"
SAIDA_CSV = "./TCC_Datasus/data/processed/cnes_hospitais.csv"


def formatar_cnes(valor) -> str:
    digitos = "".join(ch for ch in str(valor).split(".")[0] if ch.isdigit())
    return digitos.zfill(7) if digitos else ""


def buscar_nome_cnes(cnes: str) -> str:
    url = f"https://apidadosabertos.saude.gov.br/cnes/estabelecimentos/{cnes}"
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            dados = resp.json()
            return (
                dados.get("nome_fantasia")
                or dados.get("nome_razao_social")
                or f"CNES {cnes}"
            ).strip()
    except Exception:
        pass
    return f"CNES {cnes}"


def main():
    df = pd.read_parquet(PARQUET_PATH, columns=["CNES"])
    cnes_unicos = sorted({formatar_cnes(v) for v in df["CNES"].dropna() if formatar_cnes(v)})
    print(f"Consultando {len(cnes_unicos)} hospitais na API do Ministério da Saúde...")

    registros = []
    for cnes in cnes_unicos:
        nome = buscar_nome_cnes(cnes)
        print(f"  {cnes} -> {nome}")
        registros.append({"CNES": cnes, "NOME_HOSPITAL": nome})
        time.sleep(0.2)  # evita bloqueio por excesso de requisições

    pd.DataFrame(registros).to_csv(SAIDA_CSV, index=False, encoding="utf-8-sig")
    print(f"\nSalvo em {SAIDA_CSV}!")


if __name__ == "__main__":
    main()