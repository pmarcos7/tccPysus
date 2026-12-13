import contourpy
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.ndimage import gaussian_filter

from utils import CACHE_DIR, GOLD_DIR, carregar_json_cache

st.set_page_config(
    page_title="Mapa de Calor — Dengue RMC",
    layout="wide",
)


@st.cache_data(ttl="12h")
def carregar_sih() -> pd.DataFrame:
    return pd.read_parquet(GOLD_DIR / "gold_dengue_rmc_geo.parquet")


@st.cache_data(ttl="12h")
def carregar_sinan() -> pd.DataFrame:
    df = pd.read_parquet(GOLD_DIR / "gold_sinan_dengue_rmc.parquet")
    cache_geo = carregar_json_cache(CACHE_DIR / "geocoding_dengue_rmc.json")

    df["LAT_MUN"] = df["MUNICIPIO_RES"].map(lambda m: (cache_geo.get(f"MUN::{m}") or {}).get("lat"))
    df["LON_MUN"] = df["MUNICIPIO_RES"].map(lambda m: (cache_geo.get(f"MUN::{m}") or {}).get("lon"))
    return df


def gerar_geojson_contorno(
    lon_centers: np.ndarray,
    lat_centers: np.ndarray,
    z_norm: np.ndarray,
    nivel_min: float,
    nivel_max: float = 1.01,
) -> dict:
    cg = contourpy.contour_generator(
        x=lon_centers,
        y=lat_centers,
        z=z_norm.T,
        fill_type=contourpy.FillType.OuterCode,
    )
    pontos_lista, codigos_lista = cg.filled(nivel_min, nivel_max)

    features = []
    for pontos, codigos in zip(pontos_lista, codigos_lista):
        indices_inicio = np.where(codigos == 1)[0]
        aneis = np.split(pontos, indices_inicio[1:])
        coords_poligono = []

        for anel in aneis:
            if len(anel) >= 3:
                lista_pts = [[float(lon), float(lat)] for lon, lat in anel]
                if lista_pts[0] != lista_pts[-1]:
                    lista_pts.append(lista_pts[0])
                coords_poligono.append(lista_pts)

        if coords_poligono:
            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Polygon", "coordinates": coords_poligono},
                    "properties": {},
                }
            )

    return {"type": "FeatureCollection", "features": features}


def criar_camadas_isolinhas(
    df_pts: pd.DataFrame,
    sigma: float = 4.5,
    limiar_baixo: float = 0.12,
    limiar_alto: float = 0.45,
    resolucao: int = 180,
) -> list[dict]:
    if df_pts.empty or len(df_pts) < 2:
        return []

    lons = df_pts["LON"].to_numpy()
    lats = df_pts["LAT"].to_numpy()
    pesos = df_pts["CASOS"].to_numpy(dtype=float)

    pad_lon = max((lons.max() - lons.min()) * 0.15, 0.03)
    pad_lat = max((lats.max() - lats.min()) * 0.15, 0.03)

    lon_edges = np.linspace(lons.min() - pad_lon, lons.max() + pad_lon, resolucao + 1)
    lat_edges = np.linspace(lats.min() - pad_lat, lats.max() + pad_lat, resolucao + 1)

    hist, _, _ = np.histogram2d(lons, lats, bins=[lon_edges, lat_edges], weights=pesos)
    z_suave = gaussian_filter(hist, sigma=sigma)

    if z_suave.max() <= 0:
        return []

    z_norm = z_suave / z_suave.max()
    lon_centers = 0.5 * (lon_edges[:-1] + lon_edges[1:])
    lat_centers = 0.5 * (lat_edges[:-1] + lat_edges[1:])

    geo_moderado = gerar_geojson_contorno(lon_centers, lat_centers, z_norm, limiar_baixo, 1.01)
    geo_critico = gerar_geojson_contorno(lon_centers, lat_centers, z_norm, limiar_alto, 1.01)

    return [
        {
            "sourcetype": "geojson",
            "source": geo_moderado,
            "type": "fill",
            "color": "rgba(225, 87, 89, 0.24)",
            "below": "traces",
        },
        {
            "sourcetype": "geojson",
            "source": geo_moderado,
            "type": "line",
            "color": "rgba(215, 70, 75, 0.55)",
            "line": {"width": 1.2},
            "below": "traces",
        },
        {
            "sourcetype": "geojson",
            "source": geo_critico,
            "type": "fill",
            "color": "rgba(195, 42, 58, 0.50)",
            "below": "traces",
        },
        {
            "sourcetype": "geojson",
            "source": geo_critico,
            "type": "line",
            "color": "rgba(153, 27, 27, 0.85)",
            "line": {"width": 1.8},
            "below": "traces",
        },
    ]


def _fmt_int(valor) -> str:
    return f"{int(valor):,}".replace(",", ".")


# --- Barra Lateral: Escolha da Base / Nível Geográfico ---
with st.sidebar:
    st.header("Filtros")
    modo = st.radio(
        "Nível Geográfico e Base",
        [
            "Região Metropolitana — 20 Cidades (SINAN Completo)",
            "Bairros de Campinas — Internações SUS (SIH/CEP)",
        ],
    )

modo_sinan = modo.startswith("Região Metropolitana")

if modo_sinan:
    df = carregar_sinan()
    ultima_data = df["DT_NOTIFIC"].max()
    subtitulo = (
        f"Fonte: SINAN/DATASUS (Notificações totais: rede pública e privada) | "
        f"Último registro: {ultima_data:%m/%Y}" if pd.notna(ultima_data) else "Fonte: SINAN/DATASUS"
    )
    anos_disp = sorted(df["ANO"].dropna().astype(int).unique())
    classes_disp = sorted(df["CLASSIFICACAO"].dropna().unique())
    default_classes = [c for c in ["Dengue", "Dengue com Sinais de Alarme", "Dengue Grave"] if c in classes_disp]

    with st.sidebar:
        anos_sel = st.multiselect("Ano", anos_disp, default=anos_disp)
        classes_sel = st.multiselect("Classificação Final", classes_disp, default=default_classes or classes_disp)
        so_hosp = st.checkbox("Apenas Hospitalizados", value=False)
        so_obito = st.checkbox("Apenas Óbitos por Dengue", value=False)
else:
    df = carregar_sih()
    ultima_data = df["DT_INTER"].max()
    subtitulo = (
        f"Fonte: SIH/SUS (Apenas internações hospitalares no SUS com CEP) | "
        f"Último registro: {ultima_data:%m/%Y}" if pd.notna(ultima_data) else "Fonte: SIH/SUS"
    )
    anos_disp = sorted(df["ANO"].dropna().astype(int).unique())
    tipos_disp = sorted(df["TIPO_DENGUE"].dropna().unique())

    with st.sidebar:
        anos_sel = st.multiselect("Ano", anos_disp, default=anos_disp)
        tipos_sel = st.multiselect("Classificação CID-10", tipos_disp, default=tipos_disp)

with st.sidebar:
    st.divider()
    st.subheader("Ajuste Visual das Manchas")
    sigma = st.slider("Suavização (raio das manchas)", 1.5, 10.0, 5.0, 0.5)
    limiar_baixo = st.slider("Corte Zona Moderada (rosa)", 0.05, 0.40, 0.12, 0.01)
    limiar_alto = st.slider("Corte Foco Crítico (vermelho)", 0.25, 0.80, 0.45, 0.05)
    mostrar_pontos = st.checkbox("Mostrar pontos no mapa", value=True)

st.title("Mapa de Calor da Dengue — Região Metropolitana de Campinas")
st.caption(subtitulo)

# --- Preparação dos Dados Filtrados ---
if modo_sinan:
    base_hist = df[df["CLASSIFICACAO"].isin(classes_sel)].copy()
    if so_hosp:
        base_hist = base_hist[base_hist["HOSPITALIZADO"]]
    if so_obito:
        base_hist = base_hist[base_hist["OBITO_DENGUE"]]

    df_filt = base_hist[base_hist["ANO"].isin(anos_sel)].copy()
    base_mapa = df_filt.dropna(subset=["LAT_MUN", "LON_MUN"])

    agrupado = (
        base_mapa.groupby(["MUNICIPIO_RES", "LAT_MUN", "LON_MUN"], as_index=False)
        .agg(
            CASOS=("MUNICIPIO_RES", "size"),
            EXTRA=("HOSPITALIZADO", "sum"),
            OBITOS=("OBITO_DENGUE", "sum"),
        )
        .rename(columns={"MUNICIPIO_RES": "LOCAL", "LAT_MUN": "LAT", "LON_MUN": "LON"})
    )
    label_local = "Município"
    label_metrica = "Notificações"
    label_extra = "Hospitalizados"
    col_local = "MUNICIPIO_RES"
    centro = {"lat": -22.85, "lon": -47.12}
    zoom = 9.5

    # KPIs SINAN
    total_casos = len(df_filt)
    total_graves = int(df_filt["CLASSIFICACAO"].isin(["Dengue com Sinais de Alarme", "Dengue Grave"]).sum())
    total_hosp = int(df_filt["HOSPITALIZADO"].sum())
    total_obitos = int(df_filt["OBITO_DENGUE"].sum())
    top1 = agrupado.sort_values("CASOS", ascending=False).iloc[0] if not agrupado.empty else None

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Casos no Recorte", _fmt_int(total_casos))
    k2.metric("Cidade Nº 1", top1["LOCAL"] if top1 is not None else "—", f"{_fmt_int(top1['CASOS'])} casos" if top1 is not None else None, delta_color="off")
    k3.metric("Alarme / Grave", _fmt_int(total_graves))
    k4.metric("Hospitalizados", _fmt_int(total_hosp))
    k5.metric("Óbitos por Dengue", _fmt_int(total_obitos))
else:
    base_hist = df[(df["MUNICIPIO_RES"] == "Campinas") & (df["TIPO_DENGUE"].isin(tipos_sel))].copy()
    base_hist["BAIRRO_CAMPINAS"] = base_hist["BAIRRO_CAMPINAS"].fillna("Bairro não informado (sem CEP)")

    df_filt = base_hist[base_hist["ANO"].isin(anos_sel)].copy()
    base_mapa = df_filt.dropna(subset=["LAT_BAIRRO", "LON_BAIRRO"])

    agrupado = (
        base_mapa.groupby(["BAIRRO_CAMPINAS", "LAT_BAIRRO", "LON_BAIRRO"], as_index=False)
        .agg(
            CASOS=("N_AIH", "count"),
            EXTRA=("USOU_UTI", "sum"),
            OBITOS=("OBITO", "sum"),
        )
        .rename(columns={"BAIRRO_CAMPINAS": "LOCAL", "LAT_BAIRRO": "LAT", "LON_BAIRRO": "LON"})
    )
    label_local = "Bairro"
    label_metrica = "Internações"
    label_extra = "UTI"
    col_local = "BAIRRO_CAMPINAS"
    centro = {"lat": -22.9056, "lon": -47.0608}
    zoom = 11.4

    # KPIs SIH Campinas
    total_casos = len(df_filt)
    total_uti = int(df_filt["USOU_UTI"].sum())
    total_obitos = int(df_filt["OBITO"].sum())
    sem_cep = int((df_filt["BAIRRO_CAMPINAS"] == "Bairro não informado (sem CEP)").sum())
    top1 = agrupado.sort_values("CASOS", ascending=False).iloc[0] if not agrupado.empty else None

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Internações SUS", _fmt_int(total_casos))
    k2.metric("Bairro Nº 1", top1["LOCAL"] if top1 is not None else "—", f"{_fmt_int(top1['CASOS'])} internações" if top1 is not None else None, delta_color="off")
    k3.metric("Passagem por UTI", _fmt_int(total_uti))
    k4.metric("Óbitos", _fmt_int(total_obitos))
    k5.metric("Sem CEP no DATASUS", _fmt_int(sem_cep))

# --- Mapa de Isolinhas ---
fig = go.Figure()

if mostrar_pontos and not agrupado.empty:
    fig.add_trace(
        go.Scattermap(
            lat=agrupado["LAT"],
            lon=agrupado["LON"],
            mode="markers",
            marker=dict(
                size=7 if modo_sinan else 6,
                color=agrupado["CASOS"],
                colorscale=[[0, "#2d8a68"], [0.5, "#e07a5f"], [1, "#9b1c1c"]],
                opacity=0.85,
            ),
            text=agrupado["LOCAL"],
            customdata=agrupado[["CASOS", "EXTRA", "OBITOS"]].to_numpy(),
            hovertemplate=(
                "<b>%{text}</b><br>"
                f"{label_metrica}: %{{customdata[0]:,}}<br>"
                f"{label_extra}: %{{customdata[1]:,}}<br>"
                "Óbitos: %{customdata[2]:,}<extra></extra>"
            ),
            showlegend=False,
        )
    )

camadas = criar_camadas_isolinhas(
    agrupado,
    sigma=sigma,
    limiar_baixo=limiar_baixo,
    limiar_alto=limiar_alto,
)

fig.update_layout(
    map=dict(
        style="carto-positron",
        center=centro,
        zoom=zoom,
        layers=camadas,
    ),
    margin=dict(l=0, r=0, t=0, b=0),
    height=600,
)

st.plotly_chart(fig, use_container_width=True)

st.markdown(
    """
    <div style="display:flex; gap:18px; align-items:center; font-size:13px; color:#444; margin-top:-10px; margin-bottom:20px;">
        <span><b>Concentração de casos:</b></span>
        <span><span style="display:inline-block;width:14px;height:10px;background:rgba(225,87,89,0.28);border:1.5px solid rgba(215,70,75,0.65);vertical-align:middle;margin-right:4px;"></span> Moderada</span>
        <span><span style="display:inline-block;width:14px;height:10px;background:rgba(195,42,58,0.55);border:1.5px solid rgba(153,27,27,0.9);vertical-align:middle;margin-right:4px;"></span> Alta (Foco crítico)</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Painel de Números Brutos, Ranking e Comparativos ---
st.divider()
aba_rank, aba_comp, aba_hist = st.tabs([
    "Ranking Geral (Números Brutos)",
    "Comparativo Ano a Ano",
    "Tabela Histórica por Ano",
])

# ABA 1: RANKING GERAL (usa df_filt completo para bater 100% com o KPI)
with aba_rank:
    if df_filt.empty:
        st.info("Sem registros para os filtros selecionados.")
    else:
        col_extra_src = "HOSPITALIZADO" if modo_sinan else "USOU_UTI"
        col_obito_src = "OBITO_DENGUE" if modo_sinan else "OBITO"

        ranking = (
            df_filt.groupby(col_local, as_index=False)
            .agg(
                CASOS=(col_local, "size"),
                EXTRA=(col_extra_src, "sum"),
                OBITOS=(col_obito_src, "sum"),
            )
            .sort_values("CASOS", ascending=False)
            .reset_index(drop=True)
        )
        ranking.insert(0, "#", range(1, len(ranking) + 1))
        soma_rank = ranking["CASOS"].sum()
        ranking["% do Total"] = (ranking["CASOS"] / soma_rank * 100).round(1) if soma_rank else 0.0
        ranking["Letalidade (%)"] = np.where(
            ranking["CASOS"] > 0,
            (ranking["OBITOS"] / ranking["CASOS"] * 100).round(2),
            0.0,
        )

        ranking = ranking.rename(
            columns={
                col_local: label_local,
                "CASOS": label_metrica,
                "EXTRA": label_extra,
                "OBITOS": "Óbitos",
            }
        )

        st.dataframe(ranking, use_container_width=True, hide_index=True, height=430)
        st.download_button(
            "Baixar Ranking (CSV PT-BR)",
            data=ranking.to_csv(index=False, sep=";").encode("utf-8-sig"),
            file_name="ranking_dengue_rmc.csv",
            mime="text/csv",
        )

# ABA 2: COMPARATIVO ANO A ANO
with aba_comp:
    if len(anos_disp) < 2:
        st.info("É necessário ter pelo menos 2 anos na base para comparar.")
    else:
        c1, c2, c3, c4 = st.columns([1, 1, 1.4, 1.4])
        with c1:
            ano_a = st.selectbox("Ano Base", anos_disp, index=max(0, len(anos_disp) - 2))
        with c2:
            ano_b = st.selectbox("Ano Comparado", anos_disp, index=len(anos_disp) - 1)
        with c3:
            meses_sel = st.multiselect(
                "Filtrar meses (opcional)",
                options=list(range(1, 13)),
                default=list(range(1, 13)),
                format_func=lambda m: f"Mês {m:02d}",
            )
        with c4:
            ordem = st.selectbox(
                "Ordenar por",
                [
                    f"Maior volume em {ano_b}",
                    "Maior alta absoluta (+)",
                    "Maior queda absoluta (-)",
                ],
            )

        base_m = base_hist[base_hist["MES"].isin(meses_sel)]

        s_a = base_m[base_m["ANO"] == ano_a].groupby(col_local).size().rename(str(ano_a))
        s_b = base_m[base_m["ANO"] == ano_b].groupby(col_local).size().rename(str(ano_b))

        comp = pd.concat([s_a, s_b], axis=1).fillna(0).astype(int).reset_index()
        comp.columns = [label_local, str(ano_a), str(ano_b)]
        comp["Diferença"] = comp[str(ano_b)] - comp[str(ano_a)]
        comp["Variação (%)"] = np.where(
            comp[str(ano_a)] > 0,
            ((comp["Diferença"] / comp[str(ano_a)]) * 100).round(1),
            np.nan,
        )

        tot_a = int(comp[str(ano_a)].sum())
        tot_b = int(comp[str(ano_b)].sum())
        diff = tot_b - tot_a
        var = ((diff / tot_a) * 100) if tot_a > 0 else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"Total {ano_a}", _fmt_int(tot_a))
        m2.metric(f"Total {ano_b}", _fmt_int(tot_b))
        m3.metric("Diferença", f"{diff:+d}".replace(",", "."))
        m4.metric("Variação", f"{var:+.1f}%" if tot_a > 0 else "N/A")

        if ordem == "Maior alta absoluta (+)":
            comp = comp.sort_values("Diferença", ascending=False)
        elif ordem == "Maior queda absoluta (-)":
            comp = comp.sort_values("Diferença", ascending=True)
        else:
            comp = comp.sort_values(str(ano_b), ascending=False)

        st.dataframe(comp, use_container_width=True, hide_index=True, height=430)
        st.download_button(
            f"Baixar Comparativo {ano_a} vs {ano_b} (CSV PT-BR)",
            data=comp.to_csv(index=False, sep=";").encode("utf-8-sig"),
            file_name=f"comparativo_dengue_{ano_a}_vs_{ano_b}.csv",
            mime="text/csv",
        )

# ABA 3: TABELA HISTÓRICA LADO A LADO
with aba_hist:
    if base_hist.empty:
        st.info("Sem registros para montar a tabela histórica.")
    else:
        tabela_anos = (
            pd.crosstab(base_hist[col_local], base_hist["ANO"].astype("Int64"))
            .fillna(0)
            .astype(int)
        )
        tabela_anos["Total"] = tabela_anos.sum(axis=1)
        tabela_anos = tabela_anos.sort_values("Total", ascending=False).reset_index()
        tabela_anos = tabela_anos.rename(columns={col_local: label_local})

        st.dataframe(tabela_anos, use_container_width=True, hide_index=True, height=430)
        st.download_button(
            "Baixar Tabela Histórica (CSV PT-BR)",
            data=tabela_anos.to_csv(index=False, sep=";").encode("utf-8-sig"),
            file_name="historico_anual_dengue_rmc.csv",
            mime="text/csv",
        )