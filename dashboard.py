import os
import contourpy
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.ndimage import gaussian_filter

from utils import MUNICIPIOS_RMC_NORMALIZADOS, normalizar_nome

# =========================================================
# CONFIGURAÇÕES INICIAIS
# =========================================================
st.set_page_config(page_title="Dashboard SUS - RMC", layout="wide")

COORDENADAS_RMC = {
    'CAMPINAS': (-22.9099, -47.0626), 'AMERICANA': (-22.7392, -47.3315),
    'ARTUR NOGUEIRA': (-22.5732, -47.1728), 'COSMOPOLIS': (-22.6461, -47.1996),
    'ENGENHEIRO COELHO': (-22.4868, -47.2023), 'HOLAMBRA': (-22.6334, -47.0569),
    'HORTOLANDIA': (-22.8583, -47.2200), 'INDAIATUBA': (-23.0903, -47.2181),
    'ITATIBA': (-23.0016, -46.8354), 'JAGUARIUNA': (-22.7051, -46.9856),
    'MONTE MOR': (-22.9495, -47.3146), 'MORUNGABA': (-22.8837, -46.7909),
    'NOVA ODESSA': (-22.7788, -47.2954), 'PAULINIA': (-22.7618, -47.1534),
    'PEDREIRA': (-22.7423, -46.9015), "SANTA BARBARA D'OESTE": (-22.7554, -47.4146),
    'SANTO ANTONIO DE POSSE': (-22.6074, -46.9176), 'SUMARE': (-22.8206, -47.2667),
    'VALINHOS': (-22.9705, -46.9956), 'VINHEDO': (-23.0298, -46.9749),
}

# Opcional: mapeie códigos CNES (7 dígitos) para nomes amigáveis se desejar,
# ou salve um CSV ./TCC_Datasus/data/processed/cnes_hospitais.csv com colunas CNES,NOME_HOSPITAL
MAPA_HOSPITAIS_CNES = {}


def classificar_cid10(cid):
    if pd.isna(cid):
        return "Não Informado"
    prefixo = str(cid).upper()[:3]
    if 'J00' <= prefixo <= 'J06':
        return "Infecções Agudas (Vias Superiores)"
    if 'J09' <= prefixo <= 'J18':
        return "Influenza e Pneumonias"
    if 'J20' <= prefixo <= 'J22':
        return "Infecções Agudas (Vias Inferiores)"
    if 'J30' <= prefixo <= 'J39':
        return "Rinite, Sinusite e Vias Sup."
    if 'J40' <= prefixo <= 'J47':
        return "Crônicas (Asma, DPOC, Bronquite)"
    if 'J60' <= prefixo <= 'J70':
        return "Doenças Pulmonares Externas"
    return "Outras Doenças Respiratórias"


def formatar_cnes(valor):
    if pd.isna(valor):
        return "CNES Não Informado"
    digitos = "".join(ch for ch in str(valor).split(".")[0] if ch.isdigit())
    if not digitos:
        return "CNES Não Informado"
    return digitos.zfill(7)


@st.cache_data
def carregar_dados():
    caminho = './TCC_Datasus/data/processed/gold_resp_eda.parquet'
    if not os.path.exists(caminho):
        st.error(f"Ficheiro não encontrado: {caminho}")
        return pd.DataFrame()
    return pd.read_parquet(caminho)


@st.cache_data
def carregar_fluxo_saidas():
    caminho = './TCC_Datasus/data/processed/gold_resp_fluxo.parquet'
    if not os.path.exists(caminho):
        return pd.DataFrame()
    return pd.read_parquet(caminho)


@st.cache_data
def carregar_coords_bairros():
    caminho = './TCC_Datasus/data/processed/coords_bairros_campinas.csv'
    if os.path.exists(caminho):
        return pd.read_csv(caminho)
    return pd.DataFrame()


@st.cache_data
def carregar_mapa_hospitais():
    mapa = dict(MAPA_HOSPITAIS_CNES)
    caminho = './TCC_Datasus/data/processed/cnes_hospitais.csv'
    if os.path.exists(caminho):
        df_h = pd.read_csv(caminho)
        if {'CNES', 'NOME_HOSPITAL'}.issubset(df_h.columns):
            for _, row in df_h.iterrows():
                mapa[formatar_cnes(row['CNES'])] = str(row['NOME_HOSPITAL']).strip()
    return mapa


def gerar_geojson_contorno(lon_centers, lat_centers, z_norm, nivel_min, nivel_max=1.01):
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
            features.append({
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": coords_poligono},
                "properties": {},
            })

    return {"type": "FeatureCollection", "features": features}


def criar_camadas_isolinhas(df_pts, sigma=4.5, limiar_baixo=0.15, limiar_alto=0.45, resolucao=180):
    if df_pts.empty or len(df_pts) < 2:
        return []

    lons = df_pts["LON"].to_numpy()
    lats = df_pts["LAT"].to_numpy()
    pesos = df_pts["TOTAL_INTERNACOES"].to_numpy(dtype=float)

    pad_lon = max((lons.max() - lons.min()) * 0.15, 0.02)
    pad_lat = max((lats.max() - lats.min()) * 0.15, 0.02)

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
            "color": "rgba(195, 42, 58, 0.52)",
            "below": "traces",
        },
        {
            "sourcetype": "geojson",
            "source": geo_critico,
            "type": "line",
            "color": "rgba(153, 27, 27, 0.88)",
            "line": {"width": 1.8},
            "below": "traces",
        },
    ]


def extrair_flag_idoso(df_base):
    if 'FAIXA_ETARIA' in df_base.columns:
        faixa_norm = df_base['FAIXA_ETARIA'].astype(str).str.strip().str.lower()
        return faixa_norm.str.startswith('idoso').astype(int)
    if 'IDADE' in df_base.columns:
        return (pd.to_numeric(df_base['IDADE'], errors='coerce').fillna(-1) >= 60).astype(int)
    return pd.Series(0, index=df_base.index, dtype=int)


def extrair_flag_uti(df_base):
    if 'USOU_UTI' in df_base.columns:
        return (pd.to_numeric(df_base['USOU_UTI'], errors='coerce').fillna(0) > 0).astype(int)
    if 'UTI_MES_TO' in df_base.columns:
        return (pd.to_numeric(df_base['UTI_MES_TO'], errors='coerce').fillna(0) > 0).astype(int)
    return pd.Series(0, index=df_base.index, dtype=int)


def extrair_flag_obito(df_base):
    if 'MORTE' in df_base.columns:
        return (pd.to_numeric(df_base['MORTE'], errors='coerce').fillna(0) == 1).astype(int)
    return pd.Series(0, index=df_base.index, dtype=int)


df = carregar_dados()
fluxo_saidas = carregar_fluxo_saidas()
mapa_hospitais = carregar_mapa_hospitais()

if not df.empty:
    df['MUN_RES_NORM'] = df['NOME_MUNIC_RES'].apply(normalizar_nome)
    df['MUN_ATEND_NORM'] = df['NOME_MUNIC_ATENDIMENTO'].apply(normalizar_nome)
    atendimento_na_rmc = df['MUN_ATEND_NORM'].isin(MUNICIPIOS_RMC_NORMALIZADOS)
    df_rmc_atendimento = df[atendimento_na_rmc].copy()
    total_saidas = (
        int(pd.to_numeric(fluxo_saidas.get('INTERNACOES_FORA_RMC', pd.Series(dtype=float)), errors='coerce').fillna(0).sum())
        if not fluxo_saidas.empty else 0
    )

    aba_panorama, aba_evasao, aba_incidencia = st.tabs([
        "📊 Panorama RMC",
        "🚑 Fluxo e Evasão Hospitalar",
        "🔥 Monitoramento Epidemiológico e Calor",
    ])

    # =========================================================
    # ABA 0: PANORAMA REGIONAL (FIGURA 1 DO RELATÓRIO)
    # =========================================================
    with aba_panorama:
        st.title("📊 Perfil das internações respiratórias atendidas na RMC (2022–2025)")

        total_rmc = len(df_rmc_atendimento)
        st.caption(
            f"Total analisado: **{total_rmc:,}** internações de residentes da RMC atendidas na própria região.".replace(",", ".")
        )

        # a) Município de atendimento (Top 6 + Demais 14 municípios por último)
        cont_mun = df_rmc_atendimento["NOME_MUNIC_ATENDIMENTO"].value_counts()
        top6_mun = cont_mun.head(6)
        demais_qtd = int(cont_mun.iloc[6:].sum())
        df_mun = pd.DataFrame({
            "label": [*top6_mun.index.tolist(), "Demais 14 municípios"],
            "qtd": [*top6_mun.values.tolist(), demais_qtd],
        })
        df_mun["texto"] = df_mun["qtd"].apply(
            lambda v: f" {v:,} ({100 * v / total_rmc:.1f}%)".replace(",", ".")
        )
        df_mun = df_mun.iloc[::-1]

        # b) Subcategoria da doença (CID-10, cap. J)
        col_subcat = "SUBCATEGORIA_CID" if "SUBCATEGORIA_CID" in df_rmc_atendimento.columns else None
        if col_subcat:
            df_cid = df_rmc_atendimento[col_subcat].value_counts().reset_index()
        else:
            df_cid = df_rmc_atendimento["DIAG_PRINC"].apply(classificar_cid10).value_counts().reset_index()
        df_cid.columns = ["label", "qtd"]
        df_cid["texto"] = df_cid["qtd"].apply(
            lambda v: f" {v:,} ({100 * v / total_rmc:.1f}%)".replace(",", ".")
        )
        df_cid = df_cid.iloc[::-1]

        # c) Faixa etária
        mapa_faixas = {
            "Crianca": "Criança (0–11)",
            "Criança": "Criança (0–11)",
            "Adolescente": "Adolescente (12–17)",
            "Adulto": "Adulto (18–59)",
            "Idoso": "Idoso (60+)",
        }
        df_faixa = (
            df_rmc_atendimento["FAIXA_ETARIA"]
            .map(lambda x: mapa_faixas.get(str(x), str(x)))
            .value_counts()
            .reset_index()
        )
        df_faixa.columns = ["label", "qtd"]
        df_faixa["texto"] = df_faixa["qtd"].apply(
            lambda v: f" {v:,} ({100 * v / total_rmc:.1f}%)".replace(",", ".")
        )
        df_faixa = df_faixa.iloc[::-1]

        # d) Tipo de atendimento
        mapa_tipos = {"Urgencia": "Urgência", "Urgência": "Urgência", "Eletiva": "Eletiva"}
        df_tipo = (
            df_rmc_atendimento["TIPO_ATENDIMENTO"]
            .map(lambda x: mapa_tipos.get(str(x), str(x)))
            .value_counts()
            .reset_index()
        )
        df_tipo.columns = ["label", "qtd"]
        df_tipo["texto"] = df_tipo["qtd"].apply(
            lambda v: f" {v:,} ({100 * v / total_rmc:.1f}%)".replace(",", ".")
        )
        df_tipo = df_tipo.iloc[::-1]

        fig_panorama = make_subplots(
            rows=4,
            cols=1,
            subplot_titles=(
                "<b>a) Município de atendimento</b>",
                "<b>b) Subcategoria da doença (CID-10, cap. J)</b>",
                "<b>c) Faixa etária</b>",
                "<b>d) Tipo de atendimento</b>",
            ),
            vertical_spacing=0.08,
        )

        paineis = [
            (df_mun, 1, 1, "#1f4e78"),
            (df_cid, 2, 1, "#1f4e78"),
            (df_faixa, 3, 1, "#d97706"),
            (df_tipo, 4, 1, "#7f7f7f"),
        ]

        for df_p, r, c, cor in paineis:
            fig_panorama.add_trace(
                go.Bar(
                    x=df_p["qtd"],
                    y=df_p["label"],
                    orientation="h",
                    text=df_p["texto"],
                    textposition="outside",
                    textfont=dict(size=15, color="black"),
                    cliponaxis=False,
                    marker_color=cor,
                    showlegend=False,
                ),
                row=r,
                col=c,
            )
            fig_panorama.update_xaxes(
                visible=False,
                range=[0, df_p["qtd"].max() * 1.25],
                row=r,
                col=c,
            )
            fig_panorama.update_yaxes(
                tickfont=dict(size=15, color="black"),
                row=r,
                col=c,
            )

        fig_panorama.update_annotations(font_size=17)
        fig_panorama.update_layout(
            width=850,
            height=1150,
            margin=dict(l=20, r=40, t=50, b=20),
            plot_bgcolor="white",
            paper_bgcolor="white",
        )

        config_camera = {
            "toImageButtonOptions": {
                "format": "png",
                "filename": "figura1_panorama_rmc",
                "scale": 3,
            }
        }
        st.plotly_chart(fig_panorama, use_container_width=False, config=config_camera)

    # =========================================================
    # ABA 1: FLUXO DE EVASÃO
    # =========================================================
    with aba_evasao:
        st.title("🗺️ Deslocamentos para atendimento na RMC")
        if fluxo_saidas.empty:
            st.info("Execute o pipeline atualizado para gerar a contagem agregada de saídas da RMC.")

        total_com_local = len(df_rmc_atendimento) + total_saidas
        percentual_saidas = total_saidas / total_com_local if total_com_local else 0
        k_saida, k_percentual = st.columns(2)
        k_saida.metric("Internações de moradores da RMC atendidas fora", f"{total_saidas:,}".replace(',', '.'))
        k_percentual.metric("Percentual entre atendimentos com local conhecido", f"{percentual_saidas:.1%}")
        st.caption("Os destinos externos são contabilizados em conjunto; o dashboard não informa em quais municípios ocorreram.")

        col1, col2 = st.columns(2)
        with col1:
            min_pacientes = st.slider("Esconder rotas com menos de X pacientes:", min_value=1, max_value=500, value=20)
        with col2:
            foco_direcao = st.radio(
                "Filtrar fluxos internos da RMC:",
                ["Ver Toda a Rede", "Destino: atendimento em Campinas", "Origem: saídas de Campinas para outra cidade da RMC"],
            )

        df_evasao = df_rmc_atendimento[df_rmc_atendimento['ATENDIDO_FORA'] == 1].copy()
        fluxo = df_evasao.groupby(['MUN_RES_NORM', 'MUN_ATEND_NORM']).size().reset_index(name='TOTAL')

        fluxo_mapa = fluxo[fluxo['TOTAL'] >= min_pacientes]
        if foco_direcao == "Destino: atendimento em Campinas":
            fluxo_mapa = fluxo_mapa[fluxo_mapa['MUN_ATEND_NORM'] == 'CAMPINAS']
        elif foco_direcao == "Origem: saídas de Campinas para outra cidade da RMC":
            fluxo_mapa = fluxo_mapa[fluxo_mapa['MUN_RES_NORM'] == 'CAMPINAS']

        fig_fluxo = go.Figure()
        mid_lats, mid_lons, mid_texts, mid_values = [], [], [], []

        for _, row in fluxo_mapa.iterrows():
            origem = row['MUN_RES_NORM']
            destino = row['MUN_ATEND_NORM']
            total = row['TOTAL']
            coord_origem = COORDENADAS_RMC.get(origem)
            coord_destino = COORDENADAS_RMC.get(destino)

            if coord_origem and coord_destino:
                if destino == 'CAMPINAS':
                    cor_linha = '#d62728'
                elif origem == 'CAMPINAS':
                    cor_linha = '#1f77b4'
                else:
                    cor_linha = '#7f7f7f'

                fig_fluxo.add_trace(go.Scattermap(
                    mode="lines",
                    lon=[coord_origem[1], coord_destino[1]],
                    lat=[coord_origem[0], coord_destino[0]],
                    line=dict(width=max(1, total / 50), color=cor_linha),
                    opacity=0.6,
                    name=f"{origem} ➔ {destino}",
                    hoverinfo="name",
                ))

                mid_lats.append((coord_origem[0] + coord_destino[0]) / 2)
                mid_lons.append((coord_origem[1] + coord_destino[1]) / 2)
                mid_values.append(str(total))
                mid_texts.append(f"<b>{total} pacientes</b><br>{origem} ➔ {destino}")

        if mid_lats:
            fig_fluxo.add_trace(go.Scattermap(
                mode="text",
                lon=mid_lons,
                lat=mid_lats,
                text=mid_values,
                textfont=dict(size=14, color='black', family="Arial Black"),
                hovertext=mid_texts,
                hoverinfo="text",
            ))

        lats = [c[0] for c in COORDENADAS_RMC.values() if c[0] is not None]
        lons = [c[1] for c in COORDENADAS_RMC.values() if c[1] is not None]
        nomes = [nome for nome, c in COORDENADAS_RMC.items() if c[0] is not None]

        fig_fluxo.add_trace(go.Scattermap(
            mode="markers+text",
            lon=lons,
            lat=lats,
            marker=dict(size=12, color='#2ca02c', opacity=0.8),
            text=nomes,
            textposition="bottom right",
            textfont=dict(size=11, color='white'),
            hoverinfo="text",
        ))

        fig_fluxo.update_layout(
            map=dict(style="carto-positron", center=dict(lat=-22.9099, lon=-47.0626), zoom=9.5),
            margin={"r": 0, "t": 0, "l": 0, "b": 0},
            showlegend=False,
            height=650,
        )

        st.plotly_chart(fig_fluxo, use_container_width=True)

        st.subheader("📋 Principais deslocamentos entre municípios da RMC")
        tabela_rotas = fluxo.sort_values('TOTAL', ascending=False).reset_index(drop=True)
        tabela_rotas.index = [f"{i+1}º" for i in range(len(tabela_rotas))]
        tabela_rotas = tabela_rotas.rename(columns={
            'MUN_RES_NORM': 'Cidade de Origem (Saiu de)',
            'MUN_ATEND_NORM': 'Cidade de Destino (Foi para)',
            'TOTAL': 'Total de Pacientes',
        })
        st.dataframe(tabela_rotas.head(15), use_container_width=True)

        st.divider()
        st.subheader("📊 Ranking de Cidades")

        c_origem, c_destino = st.columns(2)
        with c_origem:
            top_origem = df_evasao.groupby('MUN_RES_NORM').size().reset_index(name='TOTAL').sort_values('TOTAL', ascending=False).head(10)
            tabela_origem = top_origem.copy().reset_index(drop=True)
            tabela_origem.index = [f"{i+1}º" for i in range(len(tabela_origem))]
            tabela_origem = tabela_origem.rename(columns={'MUN_RES_NORM': 'Cidade Emissora', 'TOTAL': 'Total que Saíram'})
            st.dataframe(tabela_origem, use_container_width=True)

        with c_destino:
            top_destino = df_evasao.groupby('MUN_ATEND_NORM').size().reset_index(name='TOTAL').sort_values('TOTAL', ascending=False).head(10)
            tabela_destino = top_destino.copy().reset_index(drop=True)
            tabela_destino.index = [f"{i+1}º" for i in range(len(tabela_destino))]
            tabela_destino = tabela_destino.rename(columns={'MUN_ATEND_NORM': 'Cidade Receptora', 'TOTAL': 'Total Recebidos'})
            st.dataframe(tabela_destino, use_container_width=True)

        st.divider()
        st.subheader("📈 Deslocamentos dentro da RMC e saídas da região")

        evol_total_evasao = df_evasao.groupby('ANO_CMPT').size().reset_index(name='TOTAL')
        fig_evol_evasao = px.line(
            evol_total_evasao,
            x='ANO_CMPT',
            y='TOTAL',
            markers=True,
            text='TOTAL',
            labels={'ANO_CMPT': 'Ano', 'TOTAL': 'Deslocamentos entre municípios da RMC'},
        )
        fig_evol_evasao.update_traces(textposition="top center", line_color='#ff4b4b', line_width=4, marker_size=10, textfont_size=14)
        fig_evol_evasao.update_layout(template="plotly_dark", xaxis=dict(type='category'), margin={"r": 0, "t": 10, "l": 0, "b": 0}, height=450)
        st.plotly_chart(fig_evol_evasao, use_container_width=True)

        saidas_por_ano = (
            fluxo_saidas.groupby('ANO_CMPT')['INTERNACOES_FORA_RMC'].sum()
            .rename('Moradores atendidos fora da RMC').reset_index()
            if not fluxo_saidas.empty else pd.DataFrame(columns=['ANO_CMPT', 'Moradores atendidos fora da RMC'])
        )
        fig_saidas = px.bar(
            saidas_por_ano,
            x='ANO_CMPT',
            y='Moradores atendidos fora da RMC',
            labels={'ANO_CMPT': 'Ano'},
            title='Internações de moradores da RMC atendidas fora — sem detalhar o destino',
        )
        st.plotly_chart(fig_saidas, use_container_width=True)

    # =========================================================
    # ABA 2: MAPA DE CALOR, RANKING DE BAIRROS E CRUZAMENTO HOSPITALAR
    # =========================================================
    with aba_incidencia:
        st.title("🔥 Internações respiratórias por bairro de residência em Campinas")

        df_coords = carregar_coords_bairros()

        if not df_coords.empty:
            df_campinas = df_rmc_atendimento[
                df_rmc_atendimento['MUNIC_RES'].astype(str).str.startswith('350950')
            ].copy()

            coluna_cid = 'DIAG_PRINC' if 'DIAG_PRINC' in df_campinas.columns else 'CID_PRI' if 'CID_PRI' in df_campinas.columns else None
            if coluna_cid:
                df_campinas['CATEGORIA_DOENCA'] = df_campinas[coluna_cid].apply(classificar_cid10)
            else:
                df_campinas['CATEGORIA_DOENCA'] = "Coluna de CID Não Encontrada"

            col_ano, col_estacao, col_doenca, col_local, col_obito = st.columns(5)
            with col_ano:
                anos = ["Todos os Anos"] + sorted(df_campinas['ANO_CMPT'].unique().tolist())
                ano_selecionado = st.selectbox("Filtrar por Ano (Mapa):", anos)
            with col_estacao:
                if 'ESTACAO' in df_campinas.columns:
                    estacoes = ["Todas as Estações"] + sorted(df_campinas['ESTACAO'].dropna().unique().tolist())
                    estacao_selecionada = st.selectbox("Filtrar por Estação Climática:", estacoes)
                else:
                    estacao_selecionada = "Todas as Estações"
            with col_doenca:
                doencas = ["Todas as Doenças"] + sorted(df_campinas['CATEGORIA_DOENCA'].unique().tolist())
                doenca_selecionada = st.selectbox("Filtrar por Classificação (CID-10):", doencas)
            with col_local:
                local_atend = st.selectbox(
                    "Local de Atendimento:",
                    [
                        "Todos (Moradores de Campinas)",
                        "Atendidos na própria Campinas",
                        "Atendidos em outra cidade da RMC",
                    ],
                )
            with col_obito:
                filtro_obito = st.selectbox(
                    "Desfecho (Óbito):",
                    ["Todos", "Apenas Óbitos", "Sem Óbito (Alta)"],
                )

            if local_atend == "Atendidos na própria Campinas":
                df_campinas = df_campinas[df_campinas['ATENDIDO_FORA'] == 0]
            elif local_atend == "Atendidos em outra cidade da RMC":
                df_campinas = df_campinas[df_campinas['ATENDIDO_FORA'] == 1]

            if 'MORTE' in df_campinas.columns:
                eh_obito = pd.to_numeric(df_campinas['MORTE'], errors='coerce').fillna(0) == 1
                if filtro_obito == "Apenas Óbitos":
                    df_campinas = df_campinas[eh_obito]
                elif filtro_obito == "Sem Óbito (Alta)":
                    df_campinas = df_campinas[~eh_obito]

            df_comparativo = df_campinas.copy()

            if ano_selecionado != "Todos os Anos":
                df_campinas = df_campinas[df_campinas['ANO_CMPT'] == ano_selecionado]
            if estacao_selecionada != "Todas as Estações" and 'ESTACAO' in df_campinas.columns:
                df_campinas = df_campinas[df_campinas['ESTACAO'] == estacao_selecionada]
                df_comparativo = df_comparativo[df_comparativo['ESTACAO'] == estacao_selecionada]
            if doenca_selecionada != "Todas as Doenças":
                df_campinas = df_campinas[df_campinas['CATEGORIA_DOENCA'] == doenca_selecionada]
                df_comparativo = df_comparativo[df_comparativo['CATEGORIA_DOENCA'] == doenca_selecionada]

            df_campinas['_OBITO_NUM'] = extrair_flag_obito(df_campinas)
            df_campinas['_IDOSO_NUM'] = extrair_flag_idoso(df_campinas)
            df_campinas['_UTI_NUM'] = extrair_flag_uti(df_campinas)

            total_recorte = len(df_campinas)
            com_bairro = int(df_campinas['NOME_BAIRRO'].notna().sum()) if 'NOME_BAIRRO' in df_campinas.columns else 0
            total_obitos = int(df_campinas['_OBITO_NUM'].sum())
            pct_idosos_geral = (df_campinas['_IDOSO_NUM'].mean() * 100) if total_recorte else 0.0

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Internações no recorte", f"{total_recorte:,}".replace(",", "."))
            m2.metric("Com bairro (ViaCEP)", f"{com_bairro:,}".replace(",", "."))
            m3.metric("Óbitos no recorte", f"{total_obitos:,}".replace(",", "."))
            m4.metric("% de Idosos (60+)", f"{pct_idosos_geral:.1f}%")

            if df_campinas.empty:
                st.warning("⚠️ Não existem internamentos para esta combinação de filtros.")
            else:
                focos = (
                    df_campinas.groupby('NOME_BAIRRO', as_index=False)
                    .agg(
                        TOTAL_INTERNACOES=('NOME_BAIRRO', 'size'),
                        OBITOS=('_OBITO_NUM', 'sum'),
                        IDOSOS=('_IDOSO_NUM', 'sum'),
                        UTI=('_UTI_NUM', 'sum'),
                    )
                )
                focos['LETALIDADE_%'] = np.where(
                    focos['TOTAL_INTERNACOES'] > 0,
                    (focos['OBITOS'] / focos['TOTAL_INTERNACOES'] * 100).round(1),
                    0.0,
                )
                focos['PCT_IDOSOS'] = np.where(
                    focos['TOTAL_INTERNACOES'] > 0,
                    (focos['IDOSOS'] / focos['TOTAL_INTERNACOES'] * 100).round(1),
                    0.0,
                )

                heatmap_data = (
                    focos.merge(df_coords, left_on='NOME_BAIRRO', right_on='BAIRRO', how='inner')
                    .dropna(subset=['LAT', 'LON'])
                )

                c_s1, c_s2, c_s3, c_s4 = st.columns([1.2, 1.2, 1.2, 1])
                with c_s1:
                    sigma = st.slider("Suavização das manchas:", 1.5, 10.0, 4.5, 0.5)
                with c_s2:
                    limiar_baixo = st.slider("Corte Zona Moderada:", 0.05, 0.40, 0.15, 0.01)
                with c_s3:
                    limiar_alto = st.slider("Corte Foco Crítico:", 0.25, 0.80, 0.45, 0.05)
                with c_s4:
                    mostrar_pontos = st.checkbox("Mostrar pontos", value=True)

                fig_heat = go.Figure()

                if mostrar_pontos and not heatmap_data.empty:
                    fig_heat.add_trace(
                        go.Scattermap(
                            lat=heatmap_data["LAT"],
                            lon=heatmap_data["LON"],
                            mode="markers",
                            marker=dict(
                                size=heatmap_data["TOTAL_INTERNACOES"],
                                sizemode="area",
                                sizeref=2.0 * heatmap_data["TOTAL_INTERNACOES"].max() / (22.0 ** 2),
                                sizemin=4,
                                color=heatmap_data["TOTAL_INTERNACOES"],
                                colorscale=[[0, "#2d8a68"], [0.4, "#e07a5f"], [1, "#9b1c1c"]],
                                opacity=0.9,
                                colorbar=dict(title="Internações", thickness=14),
                            ),
                            text=heatmap_data["NOME_BAIRRO"],
                            customdata=heatmap_data[["TOTAL_INTERNACOES", "OBITOS", "LETALIDADE_%", "PCT_IDOSOS"]].to_numpy(),
                            hovertemplate=(
                                "<b>%{text}</b><br>"
                                "Internações: %{customdata[0]:,}<br>"
                                "Óbitos: %{customdata[1]:,} (%{customdata[2]:.1f}%)<br>"
                                "Idosos (60+): %{customdata[3]:.1f}%<extra></extra>"
                            ),
                            showlegend=False,
                        )
                    )

                camadas = criar_camadas_isolinhas(
                    heatmap_data,
                    sigma=sigma,
                    limiar_baixo=limiar_baixo,
                    limiar_alto=limiar_alto,
                )

                fig_heat.update_layout(
                    map=dict(
                        style="carto-positron",
                        center=dict(lat=-22.9056, lon=-47.0608),
                        zoom=11.3,
                        layers=camadas,
                    ),
                    margin=dict(r=0, t=0, l=0, b=0),
                    height=650,
                )
                st.plotly_chart(fig_heat, use_container_width=True)

                st.markdown(
                    """
                    <div style="display:flex; gap:18px; align-items:center; font-size:13px; color:#444; margin-top:-10px; margin-bottom:20px;">
                        <span><b>Concentração de internações:</b></span>
                        <span><span style="display:inline-block;width:14px;height:10px;background:rgba(225,87,89,0.28);border:1.5px solid rgba(215,70,75,0.65);vertical-align:middle;margin-right:4px;"></span> Moderada</span>
                        <span><span style="display:inline-block;width:14px;height:10px;background:rgba(195,42,58,0.55);border:1.5px solid rgba(153,27,27,0.9);vertical-align:middle;margin-right:4px;"></span> Alta (Foco crítico)</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # --- RANKING DE BAIRROS (COM ÓBITOS, LETALIDADE E IDOSOS) ---
                st.divider()
                st.subheader("🏆 Ranking de Bairros — Campinas (Internações, Óbitos e Perfil Etário)")

                c_ord, c_top = st.columns([1.2, 1])
                with c_ord:
                    criterio_rank = st.selectbox(
                        "Ordenar ranking por:",
                        ["Internações", "Óbitos", "Letalidade (%) — mín. 30 internações", "% Idosos — mín. 30 internações"],
                    )
                with c_top:
                    top_n = st.slider("Quantidade de bairros no gráfico:", 5, 25, 15, key="top_n_bairros")

                ranking_base = focos.copy()
                total_bairros = ranking_base["TOTAL_INTERNACOES"].sum()
                ranking_base["% do Total"] = (
                    (ranking_base["TOTAL_INTERNACOES"] / total_bairros * 100).round(1)
                    if total_bairros > 0 else 0.0
                )

                if criterio_rank == "Óbitos":
                    ranking_bairros = ranking_base.sort_values(["OBITOS", "TOTAL_INTERNACOES"], ascending=False)
                    col_plot, sufixo_plot = "OBITOS", " óbitos"
                elif criterio_rank.startswith("Letalidade"):
                    ranking_bairros = ranking_base[ranking_base["TOTAL_INTERNACOES"] >= 30].sort_values(
                        ["LETALIDADE_%", "OBITOS"], ascending=False
                    )
                    col_plot, sufixo_plot = "LETALIDADE_%", "%"
                elif criterio_rank.startswith("% Idosos"):
                    ranking_bairros = ranking_base[ranking_base["TOTAL_INTERNACOES"] >= 30].sort_values(
                        ["PCT_IDOSOS", "TOTAL_INTERNACOES"], ascending=False
                    )
                    col_plot, sufixo_plot = "PCT_IDOSOS", "%"
                else:
                    ranking_bairros = ranking_base.sort_values("TOTAL_INTERNACOES", ascending=False)
                    col_plot, sufixo_plot = "TOTAL_INTERNACOES", ""

                ranking_bairros = ranking_bairros.reset_index(drop=True)
                ranking_bairros.insert(0, "#", range(1, len(ranking_bairros) + 1))

                col_graf, col_tab = st.columns([1.15, 1.25])

                with col_graf:
                    if not ranking_bairros.empty:
                        top_plot = ranking_bairros.head(top_n).iloc[::-1]
                        if col_plot == "TOTAL_INTERNACOES":
                            top_plot_texto = top_plot.apply(
                                lambda r: f" {int(r['TOTAL_INTERNACOES']):,} ({r['PCT_IDOSOS']:.0f}% idosos)".replace(",", "."),
                                axis=1,
                            )
                        elif col_plot == "OBITOS":
                            top_plot_texto = top_plot.apply(
                                lambda r: f" {int(r['OBITOS']):,} ({r['LETALIDADE_%']:.1f}% | {r['PCT_IDOSOS']:.0f}% idosos)".replace(",", "."),
                                axis=1,
                            )
                        else:
                            top_plot_texto = top_plot.apply(
                                lambda r: f" {r[col_plot]:.1f}% ({int(r['OBITOS'])} óbitos)",
                                axis=1,
                            )

                        fig_rank = go.Figure(
                            go.Bar(
                                x=top_plot[col_plot],
                                y=top_plot["NOME_BAIRRO"],
                                orientation="h",
                                text=top_plot_texto,
                                textposition="outside",
                                cliponaxis=False,
                                marker_color="#c32a3a",
                            )
                        )
                        fig_rank.update_layout(
                            height=max(380, len(top_plot) * 28),
                            margin=dict(l=10, r=110, t=10, b=10),
                            xaxis=dict(visible=False, range=[0, max(top_plot[col_plot].max() * 1.38, 1)]),
                            yaxis=dict(tickfont=dict(size=12)),
                            plot_bgcolor="rgba(0,0,0,0)",
                        )
                        st.plotly_chart(
                            fig_rank,
                            use_container_width=True,
                            config={"toImageButtonOptions": {"format": "png", "filename": "ranking_bairros_campinas", "scale": 3}},
                        )

                with col_tab:
                    busca = st.text_input("Buscar bairro:", placeholder="Ex: Centro, Satélite Íris, Ouro Verde...")
                    tabela_exibir = ranking_bairros[
                        ["#", "NOME_BAIRRO", "TOTAL_INTERNACOES", "OBITOS", "LETALIDADE_%", "IDOSOS", "PCT_IDOSOS", "% do Total"]
                    ].rename(
                        columns={
                            "NOME_BAIRRO": "Bairro",
                            "TOTAL_INTERNACOES": "Internações",
                            "OBITOS": "Óbitos",
                            "LETALIDADE_%": "Letalidade (%)",
                            "IDOSOS": "Idosos",
                            "PCT_IDOSOS": "% Idosos",
                        }
                    )
                    if busca:
                        tabela_exibir = tabela_exibir[
                            tabela_exibir["Bairro"].str.contains(busca, case=False, na=False)
                        ]

                    st.dataframe(tabela_exibir, use_container_width=True, hide_index=True, height=430)
                    st.download_button(
                        "Baixar Ranking de Bairros (CSV PT-BR)",
                        data=tabela_exibir.to_csv(index=False, sep=";").encode("utf-8-sig"),
                        file_name="ranking_bairros_campinas.csv",
                        mime="text/csv",
                    )

                # --- CRUZAMENTO BAIRRO -> HOSPITAL (CNES) E ÓBITOS ---
                st.divider()
                st.subheader("🏥 Cruzamento: Bairro de Residência ➔ Hospital (CNES) e Óbitos")

                if "CNES" not in df_campinas.columns:
                    st.warning(
                        "A coluna **CNES** (identificador do hospital) não está presente em `gold_resp_eda.parquet`. "
                        "Para ativar o cruzamento Bairro ➔ Hospital, inclua `'CNES'` na leitura de colunas do `data_pipeline.py` e execute o pipeline novamente."
                    )
                else:
                    st.caption(
                        "Use este painel para investigar se a diferença de óbitos entre bairros (ex.: Centro vs. Satélite Íris) "
                        "está ligada ao hospital de destino ou ao perfil etário (% de idosos) e uso de UTI."
                    )

                    df_hosp_base = df_campinas.dropna(subset=["NOME_BAIRRO"]).copy()
                    df_hosp_base["CNES_FMT"] = df_hosp_base["CNES"].apply(formatar_cnes)
                    df_hosp_base["HOSPITAL_LABEL"] = df_hosp_base["CNES_FMT"].apply(
                        lambda c: f"{mapa_hospitais[c]} ({c})" if c in mapa_hospitais else f"CNES {c}"
                    )

                    bairros_por_obito = (
                        df_hosp_base.groupby("NOME_BAIRRO")["TOTAL_INTERNACOES" if "TOTAL_INTERNACOES" in df_hosp_base.columns else "_OBITO_NUM"]
                        .sum()
                        .sort_values(ascending=False)
                        .index.tolist()
                    )
                    opcoes_bairro = ["Visão Geral (Top 10 bairros ➔ Hospitais)"] + bairros_por_obito
                    idx_padrao = opcoes_bairro.index("Centro") if "Centro" in opcoes_bairro else 0

                    c_hb1, c_hb2 = st.columns([1.6, 1])
                    with c_hb1:
                        bairro_foco = st.selectbox(
                            "Escolha um bairro para rastrear para quais hospitais os moradores vão:",
                            opcoes_bairro,
                            index=idx_padrao,
                        )
                    with c_hb2:
                        metrica_sankey = st.radio(
                            "Peso das conexões no diagrama:",
                            ["Internações", "Apenas Óbitos"],
                            horizontal=True,
                        )

                    if bairro_foco == "Visão Geral (Top 10 bairros ➔ Hospitais)":
                        top10_bairros = (
                            df_hosp_base.groupby("NOME_BAIRRO")["_OBITO_NUM" if metrica_sankey == "Apenas Óbitos" else "CNES_FMT"]
                            .agg("sum" if metrica_sankey == "Apenas Óbitos" else "size")
                            .sort_values(ascending=False)
                            .head(10)
                            .index.tolist()
                        )
                        df_cruz_plot = df_hosp_base[df_hosp_base["NOME_BAIRRO"].isin(top10_bairros)].copy()
                    else:
                        df_cruz_plot = df_hosp_base[df_hosp_base["NOME_BAIRRO"] == bairro_foco].copy()

                        # Resumo rápido do bairro escolhido
                        n_b = len(df_cruz_plot)
                        ob_b = int(df_cruz_plot["_OBITO_NUM"].sum())
                        let_b = (ob_b / n_b * 100) if n_b else 0.0
                        id_b = (df_cruz_plot["_IDOSO_NUM"].mean() * 100) if n_b else 0.0
                        uti_b = (df_cruz_plot["_UTI_NUM"].mean() * 100) if n_b else 0.0

                        rb1, rb2, rb3, rb4, rb5 = st.columns(5)
                        rb1.metric(f"Internações ({bairro_foco})", f"{n_b:,}".replace(",", "."))
                        rb2.metric("Óbitos", f"{ob_b:,}".replace(",", "."))
                        rb3.metric("Letalidade", f"{let_b:.1f}%")
                        rb4.metric("% Idosos (60+)", f"{id_b:.1f}%")
                        rb5.metric("% UTI", f"{uti_b:.1f}%")

                    cruzamento = (
                        df_cruz_plot.groupby(["NOME_BAIRRO", "HOSPITAL_LABEL"], as_index=False)
                        .agg(
                            Internações=("CNES_FMT", "size"),
                            Óbitos=("_OBITO_NUM", "sum"),
                            Idosos=("_IDOSO_NUM", "sum"),
                            UTI=("_UTI_NUM", "sum"),
                        )
                    )
                    cruzamento["Letalidade (%)"] = np.where(
                        cruzamento["Internações"] > 0,
                        (cruzamento["Óbitos"] / cruzamento["Internações"] * 100).round(1),
                        0.0,
                    )
                    cruzamento["% Idosos"] = np.where(
                        cruzamento["Internações"] > 0,
                        (cruzamento["Idosos"] / cruzamento["Internações"] * 100).round(1),
                        0.0,
                    )
                    cruzamento["% UTI"] = np.where(
                        cruzamento["Internações"] > 0,
                        (cruzamento["UTI"] / cruzamento["Internações"] * 100).round(1),
                        0.0,
                    )

                    # Diagrama Sankey Bairro -> Hospital
                    col_val = "Óbitos" if metrica_sankey == "Apenas Óbitos" else "Internações"
                    cruz_sankey = cruzamento[cruzamento[col_val] > 0].sort_values(col_val, ascending=False).head(30)

                    if not cruz_sankey.empty:
                        nos_origem = list(dict.fromkeys(cruz_sankey["NOME_BAIRRO"].tolist()))
                        nos_destino = list(dict.fromkeys(cruz_sankey["HOSPITAL_LABEL"].tolist()))
                        todos_nos = nos_origem + nos_destino
                        idx_nos = {nome: i for i, nome in enumerate(todos_nos)}

                        fig_sankey_bh = go.Figure(
                            go.Sankey(
                                node=dict(
                                    pad=16,
                                    thickness=18,
                                    label=todos_nos,
                                    color=["#1f4e78"] * len(nos_origem) + ["#c32a3a"] * len(nos_destino),
                                ),
                                link=dict(
                                    source=[idx_nos[b] for b in cruz_sankey["NOME_BAIRRO"]],
                                    target=[idx_nos[h] for h in cruz_sankey["HOSPITAL_LABEL"]],
                                    value=cruz_sankey[col_val].tolist(),
                                    customdata=cruz_sankey[["Internações", "Óbitos", "Letalidade (%)", "% Idosos"]].to_numpy(),
                                    hovertemplate=(
                                        "<b>%{source.label} ➔ %{target.label}</b><br>"
                                        "Internações: %{customdata[0]:,}<br>"
                                        "Óbitos: %{customdata[1]:,} (Letalidade: %{customdata[2]:.1f}%)<br>"
                                        "% Idosos: %{customdata[3]:.1f}%<extra></extra>"
                                    ),
                                    color="rgba(195, 42, 58, 0.28)",
                                ),
                            )
                        )
                        fig_sankey_bh.update_layout(
                            title=f"Fluxo Bairro ➔ Hospital ({metrica_sankey})",
                            height=460,
                            margin=dict(l=10, r=10, t=40, b=10),
                        )
                        st.plotly_chart(fig_sankey_bh, use_container_width=True)
                    else:
                        st.info("Sem registros positivos para montar o diagrama de fluxo neste recorte.")

                    # Tabelas: Cruzamento detalhado + Consolidado por Hospital
                    aba_cruz, aba_hosp = st.tabs([
                        "📋 Detalhe Bairro ➔ Hospital",
                        "🏥 Consolidado Geral por Hospital (CNES)",
                    ])

                    with aba_cruz:
                        cruz_exibir = cruzamento.sort_values(
                            ["Óbitos", "Internações"] if metrica_sankey == "Apenas Óbitos" else ["Internações", "Óbitos"],
                            ascending=False,
                        ).rename(columns={"NOME_BAIRRO": "Bairro", "HOSPITAL_LABEL": "Hospital (CNES)"})

                        st.dataframe(
                            cruz_exibir[["Bairro", "Hospital (CNES)", "Internações", "Óbitos", "Letalidade (%)", "% Idosos", "% UTI"]],
                            use_container_width=True,
                            hide_index=True,
                            height=380,
                        )
                        st.download_button(
                            "Baixar Cruzamento Bairro ➔ Hospital (CSV PT-BR)",
                            data=cruz_exibir.to_csv(index=False, sep=";").encode("utf-8-sig"),
                            file_name="cruzamento_bairro_hospital_campinas.csv",
                            mime="text/csv",
                        )

                    with aba_hosp:
                        hosp_geral = (
                            df_hosp_base.groupby("HOSPITAL_LABEL", as_index=False)
                            .agg(
                                Internações=("CNES_FMT", "size"),
                                Óbitos=("_OBITO_NUM", "sum"),
                                Idosos=("_IDOSO_NUM", "sum"),
                                UTI=("_UTI_NUM", "sum"),
                            )
                            .sort_values("Internações", ascending=False)
                        )
                        hosp_geral["Letalidade (%)"] = (hosp_geral["Óbitos"] / hosp_geral["Internações"] * 100).round(1)
                        hosp_geral["% Idosos"] = (hosp_geral["Idosos"] / hosp_geral["Internações"] * 100).round(1)
                        hosp_geral["% UTI"] = (hosp_geral["UTI"] / hosp_geral["Internações"] * 100).round(1)
                        hosp_geral = hosp_geral.rename(columns={"HOSPITAL_LABEL": "Hospital (CNES)"})

                        st.dataframe(
                            hosp_geral[["Hospital (CNES)", "Internações", "Óbitos", "Letalidade (%)", "% Idosos", "% UTI"]],
                            use_container_width=True,
                            hide_index=True,
                            height=380,
                        )

            # --- GRÁFICOS DE LINHAS (ABA 2) ---
            st.divider()

            if not df_comparativo.empty:
                if doenca_selecionada != "Todas as Doenças":
                    st.subheader(f"📈 Evolução de Casos: {doenca_selecionada}")
                    evolucao = df_comparativo.groupby('ANO_CMPT').size().reset_index(name='TOTAL')

                    fig_evolucao = px.line(
                        evolucao,
                        x='ANO_CMPT',
                        y='TOTAL',
                        markers=True,
                        text='TOTAL',
                        labels={'ANO_CMPT': 'Ano', 'TOTAL': 'Nº de Internações'},
                    )
                    fig_evolucao.update_traces(textposition="top center", line_color='#ff4b4b', line_width=4, marker_size=10, textfont_size=14)
                    fig_evolucao.update_layout(template="plotly_dark", margin={"r": 0, "t": 10, "l": 0, "b": 0}, xaxis=dict(type='category'), height=450)
                    st.plotly_chart(fig_evolucao, use_container_width=True)
                else:
                    st.subheader("📈 Evolução de Casos (Geral vs Por Categoria de Doença)")
                    c_geral, c_comp = st.columns(2)

                    with c_geral:
                        st.markdown("**Visão Geral (Total de Internações)**")
                        evolucao_geral = df_comparativo.groupby('ANO_CMPT').size().reset_index(name='TOTAL')
                        fig_geral = px.line(
                            evolucao_geral,
                            x='ANO_CMPT',
                            y='TOTAL',
                            markers=True,
                            text='TOTAL',
                            labels={'ANO_CMPT': 'Ano', 'TOTAL': 'Total'},
                        )
                        fig_geral.update_traces(textposition="top center", line_color='#ff7f0e', line_width=4, marker_size=10, textfont_size=14)
                        fig_geral.update_layout(template="plotly_dark", margin={"r": 0, "t": 10, "l": 0, "b": 0}, xaxis=dict(type='category'), height=400)
                        st.plotly_chart(fig_geral, use_container_width=True)

                    with c_comp:
                        st.markdown("**Comparativo (Competição entre Doenças)**")
                        evolucao_comp = df_comparativo.groupby(['ANO_CMPT', 'CATEGORIA_DOENCA']).size().reset_index(name='TOTAL')
                        fig_comp = px.line(
                            evolucao_comp,
                            x='ANO_CMPT',
                            y='TOTAL',
                            color='CATEGORIA_DOENCA',
                            markers=True,
                            labels={'ANO_CMPT': 'Ano', 'TOTAL': 'Total', 'CATEGORIA_DOENCA': 'Doença'},
                        )
                        fig_comp.update_traces(line_width=3, marker_size=8)
                        fig_comp.update_layout(
                            template="plotly_dark",
                            margin={"r": 0, "t": 10, "l": 0, "b": 0},
                            xaxis=dict(type='category'),
                            height=400,
                            legend=dict(orientation="h", yanchor="bottom", y=-0.4, xanchor="center", x=0.5),
                        )
                        st.plotly_chart(fig_comp, use_container_width=True)
            else:
                st.info("Sem dados suficientes para exibir a evolução.")
        else:
            st.info("O ficheiro 'coords_bairros_campinas.csv' não foi encontrado na pasta processed.")