"""Identidade visual do dashboard: paleta (validada para daltonismo), CSS e componentes."""
import inspect
from pathlib import Path

import streamlit as st

RAIZ = Path(__file__).resolve().parent.parent

# Paleta: mesmas matizes nos dois modos, com tons ajustados para cada fundo.
PALETA = {
    "light": {"sobreviveu": "#2a78d6", "nao": "#eb6834", "Naive Bayes (manual)": "#6250d6",
              "Árvore de Decisão": "#1baf7a", "Regressão Logística": "#eda100", "neutro": "#b9b8b1",
              "muted": "#898781", "surface": "#fcfcfb",
              "seq": ["#eef5fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"],
              "div": ["#2a78d6", "#f0efec", "#e34948"]},
    "dark": {"sobreviveu": "#3987e5", "nao": "#d95926", "Naive Bayes (manual)": "#9085e9",
             "Árvore de Decisão": "#199e70", "Regressão Logística": "#c98500", "neutro": "#4a4a46",
             "muted": "#898781", "surface": "#1a1a19",
             "seq": ["#1f2633", "#104281", "#1c5cab", "#3987e5", "#86b6ef", "#cde2fb"],
             "div": ["#3987e5", "#383835", "#e66767"]},
}
MODELOS = ["Naive Bayes (manual)", "Árvore de Decisão", "Regressão Logística"]
CURTO = {"Naive Bayes (manual)": "Bayes", "Árvore de Decisão": "Árvore", "Regressão Logística": "Reg. Logística"}


def modo() -> str:
    try:
        return "light" if st.context.theme.type == "light" else "dark"
    except Exception:
        return "dark"


def cores() -> dict:
    return PALETA[modo()]


CSS = """
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1380px;}
h1, h2, h3 {letter-spacing: -0.015em;}
.hero {position: relative; overflow: hidden; border-radius: 22px; padding: 2.4rem 2.6rem 2.1rem;
  border: 1px solid rgba(127,127,127,.22);
  background: radial-gradient(1200px 380px at 0% 0%, rgba(57,135,229,.22), transparent 60%),
              radial-gradient(900px 320px at 100% 100%, rgba(144,133,233,.18), transparent 60%),
              rgba(127,127,127,.04);}
.hero .tag {display:inline-block; font-size:.74rem; font-weight:600; letter-spacing:.08em; text-transform:uppercase;
  padding:.28rem .7rem; border-radius:99px; border:1px solid rgba(127,127,127,.3); opacity:.85; margin-bottom:.9rem;}
.hero h1 {font-size: 2.9rem; line-height: 1.08; font-weight: 750; margin: 0 0 .7rem 0; padding:0;}
.grad {background: linear-gradient(90deg, #3987e5 0%, #9085e9 55%, #1baf7a 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent;}
.hero p {font-size: 1.08rem; opacity: .8; max-width: 760px; margin: 0;}
.hero .autor {margin-top: 1.3rem; font-size: .9rem; opacity: .75;}
.cab {display:flex; align-items:flex-end; justify-content:space-between; gap:1rem; margin-bottom:.2rem;}
.cab .sobre {font-size:.78rem; font-weight:600; letter-spacing:.09em; text-transform:uppercase; opacity:.6;}
.cab h1 {margin:.1rem 0 .3rem 0; padding:0; font-size:2.2rem; font-weight:720;}
.sub {opacity:.75; font-size:1.02rem; margin-bottom: 1.2rem; max-width: 900px;}
.kpi {border:1px solid rgba(127,127,127,.22); background: rgba(127,127,127,.05); border-radius: 16px;
  padding: 1rem 1.15rem; height: 100%;}
.kpi .r {font-size:.75rem; font-weight:600; letter-spacing:.06em; text-transform:uppercase; opacity:.62;}
.kpi .v {font-size: 2rem; font-weight: 700; line-height: 1.15; margin-top: .25rem;}
.kpi .n {font-size: .82rem; opacity: .68; margin-top: .15rem;}
.dot {display:inline-block; width:.62rem; height:.62rem; border-radius:99px; margin-right:.45rem; vertical-align:middle;}
.objetivo {font-size:.9rem; opacity:.78; margin:-.35rem 0 .4rem 0;}
.insight {border-left: 3px solid #3987e5; background: rgba(57,135,229,.08); border-radius: 0 10px 10px 0;
  padding: .65rem .9rem; font-size: .93rem; margin-top: .3rem;}
.chip {display:inline-flex; align-items:center; gap:.35rem; font-weight:650; font-size:.85rem; padding:.25rem .7rem;
  border-radius:99px; border:1px solid currentColor;}
.meter {position:relative; height:10px; border-radius:99px; background: rgba(127,127,127,.2); margin:.7rem 0 .3rem;}
.meter > span {position:absolute; left:0; top:0; bottom:0; border-radius:99px;}
.meter::after {content:""; position:absolute; left:50%; top:-4px; bottom:-4px; width:2px; background: rgba(127,127,127,.7);}
.passo {display:inline-flex; align-items:center; justify-content:center; width:1.8rem; height:1.8rem; border-radius:99px;
  font-weight:700; font-size:.9rem; margin-right:.55rem; color:#fff; background: linear-gradient(135deg,#3987e5,#9085e9);}
.etapa {border:1px solid rgba(127,127,127,.22); border-radius:16px; padding:1rem 1.1rem; height:100%;
  background: rgba(127,127,127,.04);}
.etapa .t {font-weight:700; margin:.5rem 0 .2rem;}
.etapa .d {font-size:.86rem; opacity:.72;}
.mini {font-size:.82rem; opacity:.65;}
[data-testid="stSidebarNav"] {padding-top: .4rem;}
.side-card {border:1px solid rgba(127,127,127,.22); border-radius:14px; padding:.8rem .9rem; font-size:.84rem;
  background: rgba(127,127,127,.05);}
.side-card b {font-size:.92rem;}
</style>
"""


def aplicar_estilo():
    st.markdown(CSS, unsafe_allow_html=True)


@st.dialog("Código-fonte", width="large")
def dialogo_codigo(caminhos):
    nomes = [str(Path(c).resolve().relative_to(RAIZ)).replace("\\", "/") for c in caminhos]
    abas = st.tabs(nomes)
    for aba, c in zip(abas, caminhos):
        with aba:
            texto = Path(c).read_text(encoding="utf-8")
            st.caption(f"{len(texto.splitlines())} linhas")
            st.code(texto, language="python", line_numbers=True)


def cabecalho(sobre: str, titulo: str, subtitulo: str, arquivo: str, extras=()):
    """Cabeçalho de página com botão para abrir o código-fonte da própria página."""
    c1, c2 = st.columns([5, 1.1], vertical_alignment="bottom")
    c1.markdown(f'<div class="cab"><div><div class="sobre">{sobre}</div><h1>{titulo}</h1></div></div>'
                f'<div class="sub">{subtitulo}</div>', unsafe_allow_html=True)
    if c2.button("Ver código", icon=":material/code:", key=f"cod_{titulo}", width="stretch",
                 help="Abre o código-fonte desta página"):
        dialogo_codigo([arquivo, *extras])


def kpi(col, rotulo, valor, nota="", cor=None):
    dot = f'<span class="dot" style="background:{cor}"></span>' if cor else ""
    col.markdown(f'<div class="kpi"><div class="r">{dot}{rotulo}</div><div class="v">{valor}</div>'
                 f'<div class="n">{nota}</div></div>', unsafe_allow_html=True)


def plot(fig, key):
    st.plotly_chart(fig, theme="streamlit", key=key,
                    config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def card_grafico(num, titulo, objetivo, func, args, insight=None):
    """Cartão padrão: título + objetivo do gráfico + gráfico + o que ele mostra."""
    with st.container(border=True):
        st.markdown(f"#### {num}. {titulo}")
        st.markdown(f'<div class="objetivo">🎯 <b>Objetivo:</b> {objetivo}</div>', unsafe_allow_html=True)
        fig, _ = func(*args)
        plot(fig, key=f"g_{func.__name__}")
        if insight:
            st.markdown(f'<div class="insight">💡 {insight}</div>', unsafe_allow_html=True)
