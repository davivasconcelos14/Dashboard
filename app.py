"""Dashboard interativo - Titanic: quem sobreviveu?  (Davi Duarte Vasconcelos)

Executar:  python -m streamlit run app.py   (ou dar dois cliques em iniciar_dashboard.bat)
"""
import sys
from pathlib import Path

import streamlit as st

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))

from estilo import aplicar_estilo  # noqa: E402

st.set_page_config(page_title="Titanic · Análise de Dados e Probabilidade", page_icon="🚢",
                   layout="wide", initial_sidebar_state="expanded")
aplicar_estilo()

pg = st.navigation({
    "Projeto": [
        st.Page("paginas/inicio.py", title="Início", icon=":material/home:", default=True),
        st.Page("paginas/tratamento.py", title="Limpeza dos dados", icon=":material/cleaning_services:"),
    ],
    "Seção 1 · Análise dos dados": [
        st.Page("paginas/analise.py", title="Análise dos dados", icon=":material/insights:"),
    ],
    "Seção 2 · Classificação": [
        st.Page("paginas/bayes.py", title="Simulador (Bayes)", icon=":material/casino:"),
        st.Page("paginas/modelos.py", title="Resultados dos modelos", icon=":material/model_training:"),
    ],
    "Documentação": [
        st.Page("paginas/relatorio.py", title="Relatório", icon=":material/description:"),
        st.Page("paginas/codigo.py", title="Código-fonte", icon=":material/code:"),
    ],
})

with st.sidebar:
    st.markdown(
        '<div class="side-card"><b>🚢 Titanic · Quem sobreviveu?</b><br>'
        'Análise de Dados e Probabilidade<br><br>'
        '<span class="mini">Autor</span><br>Davi Duarte Vasconcelos<br><br>'
        '<span class="mini">Dados</span><br>891 passageiros reais · '
        '<a href="https://www.kaggle.com/competitions/titanic/data" target="_blank">Kaggle</a></div>',
        unsafe_allow_html=True)

pg.run()
