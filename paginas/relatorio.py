import streamlit as st

from estilo import RAIZ, cabecalho

cabecalho("Documentação", "Relatório técnico",
          "Os documentos de entrega do projeto, renderizados aqui para consulta durante a apresentação.", __file__)

docs = {"Relatório técnico": "RELATORIO_TECNICO.md", "Declaração de uso de IA": "DECLARACAO_IA.md",
        "README": "README.md"}
for aba, arq in zip(st.tabs(list(docs)), docs.values()):
    with aba:
        texto = (RAIZ / arq).read_text(encoding="utf-8")
        st.download_button(f"Baixar {arq}", texto, file_name=arq, icon=":material/download:")
        with st.container(border=True):
            st.markdown(texto)
