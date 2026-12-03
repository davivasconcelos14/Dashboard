import io
import zipfile

import streamlit as st

from estilo import RAIZ, cabecalho, kpi

cabecalho("Documentação", "Código-fonte completo",
          "Todo o código do projeto, com destaque de sintaxe. Escolha um arquivo ou baixe o projeto inteiro.", __file__)

IGNORAR = {"_estudo", "__pycache__", ".git", ".claude", "ENTREGA"}
LINGUAGEM = {".py": "python", ".toml": "toml", ".md": "markdown", ".txt": "text", ".bat": "batch"}
arquivos = sorted(
    (p for p in RAIZ.rglob("*") if p.is_file() and p.suffix in LINGUAGEM
     and not IGNORAR.intersection(p.relative_to(RAIZ).parts)),
    key=lambda p: (p.suffix != ".py", str(p.relative_to(RAIZ)).count("\\"), str(p)))
rel = {str(p.relative_to(RAIZ)).replace("\\", "/"): p for p in arquivos}
linhas_py = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in arquivos if p.suffix == ".py")

k = st.columns(3)
kpi(k[0], "Arquivos", f"{len(arquivos)}", "código, configuração e documentação")
kpi(k[1], "Linhas de Python", f"{linhas_py}", "pipeline, gráficos e páginas")
kpi(k[2], "Bibliotecas", "5", "pandas · numpy · scikit-learn · plotly · streamlit")
st.write("")

buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for p in RAIZ.rglob("*"):
        if p.is_file() and not IGNORAR.intersection(p.relative_to(RAIZ).parts):
            z.write(p, p.relative_to(RAIZ))
st.download_button("Baixar projeto completo (.zip)", buf.getvalue(), file_name="projeto_titanic.zip",
                   icon=":material/folder_zip:", type="primary")

esq, dir_ = st.columns([1, 3.2], gap="medium")
with esq:
    with st.container(border=True):
        escolha = st.radio("Arquivos", list(rel), label_visibility="collapsed")
with dir_:
    p = rel[escolha]
    texto = p.read_text(encoding="utf-8")
    st.markdown(f"**`{escolha}`** · {len(texto.splitlines())} linhas")
    st.code(texto, language=LINGUAGEM[p.suffix], line_numbers=True)
