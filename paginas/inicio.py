import streamlit as st

from dados import carregar
from estilo import RAIZ, cores, dialogo_codigo, kpi

D = carregar()
df, m, c = D["df"], D["m"], cores()

_, bt = st.columns([5, 1.1])
if bt.button("Ver código", icon=":material/code:", width="stretch", help="Abre o código desta página e do app"):
    dialogo_codigo([__file__, str(RAIZ / "app.py")])

st.markdown("""
<div class="hero">
  <div class="tag">Projeto · Análise de Dados e Probabilidade</div>
  <h1>Titanic: <span class="grad">quem tinha mais chance de sobreviver?</span></h1>
  <p>Usamos os dados reais de 891 passageiros para descobrir <b>o que influenciou a sobrevivência</b>
  e para calcular, com o <b>Teorema de Bayes</b>, a chance de um novo passageiro sobreviver.</p>
  <div class="autor">Davi Duarte Vasconcelos · dados do Kaggle</div>
</div>
""", unsafe_allow_html=True)
st.write("")

cols = st.columns(4)
kpi(cols[0], "Passageiros", f"{len(df)}", "dados reais")
kpi(cols[1], "Sobreviveram", f"{df.Survived.mean():.0%}", f"{df.Survived.sum()} pessoas", c["sobreviveu"])
kpi(cols[2], "Mulheres que sobreviveram", f"{df[df.Sex == 'female'].Survived.mean():.0%}")
kpi(cols[3], "Homens que sobreviveram", f"{df[df.Sex == 'male'].Survived.mean():.0%}")

st.markdown("### O que fizemos")
etapas = [("1", "Limpamos os dados", "Corrigimos valores faltando e valores estranhos."),
          ("2", "Analisamos", "Gráficos para ver quem sobreviveu mais."),
          ("3", "Teorema de Bayes", "Calculamos a chance de sobreviver de um novo passageiro."),
          ("4", "Comparamos", "Árvore de Decisão e Regressão Logística contra o Bayes.")]
for col, (n, t, d) in zip(st.columns(4), etapas):
    col.markdown(f'<div class="etapa"><span class="passo">{n}</span><div class="t">{t}</div>'
                 f'<div class="d">{d}</div></div>', unsafe_allow_html=True)

st.markdown("### O que descobrimos")
f, h = df[df.Sex == "female"].Survived.mean(), df[df.Sex == "male"].Survived.mean()
p1, p3 = df[df.Pclass == 1].Survived.mean(), df[df.Pclass == 3].Survived.mean()
cr = df[df.Age <= 12].Survived.mean()
st.markdown(f'<div class="insight">👩 <b>Sexo:</b> {f:.0%} das mulheres sobreviveram, contra {h:.0%} dos homens.</div>',
            unsafe_allow_html=True)
st.markdown(f'<div class="insight">🎟️ <b>Classe:</b> {p1:.0%} sobreviveram na 1ª classe e só {p3:.0%} na 3ª.</div>',
            unsafe_allow_html=True)
st.markdown(f'<div class="insight">🧒 <b>Idade:</b> {cr:.0%} das crianças (até 12 anos) sobreviveram, '
            f'acima da média de {df.Survived.mean():.0%}.</div>', unsafe_allow_html=True)
