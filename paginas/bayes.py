import inspect

import numpy as np
import pandas as pd
import streamlit as st

from dados import carregar
from estilo import RAIZ, cabecalho, cores, plot
from graficos import fig_comparacao
from pipeline import AGE_BINS, AGE_LABELS, FARE_BINS, FARE_LABELS, ML_FEATURES, BayesManual

D = carregar()
df, m, c = D["df"], D["m"], cores()
bayes = m["bayes"]

cabecalho("Seção 2 · Classificação", "Simulador",
          "Escolha as características de um passageiro e veja a chance de ele sobreviver, "
          "calculada pelo Teorema de Bayes e por dois algoritmos.", __file__, [str(RAIZ / "src" / "pipeline.py")])

PERFIS = {
    "🎻 Jack (homem, 3ª classe)": dict(sexo="Masculino", classe="3ª", idade=20, tarifa=7.75, sibsp=0, parch=0, porto="Southampton"),
    "💎 Rose (mulher, 1ª classe)": dict(sexo="Feminino", classe="1ª", idade=17, tarifa=110.0, sibsp=0, parch=1, porto="Southampton"),
}
for k, v in PERFIS["💎 Rose (mulher, 1ª classe)"].items():
    st.session_state.setdefault(k, v)


def aplicar(perfil):
    st.session_state.update(PERFIS[perfil])


pc = st.columns([1, 1, 2])
for col, nome in zip(pc, PERFIS):
    col.button(nome, on_click=aplicar, args=(nome,), width="stretch")

esq, dir_ = st.columns([1, 1.9], gap="large")
with esq:
    with st.container(border=True):
        st.markdown("##### Dados do passageiro")
        sexo = st.segmented_control("Sexo", ["Feminino", "Masculino"], key="sexo", required=True)
        classe = st.segmented_control("Classe", ["1ª", "2ª", "3ª"], key="classe", required=True)
        idade = st.slider("Idade (anos)", 0, 80, key="idade")
        tarifa = st.number_input("Tarifa paga (£)", 1.0, 520.0, step=1.0, key="tarifa")
        a, b = st.columns(2)
        sibsp = a.number_input("Irmãos / cônjuge", 0, 8, key="sibsp")
        parch = b.number_input("Pais / filhos", 0, 6, key="parch")
        porto = st.segmented_control("Porto de embarque", ["Cherbourg", "Queenstown", "Southampton"],
                                     key="porto", required=True)

# Converte as entradas para os atributos que cada modelo usa
pcl, fam, cod = int(classe[0]), sibsp + parch + 1, porto[0]
x = {"Sex": "female" if sexo == "Feminino" else "male", "Pclass": pcl, "Embarked": cod,
     "AgeGroup": str(pd.cut([max(idade, 0.5)], AGE_BINS, labels=AGE_LABELS)[0]),
     "FamilyGroup": "Sozinho" if fam == 1 else ("Pequena (2-4)" if fam <= 4 else "Grande (5+)"),
     "FareBand": str(pd.cut([tarifa], FARE_BINS, labels=FARE_LABELS)[0])}
xml = pd.DataFrame([{"Pclass": pcl, "Sex_bin": int(sexo == "Feminino"), "Age": idade, "Fare_log": np.log1p(tarifa),
                     "FamilySize": fam, "IsAlone": int(fam == 1), "Embarked_C": int(cod == "C"),
                     "Embarked_Q": int(cod == "Q"), "Embarked_S": int(cod == "S")}])[ML_FEATURES]

det = bayes.detalhar(x)
probs = {"Naive Bayes (manual)": det["posteriori"][1],
         "Árvore de Decisão": float(m["arvore"].predict_proba(xml)[0][1]),
         "Regressão Logística": float(m["logreg"].predict_proba(m["scaler"].transform(xml))[0][1])}
nomes = {"Naive Bayes (manual)": "Teorema de Bayes", "Árvore de Decisão": "Árvore de Decisão",
         "Regressão Logística": "Regressão Logística"}

with dir_:
    for col, (k, p) in zip(st.columns(3), probs.items()):
        sim = p >= .5
        cor = c["sobreviveu"] if sim else c["nao"]
        col.markdown(
            f'<div class="kpi"><div class="r"><span class="dot" style="background:{c[k]}"></span>{nomes[k]}</div>'
            f'<div class="v">{p:.0%}</div><div class="meter"><span style="width:{p * 100:.1f}%;background:{c[k]}"></span></div>'
            f'<div class="n">chance de sobreviver</div><div style="margin-top:.5rem"><span class="chip" style="color:{cor}">'
            f'{"✓ Sobrevive" if sim else "✕ Não sobrevive"}</span></div></div>', unsafe_allow_html=True)
    st.write("")
    with st.container(border=True):
        st.markdown("##### Comparação entre os três métodos")
        fig, _ = fig_comparacao(probs, c)
        plot(fig, "comparacao")

# ---- Teorema de Bayes em 3 passos ----
st.markdown("## Como o Teorema de Bayes calculou")
st.latex(r"P(\text{classe} \mid \text{passageiro}) = "
         r"\frac{P(\text{classe}) \times P(\text{características} \mid \text{classe})}{P(\text{características})}")

ROT = {"Sex": "Sexo", "Pclass": "Classe", "AgeGroup": "Faixa de idade", "FamilyGroup": "Família",
       "Embarked": "Porto", "FareBand": "Faixa de tarifa"}
VAL = {"female": "feminino", "male": "masculino", "C": "Cherbourg", "Q": "Queenstown", "S": "Southampton",
       1: "1ª", 2: "2ª", 3: "3ª"}
p0, p1 = det["priori"][0], det["priori"][1]

with st.container(border=True):
    st.markdown('<span class="passo">1</span> **A priori**: a chance de sobreviver *antes* de saber qualquer coisa '
                'sobre o passageiro. É só a proporção de sobreviventes nos dados.', unsafe_allow_html=True)
    st.latex(rf"P(\text{{Sobreviveu}}) = {p1:.2f} \qquad P(\text{{Não sobreviveu}}) = {p0:.2f}")

with st.container(border=True):
    st.markdown('<span class="passo">2</span> **Verossimilhança**: entre os que sobreviveram (e entre os que não '
                'sobreviveram), qual a proporção que tinha cada característica deste passageiro.',
                unsafe_allow_html=True)
    linhas = [{"Característica": ROT[f], "Valor": VAL.get(x[f], x[f]),
               "Entre os que sobreviveram": bayes.veross[f][1][str(x[f])],
               "Entre os que não sobreviveram": bayes.veross[f][0][str(x[f])]} for f in bayes.features]
    st.dataframe(pd.DataFrame(linhas), hide_index=True, width="stretch", column_config={
        "Entre os que sobreviveram": st.column_config.NumberColumn(format="percent"),
        "Entre os que não sobreviveram": st.column_config.NumberColumn(format="percent")})
    st.caption("Exemplo de leitura: se 'Sexo = feminino' tem 69% entre os que sobreviveram e 14% entre os que não "
               "sobreviveram, ser mulher aumenta muito a chance.")

with st.container(border=True):
    st.markdown('<span class="passo">3</span> **A posteriori**: multiplicamos a priori pelas verossimilhanças de '
                'cada classe e dividimos pela soma das duas, para o total dar 100%.', unsafe_allow_html=True)
    s, n_ = det["conjunta"][1], det["conjunta"][0]
    st.latex(rf"P(\text{{Sobreviveu}} \mid \text{{passageiro}}) = \frac{{{s:.6f}}}{{{s:.6f} + {n_:.6f}}} = "
             rf"\mathbf{{{det['posteriori'][1] * 100:.1f}\%}}")
    st.caption("Os números ficam pequenos porque multiplicamos várias probabilidades; o que importa é a "
               "comparação entre as duas classes.")

with st.expander("Ver o código do Teorema de Bayes (feito sem biblioteca)"):
    st.code(inspect.getsource(BayesManual), language="python", line_numbers=True)
