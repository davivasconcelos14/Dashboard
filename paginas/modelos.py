import streamlit as st

from dados import carregar
from estilo import RAIZ, cabecalho, card_grafico, cores
from graficos import fig_confusao, fig_metricas

D = carregar()
m, c = D["m"], cores()
res, ext = m["resultados"], m["extras"]
res_sem_auc = {k: {kk: vv for kk, vv in v.items() if kk != "auc"} for k, v in res.items()}

cabecalho("Seção 2 · Classificação", "Qual método acertou mais?",
          f"Treinamos os modelos com {ext['n_treino']} passageiros (75%) e testamos com {ext['n_teste']} "
          "passageiros que eles nunca tinham visto (25%).", __file__, [str(RAIZ / "src" / "pipeline.py")])

with st.container(border=True):
    st.markdown("##### O que significa cada métrica")
    st.markdown("- **Acurácia**: quantos o modelo acertou no total.\n"
                "- **Precisão**: quando o modelo disse *sobreviveu*, quantas vezes estava certo.\n"
                "- **Recall**: de quem realmente sobreviveu, quantos o modelo encontrou.\n"
                "- **F1**: equilíbrio entre precisão e recall.")

card_grafico(1, "Comparação dos três métodos", "comparar os acertos de cada método no teste.",
             fig_metricas, (res_sem_auc, c),
             f"A <b>Regressão Logística</b> foi a melhor no geral (acurácia {res['Regressão Logística']['acuracia']:.0%}). "
             f"A <b>Árvore</b> quase não erra quando diz que alguém sobreviveu (precisão "
             f"{res['Árvore de Decisão']['precisao']:.0%}), mas deixa passar muitos sobreviventes. O <b>Bayes</b> ficou "
             f"um pouco atrás ({res['Naive Bayes (manual)']['acuracia']:.0%}), porque supõe que as características "
             "são independentes, e não são (classe e tarifa andam juntas).")

card_grafico(2, "Acertos e erros de cada método (matriz de confusão)",
             "ver quantos acertos e erros cada método teve. VN e VP são acertos; FP e FN são erros.",
             fig_confusao, (res, c),
             "FP = o modelo disse que sobreviveu, mas a pessoa morreu. FN = disse que morreu, mas a pessoa sobreviveu.")

st.markdown('<div class="insight">🧭 <b>Conclusão:</b> os três métodos funcionam de jeitos diferentes, mas concordam '
            'que <b>sexo, classe e idade</b> foram o que mais decidiu quem sobreviveu.</div>', unsafe_allow_html=True)
