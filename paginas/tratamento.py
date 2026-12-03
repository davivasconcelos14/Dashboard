import pandas as pd
import streamlit as st

from dados import carregar
from estilo import RAIZ, cabecalho, card_grafico, cores, kpi
from graficos import fig_ausentes, fig_imputacao_idade

D = carregar()
bruto, df, c = D["bruto"], D["df"], cores()

cabecalho("Projeto · etapa 1", "Limpeza dos dados",
          "Antes de analisar, corrigimos os problemas dos dados. Cada correção tem um motivo.",
          __file__, [str(RAIZ / "src" / "pipeline.py")])

k = st.columns(3)
kpi(k[0], "Passageiros", f"{len(bruto)} → {len(df)}", "ninguém foi descartado")
kpi(k[1], "Valores com problema", "881 → 0", "faltando ou inválidos")
kpi(k[2], "Novos atributos", "5", "ex.: tamanho da família")
st.write("")

card_grafico(1, "Onde estavam os problemas", "mostrar quais colunas tinham valores faltando ou inválidos.",
             fig_ausentes, (bruto, c),
             "Depois da limpeza, nenhuma coluna ficou com valor faltando.")

card_grafico(2, "Como preenchemos a idade que faltava", "comparar dois jeitos de preencher as 177 idades que faltavam.",
             fig_imputacao_idade, (bruto, df, c),
             "Se colocássemos 28 anos para todo mundo (esquerda), criaríamos um pico falso. Usamos a idade típica de "
             "quem tem o mesmo título no nome (Sr., Sra., Srta., menino) e a mesma classe (direita).")

st.markdown("### Resumo das correções")
st.dataframe(pd.DataFrame([
    ["Idade faltando (177)", "Mediana por título + classe", "O título indica a idade (ex.: 'Master' = menino)"],
    ["Cabine faltando (687)", "Virou 'tem cabine? sim/não'", "Faltava 77%: preencher seria inventar dados"],
    ["Porto faltando (2)", "Valor mais comum (Southampton)", "Só 2 casos, impacto mínimo"],
    ["Tarifa = 0 (15)", "Mediana da classe", "Ninguém pagou zero: era erro"],
    ["Tarifas muito altas", "Mantidas, com escala log", "São bilhetes de luxo reais, não erros"],
    ["Texto → número", "Sexo 0/1, porto em colunas 0/1", "Os modelos só entendem números"],
    ["Novos atributos", "Tamanho da família, faixa de idade, faixa de tarifa", "Ajudam a ver padrões e o Bayes usa faixas"],
], columns=["Problema", "O que fizemos", "Por quê"]), hide_index=True, width="stretch")
