import streamlit as st

from dados import carregar
from estilo import RAIZ, cabecalho, card_grafico, cores
from graficos import fig_alvo, fig_correlacao, fig_familia, fig_idade, fig_sexo_classe

D = carregar()
df, c = D["df"], cores()

cabecalho("Seção 1 · Análise dos dados", "Análise dos dados",
          "Cinco gráficos que mostram o que influenciou a sobrevivência.", __file__,
          [str(RAIZ / "src" / "graficos.py")])

tx = lambda m: df[m].Survived.mean()  # noqa: E731
corr = df[["Survived", "Sex_bin", "Pclass"]].corr()["Survived"]

card_grafico(1, "Quantos sobreviveram?", "ver a proporção de sobreviventes (variável alvo).", fig_alvo, (df, c),
             f"{df.Survived.mean():.0%} sobreviveram e {1 - df.Survived.mean():.0%} não. Esses números são a "
             "probabilidade <b>a priori</b> que o Teorema de Bayes usa.")

card_grafico(2, "Sobrevivência por sexo e classe", "comparar a sobrevivência de homens e mulheres em cada classe.",
             fig_sexo_classe, (df, c),
             f"Mulheres da 1ª classe: {tx((df.Sex == 'female') & (df.Pclass == 1)):.0%}. Homens da 3ª classe: "
             f"{tx((df.Sex == 'male') & (df.Pclass == 3)):.0%}. Sexo e classe foram os fatores mais fortes.")

a, b = st.columns(2)
with a:
    card_grafico(3, "Idade de quem sobreviveu", "ver se a idade fez diferença.", fig_idade, (df, c),
                 f"A maioria tinha entre 20 e 40 anos. Crianças até 12 anos sobreviveram mais "
                 f"({tx(df.Age <= 12):.0%}).")
with b:
    card_grafico(4, "Tamanho da família", "ver se viajar com família ajudou.", fig_familia, (df, c),
                 f"Famílias de 2 a 4 pessoas sobreviveram mais ({tx(df.FamilySize.between(2, 4)):.0%}) do que "
                 f"quem estava sozinho ({tx(df.FamilySize == 1):.0%}) ou em família grande ({tx(df.FamilySize >= 5):.0%}).")

card_grafico(5, "Correlação entre as variáveis", "medir quais variáveis andam junto com a sobrevivência "
             "(de −1 a +1; perto de 0 = pouca relação).", fig_correlacao, (df, c),
             f"A maior correlação é com ser mulher (r = {corr['Sex_bin']:.2f}). Classe é negativa "
             f"(r = {corr['Pclass']:.2f}): quanto maior o número da classe (3ª), menor a chance.")
