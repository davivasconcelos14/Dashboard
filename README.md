# Titanic: Análise de Dados e Probabilidade

Projeto da disciplina **Análise de Dados e Probabilidade**.

**Integrante:** Davi Duarte Vasconcelos

**Dataset:** Titanic, com dados reais de 891 passageiros.
Fonte: https://www.kaggle.com/competitions/titanic/data
(cópia usada: https://github.com/datasciencedojo/datasets/blob/master/titanic.csv)

**Problema:** dadas as características de um passageiro (sexo, classe, idade, tarifa, família e porto), qual é a probabilidade de ele ter sobrevivido? Variável alvo: `Survived`.

## Como executar
**Jeito fácil (Windows):** dar dois cliques em `iniciar_dashboard.bat`. Ele instala as bibliotecas se faltar alguma e abre o dashboard no navegador.

**Pelo terminal:**
```bash
pip install -r requirements.txt
python -m streamlit run app.py     # abre em http://localhost:8501
python src/pipeline.py             # (opcional) gera dados limpos e métricas no terminal
```
Não precisa de internet depois de instalado.

## O dashboard
| Página | Conteúdo |
|---|---|
| Início | Resumo do projeto e principais descobertas |
| Limpeza dos dados | Problemas encontrados e como cada um foi corrigido |
| Análise dos dados (Seção 1) | 5 gráficos, cada um com objetivo e interpretação |
| Simulador (Seção 2) | Entrada de dados, Teorema de Bayes em 3 passos e previsões dos 3 métodos |
| Resultados dos modelos | Métricas e matrizes de confusão |
| Relatório | Relatório, declaração de IA e README |
| Código-fonte | Todo o código e download do projeto em .zip |

Toda página tem o botão **Ver código**.

## Estrutura
```
app.py                    navegação e configuração do dashboard
paginas/                  uma página por arquivo
src/pipeline.py           limpeza, engenharia de atributos, Bayes manual, Árvore e Reg. Logística
src/graficos.py           todos os gráficos (Plotly)
src/estilo.py             paleta (validada para daltonismo), CSS e componentes
src/dados.py              carregamento em cache (treina uma vez só)
data/                     dataset bruto e tratado
outputs/resultados.json   log dos tratamentos e métricas
.streamlit/config.toml    temas claro e escuro
```

## Métodos
1. **Teorema de Bayes (Naive Bayes implementado à mão)**: a priori, a verossimilhança com suavização de Laplace e a posteriori são calculadas por contagem, sem biblioteca. Veja a classe `BayesManual`.
2. **Árvore de Decisão** (scikit-learn, profundidade máxima 4).
3. **Regressão Logística** (scikit-learn, com padronização z-score).

| Modelo | Acurácia | Precisão | Recall | F1 |
|---|---|---|---|---|
| Naive Bayes (manual) | 0,735 | 0,642 | 0,709 | 0,674 |
| Árvore de Decisão | 0,771 | 0,830 | 0,512 | 0,633 |
| Regressão Logística | 0,794 | 0,727 | 0,744 | 0,736 |
