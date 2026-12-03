"""Gráficos do dashboard (Plotly). Cada função devolve (figura, tabela com os dados do gráfico).

Regras de design seguidas:
- cores fixas por entidade: azul = sobreviveu, laranja = não sobreviveu, e uma cor por modelo
  (paleta validada para daltonismo);
- uma única escala de eixo por gráfico; marcas finas; grade discreta;
- toda informação também aparece na aba "Dados" (não depende só da cor ou do hover).
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from pipeline import AGE_LABELS, ML_FEATURES

FONTE = "Segoe UI, system-ui, -apple-system, sans-serif"
FEAT_PT = {"Pclass": "Classe", "Sex_bin": "Sexo feminino", "Age": "Idade", "Fare_log": "log(Tarifa)",
           "FamilySize": "Tamanho da família", "IsAlone": "Viaja sozinho", "Embarked_C": "Embarcou em Cherbourg",
           "Embarked_Q": "Embarcou em Queenstown", "Embarked_S": "Embarcou em Southampton"}
ORDEM_CLASSE = ["1ª classe", "2ª classe", "3ª classe"]


def _layout(fig, altura=380, legenda=True, subplots=False):
    """Layout comum. Em gráficos com subtítulos de painel, a legenda sobe para não sobrepor."""
    topo = (84 if legenda else 52) if subplots else (36 if legenda else 16)
    fig.update_layout(height=altura, margin=dict(l=10, r=10, t=topo, b=10),
                      font=dict(family=FONTE, size=13), barcornerradius=4, bargap=0.28,
                      hoverlabel=dict(font_family=FONTE, font_size=13), showlegend=legenda,
                      legend=dict(orientation="h", yanchor="bottom", y=1.13 if subplots else 1.0, x=0,
                                  title_text=""))
    return fig


def _taxa(df, col):
    t = df.groupby(col, observed=True)["Survived"].agg(taxa="mean", n="size").reset_index()
    return t


# =========================================================================== #
# INÍCIO
# =========================================================================== #
def fig_fluxo(df, c):
    """Categorias paralelas: o caminho de cada passageiro (classe -> sexo -> desfecho)."""
    fig = go.Figure(go.Parcats(
        dimensions=[
            dict(values=df["Classe"], label="Classe", categoryorder="array", categoryarray=ORDEM_CLASSE),
            dict(values=df["Sexo"], label="Sexo"),
            dict(values=df["Situação"], label="Desfecho", categoryorder="array",
                 categoryarray=["Sobreviveu", "Não sobreviveu"])],
        line=dict(color=df["Survived"], colorscale=[[0, c["nao"]], [1, c["sobreviveu"]]], shape="hspline"),
        hoveron="color", hoverinfo="count+probability", arrangement="freeform",
        labelfont=dict(size=14, family=FONTE), tickfont=dict(size=13, family=FONTE)))
    tabela = (df.groupby(["Classe", "Sexo", "Situação"]).size().rename("Passageiros").reset_index())
    fig = _layout(fig, 430, legenda=False)
    fig.update_layout(margin=dict(l=90, r=130, t=40, b=16))
    return fig, tabela


# =========================================================================== #
# TRATAMENTO
# =========================================================================== #
def fig_ausentes(bruto, c):
    """Percentual de valores problemáticos por coluna ANTES do tratamento (depois = 0)."""
    prob = pd.DataFrame({
        "Coluna": ["Cabin", "Age", "Fare (= 0)", "Embarked"],
        "Problemas": [bruto["Cabin"].isna().sum(), bruto["Age"].isna().sum(),
                      (bruto["Fare"] == 0).sum(), bruto["Embarked"].isna().sum()]})
    prob["%"] = prob["Problemas"] / len(bruto)
    prob["Tratamento"] = ["Indicador HasCabin + descarte", "Mediana por Título + Classe",
                          "Viram ausentes → mediana da classe", "Moda (S)"]
    prob["Depois"] = 0
    fig = go.Figure(go.Bar(
        x=prob["%"], y=prob["Coluna"], orientation="h", marker_color=c["sobreviveu"],
        text=[f"{n} ({p:.1%})" for n, p in zip(prob["Problemas"], prob["%"])], textposition="outside",
        customdata=prob["Tratamento"], hovertemplate="<b>%{y}</b><br>%{x:.1%} dos registros<br>"
                                                     "Tratamento: %{customdata}<extra></extra>"))
    fig.update_xaxes(tickformat=".0%", range=[0, 0.95], title="Registros com problema (antes)")
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, 300, legenda=False), prob


def fig_imputacao_idade(bruto, df, c):
    """Compara a imputação ingênua (mediana global) com a usada (mediana por Título + Classe)."""
    conhecida = bruto["Age"].dropna()
    ingenua = pd.Series([bruto["Age"].median()] * bruto["Age"].isna().sum())
    nossa = df.loc[df["AgeImputed"] == 1, "Age"]
    fig = make_subplots(1, 2, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=(f"Ingênua: todos recebem {bruto['Age'].median():.0f} anos",
                                        "Usada: mediana por Título + Classe"))
    bins = dict(start=0, end=80, size=4)
    for col, imput in [(1, ingenua), (2, nossa)]:
        fig.add_trace(go.Histogram(x=conhecida, xbins=bins, name="Idade conhecida", marker_color=c["neutro"],
                                   showlegend=col == 1, legendgroup="k"), 1, col)
        fig.add_trace(go.Histogram(x=imput, xbins=bins, name="Idade imputada (177)", marker_color=c["sobreviveu"],
                                   showlegend=col == 1, legendgroup="i"), 1, col)
    fig.update_layout(barmode="stack", bargap=0.08)
    fig.update_xaxes(title="Idade (anos)")
    fig.update_yaxes(title="Passageiros", col=1)
    tabela = (df[df["AgeImputed"] == 1].groupby(["Title", "Pclass"])["Age"]
              .agg(Idade_imputada="first", Quantidade="size").reset_index())
    return _layout(fig, 380, subplots=True), tabela


def fig_tarifa_log(df, c):
    """Assimetria da tarifa antes e depois da transformação log1p."""
    lim = df["Fare"].quantile(.75) + 1.5 * (df["Fare"].quantile(.75) - df["Fare"].quantile(.25))
    fig = make_subplots(1, 2, horizontal_spacing=0.08, subplot_titles=(
        f"Tarifa original — assimetria {df['Fare'].skew():.2f}",
        f"log(1 + tarifa) — assimetria {df['Fare_log'].skew():.2f}"))
    fig.add_trace(go.Histogram(x=df["Fare"], nbinsx=50, marker_color=c["sobreviveu"], name="Fare"), 1, 1)
    fig.add_trace(go.Histogram(x=df["Fare_log"], nbinsx=40, marker_color=c["sobreviveu"], name="Fare_log"), 1, 2)
    fig.add_vline(x=lim, line_color=c["nao"], line_width=2, row=1, col=1,
                  annotation_text=f"limite IQR £{lim:.0f}", annotation_position="top right")
    fig.update_layout(bargap=0.06)
    fig.update_xaxes(title="Tarifa (£)", col=1)
    fig.update_xaxes(title="log(1 + tarifa)", col=2)
    fig.update_yaxes(title="Passageiros", col=1)
    tabela = df["Fare"].describe().round(2).rename("Fare").to_frame().join(
        df["Fare_log"].describe().round(2).rename("Fare_log")).reset_index(names="Estatística")
    return _layout(fig, 360, legenda=False, subplots=True), tabela


# =========================================================================== #
# ANÁLISE EXPLORATÓRIA
# =========================================================================== #
def fig_alvo(df, c):
    """Barra segmentada 100%: proporção de cada classe da variável alvo."""
    t = df["Situação"].value_counts().reindex(["Sobreviveu", "Não sobreviveu"]).fillna(0)
    fig = go.Figure()
    for nome, cor in [("Sobreviveu", c["sobreviveu"]), ("Não sobreviveu", c["nao"])]:
        p = t[nome] / t.sum() if t.sum() else 0
        fig.add_trace(go.Bar(x=[p], y=[""], orientation="h", name=nome, marker_color=cor,
                             marker_line=dict(color=c["surface"], width=2),
                             text=f"<b>{nome}</b><br>{int(t[nome])} · {p:.1%}", textposition="inside",
                             insidetextanchor="middle", textfont=dict(color="#ffffff", size=15),
                             hovertemplate=f"{nome}: {int(t[nome])} passageiros ({p:.1%})<extra></extra>"))
    fig.update_layout(barmode="stack", bargap=0)
    fig.update_xaxes(visible=False, range=[0, 1])
    fig.update_yaxes(visible=False)
    tabela = t.rename("Passageiros").rename_axis("Situação").reset_index()
    tabela["%"] = (tabela["Passageiros"] / tabela["Passageiros"].sum()).round(4)
    return _layout(fig, 150, legenda=False), tabela


def fig_sexo_classe(df, c):
    """Pequenos múltiplos: taxa de sobrevivência por classe, um painel por sexo."""
    t = df.groupby(["Sexo", "Classe"])["Survived"].agg(taxa="mean", n="size").reset_index()
    sexos = [s for s in ["Feminino", "Masculino"] if s in t["Sexo"].values]
    fig = make_subplots(1, max(len(sexos), 1), shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=[{"Feminino": "Mulheres", "Masculino": "Homens"}[s] for s in sexos])
    for i, s in enumerate(sexos, 1):
        d = t[t["Sexo"] == s].set_index("Classe").reindex(ORDEM_CLASSE).dropna().reset_index()
        fig.add_trace(go.Bar(x=d["Classe"], y=d["taxa"], marker_color=c["sobreviveu"], customdata=d["n"],
                             text=[f"{v:.0%}" for v in d["taxa"]], textposition="outside",
                             hovertemplate="%{x}: %{y:.1%} sobreviveram<br>n = %{customdata}<extra></extra>"), 1, i)
    media = df["Survived"].mean()
    fig.add_hline(y=media, line_color=c["muted"], line_width=1.5,
                  annotation_text=f"média geral {media:.0%}", annotation_position="top left")
    fig.update_yaxes(tickformat=".0%", range=[0, 1.1], title="Taxa de sobrevivência", col=1)
    t["taxa"] = t["taxa"].round(4)
    return _layout(fig, 390, legenda=False, subplots=True), t


def fig_idade(df, c):
    """Histograma empilhado da idade por desfecho (faixas de 5 anos)."""
    fig = go.Figure()
    for nome, cor in [("Sobreviveu", c["sobreviveu"]), ("Não sobreviveu", c["nao"])]:
        fig.add_trace(go.Histogram(x=df.loc[df["Situação"] == nome, "Age"], name=nome, marker_color=cor,
                                   xbins=dict(start=0, end=80, size=5),
                                   hovertemplate="%{x} anos: %{y} passageiros<extra>" + nome + "</extra>"))
    fig.update_layout(barmode="stack", bargap=0.08)
    fig.update_xaxes(title="Idade (anos)")
    fig.update_yaxes(title="Passageiros")
    tabela = (df.assign(Faixa=pd.cut(df["Age"], range(0, 85, 5), right=False).astype(str))
              .groupby("Faixa", observed=True)["Survived"].agg(Passageiros="size", Sobreviventes="sum").reset_index())
    return _layout(fig), tabela


def fig_mapa_sexo_idade(df, c):
    """Mapa de calor: taxa de sobrevivência por sexo x faixa etária ("mulheres e crianças primeiro")."""
    t = df.groupby(["Sexo", "AgeGroup"])["Survived"].agg(taxa="mean", n="size").reset_index()
    z = t.pivot(index="Sexo", columns="AgeGroup", values="taxa").reindex(columns=AGE_LABELS)
    n = t.pivot(index="Sexo", columns="AgeGroup", values="n").reindex(columns=AGE_LABELS)
    texto = [[("" if pd.isna(v) else f"<b>{v:.0%}</b><br>n={int(k)}")
              for v, k in zip(zr, nr)] for zr, nr in zip(z.values, n.values)]
    fig = go.Figure(go.Heatmap(z=z.values, x=[a.split(" (")[0] for a in z.columns], y=z.index,
                               text=texto, texttemplate="%{text}", zmin=0, zmax=1, xgap=3, ygap=3,
                               colorscale=list(zip(np.linspace(0, 1, len(c["seq"])), c["seq"])),
                               colorbar=dict(tickformat=".0%", title="Taxa", thickness=12),
                               hovertemplate="%{y}, %{x}: %{z:.1%} sobreviveram<extra></extra>"))
    t["taxa"] = t["taxa"].round(4)
    return _layout(fig, 360, legenda=False), t


def fig_tarifa(df, c):
    """Boxplot da tarifa (escala log) por classe e desfecho."""
    fig = go.Figure()
    for nome, cor in [("Sobreviveu", c["sobreviveu"]), ("Não sobreviveu", c["nao"])]:
        d = df[df["Situação"] == nome]
        fig.add_trace(go.Box(x=d["Classe"], y=d["Fare"], name=nome, marker_color=cor, line_width=1.5,
                             boxpoints="outliers", marker_size=5))
    fig.update_layout(boxmode="group")
    fig.update_xaxes(categoryorder="array", categoryarray=ORDEM_CLASSE)
    fig.update_yaxes(type="log", title="Tarifa (£, escala log)", tickvals=[5, 10, 20, 50, 100, 200, 500])
    tabela = df.groupby(["Classe", "Situação"])["Fare"].median().round(2).rename("Tarifa mediana").reset_index()
    return _layout(fig), tabela


def fig_familia(df, c):
    """Taxa de sobrevivência por tamanho da família; destaque para famílias de 2 a 4 pessoas."""
    t = _taxa(df, "FamilySize")
    cores = [c["sobreviveu"] if 2 <= f <= 4 else c["neutro"] for f in t["FamilySize"]]
    fig = go.Figure(go.Bar(x=t["FamilySize"], y=t["taxa"], marker_color=cores, customdata=t["n"],
                           text=[f"n={n}" for n in t["n"]], textposition="outside",
                           hovertemplate="Família de %{x}: %{y:.1%} sobreviveram<br>n = %{customdata}<extra></extra>"))
    media = df["Survived"].mean()
    fig.add_hline(y=media, line_color=c["muted"], line_width=1.5,
                  annotation_text=f"média geral {media:.0%}", annotation_position="top right")
    fig.update_xaxes(title="Tamanho da família (SibSp + Parch + 1)", dtick=1)
    fig.update_yaxes(tickformat=".0%", range=[0, 1.05], title="Taxa de sobrevivência")
    t["taxa"] = t["taxa"].round(4)
    return _layout(fig, legenda=False), t


def fig_correlacao(df, c):
    """Matriz de correlação de Pearson entre variáveis numéricas e o alvo."""
    cols = {"Survived": "Sobreviveu", "Sex_bin": "Sexo fem.", "Pclass": "Classe", "Age": "Idade",
            "Fare": "Tarifa", "FamilySize": "Família"}
    corr = df[list(cols)].rename(columns=cols).corr().round(2)
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1, xgap=2, ygap=2,
                               text=corr.values, texttemplate="%{text:.2f}",
                               colorscale=[[0, c["div"][2]], [0.5, c["div"][1]], [1, c["div"][0]]],
                               colorbar=dict(thickness=12, title="r"),
                               hovertemplate="%{y} × %{x}: r = %{z:.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, 440, legenda=False), corr.reset_index(names="Variável")


def fig_porto(df, c):
    """Composição de classes por porto (esq.) e taxa de sobrevivência por porto (dir.)."""
    comp = pd.crosstab(df["Porto"], df["Classe"], normalize="index").reindex(columns=ORDEM_CLASSE).fillna(0)
    taxa = _taxa(df, "Porto").set_index("Porto").reindex(comp.index)
    fig = make_subplots(1, 2, shared_yaxes=True, horizontal_spacing=0.04, column_widths=[0.6, 0.4],
                        subplot_titles=("Composição das classes", "Taxa de sobrevivência"))
    tons = [c["seq"][5], c["seq"][3], c["seq"][2]]
    for cls, cor in zip(ORDEM_CLASSE, tons):
        fig.add_trace(go.Bar(y=comp.index, x=comp[cls], orientation="h", name=cls, marker_color=cor,
                             marker_line=dict(color=c["surface"], width=2),
                             text=[f"{v:.0%}" if v >= .07 else "" for v in comp[cls]], textposition="inside",
                             hovertemplate="%{y}: %{x:.0%} na " + cls + "<extra></extra>"), 1, 1)
    fig.add_trace(go.Bar(y=taxa.index, x=taxa["taxa"], orientation="h", marker_color=c["sobreviveu"],
                         text=[f"{v:.0%}" for v in taxa["taxa"]], textposition="outside", showlegend=False,
                         hovertemplate="%{y}: %{x:.1%} sobreviveram<extra></extra>"), 1, 2)
    fig.update_layout(barmode="stack")
    fig.update_xaxes(tickformat=".0%", range=[0, 1], col=1)
    fig.update_xaxes(tickformat=".0%", range=[0, 0.8], col=2)
    tabela = comp.round(3).join(taxa["taxa"].round(3).rename("Taxa de sobrevivência")).reset_index()
    return _layout(fig, 360, subplots=True), tabela


def fig_dispersao(df, c):
    """Dispersão idade x tarifa (log), colorida pelo desfecho."""
    fig = go.Figure()
    for nome, cor in [("Não sobreviveu", c["nao"]), ("Sobreviveu", c["sobreviveu"])]:
        d = df[df["Situação"] == nome]
        fig.add_trace(go.Scatter(x=d["Age"], y=d["Fare"], mode="markers", name=nome, customdata=d[["Name", "Classe"]],
                                 marker=dict(color=cor, size=8, opacity=.8, line=dict(color=c["surface"], width=1.5)),
                                 hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} · %{x:.0f} anos · "
                                               "£%{y:.2f}<extra>" + nome + "</extra>"))
    fig.update_xaxes(title="Idade (anos)")
    fig.update_yaxes(type="log", title="Tarifa (£, escala log)", tickvals=[5, 10, 20, 50, 100, 200, 500])
    tabela = df[["Name", "Age", "Fare", "Classe", "Situação"]].rename(columns={"Name": "Nome"})
    return _layout(fig, 420), tabela


# =========================================================================== #
# CLASSIFICAÇÃO
# =========================================================================== #
def fig_comparacao(probs, c):
    """P(sobreviver) estimada por cada método, com a linha de decisão em 50%."""
    nomes = list(probs)
    curto = {"Naive Bayes (manual)": "Teorema de Bayes", "Árvore de Decisão": "Árvore de Decisão",
             "Regressão Logística": "Regressão Logística"}
    fig = go.Figure(go.Bar(y=[curto[n] for n in nomes], x=[probs[n] for n in nomes], orientation="h",
                           marker_color=[c[n] for n in nomes], text=[f"{probs[n]:.1%}" for n in nomes],
                           textposition="outside", hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    fig.add_vline(x=0.5, line_color=c["muted"], line_width=2, annotation_text="limiar de decisão (50%)",
                  annotation_position="top")
    fig.update_xaxes(tickformat=".0%", range=[0, 1.12], title="Probabilidade de sobreviver")
    fig.update_yaxes(autorange="reversed")
    tabela = pd.DataFrame({"Método": nomes, "P(sobreviver)": [round(probs[n], 4) for n in nomes],
                           "Predição": ["Sobrevive" if probs[n] >= .5 else "Não sobrevive" for n in nomes]})
    return _layout(fig, 250, legenda=False), tabela


def fig_evolucao(passos, c):
    """Atualização bayesiana: P(sobreviver) após acrescentar cada evidência."""
    x = [p[0] for p in passos]
    y = [p[1] for p in passos]
    razao = ["—"] + [f"×{p[2]:.2f}" for p in passos[1:]]
    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines+markers+text", line=dict(color=c["Naive Bayes (manual)"], width=2.5),
                               marker=dict(size=12, color=c["Naive Bayes (manual)"], line=dict(color=c["surface"], width=2)),
                               text=[f"{v:.0%}" for v in y], textposition="top center", customdata=razao,
                               hovertemplate="<b>%{x}</b><br>P(sobreviver) = %{y:.1%}<br>"
                                             "razão de verossimilhança: %{customdata}<extra></extra>"))
    fig.add_hline(y=0.5, line_color=c["muted"], line_width=1.5, annotation_text="50%",
                  annotation_position="bottom right")
    fig.update_yaxes(tickformat=".0%", range=[-0.05, 1.12], title="P(sobreviver | evidências até aqui)")
    tabela = pd.DataFrame({"Etapa": x, "P(sobreviver)": np.round(y, 4), "Razão P(x|S)/P(x|N)": razao})
    return _layout(fig, 360, legenda=False), tabela


def fig_metricas(res, c):
    """Barras agrupadas: métricas de teste dos três modelos."""
    nomes_m = {"acuracia": "Acurácia", "precisao": "Precisão", "recall": "Recall", "f1": "F1-score", "auc": "AUC"}
    nomes_m = {k: v for k, v in nomes_m.items() if k in next(iter(res.values()))}
    fig = go.Figure()
    for modelo, r in res.items():
        fig.add_trace(go.Bar(x=list(nomes_m.values()), y=[r[k] for k in nomes_m], name=modelo,
                             marker_color=c[modelo], text=[f"{r[k]:.2f}" for k in nomes_m],
                             textposition="outside", textfont_size=11,
                             hovertemplate="%{x}: %{y:.3f}<extra>" + modelo + "</extra>"))
    fig.update_layout(barmode="group", bargap=0.22, bargroupgap=0.06)
    fig.update_yaxes(range=[0, 1.05], title="Valor (0 a 1)")
    tabela = pd.DataFrame({m: {nomes_m[k]: round(r[k], 3) for k in nomes_m} for m, r in res.items()}).T
    return _layout(fig, 380), tabela.reset_index(names="Modelo")


def fig_roc(roc, res, c):
    """Curvas ROC no conjunto de teste (quanto mais perto do canto superior esquerdo, melhor)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=c["muted"], width=1.5),
                             name="Aleatório (AUC 0,50)", hoverinfo="skip"))
    for modelo, r in roc.items():
        fig.add_trace(go.Scatter(x=r["fpr"], y=r["tpr"], mode="lines", line=dict(color=c[modelo], width=2.5),
                                 name=f"{modelo} (AUC {res[modelo]['auc']:.3f})",
                                 hovertemplate="FPR %{x:.2f} · TPR %{y:.2f}<extra>" + modelo + "</extra>"))
    fig.update_xaxes(title="Taxa de falsos positivos", range=[0, 1])
    fig.update_yaxes(title="Taxa de verdadeiros positivos (recall)", range=[0, 1.02])
    tabela = pd.DataFrame({"Modelo": list(res), "AUC": [round(res[m]["auc"], 4) for m in res]})
    return _layout(fig, 420), tabela


def fig_confusao(res, c):
    """Matrizes de confusão dos três modelos lado a lado."""
    fig = make_subplots(1, 3, horizontal_spacing=0.06, subplot_titles=list(res))
    rot = [["VN", "FP"], ["FN", "VP"]]
    linhas = []
    for i, (modelo, r) in enumerate(res.items(), 1):
        cm = np.array(r["matriz_confusao"])
        txt = [[f"<b>{rot[a][b]}</b><br>{cm[a, b]}<br>{cm[a, b] / cm.sum():.0%}" for b in range(2)] for a in range(2)]
        fig.add_trace(go.Heatmap(z=cm, x=["Prev.: não", "Prev.: sim"], y=["Real: não", "Real: sim"], text=txt,
                                 texttemplate="%{text}", showscale=False, xgap=3, ygap=3, zmin=0, zmax=cm.max(),
                                 colorscale=list(zip(np.linspace(0, 1, len(c["seq"])), c["seq"])),
                                 hovertemplate="%{y} / %{x}: %{z}<extra>" + modelo + "</extra>"), 1, i)
        linhas.append({"Modelo": modelo, "VN": cm[0, 0], "FP": cm[0, 1], "FN": cm[1, 0], "VP": cm[1, 1]})
    fig.update_yaxes(autorange="reversed")
    fig.update_yaxes(showticklabels=False, col=2)
    fig.update_yaxes(showticklabels=False, col=3)
    return _layout(fig, 340, legenda=False, subplots=True), pd.DataFrame(linhas)


def fig_cv(cv, c):
    """Validação cruzada (5 dobras): distribuição da acurácia de cada modelo."""
    fig = go.Figure()
    for modelo in cv["Modelo"].unique():
        d = cv[cv["Modelo"] == modelo]
        fig.add_trace(go.Box(y=d["Acurácia"], name=modelo, marker_color=c[modelo], boxpoints="all",
                             jitter=0.3, pointpos=0, line_width=1.5, marker_size=8, boxmean=True))
    fig.update_yaxes(tickformat=".0%", title="Acurácia por dobra")
    tabela = cv.groupby("Modelo")[["Acurácia", "F1", "AUC"]].agg(["mean", "std"]).round(3)
    tabela.columns = [f"{a} ({'média' if b == 'mean' else 'desvio'})" for a, b in tabela.columns]
    return _layout(fig, 360, legenda=False), tabela.reset_index()


def fig_coeficientes(extras, c):
    """Coeficientes da Regressão Logística (variáveis padronizadas): sinal = direção do efeito."""
    s = pd.Series(extras["coef_logreg"]).rename(FEAT_PT).sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h",
                           marker_color=[c["sobreviveu"] if v > 0 else c["nao"] for v in s.values],
                           text=[f"{v:+.2f}" for v in s.values], textposition="outside",
                           hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
    fig.add_vline(x=0, line_color=c["muted"], line_width=1)
    fig.update_xaxes(title="Coeficiente (+ aumenta a chance de sobreviver)", range=[s.min() - .4, s.max() + .4])
    return _layout(fig, 380, legenda=False), s.round(4).rename("Coeficiente").rename_axis("Atributo").reset_index()


def fig_importancia(extras, c):
    """Importância dos atributos na Árvore de Decisão (redução de impureza Gini)."""
    s = pd.Series(extras["importancia_arvore"]).rename(FEAT_PT).sort_values()
    s = s[s > 0]
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=c["Árvore de Decisão"],
                           text=[f"{v:.0%}" for v in s.values], textposition="outside",
                           hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    fig.update_xaxes(tickformat=".0%", range=[0, s.max() * 1.2], title="Importância")
    return _layout(fig, 380, legenda=False), s.round(4).rename("Importância").rename_axis("Atributo").reset_index()


def dot_arvore(arvore):
    """Exporta a árvore em DOT (Graphviz), com fundo transparente para os dois temas."""
    from sklearn.tree import export_graphviz
    dot = export_graphviz(arvore, out_file=None, feature_names=[FEAT_PT[f] for f in ML_FEATURES],
                          class_names=["Não sobreviveu", "Sobreviveu"], filled=True, rounded=True,
                          impurity=False, proportion=True, precision=2, fontname="Segoe UI")
    return dot.replace("digraph Tree {", 'digraph Tree {\nbgcolor="transparent";\n'
                       'edge [color="#898781", fontcolor="#898781", fontname="Segoe UI"];', 1)
