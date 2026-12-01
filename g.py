"""
graficos.py — Visualizações dos métodos da Avaliação 02.

Sistemas lineares (Gauss, LU, Gauss-Jacobi, Gauss-Seidel):
    plotar_esparsidade          mapa dos elementos não nulos de A
    plotar_fatoracao_lu         A, L e U lado a lado (mostra o preenchimento da LU)
    plotar_convergencia         resíduo x iteração (Jacobi e Seidel)
    plotar_comparacao_metodos   tempo, resíduo e diferença para o Gauss, dos 4 métodos
    plotar_trajetorias_2x2      caminho das iterações de Jacobi e Seidel em um sistema 2x2

Interpolação (sistema linear, Lagrange, diferenças divididas):
    plotar_interpolacao_exp     f(x) = e^x e os polinômios dos três métodos
    plotar_erro_exp             erro |f - P| dos três métodos
    plotar_25                   f(x) = 1/(1+25x²) e os polinômios (sistema linear)
    plotar_erro_25              erro |f - P| dos três métodos
    plotar_co2                  itens (b) e (c) do problema do CO2

gerar_todos() salva todas as figuras em uma pasta, para usar na apresentação.

Observação: nenhum método é reimplementado aqui. As iterações de Jacobi e Seidel
não guardam histórico, então a curva de convergência chama o método real com
itmax = k para vários valores de k. O ponto inicial é sempre o mesmo, então o
resultado com itmax = k é exatamente a iteração k.
"""

import contextlib
import io
import random
import time
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from funcoes import f_25, f_exp
from leitor import ler_arquivo
from metodos import (
    fatoracao_lu,
    gauss,
    gauss_jacobi,
    gauss_seidel,
    gerarb,
    interpolacao_diferencas_divididas,
    interpolacao_lagrange,
    interpolacao_sistema_linear,
    lu,
    residuo,
)

# Os três métodos de interpolação, para percorrer todos num laço só.
METODOS_INTERPOLACAO = {
    "Sistema linear": interpolacao_sistema_linear,
    "Lagrange": interpolacao_lagrange,
    "Dif. divididas": interpolacao_diferencas_divididas,
}
# Cor, tipo de linha e marcador de cada um. O tipo de linha diferencia os métodos
# mesmo em impressão preto e branco.
ESTILO_INTERPOLACAO = {
    "Sistema linear": ("tab:blue", "-", "o"),
    "Lagrange": ("tab:orange", "--", "s"),
    "Dif. divididas": ("tab:green", ":", "^"),
}


# ---------------------------------------------------------------------------
# Funções auxiliares
# ---------------------------------------------------------------------------


def _finalizar(fig, salvar: str | None, mostrar: bool) -> None:
    """
    Ajusta o layout, salva (se pedido), mostra (se pedido) e fecha a figura.
    Entrada: figura, caminho do PNG (ou None para não salvar) e se deve abrir a janela.
    Saída: nenhuma.
    """
    # Com título geral (suptitle), reserva espaço no topo para não sobrepor os painéis.
    topo = 0.95 if getattr(fig, "_suptitle", None) is not None else 1.0
    fig.tight_layout(rect=(0, 0, 1, topo))
    if salvar:
        caminho = Path(salvar)
        caminho.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(caminho, dpi=150)
    if mostrar:
        plt.show()
    plt.close(fig)


def _silencioso(func: Callable, *args, **kwargs):
    """
    Executa func sem deixar os print() dela (os avisos de "não convergiu") irem para o terminal.
    Entrada: a função e os argumentos dela. Saída: o que a função devolve.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args, **kwargs)


def _norma_inf(v: list[float]) -> float:
    """Norma do máximo: maior valor absoluto das componentes de v."""
    return max(abs(x) for x in v)


def _amostras(itmax: int, n: int) -> list[int]:
    """
    Escolhe em quais iterações medir o resíduo: 0 e n valores espaçados em
    escala logarítmica entre 1 e itmax (escala log mostra bem o começo e o fim).
    Saída: lista ordenada de inteiros, sem repetição.
    """
    ks = {0} | {int(round(v)) for v in np.geomspace(1, itmax, n)}
    return sorted(ks)


def _curva_residuo(
    metodo: Callable,
    a: list[list[float]],
    b: list[float],
    itmax: int,
    eps: float,
    n: int,
) -> tuple[list[int], list[float], bool]:
    """
    Mede ||b - A x||inf nas iterações amostradas de um método iterativo.
    Entrada: método (gauss_jacobi ou gauss_seidel), A, b, itmax, tolerância e
             quantidade de pontos.
    Saída: (iterações, resíduos, convergiu). Para quando o método converge ou o
           resíduo estoura (divergência), para o gráfico não ficar ilegível.
    """
    ks, rs, convergiu = [], [], False
    for k in _amostras(itmax, n):
        x, it, convergiu = _silencioso(metodo, a, b, eps, k)
        r = _norma_inf(residuo(a, x, b))
        if not np.isfinite(r) or r > 1e200:
            break
        ks.append(it)
        rs.append(r)
        if convergiu:
            break
    return ks, rs, convergiu


def _executar(nome: str, func: Callable, a, b) -> dict:
    """
    Roda um método medindo tempo e resíduo.
    Entrada: nome, função (a, b) -> x ou (x, iterações, convergiu), A e b.
    Saída: dicionário com tempo, residuo, it, ok e x; ou {'falhou': mensagem}
           se o método levantar erro (pivô nulo, diagonal nula).
    """
    inicio = time.perf_counter()
    try:
        saida = _silencioso(func, a, b)
    except (ValueError, ZeroDivisionError) as erro:
        return {"nome": nome, "falhou": str(erro)}
    tempo = time.perf_counter() - inicio

    x, it, ok = saida if isinstance(saida, tuple) else (saida, None, True)
    return {
        "nome": nome,
        "x": x,
        "tempo": tempo,
        "residuo": _norma_inf(residuo(a, x, b)),
        "it": it,
        "ok": ok,
    }


# ---------------------------------------------------------------------------
# Sistemas lineares
# ---------------------------------------------------------------------------


def plotar_esparsidade(
    a: list[list[float]],
    titulo: str = "",
    salvar: str | None = None,
    mostrar: bool = True,
) -> None:
    """
    Desenha um ponto em cada posição não nula de A.
    Entrada: matriz A, título e opções de salvar/mostrar.
    Saída: nenhuma (gera a figura).
    """
    n = len(a)
    matriz = np.array(a)
    nnz = np.count_nonzero(matriz)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.spy(matriz, markersize=max(0.4, 300 / n), color="tab:blue")
    ax.set_title(f"{titulo}\n{n}×{n}, {nnz} não nulos ({100 * nnz / n**2:.1f}%)")
    _finalizar(fig, salvar, mostrar)


def plotar_fatoracao_lu(
    a: list[list[float]],
    titulo: str = "",
    limite: int = 400,
    salvar: str | None = None,
    mostrar: bool = True,
) -> None:
    """
    Mostra A, L e U lado a lado. A fatoração enche posições que eram zero em A
    (preenchimento), então L e U têm mais não nulos que A.
    Entrada: matriz A, título, tamanho máximo aceito e opções de salvar/mostrar.
    Saída: nenhuma. Levanta ValueError se n > limite (a LU em Python puro custa n³).
    """
    n = len(a)
    if n > limite:
        raise ValueError(
            f"n = {n} > {limite}: a fatoração seria lenta demais para um gráfico."
        )

    l, u = fatoracao_lu(a)
    fig, eixos = plt.subplots(1, 3, figsize=(15, 5.5))
    for ax, m, nome in zip(eixos, (a, l, u), ("A", "L", "U")):
        matriz = np.array(m)
        nnz = np.count_nonzero(matriz)
        ax.spy(matriz, markersize=max(0.4, 300 / n), color="tab:blue")
        ax.set_title(f"{nome}: {nnz} não nulos ({100 * nnz / n**2:.1f}%)")
    fig.suptitle(f"Fatoração LU — {titulo}")
    _finalizar(fig, salvar, mostrar)


def plotar_convergencia(
    a: list[list[float]],
    b: list[float],
    itmax: int = 6000,
    eps: float = 1e-6,
    n_amostras: int = 40,
    titulo: str = "",
    salvar: str | None = None,
    mostrar: bool = True,
) -> None:
    """
    Resíduo ||b - A x||inf em função da iteração, para Gauss-Jacobi e Gauss-Seidel.
    Escala logarítmica no resíduo: reta subindo = divergência; reta descendo = convergência.
    Entrada: A, b, itmax, tolerância, quantos pontos medir, título e opções.
    Saída: nenhuma.
    Custo: cerca de 2,5 x itmax iterações por método. Para matrizes grandes, use
    itmax pequeno (ex.: 30) e n_amostras pequeno (ex.: 10).
    """
    metodos = {
        "Gauss-Jacobi": (gauss_jacobi, "o-", "tab:red"),
        "Gauss-Seidel": (gauss_seidel, "s--", "tab:blue"),
    }
    curvas = {
        nome: _curva_residuo(metodo, a, b, itmax, eps, n_amostras)
        for nome, (metodo, _, _) in metodos.items()
    }

    # Um painel por método: se o Jacobi diverge até 1e180, ele esmagaria o Seidel
    # numa linha no pé do gráfico. Cada painel tem a sua escala vertical.
    fig, eixos = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, (nome, (_, estilo, cor)) in zip(eixos, metodos.items()):
        ks, rs, convergiu = curvas[nome]
        ax.plot(ks, rs, estilo, color=cor, markersize=4)
        if convergiu:
            ax.plot(ks[-1], rs[-1], "*", color=cor, markersize=16)
        situacao = f"convergiu em k = {ks[-1]}" if convergiu else "não convergiu"
        ax.axhline(
            _norma_inf(b),
            color="gray",
            linestyle=":",
            label=r"$\|b\|_\infty$ (resíduo de $x = 0$)",
        )
        ax.set_yscale("log")
        if itmax > 100:
            ax.set_xscale(
                "symlog", linthresh=1
            )  # linear até 1, log depois: cabe o k = 0
        ax.set_xlim(left=0, right=max(ks[-1], 1) * 1.5)
        ax.set_xlabel("iteração k")
        ax.set_ylabel(r"$\|b - Ax^{(k)}\|_\infty$")
        ax.set_title(f"{nome}: {situacao}")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()

    if all(convergiu for _, _, convergiu in curvas.values()):
        # Os dois convergem: mesma escala vertical nos dois painéis, para comparar a velocidade.
        valores = [r for _, rs, _ in curvas.values() for r in rs]
        for ax in eixos:
            ax.set_ylim(min(valores) / 3, max(valores) * 3)

    fig.suptitle(f"Convergência — {titulo}")
    _finalizar(fig, salvar, mostrar)


def plotar_comparacao_metodos(
    a: list[list[float]],
    b: list[float],
    eps: float = 1e-6,
    itmax: int = 6000,
    diretos: bool = True,
    titulo: str = "",
    salvar: str | None = None,
    mostrar: bool = True,
) -> None:
    """
    Compara Gauss, LU, Jacobi e Seidel no mesmo sistema, em três painéis:
    tempo, resíduo e diferença relativa para a solução do Gauss.
    Barras hachuradas = o método não convergiu; "falhou" = levantou erro (pivô nulo).
    Entrada: A, b, tolerância, itmax dos iterativos, se roda os diretos, título e opções.
    Saída: nenhuma.
    Para matrizes grandes use diretos=False (o Gauss em Python puro leva minutos).
    """
    candidatos = []
    if diretos:
        candidatos += [
            ("Gauss", lambda a, b: gauss(a, b)),
            ("LU", lambda a, b: lu(a, b)),
        ]
    candidatos += [
        ("Jacobi", lambda a, b: gauss_jacobi(a, b, eps, itmax)),
        ("Seidel", lambda a, b: gauss_seidel(a, b, eps, itmax)),
    ]
    resultados = [_executar(nome, func, a, b) for nome, func in candidatos]

    # Referência para a diferença de soluções: o Gauss, se rodou e não falhou.
    ref = next((r["x"] for r in resultados if r["nome"] == "Gauss" and "x" in r), None)

    fig, eixos = plt.subplots(1, 3, figsize=(16, 5))
    paineis = [
        ("Tempo (s)", lambda r: r["tempo"]),
        (r"Resíduo $\|b - Ax\|_\infty$", lambda r: r["residuo"]),
        (
            "Diferença relativa para o Gauss",
            lambda r: max(
                _norma_inf([p - q for p, q in zip(r["x"], ref)]) / _norma_inf(ref),
                1e-17,
            ),
        ),
    ]
    for ax, (rotulo, valor) in zip(eixos, paineis):
        for i, r in enumerate(resultados):
            if "falhou" in r:
                ax.text(
                    i,
                    0.5,
                    "falhou",
                    ha="center",
                    rotation=90,
                    transform=ax.get_xaxis_transform(),
                )
                continue
            if rotulo.startswith("Diferença") and (ref is None or r["nome"] == "Gauss"):
                if r["nome"] == "Gauss":
                    ax.text(
                        i,
                        0.5,
                        "referência",
                        ha="center",
                        rotation=90,
                        transform=ax.get_xaxis_transform(),
                    )
                continue
            v = valor(r)
            if not np.isfinite(v):
                ax.text(
                    i,
                    0.5,
                    "diverge\n(overflow)",
                    ha="center",
                    transform=ax.get_xaxis_transform(),
                )
                continue
            sem_convergir = r["it"] is not None and not r["ok"]
            ax.bar(
                i,
                v,
                color="tab:red" if sem_convergir else "tab:blue",
                hatch="//" if sem_convergir else None,
                edgecolor="black",
            )
            if r["it"] is not None:
                legenda = f"k={r['it']}" if r["ok"] else f"{r['it']} it.\nnão conv."
                ax.annotate(legenda, (i, v), ha="center", va="bottom", fontsize=8)
        ax.set_yscale("log")
        ax.set_xticks(range(len(resultados)))
        ax.set_xticklabels([r["nome"] for r in resultados])
        ax.set_xlim(
            -0.6, len(resultados) - 0.4
        )  # fixo: um método sem barra continua ocupando seu lugar
        ax.set_title(rotulo)
        ax.grid(True, axis="y", which="both", alpha=0.3)
        ax.set_ylim(top=ax.get_ylim()[1] * 5)  # folga para as legendas das barras

    fig.suptitle(f"Comparação dos métodos — {titulo}")
    _finalizar(fig, salvar, mostrar)


def plotar_trajetorias_2x2(
    n_iter: int = 8,
    n_iter_div: int = 2,
    salvar: str | None = None,
    mostrar: bool = True,
) -> None:
    """
    Mostra, em um sistema 2x2, o caminho que Jacobi e Seidel fazem até a solução.
    Cada equação é uma reta no plano; a solução é o cruzamento das duas.
    Painel esquerdo: diagonal dominante (converge). Painel direito: as MESMAS
    equações com a ordem trocada (não é dominante e diverge).
    Entrada: iterações a desenhar em cada painel e opções de salvar/mostrar.
    Saída: nenhuma.
    """
    casos = [
        (
            "Converge: diagonal dominante",
            [[4.0, -1.0], [-2.0, 5.0]],
            [3.0, 8.0],
            n_iter,
        ),
        (
            "Diverge: mesmas equações, ordem trocada",
            [[-2.0, 5.0], [4.0, -1.0]],
            [8.0, 3.0],
            n_iter_div,
        ),
    ]
    metodos = {
        "Jacobi": (gauss_jacobi, "o-", "tab:red"),
        "Seidel": (gauss_seidel, "s--", "tab:blue"),
    }
    solucao = np.linalg.solve(
        np.array(casos[0][1]), np.array(casos[0][2])
    )  # só para marcar o alvo

    fig, eixos = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, (titulo, a, b, k_max) in zip(eixos, casos):
        caminhos = {}
        for nome, (metodo, estilo, cor) in metodos.items():
            # eps = 0 nunca é atingido, então o método roda exatamente k iterações.
            pontos = np.array(
                [_silencioso(metodo, a, b, 0.0, k)[0] for k in range(k_max + 1)]
            )
            caminhos[nome] = pontos
            ax.plot(
                pontos[:, 0], pontos[:, 1], estilo, color=cor, markersize=5, label=nome
            )
            ax.annotate(
                "x⁽⁰⁾", pontos[0], textcoords="offset points", xytext=(6, 6), color=cor
            )

        todos = np.vstack(list(caminhos.values()) + [solucao])
        centro = (todos.min(axis=0) + todos.max(axis=0)) / 2
        meia = (todos.max(axis=0) - todos.min(axis=0)).max() / 2 * 1.3
        xs = np.linspace(centro[0] - meia, centro[0] + meia, 100)
        for i, (linha, cor) in enumerate(zip(a, ("gray", "black"))):
            ax.plot(
                xs,
                (b[i] - linha[0] * xs) / linha[1],
                color=cor,
                linewidth=1,
                linestyle="-" if i == 0 else "-.",
                label=f"equação {i + 1}",
            )
        ax.plot(
            *solucao,
            "*",
            color="gold",
            markeredgecolor="black",
            markersize=18,
            label="solução",
        )
        ax.set_xlim(centro[0] - meia, centro[0] + meia)
        ax.set_ylim(centro[1] - meia, centro[1] + meia)
        ax.set_title(titulo)
        ax.set_xlabel("x₁")
        ax.set_ylabel("x₂")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    _finalizar(fig, salvar, mostrar)


# ---------------------------------------------------------------------------
# Interpolação
# ---------------------------------------------------------------------------


def _avaliar(metodo: Callable, x_pontos, y_pontos, xs) -> np.ndarray:
    """
    Avalia o polinômio interpolador num conjunto de pontos.
    Entrada: método de interpolação, nós, valores nos nós e pontos onde avaliar.
    Saída: array com P(xs).
    """
    return [float(metodo(x_pontos, y_pontos, xi)) for xi in xs]


def _grade_interpolacao(
    f: Callable, a: float, b: float, graus: tuple[int, ...], por_grau: Callable
):
    """
    Monta, para cada grau n, os n+1 nós igualmente espaçados em [a, b] e entrega
    (n, nós, valores nos nós) para a função por_grau desenhar.
    """
    for n in graus:
        x_pontos = np.linspace(a, b, n + 1)
        y_pontos = [f(xi) for xi in x_pontos]
        por_grau(n, x_pontos, y_pontos)


def plotar_interpolacao_exp(
    graus: tuple[int, ...] = (3, 4, 5, 10),
    salvar: str | None = None,
    mostrar: bool = True,
) -> None:
    """
    f(x) = e^x em [1, 3] e os polinômios dos três métodos, um painel por grau.
    As três curvas coincidem: o polinômio interpolador é único, e os métodos
    só diferem por arredondamento.
    Entrada: graus a desenhar e opções de salvar/mostrar. Saída: nenhuma.
    """
    xs = np.linspace(1, 3, 200)
    fig, eixos = plt.subplots(2, 2, figsize=(12, 8))
    eixos = eixos.ravel()
    indice = iter(range(len(eixos)))

    def desenhar(n, x_pontos, y_pontos):
        ax = eixos[next(indice)]
        ax.plot(
            xs, [f_exp(x) for x in xs], color="black", linewidth=2.5, label=r"$e^x$"
        )
        for nome, metodo in METODOS_INTERPOLACAO.items():
            cor, linha, _ = ESTILO_INTERPOLACAO[nome]
            ax.plot(
                xs,
                _avaliar(metodo, x_pontos, y_pontos, xs),
                color=cor,
                linestyle=linha,
                linewidth=1.8,
                label=nome,
            )
        ax.plot(x_pontos, y_pontos, "ko", markersize=5, label="nós")
        ax.set_title(f"Grau {n} ({n + 1} pontos)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    _grade_interpolacao(f_exp, 1, 3, graus, desenhar)
    fig.suptitle("Interpolação de f(x) = eˣ em [1, 3]: três métodos, o mesmo polinômio")
    _finalizar(fig, salvar, mostrar)


def _plotar_erro(
    f: Callable,
    a: float,
    b: float,
    graus: tuple[int, ...],
    titulo: str,
    salvar: str | None,
    mostrar: bool,
) -> None:
    """
    Desenha |f(x) - P(x)| (escala log) dos três métodos, um painel por grau.
    Nos nós o erro é 0 e não existe em escala log, então é limitado a 1e-17 (piso).
    """
    xs = np.linspace(a, b, 10000)
    fig, eixos = plt.subplots(
        1, len(graus), figsize=(5.2 * len(graus), 5), squeeze=False
    )
    eixos = eixos[0]
    indice = iter(range(len(eixos)))

    def desenhar(n, x_pontos, y_pontos):
        xs = np.unique(np.concatenate([np.linspace(a, b, 10000), x_pontos]))
        ax = eixos[next(indice)]
        exato = [f(x) for x in xs]
        for nome, metodo in METODOS_INTERPOLACAO.items():
            cor, linha, _ = ESTILO_INTERPOLACAO[nome]
            interp = _avaliar(metodo, x_pontos, y_pontos, xs)
            erro = [max(abs(exato[i] - interp[i]), 1e-14) for i in range(len(exato))]
            ax.semilogy(xs, erro, color=cor, linestyle=linha, linewidth=1.6, label=nome)
        ax.plot(
            x_pontos,
            [1e-14] * len(x_pontos),
            "k|",
            markersize=10,
            label="nós",
            clip_on=False,
        )
        ax.set_title(f"Grau {n}")
        ax.set_xlabel("x")
        ax.set_ylabel(r"$|f(x) - P(x)|$")
        ax.set_ylim(bottom=1e-14)  # nos nós o erro é 0 e cai para fora do eixo
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8, loc="lower center")

    _grade_interpolacao(f, a, b, graus, desenhar)
    fig.suptitle(titulo)
    _finalizar(fig, salvar, mostrar)


def plotar_erro_exp(
    graus: tuple[int, ...] = (3, 4, 5, 10),
    salvar: str | None = None,
    mostrar: bool = True,
) -> None:
    """Erro |e^x - P(x)| em [1, 3] para os três métodos (veja _plotar_erro)."""
    _plotar_erro(
        f_exp, 1, 3, graus, "Erro da interpolação de eˣ em [1, 3]", salvar, mostrar
    )


def plotar_erro_25(
    graus: tuple[int, ...] = (4, 10, 15),
    salvar: str | None = None,
    mostrar: bool = True,
) -> None:
    """Erro |f(x) - P(x)| de f(x) = 1/(1+25x²) em [0, 4] para os três métodos."""
    _plotar_erro(
        f_25,
        0,
        4,
        graus,
        "Erro da interpolação de 1/(1+25x²) em [0, 4]",
        salvar,
        mostrar,
    )


def plotar_25(salvar: str | None = None, mostrar: bool = True) -> None:
    """
    f(x) = 1/(1+25x²) em [0, 4] e os polinômios de grau 4, 10 e 15 pelo sistema linear.
    Entrada: opções de salvar/mostrar. Saída: nenhuma.
    """
    x_real = np.linspace(0, 4, 200)
    y_real = [f_25(x) for x in x_real]

    plt.figure(figsize=(10, 6))
    plt.plot(x_real, y_real, label="Função Original (25)", color="black", linewidth=2)

    graus = [4, 10, 15]
    cores = ["blue", "orange", "red"]

    for n, cor in zip(graus, cores):
        x_pontos = np.linspace(0, 4, n + 1)
        y_pontos = [f_25(xi) for xi in x_pontos]

        y_interp = [
            interpolacao_sistema_linear(x_pontos, y_pontos, xi) for xi in x_real
        ]

        plt.plot(
            x_real, y_interp, label=f"Polinômio Grau {n}", color=cor, linestyle="--"
        )
        plt.scatter(x_pontos, y_pontos, color=cor)

    plt.title("Interpolação da Função de 25")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.legend()
    plt.grid(True)
    plt.ylim(-1, 2)
    _finalizar(plt.gcf(), salvar, mostrar)


def plotar_co2(salvar: str | None = None, mostrar: bool = True) -> None:
    """
    Problema do CO2, em dois painéis.
    (b) Estimativa para 2008 com grau 2 (2000, 2010, 2020) e grau 3 (1990 a 2020),
        contra o valor observado de 381 ppm.
    (c) Quando o CO2 chega a 350 ppm. Mostra as parábolas por (1980, 1990, 2000) e por
        (1990, 2000, 2010) e as curvas da interpolação INVERSA (ano em função do ppm).
        Os ppm de 1980 a 2000 (337, 335, 370) não são monotônicos, e a inversa por esses
        pontos não representa o ano em função do ppm: a curva pontilhada vermelha
        passa longe dos dados.
    Entrada: opções de salvar/mostrar. Saída: nenhuma.
    """
    anos = np.array([1960, 1970, 1980, 1990, 2000, 2010, 2020])
    ppm = np.array([315, 327, 337, 335, 370, 388, 411])

    fig, (ax_b, ax_c) = plt.subplots(1, 2, figsize=(15, 6))

    # --- (b) 2008 ---
    t = np.linspace(1985, 2022, 300)
    for idx, rotulo, cor, linha in (
        ([4, 5, 6], "grau 2", "tab:orange", "--"),
        ([3, 4, 5, 6], "grau 3", "tab:green", "-"),
    ):
        est = interpolacao_diferencas_divididas(anos[idx], ppm[idx], 2008)
        ax_b.plot(
            t,
            _avaliar(interpolacao_diferencas_divididas, anos[idx], ppm[idx], t),
            color=cor,
            linestyle=linha,
            label=f"{rotulo}: {est:.2f} ppm (erro {abs(est - 381):.2f})",
        )
        ax_b.plot(2008, est, "o", color=cor, markersize=9)
    ax_b.plot(anos, ppm, "ko", label="dados")
    ax_b.plot(2008, 381, "r*", markersize=16, label="observado (381 ppm)")
    ax_b.set_xlim(1985, 2022)
    ax_b.set_ylim(325, 420)
    ax_b.set_title("(b) Estimativa para 2008")
    ax_b.set_xlabel("ano")
    ax_b.set_ylabel("CO₂ (ppm)")
    ax_b.grid(True, alpha=0.3)
    ax_b.legend()

    # --- (c) 350 ppm ---
    t = np.linspace(1970, 2030, 400)
    ax_c.axhline(350, color="gray", linestyle=":", label="350 ppm")
    ax_c.plot(anos, ppm, "ko", label="dados")
    casos = (
        ([2, 3, 4], "1980, 1990, 2000", "tab:red"),
        ([3, 4, 5], "1990, 2000, 2010", "tab:green"),
    )
    for idx, rotulo, cor in casos:
        ax_c.plot(
            t,
            _avaliar(interpolacao_lagrange, anos[idx], ppm[idx], t),
            color=cor,
            linestyle="-",
            linewidth=1.5,
            label=f"parábola P(x) — {rotulo}",
        )
        y_ppm = np.linspace(min(ppm[idx]) - 3, max(ppm[idx]) + 3, 100)
        x_anos = _avaliar(interpolacao_lagrange, ppm[idx], anos[idx], y_ppm)
        ax_c.plot(
            x_anos,
            y_ppm,
            color=cor,
            linestyle=":",
            linewidth=2,
            label=f"inversa x(y) — {rotulo}",
        )
        ano_350 = interpolacao_lagrange(ppm[idx], anos[idx], 350)
        ax_c.plot(ano_350, 350, "*", color=cor, markeredgecolor="black", markersize=15)
        ax_c.annotate(
            f"{ano_350:.1f}",
            (ano_350, 350),
            textcoords="offset points",
            xytext=(-48, -30) if cor == "tab:red" else (10, -22),
            color=cor,
            bbox=dict(boxstyle="round", fc="white", alpha=0.85),
        )
    ax_c.set_xlim(1940, 2030)
    ax_c.set_ylim(320, 420)
    ax_c.set_title("(c) Ano em que o CO₂ chega a 350 ppm (interpolação inversa)")
    ax_c.set_xlabel("ano")
    ax_c.set_ylabel("CO₂ (ppm)")
    ax_c.grid(True, alpha=0.3)
    ax_c.legend(fontsize=8, loc="upper left")

    _finalizar(fig, salvar, mostrar)


# ---------------------------------------------------------------------------
# Gerar tudo
# ---------------------------------------------------------------------------


def gerar_todos(
    pasta: str = "figuras",
    pasta_dados: str = "data",
    semente: int = 2026,
    incluir_grandes: bool = False,
    mostrar: bool = False,
) -> None:
    """
    Gera e salva todas as figuras em PNG.
    Entrada:
      pasta           -- onde salvar os PNG
      pasta_dados     -- onde estão os .mtx
      semente         -- semente do sorteio do b, para repetir o resultado
      incluir_grandes -- inclui bcsstk23 e bcsstk24 (só esparsidade e convergência curta;
                         os métodos em Python puro são lentos nelas)
      mostrar         -- abre cada figura numa janela (False só salva)
    Saída: nenhuma.
    """
    # name, itmax da convergência, roda diretos na comparação?, faz LU?
    # pequenas = [
    #     ("bcsstk20", 200, True, True),
    #     ("bcsstk21", 200, True, True),
    #     ("bcsstk22", 6000, True, True),
    # ]
    # grandes = [("bcsstk23", 30, False, False), ("bcsstk24", 30, False, False)]
    # matrizes = pequenas + (grandes if incluir_grandes else [])

    # for nome, itmax, diretos, com_lu in matrizes:
    #     print(f"{nome}...")
    #     a = ler_arquivo(f"{pasta_dados}/{nome}.mtx")
    #     random.seed(semente)
    #     b = gerarb(len(a))
    #     base = f"{pasta}/{nome}"

    #     plotar_esparsidade(a, nome, f"{base}_esparsidade.png", mostrar)
    #     if com_lu:
    #         plotar_fatoracao_lu(a, nome, salvar=f"{base}_lu.png", mostrar=mostrar)
    #     plotar_convergencia(
    #         a,
    #         b,
    #         itmax=itmax,
    #         n_amostras=40 if itmax > 100 else 12,
    #         titulo=nome,
    #         salvar=f"{base}_convergencia.png",
    #         mostrar=mostrar,
    #     )
    #     plotar_comparacao_metodos(
    #         a,
    #         b,
    #         itmax=itmax,
    #         diretos=diretos,
    #         titulo=nome,
    #         salvar=f"{base}_comparacao.png",
    #         mostrar=mostrar,
    #     )

    # print("2x2...")
    # plotar_trajetorias_2x2(salvar=f"{pasta}/trajetorias_2x2.png", mostrar=mostrar)
    # print("interpolação...")
    # plotar_interpolacao_exp(salvar=f"{pasta}/interp_exp.png", mostrar=mostrar)
    plotar_erro_exp(salvar=f"{pasta}/erro_exp.png", mostrar=mostrar)
    # plotar_25(salvar=f"{pasta}/interp_25.png", mostrar=mostrar)
    plotar_erro_25(salvar=f"{pasta}/erro_25.png", mostrar=mostrar)
    # plotar_co2(salvar=f"{pasta}/co2.png", mostrar=mostrar)
    # print(f"Figuras salvas em {pasta}/")


if __name__ == "__main__":
    gerar_todos()
