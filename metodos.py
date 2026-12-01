import numpy as np
import random
from pathlib import Path
from leitor import ler_arquivo


def interpolacao_sistema_linear(x, y, x_alvo):
    n = len(x)
    A = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            A[i][j] = x[i] ** j

    coef = np.linalg.solve(A, y)  # Se quiser, podemos substituir isso por algum método de resolução de sistemas lineares que implementamos
    y_alvo = 0.0
    for c in reversed(coef):
        y_alvo = y_alvo * x_alvo + c

    return y_alvo


def interpolacao_lagrange(x, y, x_alvo):
    n = len(x)
    y_alvo = 0

    for i in range(n):
        L_i = 1
        for j in range(n):
            if i != j:
                L_i *= (x_alvo - x[j]) / (x[i] - x[j])

        y_alvo += y[i] * L_i

    return y_alvo


def interpolacao_diferencas_divididas(x, y, x_alvo):
    n = len(x)
    dd = np.zeros((n, n))
    dd[:, 0] = y

    for j in range(1, n):
        for i in range(n - j):
            dd[i][j] = (dd[i + 1][j - 1] - dd[i][j - 1]) / (x[i + j] - x[i])

    y_alvo = dd[0][0]
    x_term = 1

    for i in range(1, n):
        x_term *= x_alvo - x[i - 1]
        y_alvo += dd[0][i] * x_term

    return y_alvo


def gauss(a: list[list[float]], b: list[float]) -> list[float]:
    # Triangula a matriz aumentada a_b e a última coluna sai já transformada.
    aumentada, _ = triangulacao(escalonamento(a, b))
    b_transformado = [linha[-1] for linha in aumentada]
    # A retrossubstituição só lê as colunas 0..n-1, então a coluna extra é ignorada.
    return retrosubstituicao(aumentada, b_transformado)


def fatoracao_lu(a: list[list[float]]) -> tuple[list[list[float]], list[list[float]]]:
    copia = [[float(v) for v in linha] for linha in a]
    u, l = triangulacao(copia)
    for i in range(len(l)):
        l[i][i] = 1.0
    return l, u


def resolver_lu(
    l: list[list[float]], u: list[list[float]], b: list[float]
) -> list[float]:
    y = substituicao_progressiva(l, b)  # 1) Ly = b
    return retrosubstituicao(u, y)  # 2) Ux = y


def lu(a: list[list[float]], b: list[float]) -> list[float]:
    l, u = fatoracao_lu(a)
    return resolver_lu(l, u, b)


def criterio_linhas(a: list[list[float]]) -> bool:
    n = len(a)
    for i in range(n):
        soma = 0.0
        for j in range(n):
            if j != i:
                soma += abs(a[i][j])
        if not abs(a[i][i]) > soma:
            return False
    return True


def criterio_colunas(a: list[list[float]]) -> bool:
    n = len(a)
    for j in range(n):
        soma = 0.0
        for i in range(n):
            if i != j:
                soma += abs(a[i][j])
        if not abs(a[j][j]) > soma:
            return False
    return True


def residuo(a: list[list[float]], x: list[float], b: list[float]) -> list[float]:
    n = len(b)
    r = [0.0] * n
    for i in range(n):
        soma = 0.0
        for j in range(n):
            soma += a[i][j] * x[j]
        r[i] = b[i] - soma
    return r


def gauss_jacobi(
    a: list[list[float]], b: list[float], eps: float = 1e-6, itmax: int = 1000
) -> tuple[list[float], int, bool]:
    n = len(b)
    for i in range(n):
        if a[i][i] == 0:
            raise ValueError(f"a[{i}][{i}] = 0: não dá para isolar x[{i}].")

    if not (criterio_linhas(a) or criterio_colunas(a)):
        print(
            "Aviso: critérios das linhas e das colunas falharam; sem garantia de convergência."
        )

    x_ant = [b[i] / a[i][i] for i in range(n)]

    for k in range(1, itmax + 1):
        x = [0.0] * n
        for i in range(n):
            soma = 0.0
            for j in range(n):
                if j != i:
                    soma += a[i][j] * x_ant[j]
            x[i] = (b[i] - soma) / a[i][i]

        dabs = max(abs(x[i] - x_ant[i]) for i in range(n))
        maior = max(abs(v) for v in x)
        drel = dabs / maior if maior > 0 else dabs

        if dabs < eps and drel < eps:
            return x, k, True
        x_ant = x

    print(f"Aviso: Gauss-Jacobi não convergiu em {itmax} iterações.")
    return x_ant, itmax, False


def substituicao_progressiva(l: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    y = [0.0] * n
    for i in range(n):
        soma = 0.0
        for j in range(i):
            soma += l[i][j] * y[j]
        y[i] = (b[i] - soma) / l[i][i]
    return y


def retrosubstituicao(u: list[list[float]], y: list[float]) -> list[float]:
    n = len(y)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        soma = 0.0
        for j in range(i + 1, n):
            soma += u[i][j] * x[j]
        x[i] = (y[i] - soma) / u[i][i]
    return x


def escalonamento(a: list[list[float]], b: list[float]) -> list[list[float]]:
    size = len(a)
    if size != len(b):
        raise ValueError("Tamanho de A diferente de tamanho de B.")

    matriz_aumentada = [[0.0] * (size + 1) for _ in range(size)]
    for i in range(size):
        for j in range(size):
            matriz_aumentada[i][j] = a[i][j]
        matriz_aumentada[i][size] = b[i]
    return matriz_aumentada


def triangulacao(
    a: list[list[float]], tol: float = 1e-12
) -> tuple[list[list[float]], list[list[float]]]:
    size = len(a)
    colunas = len(a[0])  # n para LU, n+1 para Gauss
    ms = [[0.0] * size for _ in range(size)]

    for i in range(size - 1):
        pivot = a[i][i]
        if abs(pivot) < tol:
            raise ValueError(f"Pivô nulo na etapa {i}: é preciso pivoteamento.")
        for j in range(i + 1, size):
            m = a[j][i] / pivot
            ms[j][i] = m
            a[j][i] = 0.0
            for k in range(i + 1, colunas):
                a[j][k] -= m * a[i][k]
    return a, ms


def criterio_sassenfeld(a: list[list[float]]) -> bool:
    n = len(a)
    beta = [0.0] * n
    for i in range(n):
        if a[i][i] == 0:
            return False
        soma = 0.0
        for j in range(i):  # j < i usa os betas já calculados
            soma += abs(a[i][j]) * beta[j]
        for j in range(i + 1, n):  # j > i entra com peso 1
            soma += abs(a[i][j])
        beta[i] = soma / abs(a[i][i])
    return max(beta) < 1


def gauss_seidel(
    a: list[list[float]], b: list[float], eps: float = 1e-6, itmax: int = 1000
) -> tuple[list[float], int, bool]:
    n = len(b)
    for i in range(n):
        if a[i][i] == 0:
            raise ValueError(f"a[{i}][{i}] = 0: não dá para isolar x[{i}].")

    # Critérios suficientes (não necessários): linhas, Sassenfeld ou colunas.
    if not (criterio_linhas(a) or criterio_sassenfeld(a) or criterio_colunas(a)):
        print(
            "Aviso: critérios das linhas, de Sassenfeld e das colunas falharam; "
            "sem garantia de convergência."
        )

    # Aproximação inicial: x_i^(0) = b_i / a_ii (mesma escolha do Jacobi).
    x_ant = [b[i] / a[i][i] for i in range(n)]

    for k in range(1, itmax + 1):
        x = x_ant[:]  # cópia: posições j > i ainda guardam os valores antigos
        for i in range(n):
            soma = 0.0
            for j in range(n):
                if j != i:
                    # j < i -> x[j] já foi atualizado nesta iteração
                    # j > i -> x[j] ainda é o valor da iteração anterior
                    soma += a[i][j] * x[j]
            x[i] = (b[i] - soma) / a[i][i]

        # Critérios de parada: distância absoluta E relativa.
        dabs = max(abs(x[i] - x_ant[i]) for i in range(n))
        maior = max(abs(v) for v in x)
        drel = dabs / maior if maior > 0 else dabs

        if dabs < eps and drel < eps:
            return x, k, True
        x_ant = x

    print(f"Aviso: Gauss-Seidel não convergiu em {itmax} iterações.")
    return x_ant, itmax, False


def diretos(a: list[list[float]], b: list[float]):
    for func in [gauss, lu]:
        print(f"RESULT: {func(a, b)}")


def iterativos(a: list[list[float]], b: list[float]):
    for func in [gauss_jacobi, gauss_seidel]:
        print(f"RESULT: {func(a, b)}")


def gerarb(tamanho: int) -> list[float]:
    return [random.randint(-50, 50) for _ in range(tamanho)]


def testbench():
    for arquivo in Path("data").glob("*.mtx"):
        print("NOME:" + arquivo.name)
        a = ler_arquivo("data/" + arquivo.name)
        print("A: ")
        for line in a:
            print(line)

        b = gerarb(len(a))
        print("B: ")
        print(b)

        diretos(a, b)
        iterativos(a, b)
