"""
Leitor de .mtx
"""


def ler_arquivo(nome: str) -> list[list[float]]:
    with open(nome, "r") as arquivo:
        linhas = arquivo.read().splitlines()

        leitura, dados = ler_header(linhas[0])
        n_linhas, n_colunas, idx = ler_tamanho(linhas)

        a = [[0.0] * n_colunas for _ in range(n_linhas)]

        for i in range(idx + 1, len(linhas)):
            if linhas[i].startswith("%") or linhas[i] == "":
                continue

            l, c, d = leitura(n_colunas, n_linhas, linhas[i])
            dados(l, c, a, d)

        return a


def ler_tamanho(linhas: list[str]) -> tuple[int, int, int]:
    for i in range(1, len(linhas)):
        if linhas[i].startswith("%"):
            continue
        value = linhas[i].split()

        return (
            int(value[0]),
            int(value[1]),
            i,
        )  # apenas dois valores independente se coordinate ou array (deduzimos pela quantidade de linhas)

    return 0, 0, 0


def ler_header(linha: str):
    funcs = []

    l = linha.split()
    if "coordinate" in l:
        funcs.append(coordinate)
    else:
        funcs.append(array)

    if "symmetric" in l:
        funcs.append(symmetric)
    else:
        funcs.append(general)

    return funcs[0], funcs[1]


def coordinate(n_colunas: int, n_linhas: int, linha: str):
    i, j, valor = linha.split()

    return int(i) - 1, int(j) - 1, float(valor)


def array(n_colunas: int, n_linhas: int, linhas: list[str]):
    pass


def symmetric(i: int, j: int, a: list[list[float]], valor: float):
    a[i][j] = a[j][i] = valor


def general(i: int, j: int, a: list[list[float]], valor: float):
    a[i][j] = valor
