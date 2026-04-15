# =============================================================================
# SISTEMA 8-PUZZLE COM ALGORITMO A* (A ESTRELA)
# =============================================================================
# Autor: Bernardo
# Descrição: Resolve o clássico 8-Puzzle usando busca heurística A*
#            com visualização gráfica animada via Matplotlib.
#            Para executar: python 8puzzle_astar.py. Dependências: matplotlib (instale com pip install matplotlib).
# =============================================================================

import argparse    # ler argumentos da linha de comando
import heapq       # heap para escolher o próximo estado do A*
import random      # embaralhar o tabuleiro inicial
import copy        # cópia profunda de listas 3x3
import time        # medir quanto tempo a busca leva

try:
    import matplotlib.pyplot as plt          # desenhar o tabuleiro na tela
    import matplotlib.patches as patches     # desenhar os blocos coloridos
    MATPLOTLIB_DISPONIVEL = True
except ImportError:
    MATPLOTLIB_DISPONIVEL = False


# =============================================================================
# CLASSE 1: EstadoPuzzle
# Responsabilidade: representar o tabuleiro 3x3 do 8-Puzzle
# =============================================================================

class EstadoPuzzle:
    """
    Um estado do 8-Puzzle, com o tabuleiro 3x3.

    O valor 0 indica o espaço vazio que se move trocando de lugar
    com as peças vizinhas.
    """

    # Estado que queremos alcançar (objetivo final)
    ESTADO_OBJETIVO = [[1, 2, 3],
                       [4, 5, 6],
                       [7, 8, 0]]

    def __init__(self, tabuleiro):
        """
        Inicializa o estado com um tabuleiro (lista 3x3).

        Parâmetro:
            tabuleiro: lista de listas 3x3 com números de 0 a 8
        """
        self.tabuleiro = tabuleiro
        self.posicao_vazio = self._encontrar_vazio()

    def _encontrar_vazio(self):
        """
        Percorre o tabuleiro e retorna a posição (linha, coluna)
        onde está o espaço vazio (número 0).
        """
        for linha in range(3):
            for coluna in range(3):
                if self.tabuleiro[linha][coluna] == 0:
                    return (linha, coluna)

    def eh_objetivo(self):
        """
        Verifica se o tabuleiro atual é igual ao estado objetivo.
        Retorna True se o puzzle está resolvido.
        """
        return self.tabuleiro == self.ESTADO_OBJETIVO

    def calcular_heuristica_manhattan(self):
        """
        Retorna a soma das distâncias de Manhattan de cada peça.

        Cada peça conta quantos passos faltam para chegar na posição certa,
        somando deslocamento horizontal e vertical.
        """
        distancia_total = 0

        for linha in range(3):
            for coluna in range(3):
                valor = self.tabuleiro[linha][coluna]

                # O espaço vazio (0) não entra no cálculo
                if valor != 0:
                    # Calcula onde esta peça DEVERIA estar no objetivo
                    # A posição correta de cada número pode ser calculada:
                    # número 1 --> posição (0,0), número 2 --> (0,1), etc.
                    linha_correta = (valor - 1) // 3
                    coluna_correta = (valor - 1) % 3

                    # Soma a distância horizontal + vertical
                    distancia_total += abs(linha - linha_correta)
                    distancia_total += abs(coluna - coluna_correta)

        return distancia_total

    def gerar_vizinhos(self):
        """
        Cria todos os estados que podem ser obtidos com um movimento.

        O espaço vazio pode ir para cima, baixo, esquerda ou direita,
        sempre que o destino estiver dentro do tabuleiro.
        """
        vizinhos = []
        linha_vazio, coluna_vazio = self.posicao_vazio

        # Direções possíveis: (variação de linha, variação de coluna)
        movimentos = [
            (-1, 0),  # Cima
            (1, 0),   # Baixo
            (0, -1),  # Esquerda
            (0, 1)    # Direita
        ]

        for delta_linha, delta_coluna in movimentos:
            nova_linha = linha_vazio + delta_linha
            nova_coluna = coluna_vazio + delta_coluna

            # Verifica se o movimento está dentro dos limites (0 a 2)
            if 0 <= nova_linha < 3 and 0 <= nova_coluna < 3:
                # Faz uma cópia profunda para não alterar o estado atual
                novo_tabuleiro = copy.deepcopy(self.tabuleiro)

                # SWAP (troca): move a peça para o espaço vazio
                # Antes: [vazio] [peça]
                # Depois: [peça] [vazio]
                novo_tabuleiro[linha_vazio][coluna_vazio] = novo_tabuleiro[nova_linha][nova_coluna]
                novo_tabuleiro[nova_linha][nova_coluna] = 0

                vizinhos.append(EstadoPuzzle(novo_tabuleiro))

        return vizinhos

    def como_tupla(self):
        """
        Converte o tabuleiro em uma tupla para usar como chave
        em conjuntos e dicionários (necessário para controle de visitados).

        Exemplo: [[1,2,3],[4,5,6],[7,8,0]] --> (1,2,3,4,5,6,7,8,0)
        """
        return tuple(numero for linha in self.tabuleiro for numero in linha)

    def __str__(self):
        """
        Representação visual do tabuleiro para exibição no terminal.
        """
        linhas = []
        for linha in self.tabuleiro:
            linha_formatada = " ".join(str(n) if n != 0 else " " for n in linha)
            linhas.append(f"| {linha_formatada} |")
        return "\n".join(linhas)


# =============================================================================
# CLASSE 2: BuscadorAEstrela
# Responsabilidade: aplicar A* para achar a solução do puzzle
# =============================================================================

class BuscadorAEstrela:
    """
    Resolve o 8-Puzzle usando A*.

    O A* escolhe os estados mais promissores combinando:
      - o custo já gasto (movimentos feitos)
      - a estimativa que falta para o objetivo (heurística)
    """

    def resolver(self, estado_inicial):
        """
        Encontra a solução a partir do estado inicial.

        Retorna a lista de estados que leva do começo até o objetivo.
        Se não achar nenhum caminho, devolve None.
        """

        # --- FILA DE PRIORIDADE (min-heap) ---
        # Cada elemento é uma tupla: (f, g, estado, caminho)
        #   f       = G + H (menor f sai primeiro)
        #   g       = custo acumulado (número de movimentos até aqui)
        #   estado  = objeto EstadoPuzzle atual
        #   caminho = lista de estados percorridos até aqui
        fila = []
        contador = 0  # Usado para desempate no heap quando f e g forem iguais

        # Calcula H do estado inicial
        h_inicial = estado_inicial.calcular_heuristica_manhattan()
        g_inicial = 0
        f_inicial = g_inicial + h_inicial

        # Insere o estado inicial na fila
        heapq.heappush(fila, (f_inicial, g_inicial, contador, estado_inicial, [estado_inicial]))
        contador += 1

        # --- CONJUNTO DE ESTADOS VISITADOS ---
        # Armazena as tuplas dos estados já explorados
        # para evitar processar o mesmo estado duas vezes
        visitados = set()

        # --- LOOP PRINCIPAL DO A* ---
        while fila:
            # Remove o estado com menor F da fila (mais promissor)
            f_atual, g_atual, _, estado_atual, caminho_atual = heapq.heappop(fila)

            # Converte para tupla para verificar se já foi visitado
            tupla_atual = estado_atual.como_tupla()

            # Se já visitamos este estado, pula para o próximo
            if tupla_atual in visitados:
                continue

            # Marca como visitado
            visitados.add(tupla_atual)

            # Verifica se chegamos ao objetivo
            if estado_atual.eh_objetivo():
                return caminho_atual  # Retorna o caminho completo

            # --- EXPANSÃO DOS VIZINHOS ---
            # Gera todos os movimentos possíveis a partir deste estado
            for vizinho in estado_atual.gerar_vizinhos():
                tupla_vizinho = vizinho.como_tupla()

                # Só processa vizinhos não visitados
                if tupla_vizinho not in visitados:
                    g_novo = g_atual + 1  # Cada movimento tem custo 1
                    h_novo = vizinho.calcular_heuristica_manhattan()
                    f_novo = g_novo + h_novo

                    # Adiciona o vizinho à fila com o caminho atualizado
                    heapq.heappush(fila, (f_novo, g_novo, contador, vizinho, caminho_atual + [vizinho]))
                    contador += 1

        # Se a fila esvaziar sem encontrar solução, retorna None
        return None


# =============================================================================
# CLASSE 3: VisualizadorGrafico
# Responsabilidade: mostrar o tabuleiro e animar a solução com Matplotlib
# =============================================================================

class VisualizadorGrafico:
    """
    Mostra o estado do 8-Puzzle na tela usando Matplotlib.

    Desenha o tabuleiro com blocos coloridos e avança passo a passo
    pela solução encontrada.
    """

    # Cores usadas na visualização
    COR_BLOCO = "#4A90D9"       # peça normal
    COR_VAZIO = "#F0F0F0"       # espaço vazio
    COR_TEXTO = "white"          # número dentro da peça
    COR_FUNDO = "#2C3E50"        # fundo da janela

    def __init__(self, delay_segundos=2.0):
        """
        Inicializa o visualizador.

        Parâmetro:
            delay_segundos: tempo de espera entre cada passo da animação
        """
        self.delay_segundos = delay_segundos

    def _desenhar_tabuleiro(self, ax, estado, titulo=""):
        """
        Desenha o tabuleiro no gráfico.

        ax: área de desenho do Matplotlib
        estado: estado atual do tabuleiro
        titulo: texto que aparece acima
        """
        ax.clear()
        ax.set_xlim(0, 3)
        ax.set_ylim(0, 3)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_facecolor(self.COR_FUNDO)

        for linha in range(3):
            for coluna in range(3):
                valor = estado.tabuleiro[linha][coluna]

                # Ajusta a orientação para o topo ficar em cima
                linha_visual = 2 - linha

                # Escolhe a cor do bloco
                cor = self.COR_VAZIO if valor == 0 else self.COR_BLOCO

                # Desenha o retângulo (bloco)
                retangulo = patches.FancyBboxPatch(
                    (coluna + 0.05, linha_visual + 0.05),  # posição com margem
                    0.90, 0.90,                             # tamanho com margem
                    boxstyle="round,pad=0.05",
                    facecolor=cor,
                    edgecolor="white",
                    linewidth=2
                )
                ax.add_patch(retangulo)

                # Escreve o número dentro do bloco (ignora o 0)
                if valor != 0:
                    ax.text(
                        coluna + 0.5, linha_visual + 0.5,  # centro do bloco
                        str(valor),
                        ha="center", va="center",
                        fontsize=28, fontweight="bold",
                        color=self.COR_TEXTO
                    )

        ax.set_title(titulo, fontsize=13, pad=10, color="white")

    def animar_solucao(self, caminho_solucao):
        """
        Anima passo a passo todos os estados da solução.

        Parâmetro:
            caminho_solucao: lista de objetos EstadoPuzzle (do inicial ao final)
        """
        total_passos = len(caminho_solucao) - 1

        # Configura a janela do Matplotlib
        fig, ax = plt.subplots(figsize=(5, 5))
        fig.patch.set_facecolor(self.COR_FUNDO)
        plt.tight_layout()

        print("\nIniciando animação da solução...")
        print(f"   Total de passos: {total_passos}")
        print(f"   Delay entre passos: {self.delay_segundos}s\n")

        # Exibe cada estado do caminho com delay
        for indice, estado in enumerate(caminho_solucao):
            if indice == 0:
                titulo = "Estado Inicial"
            elif indice == total_passos:
                titulo = f"Resolvido em {total_passos} movimentos!"
            else:
                titulo = f"Passo {indice} de {total_passos}"

            self._desenhar_tabuleiro(ax, estado, titulo)
            plt.pause(self.delay_segundos)

        print("Animação concluída!")
        plt.show()


# =============================================================================
# CLASSE 4: GeradorPuzzle
# Responsabilidade: criar estados iniciais válidos para o puzzle
# =============================================================================

class GeradorPuzzle:
    """
    Cria estados iniciais do 8-Puzzle que podem ser resolvidos.

    Quando o tabuleiro é embaralhado, nem toda configuração tem solução.
    Por isso verificamos se o estado gerado é solucionável.
    """

    @staticmethod
    def gerar_estado_aleatorio():
        """
        Gera um estado inicial aleatório e garante que seja solucionável.

        Continua gerando até encontrar um estado solucionável.
        Retorna um objeto EstadoPuzzle pronto para uso.
        """
        while True:
            # Embaralha os números de 0 a 8
            numeros = list(range(9))
            random.shuffle(numeros)

            # Converte a lista plana em matriz 3x3
            tabuleiro = [numeros[i*3:(i+1)*3] for i in range(3)]

            # Verifica se este estado tem solução
            if GeradorPuzzle._eh_solucionavel(numeros):
                return EstadoPuzzle(tabuleiro)

    @staticmethod
    def _eh_solucionavel(numeros):
        """
        Checa se uma configuração tem solução contando inversões.

        Uma inversão é quando um número maior aparece antes de um menor
        na lista, ignorando o 0.

        Para o 8-Puzzle, o estado é solucionável quando o total de
        inversões é par.
        """
        # Remove o 0 (espaço vazio não conta para inversões)
        sem_zero = [n for n in numeros if n != 0]
        inversoes = 0

        # Conta pares onde o número da esquerda é maior que o da direita
        for i in range(len(sem_zero)):
            for j in range(i + 1, len(sem_zero)):
                if sem_zero[i] > sem_zero[j]:
                    inversoes += 1

        # Solucionável se número de inversões é par
        return inversoes % 2 == 0


# =============================================================================
# FUNÇÃO PRINCIPAL
# Responsabilidade: Orquestrar todo o fluxo de execução do sistema
# =============================================================================

def main():
    """
    Função principal que coordena todas as etapas do sistema:

    1. Gera estado inicial aleatório e válido
    2. Exibe o estado inicial no terminal
    3. Executa o algoritmo A* para encontrar a solução
    4. Exibe informações sobre a solução no terminal
    5. Anima a solução graficamente (se disponível)
    """

    parser = argparse.ArgumentParser(description="Resolve o 8-Puzzle usando A*.")
    parser.add_argument("--no-gui", action="store_true",
                        help="Executa sem visualização gráfica e exibe a solução no terminal")
    args = parser.parse_args()

    print("=" * 50)
    print("RESOLVEDOR DE 8-PUZZLE COM A*")
    print("=" * 50)

    # --- ETAPA 1: Gerar estado inicial ---
    print("\nGerando estado inicial aleatório...")
    gerador = GeradorPuzzle()
    estado_inicial = gerador.gerar_estado_aleatorio()

    print("\nEstado Inicial:")
    print(estado_inicial)

    print("\nEstado Objetivo:")
    objetivo = EstadoPuzzle(EstadoPuzzle.ESTADO_OBJETIVO)
    print(objetivo)

    # --- ETAPA 2: Resolver com A* ---
    print("\nExecutando algoritmo A*...")
    buscador = BuscadorAEstrela()

    inicio = time.time()
    solucao = buscador.resolver(estado_inicial)
    fim = time.time()

    # --- ETAPA 3: Exibir resultados no terminal ---
    if solucao:
        movimentos = len(solucao) - 1
        tempo = fim - inicio
        print(f"\nSolução encontrada em {movimentos} movimentos!")
        print(f"Tempo de busca: {tempo:.4f} segundos")
        print(f"\nHeurística inicial (Manhattan): "
              f"{estado_inicial.calcular_heuristica_manhattan()}")
    else:
        print("\nNenhuma solução encontrada.")
        return

    # --- ETAPA 4: Visualizar solução ---
    if MATPLOTLIB_DISPONIVEL and not args.no_gui:
        print("\nAbrindo visualização gráfica...")
        visualizador = VisualizadorGrafico(delay_segundos=1.5)
        visualizador.animar_solucao(solucao)
    else:
        if not MATPLOTLIB_DISPONIVEL:
            print("\nMatplotlib não está disponível. A solução será exibida no terminal.")
        else:
            print("\nModo sem GUI ativado. Exibindo solução no terminal.")

        for indice, estado in enumerate(solucao):
            print(f"\nPasso {indice}:")
            print(estado)

    print("\n" + "=" * 50)
    print("   Execução concluída com sucesso!")
    print("=" * 50)


# =============================================================================
# PONTO DE ENTRADA DO PROGRAMA
# =============================================================================

if __name__ == "__main__":
    main()
