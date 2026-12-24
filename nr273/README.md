# NR273 · Escalonamento inter-slice no cenário industrial

**Hélio, comece pelo [roteiro de pesquisa](ROTEIRO_HELIO.md).** A primeira atividade é explicar uma decisão de alocação e conferir as métricas de um canal. O treino já foi feito pelo orientador.

Esta pasta é independente do [experimento original do SBrT](../GUIA_DE_USO.md). Execute os comandos dentro de `nr273`. Aqui, `sixg_radio_mgmt` é uma cópia adaptada do módulo de rádio, com filas temporizadas e serviço por tamanho do bloco de transporte. O submódulo da raiz continua atendendo ao código original.

| Para fazer agora | O que usar |
|---|---|
| Ver os resultados | Abra `referencia/resultados/01_violacoes.png` e `comparacao.csv` no pacote do orientador. |
| Recalcular as figuras sem simular | [Guia de uso](GUIA_DE_USO.md), seções 1 e 2. Basta o ambiente do simulador e o CSV por canal. |
| Entender a decisão de cotas | [Oracle-Escolha](oracle_inter/README.md) e [teste de um canal](GUIA_DE_USO.md#4-testar-um-canal). É possível executar apenas o Oracle sem o pacote. |
| Implementar a proposta | [Roteiro](ROTEIRO_HELIO.md) e [protocolo do cenário C](CENARIO_C.md). |

O ponto de entrada é [estudo.py](estudo.py). Os programas `marl_23.py`, `marl_100.py` e os scripts de pilotos registram a evolução da campanha e contêm funções reutilizadas pelo avaliador. Suas rotinas de execução direta consultam arquivos de etapas anteriores que ficam no laboratório.

Os pesos, as posições iniciais, os resultados dos experimentos e as matrizes de canal ficam fora do Git. O pacote de apoio contém somente os materiais necessários para usar o checkpoint e recuperar as posições e os resultados. O Sionna gera o canal em memória.

Baseado no simulador do LASSE e do NEST. Consulte a [licença do simulador](LICENSE) e a [licença da versão adaptada do módulo de rádio](sixg_radio_mgmt/LICENSE.md).
