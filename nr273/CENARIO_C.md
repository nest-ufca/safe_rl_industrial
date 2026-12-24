# Cenário C · Protocolo da comparação

Esta é uma nova avaliação do MARLSafe do SBrT em um simulador adaptado. Ela investiga o efeito da **oferta e do requisito de capacidade eMBB variando juntos**. A interpretação de uma curva de carga com requisito fixo seria diferente.

## O que mudou

| Componente | Configuração atual |
|---|---|
| Propagação | O Sionna gera um canal industrial InF-DH em memória. O QuaDRiGa fornece apenas posições iniciais em parte dos canais. |
| Grade de rádio | Uma célula, 6 GHz, 100 MHz nominais, 30 dBm de potência total. São 273 PRBs de 360 kHz com espaçamento de 30 kHz. Uma decisão a cada 7 símbolos, representados por 250 µs. |
| Capacidade | Uma camada, precodificação MRT, seleção de MCS por SNR efetiva e tamanho de bloco de transporte (TBS) por UE. O serviço da fila admite transmissões parciais. |
| Filas | Pacotes inteiros, serviço FIFO, registro de entrada, conclusão, perda e vencimento por pacote. |
| Políticas | MARLSafe retreinado com a recompensa original e RR rotativo. O Oracle-Escolha examina cotas e a escolha de RR, PF ou MT para cada slice. |
| Informação | Sem atraso adicional de observação. Não há implementação de xApp ou E2. O Oracle conhece o canal e as chegadas do TTI. |

A grade ocupa 98,28 MHz dentro da banda nominal. O modelo desconta 6 elementos de referência por PRB. O limiar de BLER de 10% e a curva de 640 bits orientam a seleção de MCS. O simulador abstrai erros aleatórios de decodificação, retransmissões HARQ e interferência entre células. A latência observada é a da fila de rádio. Essas aproximações limitam a interpretação como uma rede NR completa. Consulte [grade](gerador_sionna/grade.py), [MCS](channels/nr_mcs.py), [limiares](diagnostico_mcs/limiares.csv) e [TBS](channels/nr_tbs.py).

## Carga, requisitos e tempo

Cada episódio contém 1.000 TTIs, equivalentes a 250 ms. As chegadas seguem Poisson. O parâmetro **g** assume 10, 12, 14, 16, 18, 20, 22 e 23 Mbps/UE.

| Slice | UEs | Oferta média por UE | Pacote | Capacidade média mínima por UE | Prazo |
|---|---:|---:|---:|---:|---|
| eMBB | 20 | g Mbps | 1.250 bytes | g Mbps | até 30 ms |
| URLLC | 30 | 5 Mbps | 40 bytes | 5 Mbps | menos de 1 ms |
| mMTC | 50 | 0,1 Mbps quando ativo | 64 bytes | sem piso | até 50 ms |

No mMTC a probabilidade de atividade é 50%. Com a convenção de conclusão ao fim do TTI, o prazo estrito do URLLC permite 3 TTIs. A conclusão em 1 ms já é tardia. O eMBB e o mMTC aceitam a entrega no limite de 120 e 200 TTIs, respectivamente.

## Treino e avaliação

| Finalidade | Canais | Uso |
|---|---|---|
| Treino | 1 a 70 | Três épocas de 70 episódios. As oito metas se alternam entre os 210 episódios. Cada meta aparece 26 ou 27 vezes. |
| Validação | 81 a 90 | Dez canais × oito metas após 70, 140 e 210 episódios. O maior retorno médio selecionou a segunda época, iteração 140, `checkpoint_000013`. |
| Comparação | 71 a 80 e 101 a 190 | Dez geometrias importadas e 90 uniformes. Os 100 canais são reutilizados nas oito metas, com as duas políticas no mesmo canal e nas mesmas chegadas. |
| Reserva | 91 a 100 | Fora da comparação. |

A semente do canal é 10 combinada com o índice. Na avaliação, a semente de tráfego é 20000 + índice. O treino usa uma semente inicial de 10 e incrementa por episódio. No teste não há exploração nem atualização dos pesos. A escolha do checkpoint usa a recompensa de validação. A taxa de violação apresentada nos gráficos é uma métrica separada.

O [perfil de treinamento](env_config/industrial_nr273_c_23.yml) define a grade e os parâmetros do cenário. [estudo.py](estudo.py) gera o canal por índice e usa [inputs](marl_100.py) para conservar a sequência de chegadas da campanha. A geração original parte de [industrial_nr273.yml](env_config/industrial_nr273.yml) e aplica o perfil C de [cargas_nr273.yml](env_config/cargas_nr273.yml) antes de simular. A ordem física dos UEs é preservada por [order_for](carga_ic.py). No teste, acima de 20 Mbps/UE, são acrescentados fluxos eMBB de 0,25 Mbps/UE com semente independente. A oferta e a meta passadas ao ambiente prevalecem sobre os valores iniciais do YAML. Usar apenas o YAML de treino para gerar as chegadas de teste não reproduz o pareamento.

## Como ler os gráficos

| Indicador | Cálculo |
|---|---|
| Violação global por TTI | Fração de TTIs com pelo menos um piso de capacidade descumprido ou uma nova falha de prazo. Cada TTI conta no máximo uma vez. |
| Violação do slice | Mesma regra restrita ao slice. A capacidade é a soma dos TBS dividida pela duração do TTI e pelo número de usuários do slice. Para mMTC só há o prazo. |
| Vazão efetiva | Bits de pacotes completados, inclusive tardios, divididos pelo tempo observado. Global em Mbps, por slice em Mbps/UE. A capacidade pode exceder a vazão entregue. |
| Atraso de buffer | Média das latências de fila dos usuários e TTIs, em ms por slice. |
| Falhas de prazo por pacote | Soma das falhas dividida pela soma de pacotes com janela de prazo completa dentro do episódio. As últimas chegadas sem janela completa ficam fora das duas somas. |
| Outage | Fração dos TTIs em que o Oracle não encontra ação viável no estado avaliado. No URLLC, indica que nenhuma ação disponível satisfaz sequer esse serviço. Campo vazio no MARLSafe significa que a viabilidade não foi pesquisada. |

Se 12 pacotes URLLC vencerem no mesmo TTI, contam-se 12 falhas por pacote e um TTI com violação. Só a busca do Oracle permite saber se havia uma ação viável naquele estado.

O arquivo `intervalos.csv` apresenta a diferença MARLSafe menos Oracle-Escolha. Os intervalos de 95% usam 10.000 reamostragens pareadas de canais, semente 1773, preservando os grupos 71–80, 101–120 e 121–190. As taxas usam pontos percentuais. A incerteza representa a variação dos canais com este checkpoint, sem estimar a variação entre treinamentos independentes. A interpretação da diferença depende dos [limites do Oracle](oracle_inter/README.md).
