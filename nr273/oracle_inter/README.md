# Oracle-Escolha · Qual é o alcance do ótimo?

O Oracle responde a uma pergunta local. **Dadas as filas, chegadas, medições, cursores do Round Robin e o canal deste TTI, qual decisão permitida atende à QoS e conclui mais bits de pacotes?** Depois de agir, ele avança as filas e resolve outro problema. O [protocolo](../CENARIO_C.md) descreve a carga e os indicadores.

## Espaço de decisão

As cotas inteiras não negativas de eMBB, URLLC e mMTC somam 273 PRBs. Há 37.675 triplas. Para cada slice, pode-se escolher Round Robin rotativo (RR), Proportional Fair (PF) ou Maximum Throughput (MT). As 27 combinações de escalonadores produzem **1.017.225 ações nominais** por TTI. Ações distintas podem dar a mesma distribuição. Os intervalos de frequência seguem a ordem fixa dos slices e dos usuários.

A implementação usa decomposição e poda para evitar simular cada ação completa. Fixadas as cotas, os intervalos de frequência são conhecidos. As parcelas de déficit dos dois slices extremos, eMBB e mMTC, são aditivas, assim como os bits concluídos e servidos. O algoritmo escolhe as opções desses slices por déficit e desempates e avalia as alternativas do URLLC. O arquivo [test_escolha.py](test_escolha.py) compara a implementação com uma busca de referência em casos controlados.

## Objetivo e restrições

1. Para cada slice, some os bits dos pacotes concluídos no TTI. A maximização da soma dos três termos equivale a maximizar a vazão global nesse intervalo. Pacotes concluídos tarde também entram na vazão. Em empate, prefira mais bits servidos, incluindo avanços parciais.
2. Exija capacidade média por usuário de pelo menos **g Mbps no eMBB** e **5 Mbps no URLLC**. Exija também que nenhum pacote nos três slices perca sua última oportunidade de entrega no TTI.
3. Quando nenhuma ação satisfaz todas as restrições, registre *outage*. A contingência prioriza o atendimento do URLLC. Se ele também for inviável, minimize primeiro suas novas perdas de prazo e depois seu déficit de capacidade. Em seguida minimize a soma do déficit relativo de capacidade eMBB e das frações de perdas na última oportunidade em eMBB e mMTC. Vazão e serviço resolvem os empates.

Em empates completos a implementação preserva a ordem de busca das cotas e favorece RR, PF e MT nessa sequência. PF e MT usam o serviço e a eficiência já observados. O seletor do Oracle conhece o canal atual e as chegadas para avaliar os efeitos da ação. O cursor de RR só avança quando usado, inclusive quando PF ou MT recorrem a ele por falta de pesos.

## Interpretação

O ótimo é condicionado ao estado daquele TTI, às opções intra-slice e à ordem dos PRBs. O Oracle não procura uma distribuição arbitrária por UE, não antecipa o futuro e não desconta do TTI o custo de computação. Uma cota de hoje muda a fila de amanhã. A trajetória do Oracle não garante a menor taxa acumulada de violações possível.

O MARLSafe escolhe cotas e opções intra-slice com suas próprias observações. Uma diferença entre as curvas pode refletir a idade da informação, as opções intra-slice, a recompensa de treino e os estados visitados. Para estudar apenas as cotas, compare políticas com as mesmas entradas e o mesmo mecanismo intra-slice.

Comece por [episode](avaliar.py) com `escolha=True`, [ChoiceOracle](escolha.py) e o [modelo de referência com RR](model.py). A chamada direta de `python -m oracle_inter.avaliar` usa o fluxo anterior com RR. Use [estudo.py](../estudo.py) para o cenário desta IC.
