# Da comparação entre MARLSafe e Oracle à sua proposta

Hélio, os gráficos mostram os resultados que obtivemos ao retreinar o **MARLSafe**, proposto no artigo do SBrT, e compará-lo com o **Oracle-Escolha** no novo cenário industrial.

**Como se aproximar do desempenho do Oracle com menor custo computacional, protegendo o URLLC e mantendo a vazão dos demais serviços?**

## Compare duas decisões

- **Cotas entre os slices.** Como cada método divide os 273 PRBs entre eMBB, URLLC e mMTC? Que informações usa para decidir?
- **Escalonamento dentro de cada slice.** Em que situações cada método escolhe Round Robin, Proportional Fair ou Maximum Throughput para a O-DU distribuir os PRBs entre os usuários?

No [canal 121 a 20 Mbps/UE](GUIA_DE_USO.md#4-testar-um-canal), observe o **URLLC no TTI 0** e o **eMBB no TTI 30**. No primeiro caso, mudou a cota. No segundo, mudou o escalonador. Como você investigaria o efeito de cada decisão na vazão, no atraso e nas violações?

Lembre que as filas podem evoluir de forma diferente em cada método. O [Oracle](oracle_inter/README.md) conhece o canal e as chegadas do TTI atual. Que informações sua proposta teria no momento da decisão?

## Pense no seu algoritmo

Decida se vale a pena mudar as cotas, a escolha dos escalonadores ou as duas decisões. Você pode explorar **uma heurística ou uma técnica de aprendizagem de máquina**.

Na próxima conversa, podemos discutir uma hipótese sua, o exemplo que a motivou e como testá-la. A implementação pode vir depois.

<details>
<summary>Onde encontrar as decisões no código</summary>

Nos históricos `.npz`, compare `rbs_per_slice` (cotas) e `intra_actions` (0 para RR, 1 para PF e 2 para MT). A ordem é eMBB, URLLC e mMTC. Quando a cota é zero, nenhum PRB é distribuído, mesmo que haja um código de ação registrado.

- [Observações e ações do MARLSafe](agents/marl_safe.py) e [escalonadores da O-DU](agents/common.py)
- [Escolha do Oracle](oracle_inter/escolha.py) e [aplicação da decisão](oracle_inter/avaliar.py)
- [Cenário, métricas e critérios de comparação](CENARIO_C.md)

</details>
