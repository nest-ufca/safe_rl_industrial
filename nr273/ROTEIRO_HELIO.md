# Hélio · Roteiro da próxima etapa da IC

## Pergunta de pesquisa

Como dividir 273 PRBs entre eMBB, URLLC e mMTC com poucas operações por TTI, protegendo os pacotes URLLC e mantendo a vazão efetiva da célula?

O artigo do SBrT é o ponto de partida. A nova avaliação usa o MARLSafe retreinado no cenário C, com a recompensa original. O Oracle-Escolha serve de referência para entender as decisões possíveis em cada TTI. O desafio da IC é criar uma regra de cotas de baixo custo.

## Para a próxima reunião

1. **Recalcule as curvas.** Siga o [guia de uso](GUIA_DE_USO.md) até a seção 2. No gráfico global, observe o que muda entre 16, 18, 20 e 22 Mbps/UE. Leia também o gráfico de prazo por pacote. Por que os dois percentuais diferem?
2. **Confira um caso.** Rode o canal 121 com 20 Mbps/UE. Compare as duas linhas do seu CSV com as mesmas linhas da referência. Se houver divergência, registre as versões, o comando e a saída.
3. **Explique o primeiro TTI.** Monte uma tabela com a cota de PRBs, a capacidade média por UE e os pacotes completos de cada slice. Verifique se a soma das cotas fecha em 273. Qual requisito explica a violação, mesmo quando há capacidade suficiente no URLLC? O exemplo de leitura está na seção 4 do guia.

Traga a tabela e uma hipótese. Se a instalação impedir o teste, traga a mensagem de erro e a leitura dos gráficos. As etapas seguintes serão discutidas ao longo de outras reuniões.

## Depois da primeira conferência

- **Investigue antes de programar.** Compare estados com capacidade eMBB insuficiente e estados com pacotes URLLC perto do prazo. Leia trabalhos sobre alocação de cotas com informação de fila e canal. Para cada método, registre as informações exigidas, a prioridade de QoS e o custo da decisão.
- **Proponha uma regra inter-slice.** Escreva o pseudocódigo e explicite quais medições já existem quando a decisão é tomada. A saída são três inteiros não negativos que somam 273. Explique como agir quando a demanda conjunta não cabe no TTI. Preserve a prioridade do URLLC.
- **Controle a comparação.** Implemente a regra num módulo separado. Reutilize RR, PF ou MT. Comece com uma regra intra-slice declarada e mantenha as duas referências intactas. Para atribuir um ganho ao inter-slice, faça também uma comparação controlada com a mesma informação e o mesmo intra-slice. Um novo escalonador intra-slice fica como trabalho futuro.
- **Meça qualidade e custo.** Registre quantas alternativas a proposta examina, mediana e percentil 95 do tempo por decisão. Use a mesma máquina e exclua geração do canal, leitura de arquivos e compilação inicial. Apresente violações, prazos por pacote, vazão e atraso por slice.
- **Separe desenvolvimento e avaliação.** Use canais novos a partir de 191 para ajustar a proposta. Os 100 canais de referência já foram analisados. Após fixar a regra, combine com o orientador uma avaliação independente em canais ainda não usados. Preserve 91 a 100 para a reserva.

## Onde investigar

| Pergunta | Arquivos |
|---|---|
| Onde mudam os requisitos, o canal e as chegadas? | [Configuração](env_config/industrial_nr273_c_23.yml), [entradas pareadas](marl_100.py), [tráfego](traffics/industrial.py) |
| Como os PRBs viram bits e como o prazo é medido? | [MCS](channels/nr_mcs.py), [TBS](channels/nr_tbs.py) e [filas FIFO](sixg_radio_mgmt/sixg_radio_mgmt/timed_ues.py) |
| Onde o MARLSafe divide os PRBs? | [MARLSafe](agents/marl_safe.py), em `obs_space_format` e `action_format`. Veja `player_0`, `scores_to_rbs` e [RR, PF e MT](agents/common.py). |
| Onde o Oracle compara e aplica as cotas? | [Descrição](oracle_inter/README.md), [busca](oracle_inter/escolha.py) e [laço de decisão](oracle_inter/avaliar.py) |
| Como os números foram obtidos? | [Métricas por TTI](referencias_ic.py), [por pacote](metricas_tti.py), [gráficos](graficos_ic.py) e [protocolo](CENARIO_C.md) |
