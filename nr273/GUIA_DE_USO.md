# Guia de uso · Cenário C com 273 PRBs

Trabalhe no PowerShell a partir de `safe_rl_industrial\nr273`. O [roteiro](ROTEIRO_HELIO.md) explica o que investigar e o [protocolo](CENARIO_C.md) define as métricas. A primeira conferência usa os resultados já calculados. **Não é preciso treinar o MARLSafe nem baixar matrizes de canais.**

## 1. Preparar a pasta e o simulador

Se já tiver uma cópia limpa, faça `git pull --ff-only` na raiz e entre em `nr273`. Para uma cópia nova, use uma pasta curta e rode

~~~powershell
git clone https://github.com/nest-ufca/safe_rl_industrial.git
Set-Location .\safe_rl_industrial\nr273
~~~

Se recebeu `apoio_nr273.zip` do orientador, extraia-o aqui. Ajuste o caminho do arquivo. O ZIP contém a pasta `referencia` e o roteiro em PDF. Confira se as três verificações retornam `True`. Use apenas o checkpoint recebido diretamente do orientador, pois o carregamento do formato pickle executa código.

~~~powershell
Expand-Archive -LiteralPath "$HOME\Downloads\apoio_nr273.zip" -DestinationPath .
Test-Path .\referencia\resultados\por_canal.csv
Test-Path .\referencia\checkpoint\policies\inter_slice_sched\policy_state.pkl
Test-Path .\referencia\posicoes\sim_71.mat
~~~

O ambiente principal é Python 3.10 x64. Abra um terminal sem outro ambiente ativo. O arquivo de dependências é o da pasta `nr273`. Use `dm-tree`, que já está no lock. Evite instalar o pacote `Tree` junto com ele.

~~~powershell
py -3.10 -m pip install pipenv
$env:PIPENV_VENV_IN_PROJECT = '1'
py -3.10 -m pipenv sync
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install --only-binary=:all: numba==0.60.0 llvmlite==0.43.0
& $py -B -c "import tree, ray, torch, numba, numpy; print(ray.__version__, torch.__version__, numba.__version__, numpy.__version__)"
~~~

A campanha usou Ray 2.10.0, Torch 2.2.2 em CPU, Numba 0.60.0 e NumPy 1.26.4. Ao reabrir o terminal em `nr273`, redefina `$py`. Os comandos usam uma pasta de saída inédita para preservar os experimentos anteriores.

## 2. Conferir os resultados sem abrir os canais

~~~powershell
& $py -B estudo.py results\conferencia --recalcular
Import-Csv .\results\conferencia\comparacao.csv | Format-Table
~~~

O programa lê `referencia/resultados/por_canal.csv`, confere 800 pares e refaz os cinco gráficos, a tabela de médias e os 40 intervalos de confiança. Aqui você testa a análise do CSV. Na seção 4 você testa as políticas e o simulador.

## 3. Instalar o gerador para os testes de rádio

Use um segundo ambiente, com Python 3.11 x64. O simulador detecta o executável em `gerador_sionna\.venv`. Se o ambiente já existir em outro local, defina `$env:SIONNA_PYTHON` com o caminho completo do respectivo `python.exe`. [Detalhes do gerador](gerador_sionna/README.md).

~~~powershell
py -3.11 -m venv .\gerador_sionna\.venv
$gerador = (Resolve-Path .\gerador_sionna\.venv\Scripts\python.exe).Path
& $gerador -m pip install -r .\gerador_sionna\requirements.txt
& $gerador -B -c "from importlib.metadata import version; print(version('sionna-no-rt'))"
~~~

## 4. Testar um canal

Para conferir o ambiente sem o ZIP, rode apenas o Oracle no canal 121. Em seguida, se já recebeu o pacote, rode os dois métodos juntos. O segundo comando de simulação inclui o Oracle e basta para a comparação.

~~~powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '1'
& $py -B -u estudo.py results\oracle121 --canais 121 --metas 23 --so-oracle
& $py -B -u estudo.py results\par121 --canais 121 --metas 20
Import-Csv .\results\par121\por_canal.csv | Format-Table metodo,canal,meta_embb,ttis,violacao_global_tti_pct,global_mbps
~~~

Cada método simula 1.000 TTIs. A primeira chamada pode demorar mais pela compilação do Numba. Confira as duas linhas contra as do pacote. Use o mesmo canal e a mesma meta, pois a média dos 100 canais é uma comparação diferente.

~~~powershell
Import-Csv .\referencia\resultados\por_canal.csv | Where-Object { $_.canal -eq '121' -and $_.meta_embb -eq '20' } | Format-Table metodo,canal,meta_embb,ttis,violacao_global_tti_pct,global_mbps
~~~

Para inspecionar o primeiro TTI (índice 0), execute este exemplo após o par de 20 Mbps/UE. Os vetores seguem a ordem eMBB, URLLC e mMTC. A capacidade considera também PRBs que ficaram sem dados úteis para transmitir.

~~~powershell
@'
import numpy as np
from pathlib import Path
for path in Path("results/par121").glob("*/meta_20/sim_121.npz"):
    with np.load(path, allow_pickle=False) as h:
        t = 0
        print(path.parts[-3], "PRBs", h["rbs_per_slice"][t])
        mask = h["slice_ue_assoc"][t].astype(float)
        print("Capacidade em Mbps/UE", (mask @ h["capacity_bits"][t]) / (250 * mask.sum(1)))
        print("Pacotes completos", mask @ h["pkt_effective_thr"][t])
        if "feasible_count" in h:
            print("Cotas viaveis", h["feasible_count"][t])
            print("Novas falhas de prazo", h["missed_pkts"][t])
'@ | & $py -B -
~~~

## 5. Escolher o tamanho da avaliação

- Para desenvolver a proposta, use novos índices a partir de 191. Por exemplo, `--canais 191 192 --metas 16 20 23`. Os índices 91 a 100 estão reservados.
- Para conferir as posições importadas, use `--canais 71 --metas 20` com o ZIP. Os arquivos em `referencia/posicoes` contêm apenas `posUEs`. Eles não servem como canais offline.
- Para reproduzir as oito metas nos 100 canais, use o comando abaixo somente quando necessário. O lote grava os históricos e pode levar horas. Uma interrupção preserva os arquivos gravados. Para testar um subconjunto novamente, escolha outra pasta e use `--canais` e `--metas`.

~~~powershell
$p = Start-Process -FilePath $py -ArgumentList @('-B','-u','estudo.py','results\campanha01','--todos') -WorkingDirectory $PWD.Path -WindowStyle Hidden -RedirectStandardOutput 'campanha01.log' -RedirectStandardError 'campanha01.err' -PassThru
$p.PriorityClass = 'BelowNormal'
Get-Content .\campanha01.log -Tail 5
~~~

## 6. Treino opcional e testes do código

A reprodução da referência usa o checkpoint escolhido pelo orientador. O comando abaixo inicia um **novo treino** de três épocas e requer as posições dos canais de treino e validação. Um treino independente pode produzir outros pesos. Guarde o novo diretório separado de `referencia`.

~~~powershell
& $py -B -u simu_marl_industrial.py --config industrial_nr273_c_23 --train-output execucoes\treino_novo
~~~

Para testar o código do simulador sem rodar o treinamento, execute `& $py -B -m unittest discover -v`. Os testes que dependem de arquivos opcionais do laboratório podem aparecer como ignorados.
