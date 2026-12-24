# Gerador industrial Sionna

O [guia do cenário C](../GUIA_DE_USO.md) instala este ambiente em Python 3.11, separado do simulador em Python 3.10. Para a comparação, [estudo.py](../estudo.py) pede um canal por vez ao processo [worker.py](worker.py). A matriz em memória é usada pelos dois métodos. Não é necessário gravar arquivos de canais.

O perfil InF-DH usa um galpão de 68,4 × 13,2 m, teto modelado a 10 m, usuários a 1,5 m e velocidade de 3 km/h. A estação opera em 6 GHz. A [grade](grade.py) usa 273 PRBs em 100 MHz. O índice e a semente mestre 10 determinam a realização. Em 71 a 80, as posições vêm de `referencia/posicoes`. Em 101 a 190 são sorteadas uniformemente. Os arquivos pequenos de posições contêm a matriz `posUEs` de dimensões 3 × 100, sem coeficientes de propagação.

Para um teste opcional do gerador, na pasta `nr273` execute

~~~powershell
$gerador = (Resolve-Path .\gerador_sionna\.venv\Scripts\python.exe).Path
& $gerador -B -m unittest discover -s gerador_sionna -p test_gerador.py
~~~

Para gerar um arquivo offline de desenvolvimento com posições uniformes, o comando a seguir usa uma pasta nova. Cada matriz de 273 PRBs ocupa cerca de 875 MB. Mantenha os canais fora do Git.

~~~powershell
& $gerador -B .\gerador_sionna\gerar.py --saida .\canais_sionna --grade nr273 --cenario DH --inicio 191 --quantidade 1 --seed 10
~~~

A opção `--posicoes` permite reutilizar a variável `posUEs` de um arquivo `sim_N.mat` em outra pasta. Não misture as grades `legacy100` e `nr273` em um mesmo diretório. O parâmetro `--bloco` controla o tamanho dos blocos usados no processamento do canal. Mantenha o padrão da campanha para conferir resultados.
