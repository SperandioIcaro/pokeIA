# PokeIA 🔎

IA que descobre **qual Pokémon aparece numa imagem**: foto de arquivo, webcam ou a câmera do celular (pelo app
[PokeApp](https://github.com/SperandioIcaro/PokeApp)). O modelo tem ~95 MB e roda na CPU, sem GPU.

## Como funciona (resumão)

1. Você coloca as imagens em pastas, uma pasta por Pokémon (`dataset/pikachu/...`).
2. `src/train_siglip.py` treina a IA: um modelo pronto do Google (SigLIP), com o final dele e uma camada nova ajustados às
   suas imagens, transformadas na hora em fotos simuladas de celular (tela, carta, reflexo, inclinação).
3. O treino salva `models/pokemon.tflite` (o modelo) e `models/class_names.json` (os nomes).
4. A API (`src/app.py`) ou o `src/predict.py` usam esse modelo para dizer quem é o Pokémon.
5. Antes disso, na câmera do app, um segundo modelo bem menor (`models/finder.tflite`) acha **onde** está o Pokémon na
   imagem. A API recorta aquele pedaço e o app leva a mira até ele, então ninguém precisa centralizar.

```text
dataset/ → train_siglip.py → models/pokemon.tflite → predict.py (arquivo/webcam)
                                                  → app.py (API) ← PokeApp (celular)
```

## O que vem no GitHub (e o que não vem)

O repositório já traz o **modelo pronto** (`models/pokemon.tflite` e `class_names.json`), então dá para rodar a API sem
treinar nada. Estas coisas **não** vão para o GitHub (estão no `.gitignore`):

| O quê | Por quê |
|---|---|
| `dataset/`, `datasettemp/`, `data/`, `*.zip` | imagens de treino: muito grandes |
| `fotos_reais/`, `fotos_reais_outros/` | suas fotos, guardadas pelos botões Acertou/Errou do app |
| `fotos_nuvem/` | fotos do Acertou/Errou baixadas da nuvem |
| `dataset3d/`, `fundos/`, `siglip/` | renders 3D, fotos de fundo e o SigLIP baixado pelo treino |
| `venv/`, `.venv/` | ambiente do Python: grande e cada PC tem o seu |
| `models/A_128/` etc., `models_antes.../`, `*.keras`, `*.h5`, `*.pkl` | testes de treino e modelos antigos, pesados |
| `logs/`, `logs_geral.txt`, `nohup.out` | saída dos treinos |
| `.env`, `kaggle.json`, `.qodo/` | configuração local e chave do Kaggle |

O dataset está aqui: <https://drive.google.com/drive/folders/1M1zAbCHRkCD40-6X3K7v3UMeW7tNLJoh?usp=sharing>

## Instalar

Use sempre um venv (no Arch o `pip` direto é bloqueado):

```bash
git clone git@github.com:SperandioIcaro/pokeIA.git
cd pokeIA
python -m venv venv
source venv/bin/activate

pip install -r requirements-infer.txt   # só rodar o modelo / a API (leve)
pip install -r requirements.txt         # treinar também (traz o TensorFlow)
```

Só quer usar com o app? Instale o `requirements-infer.txt` e rode `MIN_CONFIDENCE=0.6 bash rodar_api.sh`. Ele mostra o
IP do PC, que vai no `.env` do PokeApp.

Se o TensorFlow não instalar, seu Python é novo demais: crie o venv com Python 3.12 (`uv venv --python 3.12`).

## Deixar a API na nuvem

Com o Google Cloud Run, a IA fica sempre disponível em um endereço `https`, sem o PC ligado, e cada push na `main` publica
a versão nova sozinho. O passo a passo e os custos estão em [nuvem/README.md](nuvem/README.md).

## Dataset

Uma pasta por Pokémon, com o nome da PokeAPI (`mr-mime`, `aegislash-blade`). Maiúscula e espaço são ajeitados sozinhos
(`Aipom` vira `aipom`).

```text
dataset/
├── pikachu/   001.png 002.png ...
└── mr-mime/   ...
datasettemp/   (opcional, outro pacote com a mesma estrutura)
```

- Baixar sprites da PokeAPI: `python src/poke_downloader.py`. Ele completa as pastas que já existem em `dataset/`; com a
  pasta vazia, baixa só 10 Pokémon de exemplo.
- Limpar o `dataset/`: `python src/clean_dataset.py`. **Apaga** as imagens quebradas e os arquivos ocultos.

## Treinar

Treino forte (o do modelo atual). Precisa de uma pasta com fotos quaisquer, sem Pokémon, para usar de fundo, e baixa
~760 MB na primeira vez. Precisa de GPU: numa CPU leva dias.
O jeito mais fácil é o notebook do Kaggle, que faz tudo sozinho. Com uma GPU no PC:

```bash
python src/train_siglip.py --data dataset datasettemp --fundos fundos --geracoes 1 2 3 4 5 6 7 8 9
```

| Opção | Para quê |
|---|---|
| `--data` | uma ou mais pastas de imagens (pastas com o mesmo nome se juntam). Junte `fotos_reais` quando tiver |
| `--fundos` | pasta com fotos de fundo (pelo menos 20) |
| `--geracoes` | só essas gerações; sem isso, todas as pastas |
| `--vistas` | fotos simuladas de cada Pokémon no ajuste fino (padrão 400) |
| `--horas` | para e guarda o andamento depois desse tempo |
| `--partes` | pasta do andamento (padrão `treino_parcial/`): rode o mesmo comando para continuar |
| `--out pasta` | onde salvar (padrão `models/`, por cima do atual: guarde uma cópia antes) |

O modelo atual conhece os 1.025 Pokémon, da 1ª à 9ª geração. Resultados:

| Teste | Modelo anterior (649) | Modelo atual (1.025) |
|---|---|---|
| 19 fotos reais de tela de PC (só 1ª geração) | 19 de 19 | 19 de 19 |
| Fotos simuladas, gerações 1 a 5 | 87% | 96% |
| Fotos simuladas, gerações 6 a 9 | não conhecia | 96% |

As fotos simuladas são 2 por Pokémon (tela e carta), com imagens dos jogos do Switch que nenhum dos dois viu no treino.
Com `MIN_CONFIDENCE=0.6`, o modelo atual responde em 95% delas e acerta 99% dessas.

São ~35 ms por imagem na CPU. O SigLIP B/16 é do Google, com licença Apache 2.0.

O GitHub recusa arquivos acima de 100 MB: confira o tamanho de `pokemon.tflite` antes do commit.

O localizador (`finder.tflite`) só precisa de treino novo se estiver errando o lugar do Pokémon. Ele não depende da lista
de Pokémon conhecidos: `python src/train_finder.py --data dataset3d --fundos fundos`.

Treino leve (modelo de ~2 MB, bem menos preciso): `python src/train_light.py --data dataset datasettemp`, ou vários de
uma vez com `bash treinar_tudo.sh`.

## Usar

```bash
python src/eval_light.py --data dataset datasettemp --geracoes 1 2 3 4 5 6 7 8 9   # mede o modelo
python src/predict.py foto.png                        # reconhece arquivos
python src/predict.py --camera                        # webcam (pip install opencv-python)
MIN_CONFIDENCE=0.6 bash rodar_api.sh                  # sobe a API na porta 8000
```

A API:

- `GET /health` → `{"ok": true, "classes": 1025}` (quantos Pokémon o modelo conhece)
- `POST /predict` com `{"image": "<base64>"}` → `{"status": "sucesso" | "incerto", "pokemon": "aipom", "confidence": 0.91, "top": [...]}`.
  Com `"find": true` no pedido, acha o Pokémon antes e devolve também `"found": {"crop", "outline", "details"}` (de 0 a 1
  na imagem) ou `null` se não achou
- `GET /labels` → `{"labels": ["abra", ...]}` (os nomes que o modelo conhece)
- `POST /feedback` com `{"image", "correct", "predicted", "confidence"}` → guarda a foto (veja abaixo)

Variáveis opcionais: `PORT` (8000), `MIN_CONFIDENCE` (0.5; recomendado 0.6), `CORS_ORIGINS` (`*`),
`LIMITE_POR_MINUTO` (pedidos de cada IP; 0 = sem limite) e `FOTOS_BUCKET` (guarda as fotos no Google Cloud Storage).

Para o celular acessar: mesmo Wi-Fi do PC e porta 8000 liberada no firewall
(`sudo ufw allow from 192.168.15.0/24 to any port 8000 proto tcp`, ajuste a faixa de IP da sua rede).

## Ensinar com o uso (Acertou / Errou)

No resultado do PokeApp, toque em **ACERTOU** ou em **ERROU** e diga qual era. A API guarda a foto no PC, exatamente como
a IA a recebeu, na pasta do Pokémon certo:

```text
fotos_reais/
├── registro.jsonl   o palpite, a confiança e a resposta certa de cada foto
└── pikachu/         real_20261225-101500_3f9a1c22b0de.jpg ...
```

A IA **não muda na hora**: ela aprende quando essas fotos entram em um treino novo.

- Respondeu errado? Toque em **MUDAR RESPOSTA** no app, ou mova/apague o arquivo na pasta.
- A IA ainda não conhece o Pokémon certo? A foto vai para `fotos_reais_outros/`, fora do treino e do placar. Quando for
  treinar essa geração, mova a pasta dele para `fotos_reais/`.
- Para guardar em outro lugar, use `FOTOS_DIR=/caminho`.
- Com a API na nuvem, as fotos ficam em um bucket particular: `nuvem/baixar_fotos.sh` traz tudo para o PC.

## Estrutura

```text
models/                  o modelo em uso: pokemon.tflite, class_names.json e finder.tflite
src/app.py               API usada pelo PokeApp
src/feedback.py          guarda as fotos do Acertou / Errou
src/limite.py            limite de pedidos por minuto, usado na nuvem
nuvem/                   publicar no Google Cloud Run (com o Dockerfile e o cloudbuild.yaml)
src/classifier.py        carrega o modelo e dá os palpites
src/finder.py            acha onde está o Pokémon na imagem
src/predict.py           reconhece arquivos ou a webcam, pelo terminal
src/train_siglip.py      treino forte (o do modelo atual)
src/train_finder.py      treino do localizador
src/train_light.py       treino leve; treinar_tudo.sh roda vários
src/eval_light.py        mede o acerto de um modelo
src/poke_downloader.py   baixa sprites da PokeAPI
src/clean_dataset.py     limpa as imagens quebradas
src/common.py            funções usadas pelos outros arquivos
```

## Problemas comuns

- **`pip: command not found`** → use o venv (`source venv/bin/activate`).
- **`python main.py` não existe** → agora é `python src/train_siglip.py` (ou `src/train_light.py`, o leve).
- **Faltou runtime do TFLite** → `pip install ai-edge-litert`.
- **Aviso `cuInit ... 303`** → pode ignorar, o treino roda na CPU.
- **Celular não conecta na API** → mesmo Wi-Fi? Firewall liberado? IP certo no `.env` do app?

## Licença

MIT.
