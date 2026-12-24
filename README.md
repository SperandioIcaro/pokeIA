# PokeIA 🔎

IA que descobre **qual Pokémon aparece numa imagem**: foto de arquivo, webcam ou a câmera do celular (pelo app
[PokeApp](https://github.com/SperandioIcaro/PokeApp)). O modelo é pequeno (~2 MB) e roda na CPU, sem GPU.

## Como funciona (resumão)

1. Você coloca as imagens em pastas, uma pasta por Pokémon (`dataset/pikachu/...`).
2. `src/train_light.py` treina uma IA leve: um modelo pronto da Google (MobileNetV3-Small) congelado + uma camada final
   treinada por você. Gira as imagens, muda brilho etc. na hora, então não ocupa disco com cópias.
3. O treino salva `models/pokemon.tflite` (o modelo) e `models/class_names.json` (os nomes).
4. A API (`src/app.py`) ou o `src/predict.py` usam esse modelo para dizer quem é o Pokémon.

```text
dataset/ → train_light.py → models/pokemon.tflite → predict.py (arquivo/webcam)
                                                  → app.py (API) ← PokeApp (celular)
```

## O que vem no GitHub (e o que não vem)

O repositório já traz o **modelo pronto** (`models/pokemon.tflite` e `class_names.json`), então dá para rodar a API sem
treinar nada. Estas coisas **não** vão para o GitHub (estão no `.gitignore`):

| O quê | Por quê |
|---|---|
| `dataset/`, `datasettemp/`, `dataset3d/`, `data/` | imagens de treino: muito grandes |
| `venv/` | ambiente do Python: grande e cada PC tem o seu |
| `models/A_128/`, `models/B_160/` etc., `*.keras`, `*.h5`, `*.pkl` | testes de treino, pesados |
| `logs/`, `logs_geral.txt` | saída dos treinos |
| `.env`, `.qodo/` | configuração local |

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

Se o TensorFlow não instalar, seu Python é novo demais: crie o venv com Python 3.12 (`uv venv --python 3.12`).

## Dataset

Uma pasta por Pokémon, com o nome da PokeAPI (`mr-mime`, `aegislash-blade`). Maiúscula e espaço são ajeitados sozinhos
(`Aipom` vira `aipom`).

```text
dataset/
├── pikachu/   001.png 002.png ...
└── mr-mime/   ...
datasettemp/   (opcional, outro pacote com a mesma estrutura)
```

- Baixar sprites da PokeAPI: `python src/poke_downloader.py`
- Limpar imagens quebradas: `python src/clean_dataset.py`

## Gerar imagens com modelos 3D

Uma página que fotografa os modelos 3D (os mesmos do PokeApp) de vários ângulos, com filtro por geração:

```bash
python src/gerador3d.py        # abre http://localhost:8033, não precisa instalar nada
```

1. Escolha a geração e os Pokémon. O botão **ver** mostra os ângulos antes de gerar.
2. Clique em **Gerar imagens**. Elas vão para `dataset3d/<pokemon>/3d_0001.png`, ou para um `.zip` se preferir.
3. Treine junto com as outras: `python src/train_light.py --data dataset datasettemp dataset3d`

O fundo é transparente de propósito: o treino pinta um fundo de cor diferente a cada vez. As imagens 3D entram só no
treino, nunca na validação, para o acerto medido continuar valendo para imagens de verdade. Elas ajudam a IA a ver o
Pokémon por outros lados, mas não substituem fotos reais.

Precisa de internet para baixar os modelos. São modelos de fãs e pertencem à Nintendo/Game Freak: só para estudo.

## Treinar

```bash
python src/train_light.py --data dataset datasettemp --epochs 30 --batch 32 --img-size 160
```

| Opção | Para quê |
|---|---|
| `--data` | uma ou mais pastas de imagens (pastas com o mesmo nome se juntam) |
| `--img-size` | 160 (padrão), 128 ou 96: menor = mais leve |
| `--epochs` / `--batch` | o treino para sozinho se parar de melhorar; use `--batch 16` se faltar memória |
| `--max-per-class` | limita imagens por Pokémon |
| `--finetune 30` | ajusta mais camadas (mais lento, pouco ganho) |
| `--out pasta` | onde salvar (padrão `models/`) |

Vários treinos de uma vez, cada um numa pasta: `bash treinar_tudo.sh` (resumo no final). Para usar o melhor:

```bash
cp models/B_160/pokemon.tflite models/
cp models/B_160/class_names.json models/
```

Resultados que medimos (1189 classes, ~3 imagens de treino por Pokémon, validação em sprites):

| Modelo | Acerto | Top-3 |
|---|---|---|
| A_128 | 47,5% | 56,9% |
| B_160 | 56,0% | 62,8% |
| C_128_ft | 55,4% | 62,3% |

Com foto de câmera real o acerto tende a ser menor. O que mais ajuda é ter mais imagens por Pokémon.

## Usar

```bash
python src/eval_light.py --data dataset datasettemp   # mede o modelo
python src/predict.py foto.png                        # reconhece arquivos
python src/predict.py --camera                        # webcam (pip install opencv-python)
bash rodar_api.sh                                     # sobe a API na porta 8000
```

A API:

- `GET /health` → `{"ok": true, "classes": 1189}`
- `POST /predict` com `{"image": "<base64>"}` → `{"status": "sucesso" | "incerto", "pokemon": "aipom", "confidence": 0.91, "top": [...]}`

Variáveis opcionais: `PORT` (8000), `MIN_CONFIDENCE` (0.5), `CORS_ORIGINS` (`*`).

Para o celular acessar: mesmo Wi-Fi do PC e porta 8000 liberada no firewall
(`sudo ufw allow from 192.168.15.0/24 to any port 8000 proto tcp`, ajuste a faixa de IP da sua rede).

## Problemas comuns

- **`pip: command not found`** → use o venv (`source venv/bin/activate`).
- **`python main.py` não existe** → agora é `python src/train_light.py`.
- **Faltou runtime do TFLite** → `pip install ai-edge-litert`.
- **Aviso `cuInit ... 303`** → pode ignorar, o treino roda na CPU.
- **Celular não conecta na API** → mesmo Wi-Fi? Firewall liberado? IP certo no `.env` do app?

## Licença

MIT.
