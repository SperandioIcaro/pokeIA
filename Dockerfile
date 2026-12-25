# Imagem da API para o Google Cloud Run (veja nuvem/README.md). No PC, continue usando o rodar_api.sh.
FROM python:3.12-slim

WORKDIR /app
COPY nuvem/requirements.txt nuvem/requirements.txt
RUN pip install --no-cache-dir -r nuvem/requirements.txt

COPY models/ models/
COPY src/ src/

WORKDIR /app/src
# Carrega os modelos e faz um palpite. Se o modelo e os nomes não combinarem, a publicação para aqui
# e a versão que já está no ar continua funcionando.
RUN python -c "from PIL import Image; from classifier import Classifier; from finder import Finder; import app; i = Image.new('RGB', (64, 64)); print(Classifier().predict(i), Finder().find(i))" \
 && useradd --no-create-home api
USER api

CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-8080}"]
