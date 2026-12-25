#!/usr/bin/env bash
# Prepara o Google Cloud para a API do pokeIA. Rode no Cloud Shell, com o projeto já escolhido:
#   bash nuvem/configurar.sh
# Pode rodar de novo quando quiser: ele aproveita o que já existe.
set -euo pipefail

REGIAO=us-east1   # região com cota grátis de armazenamento; se mudar, mude também no cloudbuild.yaml
SERVICO=pokeia
ALERTA=5          # avisa por e-mail quando o gasto do mês chegar a 50% e 100% deste valor (na moeda da conta)

PROJETO=$(gcloud config get-value project 2>/dev/null)
if [ -z "$PROJETO" ] || [ "$PROJETO" = "(unset)" ]; then
  echo "Escolha o projeto antes: gcloud config set project ID_DO_PROJETO"; exit 1
fi
CONTA=$(gcloud billing projects describe "$PROJETO" --format='value(billingAccountName)')
if [ -z "$CONTA" ]; then
  echo "O projeto $PROJETO não tem conta de faturamento. Vincule em https://console.cloud.google.com/billing/projects"; exit 1
fi
FOTOS="$PROJETO-pokeia-fotos"
API="pokeia-api@$PROJETO.iam.gserviceaccount.com"        # identidade da API: só mexe na pasta das fotos
BUILD="pokeia-build@$PROJETO.iam.gserviceaccount.com"    # identidade de quem publica as atualizações

# Uma conta de serviço recém-criada leva alguns segundos para aparecer nos outros serviços.
tentar() {
  for _ in 1 2 3 4 5; do "$@" >/dev/null && return 0; sleep 8; done
  echo "Falhou: $*"; return 1
}

echo ">> 1/6 Ligando os serviços do Google (demora um pouco)"
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
  storage.googleapis.com iam.googleapis.com secretmanager.googleapis.com billingbudgets.googleapis.com

echo ">> 2/6 Alerta de gasto"
if [ -n "$(gcloud billing budgets list --billing-account="${CONTA#billingAccounts/}" --filter='displayName=pokeIA' --format='value(name)' 2>/dev/null)" ]; then
  echo "   já existe"
elif ! gcloud billing budgets create --billing-account="${CONTA#billingAccounts/}" --display-name=pokeIA \
    --budget-amount="$ALERTA" --filter-projects="projects/$PROJETO" \
    --threshold-rule=percent=0.5 --threshold-rule=percent=1.0 >/dev/null; then
  echo "   NÃO CRIADO. Crie à mão em https://console.cloud.google.com/billing/budgets"
fi

echo ">> 3/6 Lugar das imagens da API (guarda só as 2 últimas)"
gcloud artifacts repositories describe pokeia --location="$REGIAO" >/dev/null 2>&1 ||
  gcloud artifacts repositories create pokeia --location="$REGIAO" --repository-format=docker
LIMPEZA=$(mktemp)
cat > "$LIMPEZA" <<'JSON'
[
  {"name": "apagar-antigas", "action": {"type": "Delete"}, "condition": {"tagState": "any"}},
  {"name": "guardar-2", "action": {"type": "Keep"}, "mostRecentVersions": {"keepCount": 2}}
]
JSON
gcloud artifacts repositories set-cleanup-policies pokeia --location="$REGIAO" --policy="$LIMPEZA" --no-dry-run >/dev/null

echo ">> 4/6 Pasta das fotos do Acertou/Errou (particular)"
gcloud storage buckets describe "gs://$FOTOS" >/dev/null 2>&1 ||
  gcloud storage buckets create "gs://$FOTOS" --location="$REGIAO" --uniform-bucket-level-access \
    --public-access-prevention --soft-delete-duration=0

echo ">> 5/6 Permissões"
for c in pokeia-api pokeia-build; do
  gcloud iam service-accounts describe "$c@$PROJETO.iam.gserviceaccount.com" >/dev/null 2>&1 ||
    gcloud iam service-accounts create "$c" >/dev/null
done
tentar gcloud storage buckets add-iam-policy-binding "gs://$FOTOS" --member="serviceAccount:$API" --role=roles/storage.objectUser
tentar gcloud artifacts repositories add-iam-policy-binding pokeia --location="$REGIAO" --member="serviceAccount:$BUILD" --role=roles/artifactregistry.writer
tentar gcloud iam service-accounts add-iam-policy-binding "$API" --member="serviceAccount:$BUILD" --role=roles/iam.serviceAccountUser
for r in roles/run.developer roles/logging.logWriter; do
  tentar gcloud projects add-iam-policy-binding "$PROJETO" --member="serviceAccount:$BUILD" --role="$r" --condition=None
done

echo ">> 6/6 Criando o serviço"
IMAGEM=$(gcloud run services describe "$SERVICO" --region="$REGIAO" --format='value(spec.template.spec.containers[0].image)' 2>/dev/null || true)
# Na primeira vez entra uma página de exemplo do Google; o primeiro push (ou "Executar") põe a IA no lugar.
# --max-instances=1 é o teto de gasto: nunca há mais de uma máquina ligada. Sem uso, ela desliga sozinha.
gcloud run deploy "$SERVICO" --region="$REGIAO" --image="${IMAGEM:-us-docker.pkg.dev/cloudrun/container/hello}" \
  --service-account="$API" --allow-unauthenticated \
  --cpu=1 --memory=1Gi --cpu-throttling --cpu-boost --min-instances=0 --max-instances=1 --concurrency=20 --timeout=30 \
  --set-env-vars="MIN_CONFIDENCE=0.6,FOTOS_BUCKET=$FOTOS,LIMITE_POR_MINUTO=300,TZ=America/Sao_Paulo"

echo
echo "Pronto. Endereço da IA (vai no src/config.ts do PokeApp):"
gcloud run services describe "$SERVICO" --region="$REGIAO" --format='value(status.url)'
echo "Agora ligue o GitHub: passo 3 do nuvem/README.md"
