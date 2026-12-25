#!/usr/bin/env bash
# Junta as fotos do Acertou/Errou guardadas na nuvem em um zip e baixa para o PC. Rode no Cloud Shell:
#   bash nuvem/baixar_fotos.sh
# No PC, extraia dentro da pasta do pokeIA: as fotos vão para fotos_nuvem/ e não se misturam com fotos_reais/.
set -euo pipefail
PROJETO=$(gcloud config get-value project 2>/dev/null)
cd "$(mktemp -d)"
mkdir fotos_nuvem
gcloud storage cp -r "gs://$PROJETO-pokeia-fotos/*" fotos_nuvem/
zip -qr fotos_nuvem.zip fotos_nuvem
cloudshell download fotos_nuvem.zip
