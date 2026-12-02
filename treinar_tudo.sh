#!/usr/bin/env bash
# Treina vários modelos em sequência e mostra um resumo no final.
#   chmod +x treinar_tudo.sh
#   nohup ./treinar_tudo.sh > logs_geral.txt 2>&1 &     # roda em segundo plano
#   tail -f logs_geral.txt                              # acompanhar
# Para tirar um treino, apague ou comente a linha "run ..." dele.
cd "$(dirname "$0")" || exit 1
source venv/bin/activate || exit 1
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=-1 TF_CPP_MIN_LOG_LEVEL=2   # CPU, sem ruído de CUDA
DATA="dataset datasettemp"
mkdir -p logs models

run() {  # run <nome> <argumentos extras...>
  local nome=$1; shift
  echo "=== [$(date +%H:%M)] iniciando $nome ==="
  python src/train_light.py --data $DATA --out "models/$nome" --batch 32 "$@" 2>&1 \
    | tee "logs/$nome.log" \
    | grep --line-buffered -v -E "TensorSpec|Captures|Endpoint|args_0|Output Type|Saved artifact|^$"
  [ "${PIPESTATUS[0]}" -eq 0 ] && echo "=== [$(date +%H:%M)] $nome OK ===" || echo "=== $nome FALHOU (veja logs/$nome.log) ==="
}

run A_128    --img-size 128 --epochs 30
run B_160    --img-size 160 --epochs 30
run C_128_ft --img-size 128 --epochs 30 --finetune 30 --ft-epochs 8

echo; echo "################ RESUMO ################"
for f in logs/*.log; do
  echo "--- $(basename "$f" .log)"; grep -E "classes \||Keras  ->|TFLite ->" "$f"
done
echo "Para usar o melhor:  cp models/<nome>/pokemon.tflite models/ && cp models/<nome>/class_names.json models/"
