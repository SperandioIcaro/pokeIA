#!/usr/bin/env bash
# Tira do repositório o que é lixo ou não deve ir para o GitHub.
# Rode DENTRO da pasta do pokeIA, depois de copiar o .gitignore e o README novos:
#   bash limpar-pokeIA.sh
set -e
[ -d .git ] || { echo "Rode dentro da pasta do pokeIA (precisa ter .git)."; exit 1; }

LIXO=(
  predict.py src/main.py src/cross_validation.py            # scripts antigos (trocados por src/train_light.py)
  pokemon_model.h5 pokemon_model.keras pokemon_identifier.keras best_model.keras
  fold_1_model.keras fold_2_model.keras fold_3_model.keras fold_4_model.keras
  history.pkl training_history.pkl                          # modelos e históricos antigos
  package-lock.json yarn.lock .gitattributes                # não é projeto Node / LFS sem uso
  HEAD config description hooks info .qodo                  # arquivos internos do git e da IDE commitados por engano
  logs logs_geral.txt gitignore-adicionar.txt               # saídas de treino
)

echo "Vou apagar (só os que existirem):"
for f in "${LIXO[@]}"; do [ -e "$f" ] && echo "  - $f"; done
echo
echo "NÃO mexo em: dataset/ datasettemp/ venv/ models/ (continuam no seu PC; o .gitignore cuida deles)."
read -r -p "Continuar? [s/N] " r
[ "$r" = "s" ] || { echo "Cancelado."; exit 0; }

for f in "${LIXO[@]}"; do
  git rm -r -q --cached --ignore-unmatch -- "$f" 2>/dev/null || true
  rm -rf -- "$f"
done

git add -A
echo
echo "Pronto. Confira o que vai no commit:"
git status --short
echo
echo "Se estiver certo:  git commit -m 'limpa o repositório'  e depois  git push"
