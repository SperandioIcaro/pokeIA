# pokeIA na nuvem (Google Cloud Run) ☁️

A API fica sempre disponível em um endereço `https://...run.app`, e cada `git push` na `main` publica a versão nova
sozinho, em alguns minutos. Se a versão nova estiver quebrada, a publicação para e a que está no ar continua.

Sem uso, a máquina desliga e não gasta nada. A primeira leitura depois disso demora alguns segundos a mais.

## Quanto custa

| O quê | Grátis por mês | Quanto a API usa |
|---|---|---|
| Processamento (Cloud Run) | 180 mil segundos de CPU | ~50 horas de câmera aberta |
| Imagens da API (Artifact Registry) | 0,5 GB | ~0,4 GB (só as 2 últimas ficam) |
| Publicações (Cloud Build) | 2.500 minutos | alguns minutos por push |
| Fotos do Acertou/Errou (Cloud Storage) | 5 GB e 5 mil gravações | ~2.500 respostas |

Preços de dezembro de 2026: [cota grátis](https://docs.cloud.google.com/free/docs/free-cloud-features),
[Cloud Run](https://cloud.google.com/run/pricing). O tráfego da resposta para o Brasil não está na cota, mas cada
resposta tem menos de 1 KB: são centavos.

As proteções contra conta alta:

- **Conta nova do Google Cloud:** US$ 300 de crédito por 90 dias. Nesse período nada é cobrado, e a cobrança só começa
  se você ativar a conta paga. **Se não ativar até o fim, a API sai do ar.**
- **Limite de gasto (passo 4):** o Google pausa a API quando o valor é atingido. É a proteção principal.
- **Uma máquina só** e no máximo 300 leituras por minuto de cada IP, porque o endereço é público.
- **Alerta por e-mail** do projeto inteiro. Ele só avisa, não bloqueia.

## Colocar no ar (uma vez só)

Antes: o `Dockerfile`, o `cloudbuild.yaml` e a pasta `nuvem/` precisam estar na `main` do GitHub.

### 1. Criar o projeto

1. Entre em <https://console.cloud.google.com> e ative o teste grátis (pede cartão para confirmar a identidade).
2. Crie um projeto em <https://console.cloud.google.com/projectcreate>, por exemplo `pokeia`, e deixe-o selecionado.

### 2. Preparar tudo com o script

Abra o Cloud Shell (ícone `>_` no alto do console) e rode:

```bash
gcloud config set project ID_DO_PROJETO    # o ID aparece na tela inicial do projeto
git clone --depth 1 https://github.com/SperandioIcaro/pokeIA.git
cd pokeIA
bash nuvem/configurar.sh
```

No fim ele mostra o **endereço da IA**. Guarde: ele vai no PokeApp. Por enquanto abre uma página de exemplo do Google.

### 3. Ligar o GitHub

1. Em <https://console.cloud.google.com/cloud-build/repositories/2nd-gen>, clique em **Criar conexão de host**: GitHub,
   região `us-east1`, nome `github`. Autorize e dê acesso só ao `pokeIA`.
2. Na mesma tela, **Vincular repositório**: escolha a conexão e o `pokeIA`.
3. Em <https://console.cloud.google.com/cloud-build/triggers>, clique em **Criar gatilho**:

| Campo | Valor |
|---|---|
| Nome | `pokeia-main` |
| Região | `us-east1` |
| Evento | Push em uma ramificação |
| Repositório | 2ª geração, `pokeIA` |
| Ramificação | `^main$` |
| Configuração | Arquivo de configuração do Cloud Build, local: `cloudbuild.yaml` |
| Conta de serviço | `pokeia-build@...` |

4. Na lista de gatilhos, clique em **Executar** para publicar a primeira vez.
5. Quando terminar, abra `https://ENDEREÇO/health`. Tem que aparecer `{"ok":true,"classes":1025}`.

Daqui para a frente, basta dar `git push` na `main`.

### 4. Limite de gasto

Em <https://console.cloud.google.com/billing/budgets>, **Criar orçamento** com **aplicação de limite de gastos** (*Spend
cap enforcement*): escolha o projeto, o serviço **Cloud Run** e um valor de cerca de **R$ 30**. O limite conta o preço
cheio, sem descontar a cota grátis, e R$ 30 é mais ou menos o tamanho dela. Pode passar um pouco antes de pausar, e a API
volta sozinha no mês seguinte.

## Dia a dia

- **Ver se publicou:** <https://console.cloud.google.com/cloud-build/builds>.
- **Desfazer uma versão ruim:** `git revert HEAD` e `git push`.
- **Baixar as fotos do Acertou/Errou:** no Cloud Shell, dentro de `pokeIA`, rode `bash nuvem/baixar_fotos.sh`. Extraia o
  zip na pasta do pokeIA do PC e treine com `--data dataset fotos_reais fotos_nuvem/fotos_reais`.
- **Mudar memória, confiança ou limites:** edite o `configurar.sh` e rode de novo no Cloud Shell.
- **Desligar tudo:** apague o projeto em <https://console.cloud.google.com/iam-admin/settings>. As fotos somem junto.
