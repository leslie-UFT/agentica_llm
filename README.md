# Agente redator de ETP e TR

Protótipo de agente único baseado em LLM para apoiar o planejamento de contratações públicas. Recebe uma demanda, pesquisa materiais e preços públicos, consulta documentos externos e produz uma prévia ou minuta de Estudo Técnico Preliminar (ETP) e/ou Termo de Referência (TR).

Este README descreve **`Agent_one_ETP_TR_CATMAT.ipynb`** é uma versão relacionada cuja indexação usa TF-IDF em memória. As instruções sobre ChromaDB e embeddings deste documento se aplicam à versão Chroma.

> As peças são sugestões para revisão. O agente não substitui a pesquisa de preços formal, a conferência dos fatos, a avaliação técnica ou a análise jurídica do órgão.

## Problema e abordagem

Uma demanda de contratação pode chegar com informações incompletas. Elaborar ETP e TR exige identificar lacunas, consultar fontes pertinentes, conferir quantitativos e preços e manter coerência entre as peças.

O notebook utiliza um único agente que toma decisões em um ciclo inspirado em ReAct. A cada rodada, o modelo escolhe uma ação permitida, recebe a observação da ferramenta e decide o próximo passo. Cálculos, validações e limites são executados por código determinístico. As propostas de texto e a escolha de consultas dependem do LLM e dos dados disponíveis.

## Fluxo resumido

1. Preparar o ambiente e importar documentos externos.
2. Escolher se deseja aplicar OCR, extrair textos e indexar os trechos no ChromaDB.
3. Informar material e quantidade, consultar candidatos CATMAT e selecionar um código.
4. Conferir o PDM, a descrição, as referências de preço e a prévia do objeto.
5. Executar os testes de comportamento.
6. Selecionar um caso e um provedor LLM para gerar ou revisar a minuta.
7. Conferir pendências e evidências e, se desejado, exportar as peças.

## Requisitos

- Google Colab com Python 3 com versão de execução 2026.01. O notebook também prevê uso local em Jupyter e VS Code, utilizando LMStudio com modelos locais como qwen/qwen3.5-9b, qwen3-vl-8b-instruct, google/gemma-4-12b-qat (Testado com GPU NVIDIA RTX PRO 1000 Blackwell Generation Laptop com 8GB VRAM).
- Internet para instalar bibliotecas, baixar o modelo de embeddings na primeira execução e acessar as fontes e APIs externas selecionadas.
- Uma chave do provedor LLM escolhido para a execução remota. O LM Studio pode ser usado localmente com servidor próprio.
- Documentos externos pertinentes. Os documentos do índice são baixados ou enviados pelo usuário.

As dependências são instaladas na primeira célula. Entre elas estão ChromaDB, Sentence Transformers, MCP, FastAPI, Pydantic, PDFium e RapidOCR. Se o Colab solicitar reinicialização após a instalação, reinicie o ambiente e execute as células novamente em ordem. A GPU é opcional. O código seleciona CUDA para os embeddings quando disponível, enquanto o OCR configurado utiliza CPU.

## Executar no Google Colab

1. Abra `Agent_one_ETP_TR_CATMAT.ipynb` no Colab.
2. Em **Secrets**, cadastre e autorize a chave do provedor remoto que deseja usar.
3. Execute as células em ordem. Na seção de importação, escolha as fontes e envie os documentos necessários.
4. Na indexação, responda **S** ou **N** à pergunta sobre OCR.
5. Verifique o inventário de arquivos, os avisos de leitura e a quantidade de trechos na coleção do ChromaDB.
6. Preencha o nome, a quantidade e a unidade na seção 8.1. Escolha um código retornado na seção 8.2 e confira os dados na seção 8.3.
7. Execute os testes da seção 9. Na seção 10, escolha o caso, o provedor e o modelo.
8. Revise a prévia, o resultado do agente, as pendências e as fontes. Para gerar um ZIP, confira a opção `EXPORTAR` na seção 11.

O notebook contém uma célula adicional de download do GitHub configurada com nomes de repositório e arquivos específicos. **Revise essa célula antes de executá-la.** Ela grava em `/content/documents/etp_tr`, enquanto o índice usa `BASE/documentos/etp_tr`, normalmente `/content/documentos/etp_tr` no Colab. Para usar os arquivos baixados, copie-os para as categorias da pasta efetivamente exibida na preparação ou ajuste a célula de download. A importação por fontes oficiais e upload fica na célula seguinte.

### Chaves e Secrets

| Provedor | Nome da chave |
|---|---|
| Gemini | `GEMINI_API_KEY` |
| Groq | `GROQ_API_KEY` |
| OpenAI | `OPENAI_API_KEY` |
| LM Studio, se configurado para exigir autenticação | `LMSTUDIO_API_KEY` |

A configuração procura a chave em Secrets do Colab, depois em variáveis de ambiente e, por fim, no arquivo `.env`. Se não encontrar a chave de um provedor remoto, solicita entrada oculta. A execução pede autorização antes de enviar dados administrativos e trechos recuperados ao provedor remoto.

O token `HF_TOKEN` pode ser usado para autenticar o download do modelo no Hugging Face. **O notebook descrito não possui uma célula específica para ler esse segredo.** Se quiser utilizá-lo no Colab, cadastre `HF_TOKEN` em Secrets e execute esta célula antes da primeira importação de `sentence_transformers`:

```python
import os
from google.colab import userdata

os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN").strip()
print("Token do Hugging Face configurado.")
```

Se o modelo já tiver sido importado, reinicie o ambiente e execute essa célula antes da preparação. O token é opcional para o modelo público, sujeito às condições de acesso do serviço. Não inclua valores de chaves em arquivos compartilhados.

### LM Studio

Inicie o servidor do LM Studio e carregue um modelo de conversa. O endereço padrão é `http://127.0.0.1:1234/v1`. O notebook consulta os modelos disponíveis e permite selecionar um deles.

Em um Colab hospedado, `127.0.0.1` representa o próprio ambiente do Colab. Para usar o LM Studio instalado no computador sem configurar uma conexão de rede entre os ambientes, execute o notebook localmente. O tempo de espera é configurado por `LMSTUDIO_TIMEOUT`.

## Documentos e RAG

A pasta-base é `BASE/documentos/etp_tr`, com as seguintes categorias.

| Categoria | Conteúdo esperado |
|---|---|
| `modelos_branco` | Formulários modelos de ETP e TR |
| `modelos_oficiais` | Modelos publicados por órgãos oficiais |
| `modelos_preenchidos` | ETP e TR anteriores autorizados para consulta |
| `leis_normas` | Leis, regulamentos e instruções aplicáveis |
| `especificacoes` | Datasheets e manuais do objeto |
| `revisao` | Guias de redação e glossários |

A célula de coleta aceita upload por categoria e URLs configuradas, além de tentar obter fontes públicas. Os formatos previstos são PDF, DOCX, HTML, TXT e Markdown. Confira o inventário após a leitura. PDFs protegidos, corrompidos ou com imagens podem exigir outra cópia ou OCR.

O RAG divide o texto extraído em trechos e gera embeddings com `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. O ChromaDB armazena vetores, textos e metadados de origem. As consultas permitem filtrar categoria e arquivo, preservando a referência para conferência.

O banco é salvo por padrão em `BASE/chroma_etp_tr`. No Colab, essa pasta pertence ao ambiente temporário. Para persistir entre sessões, monte o Google Drive e ajuste `PASTA_VETORES` na célula de indexação. Uma alteração no conjunto de trechos ou no nome do modelo produz uma nova coleção. Coleções anteriores não são removidas automaticamente.

A indexação depende do texto que foi efetivamente extraído. Revise os avisos e o OCR. O modelo de embeddings possui limite de tokens e pode truncar trechos longos. A recuperação semântica também não garante pertinência jurídica ou técnica.

## Pesquisa de material e preços

A FastAPI executa dentro do notebook, usando transporte ASGI, sem exigir um servidor separado. A rota interna `/search` consulta a busca textual da LicitaAI. A rota `/material/{codigo}` consulta o catálogo e as compras públicas do Compras.gov.br.

Na seção 8.1, informe `NOME_ITEM`, `QUANTIDADE` e `UNIDADE`. Em 8.2, escolha um `CODIGO_ITEM` entre os candidatos e examine a descrição completa. A consulta de preços considera código, unidade, data e registros de compras distintas, conforme os filtros implementados. A mediana e o total são calculados quando houver pelo menos três referências distintas. Esse mínimo é um controle desta implementação.

O responsável deve conferir se as compras são comparáveis quanto a especificação, unidade, escala, local, data, frete e condições. Marque `CONFIRMAR_COMPARABILIDADE` somente após essa análise. Na versão descrita, esse campo está inicialmente como `True`, por isso é necessário verificá-lo antes de usar o resultado.

A análise de cota e exclusividade é uma triagem. O percentual é fornecido pelo responsável e as regras e os limites devem ser conferidos na data da contratação. O notebook pede parâmetros adicionais para datas a partir de 2027.

## Ferramentas do agente

| Ferramenta MCP | Função |
|---|---|
| `conferir_catalogo` | Conferir CATMAT, PDM, quantidade e referências de preços |
| `buscar_base_legal` | Pesquisar trechos da base externa por categoria |
| `listar_campos_obrigatorios` | Apresentar o checklist para a peça e o objeto |
| `verificar_lacunas` | Identificar dados ausentes |
| `calcular_estimativa` | Calcular mediana, subtotais, total e triagem de cotas |
| `redigir_secao` | Montar seções com dados e evidências disponíveis |
| `validar_documento` | Verificar campos, coerência, marcas e revisão ortográfica |

As entradas e observações são validadas com Pydantic. O agente registra ações e observações, limita rodadas e trata repetição, erros de ferramentas e falhas de resposta do modelo. O resultado pode ser `parcial` ou `completo`. Completo significa aprovação nos controles implementados, e ainda exige conferência humana.

Os modelos preenchidos podem apoiar sugestões quando forem identificados como compatíveis com o objeto. As propostas ficam sujeitas à confirmação. Informações administrativas de outro processo não devem ser aceitas automaticamente.

## Casos e parâmetros

Na seção 10, `CASO` aceita `CATMAT`, `ensaio TIC`, `dados incompletos`, `pergunta`, `pedido livre`, `minha demanda` ou `JSON`. Para manter a prévia sem solicitar inferência, digite `sair` na seleção de provedor.

Em `minha demanda`, `itens` deve conter **objetos**, não apenas nomes em texto. O valor `itens=['notebook']` presente na versão descrita não atende ao esquema `Item`. Edite-o com dados confirmados, por exemplo:

```python
MINHA_DEMANDA["itens"] = [
    {
        "descricao": "Notebook",
        "quantidade": 40,
        "unidade": "UN",
        "precos": []  # Inserir referências reais com fonte, data e valor.
    }
]
```

O exemplo de quantidade é apenas ilustrativo. A ausência de preços deve gerar pendência. O JSON deve seguir os mesmos campos aceitos pelos modelos Pydantic do notebook.

Parâmetros de execução, incluindo `MAX_PASSOS`, `TENTATIVAS`, `TOKENS_DECISAO`, `LIMITE_TOKENS`, `API_TIMEOUT` e `LMSTUDIO_TIMEOUT`, ficam na preparação. O anexo usa `MAX_PASSOS = 10` e `TENTATIVAS = 1`. Com uma tentativa, não há repetição adicional da chamada ao LLM. Os testes de truncamento usam configuração simulada própria.

## Testes e evidências

A seção 9 verifica seleção de ferramentas, ausência de dados, limites, falha e reformulação, entrada inválida, pedido fora do escopo, conclusão e prevenção de repetição. Também há testes para FastAPI, amostra de preços e resposta truncada.

Os testes de comportamento utilizam decisões programadas e respostas simuladas. Eles exercitam o fluxo controlado, mas não comprovam por si só que um LLM real escolherá boas ações. Para a apresentação, execute também um caso com o provedor escolhido e confira o traço, as fontes, as pendências e a saída.

A versão Chroma foi entregue sem comprovação de execução completa com ChromaDB e embeddings reais no Colab. A célula de indexação contém verificações de contagem, leitura e recuperação filtrada para serem executadas no ambiente. Avalie também se os trechos recuperados são pertinentes.

## Exportação e limitações

Com `EXPORTAR = True`, a seção 11 cria um arquivo ZIP contendo `registro.json`, `minutas.md` e um DOCX por peça disponível. O registro pode conter informações administrativas, trechos recuperados e o histórico de ações. Guarde e compartilhe os arquivos conforme as regras do órgão.

- `completo` não equivale a aprovação jurídica ou autorização da contratação.
- A pesquisa automática produz uma amostra inicial, sem corrigir preços automaticamente pela inflação.
- A conferência de marca, ortografia e coerência cobre apenas os controles implementados.
- O notebook gera documentos próprios. Ele consulta modelos, mas não reproduz automaticamente o layout do formulário enviado.
- A qualidade da saída depende da extração dos documentos, dos dados fornecidos, das fontes acessíveis e do modelo escolhido.
