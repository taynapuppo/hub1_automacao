
# Chatbot Águia Sistemas

Este repositório contém um chatbot desenvolvido com integração ao banco de dados da empresa Águia Sistemas, utilizando modelos LLM via API OpenAI e estruturado com o LlamaIndex.

## Requisitos

- Python 3.8+
- Docker
- DBeaver
- Conta na OpenAI com chave de API

---

## Instalação e Configuração

### 1. Banco de Dados

O banco de dados utilizado é o **PostgreSQL**, rodando via Docker e gerenciado via DBeaver. Os dados foram fornecidos em arquivos `.csv`.

#### Passos:

1. **Instale o Docker**  
   [Guia oficial de instalação](https://docs.docker.com/engine/install/ubuntu/)

2. **Instale o DBeaver**  
   [Download aqui](https://dbeaver.io/download/)

3. **Crie o banco de dados com Docker**  
   Execute no terminal, substituindo os valores entre `<>`:

   ```bash
   docker run --name <nome-container> \
     -e POSTGRES_PASSWORD=<senha> \
     -e POSTGRES_USER=<usuario> \
     -e POSTGRES_DB=<nome-db> \
     -p 5432:5432 \
     -d postgres:latest
   ```

4. **Configure a conexão no DBeaver**  
   - Abra o DBeaver e escolha PostgreSQL como gerenciador.
   - Insira as credenciais utilizadas no passo anterior.

5. **Importe os dados**  
   - Importe o arquivo `.csv` manualmente via DBeaver.  
   - Altere os tipos de dados das colunas conforme necessário.

---

### 2. Chave de API OpenAI

Antes de executar o modelo, é necessário obter uma chave da API da OpenAI:

1. **Crie uma Conta na OpenAI**
   - Acesse o site da [OpenAI](https://openai.com/) .
   - Clique em “Sign Up” no canto superior direito da página.
   - Preencha os campos necessários com suas informações ou faça login utilizando sua conta do Google.

2. **Acesse a Área de API Keys**
   - No painel principal da OpenAI, clique em “API” no menu lateral esquerdo.
   - Em seguida, clique em “API Keys”. 
   - Gere uma nova chave.  
   
3. **OPENAI_API_KEY**
   - No arquivo `.env`, substitua `<KEY>` pela chave gerada no site.

---

### 3. Configuração do Projeto

No arquivo `config.py`, insira os dados de conexão do seu banco de dados:

```python
DB_HOST = "localhost"
DB_PORT = "5432"
DB_NAME = "<nome-db>"
DB_USER = "<usuario>"
DB_PASSWORD = "<senha>"
```

---

## Execução do Modelo

1. **Instale as dependências**

   ```bash
   pip install -r requirements.txt
   ```

2. **Arquivo `dictionary.json`**  
   - Armazena definições e descrições das tabelas e colunas do banco (por exemplo, para enriquecer as respostas do 
chatbot com contexto sobre o schema).

3. **Arquivo `config.py`**
   - Configurações para acesso ao banco de dados.

4. **Arquivo `.env`**
   - Chave OpenAI.

5. **Arquivo `model.py`**  
   - Conecta ao banco de dados.  
   - Configura o pipeline LlamaIndex (modelos, índices, prompts).

6. **Arquivo `auth.py`**  
   - Autenticação (login) para restringir o uso a usuários autorizados.

7. **Arquivo `chat_memory.py`**  
   - Gerencia memória de conversa (histórico, contexto persistente ou recuperável).
   
8. **Arquivo `app.py`**  
   - Interface do chatbot (UI) + fluxo de login.  
   - Para executar, use:

   ```bash
   python app.py
   ```

9. **Acesse o chatbot**  
   Um link será exibido no terminal após a execução, direcionando para a interface web do chat.

---

## Sobre o Chatbot

- Permite interação simples e direta com o usuário.  
- O histórico da conversa fica visível.  
- É possível limpar o campo de entrada a qualquer momento.  
- Caso ocorra erro ao enviar uma pergunta, limpe o campo e envie uma nova.

---

## Observações

- Certifique-se de que o container do banco esteja em execução antes de iniciar o chatbot:

   ```bash
   docker ps
   ```
  
- Caso o container não esteja em execução, inicia-o com o comando:

   ```bash
   docker start <nome-container>
   ```
  
- Para parar a execução:

   ```bash
   docker stop <nome-container>
   ```

- A execução inicial pode demorar alguns minutos.
