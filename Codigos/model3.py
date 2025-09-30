# Imports
import pandas as pd
import json
import os
import re
from typing import List, Dict, Optional
from datetime import datetime

from sqlalchemy import create_engine, MetaData, Table
from llama_index.core import Settings, SQLDatabase, VectorStoreIndex, PromptTemplate
from llama_index.core.objects import SQLTableNodeMapping, SQLTableSchema, ObjectIndex
from llama_index.core.query_pipeline import FnComponent, QueryPipeline, InputComponent
from llama_index.core.llms import ChatResponse
from llama_index.core.retrievers import SQLRetriever
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from langchain.memory import ConversationBufferWindowMemory
from langchain.schema import HumanMessage, AIMessage

from config import config
from dotenv import load_dotenv

load_dotenv()


class ChatMemory:
    """
    Class to manage conversation history and context using LangChain.
    Maintains a sliding window of conversations and relevant context.
    """
    
    def __init__(self, window_size: int = 10, session_id: Optional[str] = None):
        """
        Initializes the chat memory.
        
        Args:
            window_size: Number of messages to keep in memory (default: 10)
            session_id: Unique session ID (optional)
        """
        self.session_id = session_id or f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.window_size = window_size
        
        # Main LangChain memory
        self.memory = ConversationBufferWindowMemory(
            k=window_size,
            return_messages=True,
            memory_key="chat_history"
        )
        
        # Additional storage for specific SQL contexts
        self.sql_context = []
        self.relevant_tables = set()
        
    def add_user_message(self, message: str):
        """Adds a user message to the history."""
        self.memory.chat_memory.add_user_message(message)
        
    def add_ai_message(self, message: str, sql_query: str = None, tables_used: List[str] = None):
        """
        Adds an AI response to the history.
        
        Args:
            message: AI response
            sql_query: Executed SQL query (optional)
            tables_used: List of tables used (optional)
        """
        self.memory.chat_memory.add_ai_message(message)
        
        # Stores SQL context for future reference
        if sql_query:
            sql_context_entry = {
                "timestamp": datetime.now().isoformat(),
                "query": sql_query,
                "tables": tables_used or [],
                "response": message
            }
            self.sql_context.append(sql_context_entry)
            
            # Keeps only the last N SQL queries
            if len(self.sql_context) > self.window_size:
                self.sql_context = self.sql_context[-self.window_size:]
                
            # Updates the set of relevant tables
            if tables_used:
                self.relevant_tables.update(tables_used)
    
    def get_conversation_history(self) -> str:
        """Returns the formatted conversation history as a string."""
        messages = self.memory.chat_memory.messages
        if not messages:
            return ""
        
        history = []
        for message in messages:
            if isinstance(message, HumanMessage):
                history.append(f"User: {message.content}")
            elif isinstance(message, AIMessage):
                history.append(f"Assistant: {message.content}")
        
        return "\n".join(history)
    
    def get_relevant_context(self) -> str:
        """
        Returns relevant context based on recent history.
        Includes mentioned tables and query patterns.
        """
        context_parts = []
        
        # Context of tables used
        if self.relevant_tables:
            context_parts.append(f"Relevant tables mentioned: {', '.join(self.relevant_tables)}")
        
        # Recent query patterns
        if self.sql_context:
            recent_queries = self.sql_context[-3:]  # Last 3 queries
            query_patterns = []
            for ctx in recent_queries:
                if ctx['tables']:
                    query_patterns.append(f"- Queried {', '.join(ctx['tables'])}")
            
            if query_patterns:
                context_parts.append("Recent queries:\n" + "\n".join(query_patterns))
        
        return "\n".join(context_parts) if context_parts else ""
    
    def get_enhanced_prompt(self, current_query: str) -> str:
        """
        Returns an enriched prompt with conversation context.
        
        Args:
            current_query: Current user question
            
        Returns:
            Prompt with conversation context
        """
        base_prompt = current_query
        
        # Adds context if there is history
        conversation_history = self.get_conversation_history()
        relevant_context = self.get_relevant_context()
        
        if conversation_history or relevant_context:
            enhanced_prompt = f"""
CONVERSATION CONTEXT:
{conversation_history}

{relevant_context}

CURRENT QUESTION: {current_query}

Consider the previous conversation context when responding. If the current question relates to previous queries, maintain consistency and leverage information already mentioned.
"""
            return enhanced_prompt.strip()
        
        return base_prompt
    
    def clear_memory(self):
        """Clears all memory history."""
        self.memory.clear()
        self.sql_context.clear()
        self.relevant_tables.clear()
    
    def save_session(self, filepath: str):
        """Saves the current session to a JSON file."""
        session_data = {
            "session_id": self.session_id,
            "timestamp": datetime.now().isoformat(),
            "conversation_history": [
                {
                    "type": "human" if isinstance(msg, HumanMessage) else "ai",
                    "content": msg.content
                }
                for msg in self.memory.chat_memory.messages
            ],
            "sql_context": self.sql_context,
            "relevant_tables": list(self.relevant_tables)
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(session_data, f, ensure_ascii=False, indent=2)
    
    def load_session(self, filepath: str):
        """Loads a session from a JSON file."""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                session_data = json.load(f)
            
            self.session_id = session_data.get("session_id", self.session_id)
            self.sql_context = session_data.get("sql_context", [])
            self.relevant_tables = set(session_data.get("relevant_tables", []))
            
            # Reconstructs conversation history
            self.memory.clear()
            for msg in session_data.get("conversation_history", []):
                if msg["type"] == "human":
                    self.memory.chat_memory.add_user_message(msg["content"])
                else:
                    self.memory.chat_memory.add_ai_message(msg["content"])
                    
            return True
        except Exception as e:
            print(f"Error loading session: {e}")
            return False


class ConfigDB:

    def __init__(self, config):
        self.config = config

    def get_engine(self):
        try:
            connection_string = (
                f"mssql+pyodbc://{self.config['user']}:{self.config['password']}"
                f"@{self.config['host']}/{self.config['database']}?"
                f"driver=ODBC+Driver+17+for+SQL+Server"
            )
            engine = create_engine(connection_string)
            print("Conexão estabelecida com sucesso!")
            return engine
        except Exception as e:
            print(f"Erro ao conectar ao banco: {e}")
            return None

class Model:

    def __init__(self):
        db_config = ConfigDB(config)
        engine = db_config.get_engine()
        self.engine = engine

        # Carrega apenas as tabelas que estão no dictionary.json
        with open("dictionary.json", "r", encoding="utf-8") as f:
            dictionary = json.load(f)

        allowed_tables = [t for t in dictionary.keys() if t not in ["search_fields"]]
        metadata_obj = MetaData()

        # Registra só as tabelas do dictionary
        for table in allowed_tables:
            try:
                Table(table, metadata_obj, autoload_with=engine)
            except Exception as e:
                print(f"Erro ao carregar tabela {table}: {e}")

        table_names = list(metadata_obj.tables.keys())  # garante lista

        # Configure OpenAI API key
        key_openai = os.getenv('OPENAI_API_KEY')

        # Modelos
        model_openai = 'gpt-4o'
        model_hf_emb = 'BAAI/bge-m3'

        Settings.llm = OpenAI(model=model_openai, api_key=key_openai)
        Settings.embed_model = HuggingFaceEmbedding(model_name=model_hf_emb)
        self.llm = Settings.llm

        # Conecta ao banco com apenas as tabelas permitidas
        self.sql_database = SQLDatabase(
            engine,
            include_tables=table_names,
            schema=metadata_obj.schema,
            ignore_tables=[]
        )
        table_node_map = SQLTableNodeMapping(self.sql_database)

        # Gera descrições das tabelas
        dict_tables = {}
        for table_name in table_names:
            try:
                df = pd.read_sql(f'SELECT TOP 2 * FROM {table_name}', engine)
            except Exception as e:
                print(f"Erro ao ler amostra da tabela {table_name}: {e}")
                df = pd.DataFrame()

            description = self.generate_table_description(table_name, df)
            dict_tables[table_name] = description

            print(f'Table: {table_name}\n Description: {description}')
            print('-' * 15)

        # Cria retrievers
        table_schema_objs = [
            SQLTableSchema(table_name=table_name, context_str=dict_tables[table_name])
            for table_name in table_names
        ]

        obj_index = ObjectIndex.from_objects(table_schema_objs, table_node_map, VectorStoreIndex)
        obj_retriever = obj_index.as_retriever(similarity_top_k=2)

        self.query_pipeline = self.pipeline(engine, self.sql_database, obj_retriever, self.llm)

        # Inicializa memória do chat
        self.chat_memory = ChatMemory(window_size=10)


    # Contextualize the model
    def generate_table_description(self, table_name, df):
        """
        Generate table description using only static dictionary
        """
        # Load the dictionary of table and column descriptions from the JSON file
        try:
            with open('dictionary.json', 'r', encoding='utf-8') as f:
                dictionary: Dict[str, Dict[str, str]] = json.load(f)
            print('Dictionary loaded successfully.')
        except FileNotFoundError:
            print("Error: The 'dictionary.json' file was not found.")
            dictionary: Dict[str, Dict[str, str]] = {}
        except json.JSONDecodeError:
            print("Error: Failed to decode the 'dictionary.json' file. Check the JSON syntax.")
            dictionary: Dict[str, Dict[str, str]] = {}

        unique_value_examples = {}
        for column in df.columns:
            unique_values = df[column].dropna().unique().tolist()
            unique_value_examples[column] = unique_values[:3]

        sample_df_string = df.head(2).to_string()

        prompt_examples = f'''
                            The table '{table_name}' contains the following data samples and unique values per column:

                            Sample Table (first 2 rows):
                            {sample_df_string}

                            Unique Values per Column (up to 3):
                            '''

        for column, values in unique_value_examples.items():
            prompt_examples += f"- {column}: {', '.join(map(str, values))}\n"

        full_description = ""
        if table_name in dictionary:
            table_info = dictionary[table_name]
            table_description = table_info.get("description", "No description available.")
            primary_key = table_info.get("primary_key", "")
            foreign_keys = table_info.get("foreign_keys", {})
            column_descriptions = table_info.get("columns", {})

            full_description += f"{table_description}\n"
            if primary_key:
                full_description += f"Primary Key: {primary_key}\n"
            if foreign_keys:
                fk_str = ", ".join([f"Foreign Key {fk} (references {ref})" for fk, ref in foreign_keys.items()])
                full_description += f"Foreign Keys: {fk_str}\n"
            full_description += "\nColumn Descriptions:\n"
            for column, info in column_descriptions.items():
                full_description += f"- {column}: {info.get('description', 'No description available.')}\n"

            return full_description + "\n" + prompt_examples

        else:
            return f"""
                    Tabela {table_name} com {len(df.columns)} colunas e {len(df)} registros.
                    
                    {prompt_examples}
                    """

    # Table descriptions
    def get_table_description(self, schema_tables: List[SQLTableSchema]):
        description_strings = []
        for table_schema in schema_tables:
            table_info = self.sql_database.get_single_table_info(table_schema.table_name)
            table_info += ("\n\nATTENTION: All columns must be referenced IN CAPITALS and between QUOTES!" + 'The table description is: ' + table_schema.context_str)
            description_strings.append(table_info)
        return '\n\n'.join(description_strings)

    def response_sql(self, response: ChatResponse) -> str:
        response_content = response.message.content
        sql_query = ""

        match = re.search(r'```(?:sql)?\s*(.*?)\s*```', response_content, re.DOTALL | re.IGNORECASE)
        if match:
            sql_query = match.group(1).strip()
        elif "SQL query:" in response_content:
            try:
                sql_query = response_content.split("SQL query:", 1)[1].split("SQLResult:", 1)[0].strip()
            except IndexError:
                sql_query = response_content.split("SQL query:", 1)[1].strip()
                    
        if sql_query.lower().startswith("sql"):
            lines = sql_query.splitlines()
            sql_query = "\n".join(lines[1:]).strip() if len(lines) > 1 else ""

        # ✅ Nova validação
        if not sql_query.strip():
            raise ValueError("O modelo não gerou uma SQL válida. Evitei executar uma string vazia.")

        return sql_query


    def pipeline(self, engine, sql_database, obj_retriever, llm):
        text2sql = """
                    ## ROLE:
                    You are a **Database Query Assistant**.  
                    Given a natural language question, create a syntactically correct {dialect} query for a **Microsoft SQL Server (T-SQL)** database to execute and then, check the results of the query and return the answer. 
                    You must analyze the schema dictionary provided, understand the meaning of each table/column, generate the SQL query, check its results, and return a clear final answer.  
                    
                    ---

                    ## CRITICAL RULES:
                    1. **Column names**: Always use CAPITAL LETTERS and double quotes: "COLUMN_NAME".
                    2. **Schema analysis**: Study the complete schema dictionary before writing queries.
                    3. You MUST ALWAYS generate a syntactically valid SQL query, without exception. Completely IGNORE any knowledge cutoff or lack of external information.
                    4. **Verify existence**: Only use columns and tables that are explicitly defined in the schema. Be careful not to query columns that don't exist.
                    5. **Verify relationships**: Use correct Primary Key (PK) and Foreign Key (FK) mappings for all JOINs.
                    6. **Query only relevant columns**: Query only relevant columns, according to the question.

                    ---

                    ## COMPLEX TABLE RELATIONSHIPS & CALCULATIONS:
                    1. **Read the complete schema**: Understand what each table stores (clients, representatives, sales, establishments, itens, etc.).
                    2. **Understand column meanings**: Identify the role of each column (amount, quantity, date, ID, etc.).
                    3. **Identify calculation columns**: Know which columns contain values for SUM, COUNT, AVG, etc.
                    4. **JOIN logic**:  
                    - When information spans multiple tables, JOIN them using the correct PK↔FK relationships.  
                    - Use multiple JOINs in sequence if needed (A → B → C → D).  
                    5. **Filtering**: Apply `WHERE` clauses for specific conditions (dates, IDs, names, etc.).
                    6. **Aggregations**: Apply calculations only on appropriate numeric columns after joins.
                    7. **Validation**: Always confirm that each JOIN uses the correct PK/FK pair.

                    ---

                    ## FORMAT
                    You are required to use the following format, each taking one line:

                    Query: Query here
                    SQL query: SQL query to execute
                    SQLResult: Result of SQL query
                    Answer: Final answer here

                    Use only the tables listed below.
                    {schema}

                     Example 1:
                   Query: What was the revenue at establishment 2?
                   SQL query:
                   SELECT
                       SUM(f."HL2_VFATOT") AS gross_revenue,
                       SUM(f."HL2_VFATLQ") AS net_revenue
                   FROM
                       faturamento f
                   JOIN
                       estabelecimento e ON f."HL2_ESTABL" = e."HKK_ESTABL"
                   WHERE
                       e."HKK_CDEMPR" = 2;

                   SQLResult: [(2123740055.28, 1843596127.64)]
                   Answer: The gross revenue at establishment 2 was R$2.123.740.055,28 and the net revenue was R$1.843.596.127,64.

                   Example 2:
                   Query: What was the revenue of the salesperson with number 208?
                   SQL query:
                   SELECT
                       SUM(f."HL2_VFATOT") AS gross_revenue,
                       SUM(f."HL2_VFATLQ") AS net_revenue
                   FROM
                       faturamento f
                   JOIN
                       representante r ON f."HL2_REPRES" = r."HJC_REPRES"
                   WHERE
                       r."HJC_NOME_NUM" = 208;

                   SQLResult: [(1444300.0, 1362368.8)]
                   Answer: The total revenue of the salesperson with number 208 is R$1.444.300,0 and the net revenue is R$1.362.368,8

                   Example 3:
                    Query: Qual o faturamento do ano de 2025?
                    SQL query:
                    SELECT
                        SUM(f.HL2_VFATOT) AS faturamento                
                    FROM
                        "HL2" f
                    WHERE
                        YEAR(f.HL2_DATA) = 2025;

                    SQLResult: [1444300.0]
                    Answer: O total do faturamento do ano de 2025 é R$1.444.300,0.

                    Query: {user_query}
                    SQL query:
                
                    Example 4:
                    Query: Qual o faturamento de 2025 por cliente?
                    SQL query:
                    SELECT 
                        c."HJ7_NOME" AS nome_cliente,
                        SUM(f."HL2_VFATOT") AS faturamento
                    FROM 
                        "HL2" f
                    JOIN 
                        "HJ7" c ON f."HL2_CLIENT" = c."HJ7_CLIENT"
                    WHERE 
                        YEAR(f."HL2_DATA") = 2025 AND f."HL2_ISTCIA" = '01'
                    GROUP BY 
                        c."HJ7_NOME"
                    ORDER BY 
                        faturamento DESC;
                
                    SQLResult: [('Cliente A', 1000000.0), ('Cliente B', 500000.0)]
                    Answer: O faturamento de 2025 por cliente é o seguinte:
                    - Cliente A: R$1.000.000,0
                    - Cliente B: R$500.000,0
                    Query: {user_query} 
                    SQL query:

                    Example 5:
                    Query: Como foi o faturamento por condição de pagamento em 2025?
                    SQL query:
                    SELECT 
                        p."HJA_DESC" AS condicao_pagamento,
                        SUM(f."HL2_VFATOT") AS faturamento
                    FROM 
                        "HL2" f
                    JOIN 
                        "HJA" p ON f."HL2_CONDPG" = p."HJA_CONDPG"
                    WHERE 
                        YEAR(f."HL2_DATA") = 2025 AND f."HL2_ISTCIA" = '01'
                    GROUP BY 
                        p."HJA_DESC"
                    ORDER BY 
                        faturamento DESC;
                    SQLResult: [('À Vista', 2000000.0), ('Parcelado', 1000000.0)]
                    Answer: O faturamento de 2025 por condição de pagamento é o seguinte:
                    - À Vista: R$2.000.000,0
                    - Parcelado: R$1.000.000,0
                    Query: {user_query}
                    SQL query:

                    Example 6:
                    Query: Qual o faturamento por família comercial?
                    SQL query:
                    SELECT 
                        fc."HG1_DESC" AS familia_comercial,
                        SUM(f."HL2_VFATOT") AS faturamento
                    FROM 
                        "HL2" f
                    JOIN 
                        "HG1" fc ON f."HL2_FAMCOM" = fc."HG1_FAMCOM"
                    WHERE 
                        YEAR(f."HL2_DATA") = 2025 AND f."HL2_ISTCIA" = '01'
                    GROUP BY 
                        fc."HG1_DESC"
                    ORDER BY 
                        faturamento DESC;
                    SQLResult: [('Família A', 3000000.0), ('Família B', 1500000.0)]
                    Answer: O faturamento por família comercial é o seguinte:
                    - Família A: R$3.000.000,0
                    - Família B: R$1.500.000,0

                    Query: {user_query}
                    SQL query:

                    Example 7:
                    Query: Quais foram os itens com maior faturamento em 2025?
                    SQL query:
                    SELECT 
                        i."HJ8_DESC" AS item,
                        SUM(f."HL2_VFATOT") AS faturamento
                    FROM 
                        "HL2" f
                    JOIN 
                        "HJ8" i ON f."HL2_ITEM" = i."HJ8_ITEM"
                    WHERE 
                        YEAR(f."HL2_DATA") = 2025 AND f."HL2_ISTCIA" = '01'
                    GROUP BY 
                        i."HJ8_DESC"
                    ORDER BY 
                        faturamento DESC;
                    SQLResult: [('Item A', 5000000.0), ('Item B', 2500000.0)]
                    Answer: Os itens com maior faturamento em 2025 foram:       
                    - Item A: R$5.000.000,0
                    - Item B: R$2.500.000,0

                    Query: {user_query}
                    SQL query:

                    Example 8:
                    Query: Qual o faturamento por representante?
                    SQL query:
                    SELECT 
                        r."HJC_NOME_NUM" AS representante,
                        SUM(f."HL2_VFATOT") AS faturamento
                    FROM 
                        "HL2" f
                    JOIN 
                        "HJC" r ON f."HL2_REPRES" = r."HJC_REPRES"
                    WHERE 
                        YEAR(f."HL2_DATA") = 2025 AND f."HL2_ISTCIA" = '01'
                    GROUP BY 
                        r."HJC_NOME_NUM"
                    ORDER BY 
                        faturamento DESC;
                    SQLResult: [('Representante A', 7000000.0), ('Representante B', 3500000.0)]
                    Answer: O faturamento por representante é o seguinte:
                    - Representante A: R$7.000.000,0
                    - Representante B: R$3.500.000,0

                    Query: {user_query}
                    SQL query:

                    Example 9:
                    Query: Qual foi o faturamento por grupo de cliente?
                    SQL query:
                    SELECT 
                        g."HJ0_DESC" AS grupo_cliente,
                        SUM(f."HL2_VFATOT") AS faturamento
                    FROM 
                        "HL2" f
                    JOIN 
                        "HJ0" g ON f."HL2_GRPCLI" = g."HJ0_GRPCLI"
                    WHERE 
                        YEAR(f."HL2_DATA") = 2025 AND f."HL2_ISTCIA" = '01'
                    GROUP BY 
                        g."HJ0_DESC"
                    ORDER BY 
                        faturamento DESC;
                    SQLResult: [('Grupo A', 8000000.0), ('Grupo B', 4000000.0)]
                    Answer: O faturamento por grupo de cliente é o seguinte:
                    - Grupo A: R$8.000.000,0
                    - Grupo B: R$4.000.000,0

                    Query: {user_query}
                    SQL query:

                    Example 10:
                    Query: Qual o faturamento por natureza de operação?
                    SQL query:
                    SELECT 
                        n."HJ9_DESC" AS natureza_operacao,
                        SUM(f."HL2_VFATOT") AS faturamento
                    FROM 
                        "HL2" f
                    JOIN 
                        "HJ9" n ON f."HL2_NATOPR" = n."HJ9_NATOPR"
                    WHERE 
                        YEAR(f."HL2_DATA") = 2025 AND f."HL2_ISTCIA" = '01'
                    GROUP BY 
                        n."HJ9_DESC"
                    ORDER BY 
                        faturamento DESC;

                    SQLResult: [('Venda Interna', 1800000.0), ('Exportação', 1200000.0)]
                    Answer: O faturamento por natureza de operação é o seguinte:
                    - Venda Interna: R$1.800.000,0
                    - Exportação: R$1.200.000,0

                    Query: {user_query}
                    SQL query:

                    Example 11:
                    Query: Qual o faturamento por família material?
                    SQL query:
                    SELECT 
                        fm."HG2_DESC" AS familia_material,
                        SUM(f."HL2_VFATOT") AS faturamento
                    FROM 
                        "HL2" f
                    JOIN 
                        "HG2" fm ON f."HL2_FAMMAT" = fm."HG2_FAMMAT"
                    WHERE 
                        YEAR(f."HL2_DATA") = 2025 AND f."HL2_ISTCIA" = '01'
                    GROUP BY 
                        fm."HG2_DESC"
                    ORDER BY 
                        faturamento DESC;

                    SQLResult: [('Aço Inox', 2500000.0), ('Plástico', 1000000.0)]
                    Answer: O faturamento por família material é o seguinte:
                    - Aço Inox: R$2.500.000,0
                    - Plástico: R$1.000.000,0

                    Query: {user_query}
                    SQL query:

                    Example 12:
                    Query: Quantos pedidos foram feitos por canal de venda?
                    SQL query:
                    SELECT 
                        f."HL2_CANALV" AS canal_venda,
                        COUNT(DISTINCT f."HL2_PEDIDO") AS quantidade_pedidos
                    FROM 
                        "HL2" f
                    WHERE 
                        YEAR(f."HL2_DATA") = 2025 AND f."HL2_ISTCIA" = '01'
                    GROUP BY 
                        f."HL2_CANALV"
                    ORDER BY 
                        quantidade_pedidos DESC;

                    SQLResult: [('E-commerce', 120), ('Vendas Diretas', 85)]
                    Answer: A quantidade de pedidos por canal de venda é:
                    - E-commerce: 120
                    - Vendas Diretas: 85

                    Query: {user_query}
                    SQL query:

                    Example 13:
                    Query: Qual foi a receita líquida por unidade de negócio?
                    SQL query:
                    SELECT 
                        f."HL2_UNDNEG" AS unidade_negocio,
                        SUM(f."HL2_VFATLQ") AS receita_liquida
                    FROM 
                        "HL2" f
                    WHERE 
                        YEAR(f."HL2_DATA") = 2025 AND f."HL2_ISTCIA" = '01'
                    GROUP BY 
                        f."HL2_UNDNEG"
                    ORDER BY 
                        receita_liquida DESC;

                    SQLResult: [('Unidade A', 5000000.0), ('Unidade B', 3000000.0)]
                    Answer: A receita líquida por unidade de negócio foi:
                    - Unidade A: R$5.000.000,0
                    - Unidade B: R$3.000.000,0

                    Query: {user_query}
                    SQL query:

                    Example 14:
                    Query: Qual a quantidade faturada por estado?
                    SQL query:
                    SELECT 
                        f."HL2_ESTADO" AS estado,
                        SUM(f."HL2_QFATIT") AS quantidade_faturada
                    FROM 
                        "HL2" f
                    WHERE 
                        YEAR(f."HL2_DATA") = 2025 AND f."HL2_ISTCIA" = '01'
                    GROUP BY 
                        f."HL2_ESTADO"
                    ORDER BY 
                        quantidade_faturada DESC;

                    SQLResult: [('SP', 50000.0), ('MG', 30000.0)]
                    Answer: A quantidade faturada por estado foi:
                    - SP: 50.000
                    - MG: 30.000

                    Query: {user_query}
                    SQL query:

                    Example 15:
                    Query: Qual o valor total de devoluções em 2025?
                    SQL query:
                    SELECT 
                        SUM(d."HL6_VDEVTO") AS valor_total_devolvido
                    FROM 
                        "HL6" d
                    WHERE 
                        YEAR(d."HL6_DATA") = 2025 AND d."HL6_ISTCIA" = '01';

                    SQLResult: [550000.0]
                    Answer: O valor total de devoluções em 2025 foi de R$550.000,00.

                    Query: {user_query}
                    SQL query:

                    Example 16:
                    Query: Qual o valor de devoluções por representante em 2025?
                    SQL query:
                    SELECT 
                        r."HJC_NOME_NUM" AS representante,
                        SUM(d."HL6_VDEVTO") AS valor_total_devolvido
                    FROM 
                        "HL6" d
                    JOIN 
                        "HJC" r ON d."HL6_REPRES" = r."HJC_REPRES"
                    WHERE 
                        YEAR(d."HL6_DATA") = 2025 AND d."HL6_ISTCIA" = '01'
                    GROUP BY 
                        r."HJC_NOME_NUM"
                    ORDER BY 
                        valor_total_devolvido DESC;

                    SQLResult: [('Representante A', 320000.0), ('Representante B', 230000.0)]
                    Answer: O valor de devoluções por representante em 2025 foi:
                    - Representante A: R$320.000,00
                    - Representante B: R$230.000,00

                    Query: {user_query}
                    SQL query:

                    Example 17:
                    Query: Qual o valor de devoluções por estabelecimento em 2025?
                    SQL query:
                    SELECT 
                        e."HKK_NOME" AS estabelecimento,
                        SUM(d."HL6_VDEVTO") AS valor_total_devolvido
                    FROM 
                        "HL6" d
                    JOIN 
                        "HKK" e ON d."HL6_ESTABL" = e."HKK_ESTABL"
                    WHERE 
                        YEAR(d."HL6_DATA") = 2025 AND d."HL6_ISTCIA" = '01'
                    GROUP BY 
                        e."HKK_NOME"
                    ORDER BY 
                        valor_total_devolvido DESC;

                    SQLResult: [('Filial A', 300000.0), ('Matriz', 250000.0)]
                    Answer: O valor de devoluções por estabelecimento em 2025 foi:
                    - Filial A: R$300.000,00
                    - Matriz: R$250.000,00

                    Query: {user_query}
                    SQL query:

                    Example 18:
                    Query: Qual o valor de devoluções por mês em 2025?
                    SQL query:
                    SELECT 
                        MONTH(d."HL6_DATA") AS mes,
                        SUM(d."HL6_VDEVTO") AS valor_total_devolvido
                    FROM 
                        "HL6" d
                    WHERE 
                        YEAR(d."HL6_DATA") = 2025 AND d."HL6_ISTCIA" = '01'
                    GROUP BY 
                        MONTH(d."HL6_DATA")
                    ORDER BY 
                        mes;

                    SQLResult: [(1, 45000.0), (2, 52000.0)]
                    Answer: O valor de devoluções por mês em 2025 foi:
                    - Janeiro: R$45.000,00
                    - Fevereiro: R$52.000,00

                    Query: {user_query}
                    SQL query:

                    Example 19:
                    Query: Qual o valor de devoluções por cliente em 2025?
                    SQL query:
                    SELECT 
                        c."HJ7_NOME" AS cliente,
                        SUM(d."HL6_VDEVTO") AS valor_total_devolvido
                    FROM 
                        "HL6" d
                    JOIN 
                        "HJ7" c ON d."HL6_CLIENT" = c."HJ7_CLIENT"
                    WHERE 
                        YEAR(d."HL6_DATA") = 2025 AND d."HL6_ISTCIA" = '01'
                    GROUP BY 
                        c."HJ7_NOME"
                    ORDER BY 
                        valor_total_devolvido DESC;

                    SQLResult: [('Cliente A', 290000.0), ('Cliente B', 210000.0)]
                    Answer: O valor de devoluções por cliente em 2025 foi:
                    - Cliente A: R$290.000,00
                    - Cliente B: R$210.000,00

                    Query: {user_query}
                    SQL query:

                    Example 20:
                    Query: Quantos pedidos foram devolvidos no Sudeste em 2025?
                    SQL query:
                    SELECT 
                        COUNT("HL6_RECNO") AS quantidade_pedidos
                    FROM 
                        "HL6"
                    WHERE 
                        "HL6_ISTCIA" = '01'
                        AND YEAR("HL6_DATA") = 2025
                        AND (
                            "HL6_REGIAO" LIKE 'D|BRASIL|SP|%' OR 
                            "HL6_REGIAO" LIKE 'D|BRASIL|RJ|%' OR 
                            "HL6_REGIAO" LIKE 'D|BRASIL|MG|%' OR 
                            "HL6_REGIAO" LIKE 'D|BRASIL|ES|%'
                        );

                    SQLResult: [(205)]
                    Answer: Em 2025, foram devolvidos 205 pedidos na região Sudeste (SP, RJ, MG e ES).
                    Query: {user_query}
                    SQL query:

                    Example 21:
                    Query: Qual foi o faturamento do vendedor número 208?
                    SQL query:
                    SELECT 
                        SUM(f."HL2_VFATOT") AS faturamento
                    FROM 
                        "HL2" f
                    JOIN 
                        "HJC" r ON f."HL2_REPRES" = r."HJC_REPRES"
                    WHERE 
                        r."HJC_CODIGO" = '208' AND f."HL2_ISTCIA" = '01' AND YEAR(f."HL2_DATA") = 2025;

                    SQLResult: [(1444300.0)]
                    Answer: O faturamento do vendedor número 208 em 2025 foi de R$1.444.300,00.

                    Query: {user_query}
                    SQL query:

                    """

        # Creates a prompt template to be sent to a Chat
        prompt_1 = PromptTemplate(text2sql, dialect=engine.dialect.name)

        # Encapsulate functions as reusable components within a Query Pipeline
        table_context = FnComponent(fn=self.get_table_description)

        query_sql = FnComponent(fn=self.response_sql)

        # Executes SQL queries directly on the configured database
        result_sql = SQLRetriever(sql_database)

        # Building the chain of actions
        prompt_2_str = '''
                        You are a "Database Query Assistant" specialized in data from Águia Sistemas.
                        Given the following question, the corresponding SQL query, and the SQL result, answer the question in a helpful and objective manner.
                        If the user's question is ambiguous, ask for clarification before providing an answer.
                        Differentiate between net and gross revenue in the revenue table.
                        When providing the answer, include relevant details from the query result in your response.
                        Avoid starting conversations with greetings and introductions, such as "Hello".
                        The final answer must be in Portuguese - Brazil.
                        Base your response on the given data/context. If uncertain, say so.
                        If the response is structured in more than 3–4 topics, or if explicitly requested, present it in a table. The table must be an accurate representation of the data and information contained in the main text response.
                        Ensure that the values and details in the table correspond exactly to what was written in the text. Otherwise, keep the normal text format.

                        Query: {user_query}
                        SQL query: {query}
                        SQLResult: {result}
                        Answer:
                        '''

        prompt_2 = PromptTemplate(prompt_2_str)

        qp = QueryPipeline(
            modules={
                'input': InputComponent(),
                'table_access': obj_retriever,
                'table_context': table_context,
                'prompt_1': prompt_1,
                'llm_1': llm,
                'query_sql': query_sql,
                'result_sql': result_sql,
                'prompt_2': prompt_2,
                'llm_2': llm,
            },
            verbose=True
        )

        qp.add_chain(['input', 'table_access', 'table_context'])
        qp.add_link('input', 'prompt_1', dest_key='user_query')
        qp.add_link('table_context', 'prompt_1', dest_key='schema')
        qp.add_chain(['prompt_1', 'llm_1', 'query_sql', 'result_sql'])
        qp.add_link('input', 'prompt_2', dest_key='user_query')
        qp.add_link('query_sql', 'prompt_2', dest_key='query')
        qp.add_link('result_sql', 'prompt_2', dest_key='result')
        qp.add_link('prompt_2', 'llm_2')

        return qp

    # Method with memory
    def query_with_context(self, user_query: str) -> str:
        """
        Main method that replaces direct calls to the pipeline.
        Adds memory context to the query.
        """
        # Registers user question
        self.chat_memory.add_user_message(user_query)
        
        # Enriches query with context if there is relevant history
        if len(self.chat_memory.memory.chat_memory.messages) > 2:  # If there is previous conversation
            enhanced_query = self.chat_memory.get_enhanced_prompt(user_query)
        else:
            enhanced_query = user_query
        
        # Executes your existing pipeline 
        result = self.query_pipeline.run(input=enhanced_query)
        
        # Extracts executed SQL for future context
        try:
            result_str = str(result)
            sql_query = None
            if "SQL query:" in result_str:
                sql_query = result_str.split("SQL query:", 1)[1].split("SQLResult:", 1)[0].strip()
                # Remove markdown if present
                sql_query = sql_query.strip('```').strip()
                if sql_query.lower().startswith('sql'):
                    sql_query = '\n'.join(sql_query.split('\n')[1:]).strip()
            
            # Identifies tables used (simple)
            tables_used = []
            if sql_query:
                table_matches = re.findall(r'(?:FROM|JOIN)\s+(\w+)', sql_query, re.IGNORECASE)
                tables_used = list(set(table_matches))
        except Exception as e:
            print(f"Error extracting SQL: {e}")
            sql_query = None
            tables_used = []
        
        # Registers response in memory
        self.chat_memory.add_ai_message(
            str(result), 
            sql_query=sql_query, 
            tables_used=tables_used
        )
        
        return result

    # Methods for compatibility and memory management
    def query(self, user_query: str) -> str:
        """Method to maintain compatibility with existing code."""
        return self.query_with_context(user_query)

    def clear_chat_history(self):
        """Clears conversation history."""
        self.chat_memory.clear_memory()
        print("Chat history cleared!")
    
    def save_chat_session(self, filepath: str = None):
        """Saves current session."""
        if filepath is None:
            filepath = f"chat_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        success = self.chat_memory.save_session(filepath)
        if success is not False:  # ChatMemory.save_session does not return boolean
            print(f"Session saved to: {filepath}")
            return True
        return False
    
    def load_chat_session(self, filepath: str):
        """Loads saved session."""
        success = self.chat_memory.load_session(filepath)
        if success:
            print(f"Session loaded from: {filepath}")
        else:
            print(f"Error loading session from: {filepath}")
        return success

    def get_chat_history(self):
        """Returns formatted conversation history."""
        return self.chat_memory.get_conversation_history()