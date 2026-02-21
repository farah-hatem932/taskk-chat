import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits.sql.base import create_sql_agent
from langchain.agents.agent_types import AgentType
from dotenv import load_dotenv
import os
import re

# ==============================
# LOAD ENV
# ==============================
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

DB_URL = os.getenv(
    "DB_URL",
    "postgresql://postgres:YOUR_PASSWORD@HOST:PORT/DBNAME"
)

# ==============================
# STREAMLIT UI
# ==============================
st.set_page_config(page_title="SQL Chatbot")
st.title("💬 Chat with PostgreSQL Database")

# ==============================
# DATABASE
# ==============================
@st.cache(allow_output_mutation=True)
def get_db():
    return SQLDatabase.from_uri(DB_URL)

db = get_db()

# ==============================
# PROMPT
# ==============================
SQL_PREFIX = """
You are an expert PostgreSQL analyst working with the Chinook database.

Tables: Artist, Album, Track, Genre, Customer, Employee, Invoice, InvoiceLine, Playlist, PlaylistTrack.

IMPORTANT:
- Tables created via pandas → MixedCase names must use double quotes.
Example:
SELECT "AlbumId","Title" FROM "Album";

Rules:
1. You can ONLY generate SELECT queries. NO DELETE, UPDATE, INSERT, DROP, ALTER, CREATE.
2. Use JOIN when needed.
3. If question not answerable → say:
   "This question cannot be answered using the available database."
4. Return SQL + short explanation.
5. Use ORDER BY and LIMIT when useful.
6. Use COUNT, SUM, AVG when needed.
7. Use GROUP BY correctly.
8. Max results {top_k}
9. Dialect {dialect}

10. If user greeting or small talk → reply normal text.
11. If unrelated to DB → reply:
"This assistant only answers database questions."
"""

# ==============================
# LLM
# ==============================
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0,
)

# ==============================
# AGENT
# ==============================
agent = create_sql_agent(
    llm=llm,
    db=db,
    agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    prefix=SQL_PREFIX,
    verbose=True,
    handle_parsing_errors=True
)

# ==============================
# HELPER: EXTRACT SQL
# ==============================
def extract_sql(text):
    match = re.search(r"SELECT.*?;", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(0)
    return None

# ==============================
# INPUT
# ==============================
question = st.text_input("Ask about your database:")

# ==============================
# RUN
# ==============================
if question:
    with st.spinner("Thinking..."):

        try:
            response = agent.invoke({"input": question})
            answer = response.get("output", str(response))

            st.subheader("💡 Answer")
            st.write(answer)

            # Try to execute SQL
            sql_query = extract_sql(answer)

            if sql_query:
                st.subheader("📊 Query Result")

                try:
                    result = db.run(sql_query)

                    if result:
                        st.write(result)
                    else:
                        st.info("Query executed but returned no rows.")

                except Exception as e:
                    st.error(f"SQL Execution Error: {e}")

        except Exception as e:
            st.error(f"Error: {e}")
