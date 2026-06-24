# ============================================================
#  CV PARSER — Simple Version with Google Gemini + LangGraph
# ============================================================
#
#  INSTALL THESE LIBRARIES FIRST (run this in your terminal):
#    pip install langgraph langchain langchain-google-genai pymupdf python-docx
#
#  THEN RUN:
#    python cv_parser.py
# ============================================================


# -- IMPORTS --------------------------------------------------
# TypedDict lets us define what fields our State dictionary must have
# Annotated lets us attach extra info to a type (used with add_messages below)
from typing import TypedDict, Annotated

# StateGraph is the main LangGraph class that builds the agent graph
# START is the entry point of the graph, END is the exit point
from langgraph.graph import StateGraph, START, END

# add_messages tells LangGraph to APPEND new messages instead of replacing old ones
from langgraph.graph.message import add_messages

# @tool decorator turns a normal Python function into a tool the AI can call
from langchain_core.tools import tool

# HumanMessage = a message we send TO Gemini
# ToolMessage  = the result that comes back AFTER a tool runs
from langchain_core.messages import HumanMessage, ToolMessage

# ChatGoogleGenerativeAI is the LangChain wrapper that lets us talk to Gemini
from langchain_google_genai import ChatGoogleGenerativeAI

# fitz is the PyMuPDF library — it opens and reads PDF files page by page
import fitz

# Document is from python-docx — it opens and reads Word (.docx) files
from docx import Document


# ============================================================
#  CHANGE THESE THREE THINGS BEFORE RUNNING
# ============================================================

API_KEY   = ""  # get free key at aistudio.google.com/app/apikey
MODEL     = ""            # the Gemini model to use (you can change this)
FILE_PATH = ""                      # path to your CV file — change to your actual file

# ============================================================


# ============================================================
#  TOOL 1 — read_pdf
#  Reads a PDF file and returns all its text.
# ============================================================
@tool  # registers this function as a tool Gemini can choose to call
def read_pdf(file_path: str) -> str:
    """Read and return all text from a PDF file."""
    doc = fitz.open(file_path)   # open the PDF file from the given path
    text = ""                    # start with an empty string to collect all text
    for page in doc:             # loop through every page in the PDF
        text += page.get_text()  # extract the text from this page and add it
    doc.close()                  # close the file when done to free memory
    return text                  # return all the collected text


# ============================================================
#  TOOL 2 — read_docx
#  Reads a Word file and returns all its text.
# ============================================================
@tool  # registers this function as a tool Gemini can choose to call
def read_docx(file_path: str) -> str:
    """Read and return all text from a DOCX (Word) file."""
    doc = Document(file_path)         # open the Word file from the given path
    text = ""                         # start with an empty string to collect all text
    for paragraph in doc.paragraphs:  # loop through every paragraph in the document
        text += paragraph.text + "\n" # add this paragraph's text plus a new line
    return text                       # return all the collected text


# ============================================================
#  STATE
#  The shared "whiteboard" passed between every node.
# ============================================================
class State(TypedDict):
    messages: Annotated[list, add_messages] # full chat history (auto-appended by LangGraph)
    file_path: str                          # path to the CV file


# ============================================================
#  TWO GEMINI MODELS
#
#  WHY TWO?
#  Gemini throws an error if you pass a history ending with a
#  ToolMessage to a model that still has tools bound to it.
#  The solution:
#    - llm_with_tools  : used in agent_node to pick and call a tool
#    - llm_plain       : used in parse_node to read the result and
#                        parse the CV — no tools attached, no error
# ============================================================
TOOLS = [read_pdf, read_docx]           # list of both tools

TOOL_MAP = {t.name: t for t in TOOLS}  # name -> function, e.g. TOOL_MAP["read_pdf"] = read_pdf

llm_with_tools = ChatGoogleGenerativeAI(  # model that can call tools
    model=MODEL,
    google_api_key=API_KEY,
    temperature=0,
).bind_tools(TOOLS)                       # attach the two tools to this model

llm_plain = ChatGoogleGenerativeAI(       # plain model with NO tools attached
    model=MODEL,
    google_api_key=API_KEY,
    temperature=0,
)                                         # no .bind_tools() here — this is intentional


# ============================================================
#  NODE 1 — agent_node
#  Sends the file path + instructions to Gemini.
#  Gemini looks at the file extension and calls the right tool.
# ============================================================
def agent_node(state: State) -> dict:  # receives the current state

    prompt = f"""
You are a CV parser. The user has given you this file: {state['file_path']}

Step 1 — Look at the file extension:
  - If it ends with .pdf  -> call the read_pdf tool
  - If it ends with .docx -> call the read_docx tool
"""
    # send the prompt to Gemini (with tools) — it will respond with a tool call
    response = llm_with_tools.invoke([HumanMessage(content=prompt)])

    return {"messages": [response]}  # save Gemini's response to message history


# ============================================================
#  NODE 2 — tool_node
#  Runs whichever tool Gemini chose and saves the result.
# ============================================================
def tool_node(state: State) -> dict:   # receives the current state

    last_message = state["messages"][-1]  # get Gemini's last message (the tool call)
    results = []                          # collect tool output messages here

    for tool_call in last_message.tool_calls:           # loop through tool calls Gemini made
        tool_fn = TOOL_MAP[tool_call["name"]]           # look up the function by name
        output  = tool_fn.invoke(tool_call["args"])     # run the tool with Gemini's arguments
        results.append(                                 # wrap the result in a ToolMessage
            ToolMessage(
                content=output,                         # the text extracted from the file
                tool_call_id=tool_call["id"]            # links this result to Gemini's tool call
            )
        )

    return {"messages": results}  # add tool result to message history


# ============================================================
#  NODE 3 — parse_node
#  Takes the extracted CV text and asks Gemini to parse it.
#
#  We use llm_plain (no tools) here because:
#    - The message history ends with a ToolMessage
#    - Gemini refuses to respond to a ToolMessage if tools are
#      still bound (it thinks another tool call is expected)
#    - A plain model has no tools, so it just reads and responds
# ============================================================
def parse_node(state: State) -> dict:  # receives the current state

    # Get the raw CV text from the last ToolMessage in history
    tool_result = ""                              # will hold the extracted text
    for msg in state["messages"]:                 # loop through all messages
        if isinstance(msg, ToolMessage):          # find the ToolMessage
            tool_result = msg.content             # grab its content (the CV text)

    # Build a fresh, clean prompt with just the CV text
    # We do NOT pass the full message history — we start fresh
    # This avoids the tool-call-order error completely
    parse_prompt = f"""
You are a CV parser. Below is the raw text extracted from a CV file.
Parse it and extract:
  - Name
  - Email
  - Phone
  - Location
  - Summary
  - Skills (as a list)
  - Work Experience (job title, company, duration, description)
  - Education (degree, institution, year)
  - Languages
  - Certifications

Print the result in a clean, readable format.

CV TEXT:
{tool_result}
"""
    # use llm_plain (no tools bound) — clean call, no message order issues
    response = llm_plain.invoke([HumanMessage(content=parse_prompt)])

    return {"messages": [response]}  # save Gemini's parsed output to history


# ============================================================
#  ROUTING FUNCTION — should_use_tool
#  After agent_node, check if Gemini called a tool.
#  If yes -> go to tool_node
#  If no  -> go to END
# ============================================================
def should_use_tool(state: State) -> str:               # returns the name of the next node
    last = state["messages"][-1]                        # get the last message
    if hasattr(last, "tool_calls") and last.tool_calls: # did Gemini call a tool?
        return "tool_node"                              # yes -> run the tool
    return END                                          # no  -> finish


# ============================================================
#  BUILD THE GRAPH
#
#  START -> agent_node -> tool called? -> YES -> tool_node -> parse_node -> END
#                              | NO
#                             END
# ============================================================
graph = StateGraph(State)                                  # create the graph

graph.add_node("agent_node", agent_node)                   # register agent_node
graph.add_node("tool_node",  tool_node)                    # register tool_node
graph.add_node("parse_node", parse_node)                   # register parse_node

graph.add_edge(START, "agent_node")                        # start at agent_node
graph.add_conditional_edges("agent_node", should_use_tool) # route based on tool call
graph.add_edge("tool_node", "parse_node")                  # after tool -> parse
graph.add_edge("parse_node", END)                          # after parse -> done

app = graph.compile()                                      # compile into runnable app


# ============================================================
#  RUN THE APP
# ============================================================
result = app.invoke({              # run the graph
    "messages":  [],               # empty history at start
    "file_path": FILE_PATH         # the file path from the top of this file
})

print("\n" + "="*50)                   # separator
print(result["messages"][-1].content)  # Gemini's final parsed CV output
print("="*50)                          # separator