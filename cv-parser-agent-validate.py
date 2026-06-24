# ============================================================
#  CV PARSER — Two Agents: Extractor + Validator
#
#  AGENT 1 (Extractor):
#    - Has access to read_pdf and read_docx tools
#    - Reads the file and parses the CV into structured fields
#    - Passes the parsed result to Agent 2
#
#  AGENT 2 (Validator):
#    - Has access to the SAME read_pdf and read_docx tools
#    - Receives the parsed CV from Agent 1
#    - Re-reads the original file to double-check
#    - Validates every field and reports missing or wrong data
#
#  INSTALL:
#    pip install langgraph langchain langchain-google-genai pymupdf python-docx
#
#  RUN:
#    python cv_two_agents.py
# ============================================================


# ── IMPORTS ──────────────────────────────────────────────────
from typing import TypedDict, Annotated       # TypedDict = typed dict, Annotated = attach metadata
from langgraph.graph import StateGraph, START, END  # graph builder, entry and exit points
from langgraph.graph.message import add_messages    # tells LangGraph to append, not replace, messages
from langchain_core.tools import tool               # @tool decorator — makes a function callable by AI
from langchain_core.messages import HumanMessage, ToolMessage  # message types
from langchain_google_genai import ChatGoogleGenerativeAI      # Gemini model wrapper
import fitz                                         # PyMuPDF — reads PDF files
from docx import Document                           # python-docx — reads Word files


# ============================================================
#  CHANGE THESE THREE THINGS BEFORE RUNNING
# ============================================================

API_KEY   = ""   # get free key at aistudio.google.com/app/apikey
MODEL     = ""             # Gemini model to use
FILE_PATH = ""                       # path to your CV file (.pdf or .docx)

# ============================================================


# ============================================================
#  TOOL 1 — read_pdf
#  Both agents can call this to read a PDF file.
# ============================================================
@tool  # registers this as a callable tool for Gemini
def read_pdf(file_path: str) -> str:
    """Read and return all text from a PDF file."""
    doc  = fitz.open(file_path)   # open the PDF
    text = ""                     # empty string to collect text
    for page in doc:              # loop every page
        text += page.get_text()   # extract and append page text
    doc.close()                   # always close the file
    return text                   # return all collected text


# ============================================================
#  TOOL 2 — read_docx
#  Both agents can call this to read a Word file.
# ============================================================
@tool  # registers this as a callable tool for Gemini
def read_docx(file_path: str) -> str:
    """Read and return all text from a DOCX (Word) file."""
    doc  = Document(file_path)        # open the Word file
    text = ""                         # empty string to collect text
    for paragraph in doc.paragraphs:  # loop every paragraph
        text += paragraph.text + "\n" # append paragraph text
    return text                       # return all collected text


# ============================================================
#  STATE — the shared whiteboard between ALL nodes
#
#  Every node reads from this and can write updates to it.
#  LangGraph merges the returned dict into the existing state.
#
#  New fields vs the old single-agent version:
#    extracted_cv  — stores Agent 1's parsed result (string)
#    raw_cv_text   — stores the raw file text (used by both agents)
#    validation    — stores Agent 2's validation report (string)
# ============================================================
class State(TypedDict):
    messages:     Annotated[list, add_messages]  # full chat history, auto-appended
    file_path:    str                            # path to the uploaded CV file
    raw_cv_text:  str                            # raw text extracted from the file
    extracted_cv: str                            # Agent 1's parsed CV result
    validation:   str                            # Agent 2's validation report


# ============================================================
#  MODELS
#
#  Same proven pattern as before:
#    llm_with_tools — used when we need to call a tool (agent nodes)
#    llm_plain      — used when we just need a text answer (parse/validate nodes)
#
#  Using llm_plain after a ToolMessage avoids Gemini's 400 error.
# ============================================================
TOOLS    = [read_pdf, read_docx]           # both tools available to both agents
TOOL_MAP = {t.name: t for t in TOOLS}     # name -> function lookup

llm_with_tools = ChatGoogleGenerativeAI(   # model with tools attached
    model=MODEL,
    google_api_key=API_KEY,
    temperature=0,
).bind_tools(TOOLS)                        # Gemini knows it can call read_pdf or read_docx

llm_plain = ChatGoogleGenerativeAI(        # plain model — NO tools attached
    model=MODEL,
    google_api_key=API_KEY,
    temperature=0,
)                                          # intentionally no .bind_tools() — avoids 400 error


# ============================================================
#  SHARED HELPER — run_tool_node
#
#  Both agents use tools the same way, so we write this logic
#  once and reuse it in both tool nodes below.
#
#  It looks at the last message, finds all tool calls Gemini made,
#  runs each tool, and returns a list of ToolMessage results.
# ============================================================
def run_tool_calls(state: State) -> list:
    last_message = state["messages"][-1]   # get Gemini's last message (contains tool calls)
    results = []                           # collect ToolMessage results here

    for tool_call in last_message.tool_calls:          # loop through each tool call
        tool_fn = TOOL_MAP[tool_call["name"]]          # look up the function by name
        output  = tool_fn.invoke(tool_call["args"])    # run the tool with Gemini's args
        results.append(ToolMessage(                    # wrap output in a ToolMessage
            content=output,                            # the extracted text
            tool_call_id=tool_call["id"]               # links result to the specific tool call
        ))

    return results                         # return list of ToolMessage objects


# ============================================================
#
#  ██████  AGENT 1 — EXTRACTOR
#
#  Nodes:
#    extractor_agent_node  — asks Gemini to pick the right tool
#    extractor_tool_node   — runs the tool, saves raw text to state
#    extractor_parse_node  — parses raw text into structured CV fields
#
# ============================================================


# ── NODE 1A: extractor_agent_node ────────────────────────────
# Sends the file path to Gemini and asks it to call the right tool.
# Gemini responds with a tool call (not text).
def extractor_agent_node(state: State) -> dict:

    prompt = f"""
You are a CV extractor agent.
You have been given this file: {state['file_path']}

Look at the file extension:
  - If it ends with .pdf  -> call the read_pdf tool
  - If it ends with .docx -> call the read_docx tool

Call the correct tool now with the exact file path.
"""
    # Send to Gemini WITH tools — it will respond with a tool call
    response = llm_with_tools.invoke([HumanMessage(content=prompt)])

    return {"messages": [response]}   # save Gemini's tool-call response to history


# ── NODE 1B: extractor_tool_node ─────────────────────────────
# Runs whichever tool Gemini chose and saves the raw text.
def extractor_tool_node(state: State) -> dict:

    results      = run_tool_calls(state)   # run the tool(s) Gemini called
    raw_cv_text  = results[0].content      # grab the extracted text from the first result
                                           # (there will always be exactly one tool call here)

    return {
        "messages":    results,            # add ToolMessage(s) to history
        "raw_cv_text": raw_cv_text,        # save raw text to state for Agent 2 to reuse
    }


# ── NODE 1C: extractor_parse_node ────────────────────────────
# Reads raw_cv_text from state and asks Gemini to parse the CV.
# Uses llm_plain (no tools) to avoid the 400 error.
def extractor_parse_node(state: State) -> dict:

    parse_prompt = f"""
You are a CV extractor agent. Below is the raw text from a CV file.
Parse it and extract ALL of the following fields:

  - Name
  - Email
  - Phone
  - Location
  - Summary
  - Skills (list every skill mentioned)
  - Work Experience (for each job: title, company, duration, description)
  - Education (for each entry: degree, institution, year)
  - Languages
  - Certifications

Format the output clearly with headings for each section.
If a field is not found, write "Not found" for that field.

CV TEXT:
{state['raw_cv_text']}
"""
    # Use llm_plain — fresh prompt, no message history, no 400 error
    response = llm_plain.invoke([HumanMessage(content=parse_prompt)])

    return {
        "messages":     [response],         # add Gemini's parsed CV to history
        "extracted_cv": response.content,   # save parsed result to state for Agent 2
    }


# ── ROUTING for Agent 1 ──────────────────────────────────────
# After extractor_agent_node: did Gemini call a tool?
# YES -> extractor_tool_node
# NO  -> something went wrong, go to END
def extractor_should_use_tool(state: State) -> str:
    last = state["messages"][-1]                         # get Gemini's last message
    if hasattr(last, "tool_calls") and last.tool_calls:  # check for tool calls
        return "extractor_tool_node"                     # yes -> run the tool
    return END                                           # no  -> stop (shouldn't happen)


# ============================================================
#
#  ██████  AGENT 2 — VALIDATOR
#
#  Nodes:
#    validator_agent_node  — asks Gemini to re-read the file to verify
#    validator_tool_node   — runs the tool, gets raw text again
#    validator_node        — compares raw text vs extracted_cv, reports issues
#
#  NOTE: Agent 2 re-reads the file itself so it can independently
#        verify the data — it doesn't just trust Agent 1's output.
#
# ============================================================


# ── NODE 2A: validator_agent_node ────────────────────────────
# Asks Gemini to call the right tool to re-read the file.
# This is identical in structure to extractor_agent_node.
def validator_agent_node(state: State) -> dict:

    prompt = f"""
You are a CV validator agent.
You need to re-read this file to verify extracted data: {state['file_path']}

Look at the file extension:
  - If it ends with .pdf  -> call the read_pdf tool
  - If it ends with .docx -> call the read_docx tool

Call the correct tool now with the exact file path.
"""
    # Send to Gemini WITH tools — it will respond with a tool call
    # We send a fresh HumanMessage (not the full history) to avoid
    # any confusion from Agent 1's messages being in the history
    response = llm_with_tools.invoke([HumanMessage(content=prompt)])

    return {"messages": [response]}   # save Gemini's tool-call response to history


# ── NODE 2B: validator_tool_node ─────────────────────────────
# Runs the tool again so Validator has its own copy of the raw text.
def validator_tool_node(state: State) -> dict:

    results = run_tool_calls(state)   # run the tool(s) Gemini called

    return {"messages": results}      # add ToolMessage to history
                                      # (we already have raw_cv_text in state from Agent 1
                                      #  but Agent 2 reads it fresh for independence)


# ── NODE 2C: validator_node ──────────────────────────────────
# Compares Agent 1's parsed CV against the raw file text.
# Reports what is correct, missing, or wrong.
# Uses llm_plain (no tools) — fresh prompt, no 400 error.
def validator_node(state: State) -> dict:

    # Get the raw text that Agent 2 just re-extracted
    # (the last ToolMessage in history belongs to Agent 2's tool call)
    raw_text_for_validation = ""
    for msg in reversed(state["messages"]):   # loop backwards through messages
        if isinstance(msg, ToolMessage):       # find the most recent ToolMessage
            raw_text_for_validation = msg.content
            break                             # stop at the first one we find

    validate_prompt = f"""
You are a CV validator agent. Your job is to validate the work of an extractor agent.

You have two inputs:

1. EXTRACTED CV (what Agent 1 parsed):
{state['extracted_cv']}

2. ORIGINAL RAW TEXT (from the actual file — use this as ground truth):
{raw_text_for_validation}

Your validation tasks:
  - Check every field: Name, Email, Phone, Location, Summary, Skills,
    Work Experience, Education, Languages, Certifications
  - For each field, confirm if it is CORRECT, MISSING, or WRONG
  - If WRONG or MISSING, state what the correct value should be
  - Give an overall confidence score from 0 to 100
  - Write a short summary of your findings

Format your report clearly with these sections:
  FIELD-BY-FIELD VALIDATION
  ISSUES FOUND
  OVERALL CONFIDENCE SCORE
  SUMMARY
"""
    # Use llm_plain — fresh prompt, no tools, no 400 error
    response = llm_plain.invoke([HumanMessage(content=validate_prompt)])

    return {
        "messages":   [response],          # add validation report to history
        "validation": response.content,    # save report to state
    }


# ── ROUTING for Agent 2 ──────────────────────────────────────
# After validator_agent_node: did Gemini call a tool?
# YES -> validator_tool_node
# NO  -> something went wrong, go to END
def validator_should_use_tool(state: State) -> str:
    last = state["messages"][-1]                         # get Gemini's last message
    if hasattr(last, "tool_calls") and last.tool_calls:  # check for tool calls
        return "validator_tool_node"                     # yes -> run the tool
    return END                                           # no  -> stop


# ============================================================
#  BUILD THE GRAPH
#
#  Full flow:
#
#  START
#    -> extractor_agent_node   (Agent 1 picks tool)
#    -> extractor_tool_node    (runs tool, gets raw text)
#    -> extractor_parse_node   (parses CV into fields)
#    -> validator_agent_node   (Agent 2 picks tool to re-read file)
#    -> validator_tool_node    (runs tool again independently)
#    -> validator_node         (compares & validates)
#    -> END
# ============================================================
graph = StateGraph(State)   # create the graph using our State shape

# Register all 6 nodes
graph.add_node("extractor_agent_node",  extractor_agent_node)   # Agent 1: pick tool
graph.add_node("extractor_tool_node",   extractor_tool_node)    # Agent 1: run tool
graph.add_node("extractor_parse_node",  extractor_parse_node)   # Agent 1: parse CV

graph.add_node("validator_agent_node",  validator_agent_node)   # Agent 2: pick tool
graph.add_node("validator_tool_node",   validator_tool_node)    # Agent 2: run tool
graph.add_node("validator_node",        validator_node)         # Agent 2: validate

# Wire up the edges
graph.add_edge(START, "extractor_agent_node")                   # always start at Agent 1

graph.add_conditional_edges(                                    # after Agent 1's agent node:
    "extractor_agent_node",
    extractor_should_use_tool,                                  # route based on tool call
    {"extractor_tool_node": "extractor_tool_node", END: END}   # yes -> tool, no -> end
)

graph.add_edge("extractor_tool_node",  "extractor_parse_node") # tool done -> parse
graph.add_edge("extractor_parse_node", "validator_agent_node") # parse done -> Agent 2 starts

graph.add_conditional_edges(                                    # after Agent 2's agent node:
    "validator_agent_node",
    validator_should_use_tool,                                  # route based on tool call
    {"validator_tool_node": "validator_tool_node", END: END}   # yes -> tool, no -> end
)

graph.add_edge("validator_tool_node", "validator_node")        # tool done -> validate
graph.add_edge("validator_node",      END)                     # validate done -> finished

app = graph.compile()   # compile into a runnable app


# ============================================================
#  RUN THE APP
# ============================================================
result = app.invoke({
    "messages":     [],         # empty message history at start
    "file_path":    FILE_PATH,  # file path from the top of this file
    "raw_cv_text":  "",         # will be filled by extractor_tool_node
    "extracted_cv": "",         # will be filled by extractor_parse_node
    "validation":   "",         # will be filled by validator_node
})

# ── Print Agent 1 result ─────────────────────────────────────
print("\n" + "="*60)
print("  AGENT 1 — EXTRACTED CV")
print("="*60)
print(result["extracted_cv"])   # Agent 1's parsed CV

# ── Print Agent 2 result ─────────────────────────────────────
print("\n" + "="*60)
print("  AGENT 2 — VALIDATION REPORT")
print("="*60)
print(result["validation"])     # Agent 2's validation report
print("="*60)