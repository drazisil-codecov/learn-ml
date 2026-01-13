"""
================================================================================
07_build_an_agent.py - Build Your Own AI Agent from Scratch
================================================================================

This file shows you exactly how to build an agent - the wrapper that turns
a "text predictor" into something that can actually DO things.

WHAT YOU'LL BUILD:
1. Tool definitions (what the model can do)
2. Tool executor (actually does the things)
3. Agent loop (orchestrates everything)

REQUIREMENTS:
- Ollama installed (ollama.ai)
- A model that supports tools (llama3.1, mistral, etc.)

Run: ollama pull llama3.1
Then: python 07_build_an_agent.py

================================================================================
"""

import json
import os
import subprocess
from datetime import datetime

# Check if ollama package is available
try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False
    print("Note: 'ollama' package not installed. Install with: pip install ollama")
    print("Showing code structure anyway...\n")


# ==============================================================================
# PART 1: Define Your Tools
# ==============================================================================

print("=" * 70)
print("PART 1: Defining Tools")
print("=" * 70)

print("""
Tools are just descriptions that tell the model what it CAN do.
The model doesn't execute them - it just outputs "I want to call X with Y".
YOU execute them in your agent code.
""")

# Tool definitions follow JSON Schema format
# This is the "standard" most providers agree on

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file from the filesystem",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The path to the file to read"
                    }
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The path to the file to write"
                    },
                    "content": {
                        "type": "string",
                        "description": "The content to write to the file"
                    }
                },
                "required": ["path", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "List files and folders in a directory",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The directory path to list"
                    }
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Execute Python code and return the output",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "The Python code to execute"
                    }
                },
                "required": ["code"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current date and time",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a mathematical expression",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The math expression to evaluate, e.g., '2 + 2 * 3'"
                    }
                },
                "required": ["expression"]
            }
        }
    }
]

print(f"  Defined {len(TOOLS)} tools:")
for tool in TOOLS:
    name = tool["function"]["name"]
    desc = tool["function"]["description"][:50]
    print(f"    - {name}: {desc}...")


# ==============================================================================
# PART 2: Implement Tool Execution
# ==============================================================================

print("\n" + "=" * 70)
print("PART 2: Implementing Tool Execution")
print("=" * 70)

print("""
The model outputs "I want to call tool X with arguments Y".
This function ACTUALLY DOES IT.

This is where the "agent" has real power - it can affect the world.
Be careful what tools you give it!
""")


def execute_tool(tool_name: str, arguments: dict) -> str:
    """
    Execute a tool and return the result as a string.
    
    This is the bridge between "model wants to do X" and "X actually happens".
    
    Args:
        tool_name: Name of the tool to execute
        arguments: Dictionary of arguments for the tool
    
    Returns:
        String result to feed back to the model
    """
    
    print(f"\n  [EXECUTING] {tool_name}({arguments})")
    
    try:
        # ----- READ FILE -----
        if tool_name == "read_file":
            path = arguments.get("path", "")
            if not os.path.exists(path):
                return f"Error: File '{path}' not found"
            with open(path, "r") as f:
                content = f.read()
            # Truncate if too long (context limits!)
            if len(content) > 2000:
                content = content[:2000] + "\n... [truncated]"
            return content
        
        # ----- WRITE FILE -----
        elif tool_name == "write_file":
            path = arguments.get("path", "")
            content = arguments.get("content", "")
            # Safety: only allow writing in current directory
            if ".." in path or path.startswith("/"):
                return "Error: Can only write files in current directory"
            with open(path, "w") as f:
                f.write(content)
            return f"Successfully wrote {len(content)} characters to {path}"
        
        # ----- LIST DIRECTORY -----
        elif tool_name == "list_directory":
            path = arguments.get("path", ".")
            if not os.path.exists(path):
                return f"Error: Directory '{path}' not found"
            files = os.listdir(path)
            return "\n".join(files)
        
        # ----- RUN PYTHON -----
        elif tool_name == "run_python":
            code = arguments.get("code", "")
            # DANGER: This executes arbitrary code!
            # In production, you'd sandbox this heavily
            try:
                # Use subprocess for some isolation
                result = subprocess.run(
                    ["python", "-c", code],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                output = result.stdout
                if result.stderr:
                    output += f"\nStderr: {result.stderr}"
                return output or "(no output)"
            except subprocess.TimeoutExpired:
                return "Error: Code execution timed out"
            except Exception as e:
                return f"Error executing code: {e}"
        
        # ----- GET CURRENT TIME -----
        elif tool_name == "get_current_time":
            return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # ----- CALCULATOR -----
        elif tool_name == "calculator":
            expression = arguments.get("expression", "")
            # Safety: only allow math operations
            allowed_chars = set("0123456789+-*/.() ")
            if not all(c in allowed_chars for c in expression):
                return "Error: Invalid characters in expression"
            try:
                result = eval(expression)  # Safe because we filtered chars
                return str(result)
            except Exception as e:
                return f"Error: {e}"
        
        # ----- UNKNOWN TOOL -----
        else:
            return f"Error: Unknown tool '{tool_name}'"
    
    except Exception as e:
        return f"Error executing {tool_name}: {e}"


# Test tool execution
print("\n  Testing tools:")
print(f"    get_current_time: {execute_tool('get_current_time', {})}")
print(f"    calculator 2+2*3: {execute_tool('calculator', {'expression': '2+2*3'})}")
print(f"    list_directory .: {execute_tool('list_directory', {'path': '.'})[:50]}...")


# ==============================================================================
# PART 3: The Agent Loop
# ==============================================================================

print("\n" + "=" * 70)
print("PART 3: The Agent Loop")
print("=" * 70)

print("""
This is the heart of an agent:
1. Send message to model (with tool definitions)
2. Model responds with text OR tool calls
3. If tool calls: execute them, feed results back, goto 1
4. If just text: we're done, return to user

The agent keeps looping until the model is satisfied.
""")


class SimpleAgent:
    """
    A minimal agent that can use tools to accomplish tasks.
    
    This demonstrates the core agent pattern:
    - Maintain conversation history
    - Parse tool calls from model output
    - Execute tools
    - Feed results back
    - Loop until done
    """
    
    def __init__(self, model: str = "llama3.1", max_iterations: int = 10):
        """
        Initialize the agent.
        
        Args:
            model: Ollama model name (must support tool use)
            max_iterations: Safety limit to prevent infinite loops
        """
        self.model = model
        self.max_iterations = max_iterations
        self.conversation_history = []
    
    def chat(self, user_message: str) -> str:
        """
        Send a message and get a response, using tools as needed.
        
        This is the main agent loop.
        """
        
        # Add user message to history
        self.conversation_history.append({
            "role": "user",
            "content": user_message
        })
        
        print(f"\n  [USER] {user_message}")
        
        # Agent loop
        for iteration in range(self.max_iterations):
            print(f"\n  [ITERATION {iteration + 1}]")
            
            # Call the model
            if not OLLAMA_AVAILABLE:
                print("    (Ollama not available - showing what would happen)")
                return "(Demo mode - install ollama package to run for real)"
            
            response = ollama.chat(
                model=self.model,
                messages=self.conversation_history,
                tools=TOOLS
            )
            
            message = response["message"]
            
            # Check if model wants to use tools
            if message.get("tool_calls"):
                print(f"    Model wants to use {len(message['tool_calls'])} tool(s)")
                
                # Add assistant's response (with tool calls) to history
                self.conversation_history.append(message)
                
                # Execute each tool call
                for tool_call in message["tool_calls"]:
                    tool_name = tool_call["function"]["name"]
                    
                    # Parse arguments (might be string or dict)
                    args = tool_call["function"]["arguments"]
                    if isinstance(args, str):
                        args = json.loads(args)
                    
                    # Execute the tool
                    result = execute_tool(tool_name, args)
                    
                    print(f"    [RESULT] {result[:100]}...")
                    
                    # Add tool result to history
                    self.conversation_history.append({
                        "role": "tool",
                        "content": result
                    })
                
                # Continue loop - model will process tool results
                continue
            
            else:
                # No tool calls - model is done, return response
                final_response = message.get("content", "")
                print(f"    [FINAL] {final_response[:100]}...")
                
                # Add to history
                self.conversation_history.append(message)
                
                return final_response
        
        return "Error: Max iterations reached"
    
    def reset(self):
        """Clear conversation history."""
        self.conversation_history = []


# ==============================================================================
# PART 4: Using the Agent
# ==============================================================================

print("\n" + "=" * 70)
print("PART 4: Demo - Using the Agent")
print("=" * 70)


def demo():
    """Run a demo of the agent."""
    
    agent = SimpleAgent(model="llama3.1")
    
    # Test queries that require tool use
    test_queries = [
        "What time is it right now?",
        "What's 42 * 17 + 99?",
        "List the files in the current directory",
    ]
    
    print("\n  Running demo queries...\n")
    
    for query in test_queries:
        print("-" * 50)
        response = agent.chat(query)
        print(f"\n  Response: {response}\n")
        agent.reset()  # Clear history between queries


if OLLAMA_AVAILABLE:
    try:
        demo()
    except Exception as e:
        print(f"\n  Demo failed: {e}")
        print("  Make sure Ollama is running: ollama serve")
        print("  And you have a model: ollama pull llama3.1")
else:
    print("\n  To run the demo:")
    print("  1. Install Ollama: https://ollama.ai")
    print("  2. Run: ollama pull llama3.1")
    print("  3. Install package: pip install ollama")
    print("  4. Run this script again")


# ==============================================================================
# PART 5: Understanding What Just Happened
# ==============================================================================

print("\n" + "=" * 70)
print("PART 5: What You Just Built")
print("=" * 70)

print("""
┌─────────────────────────────────────────────────────────────────────┐
│  THE AGENT PATTERN                                                  │
│                                                                     │
│  User: "What time is it?"                                           │
│         │                                                           │
│         ▼                                                           │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ AGENT LOOP                                                  │    │
│  │                                                             │    │
│  │  1. Send to model: "What time is it?" + tool definitions   │    │
│  │                          │                                  │    │
│  │                          ▼                                  │    │
│  │  2. Model outputs: <call get_current_time>                  │    │
│  │                          │                                  │    │
│  │                          ▼                                  │    │
│  │  3. Agent EXECUTES: get_current_time()                      │    │
│  │     Result: "2024-01-13 15:42:33"                           │    │
│  │                          │                                  │    │
│  │                          ▼                                  │    │
│  │  4. Feed result back to model                               │    │
│  │                          │                                  │    │
│  │                          ▼                                  │    │
│  │  5. Model outputs: "The current time is 3:42 PM"            │    │
│  │                          │                                  │    │
│  │                          ▼                                  │    │
│  │  6. No more tool calls → return to user                     │    │
│  │                                                             │    │
│  └─────────────────────────────────────────────────────────────┘    │
│         │                                                           │
│         ▼                                                           │
│  User sees: "The current time is 3:42 PM"                           │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘

KEY INSIGHT:
- The MODEL just predicts text (including tool call syntax)
- The AGENT parses tool calls and executes them
- The AGENT feeds results back
- The loop continues until model outputs plain text

The model has no hands. The agent is the hands.
""")


# ==============================================================================
# PART 6: Extending the Agent
# ==============================================================================

print("\n" + "=" * 70)
print("PART 6: Ideas for Extending")
print("=" * 70)

print("""
You now have the foundation. Here's how to make it more powerful:

┌─────────────────────────────────────────────────────────────────────┐
│  MORE TOOLS:                                                        │
│  - web_search: Search the internet                                  │
│  - send_email: Send emails                                          │
│  - query_database: Run SQL queries                                  │
│  - call_api: Make HTTP requests                                     │
│  - edit_file: Surgical file edits (not just overwrite)              │
│                                                                     │
│  BETTER CONTROL:                                                    │
│  - Add system prompt for personality/rules                          │
│  - Add memory (save important facts to file/database)               │
│  - Add reflection ("did I accomplish the goal?")                    │
│  - Add planning ("break this into steps")                           │
│                                                                     │
│  SAFETY:                                                            │
│  - Sandbox code execution (Docker, subprocess limits)               │
│  - Confirm dangerous actions with user                              │
│  - Rate limiting                                                    │
│  - Audit logging                                                    │
│                                                                     │
│  FRAMEWORKS THAT DO THIS FOR YOU:                                   │
│  - LangChain (Python, most popular)                                 │
│  - LlamaIndex (Python, good for RAG)                                │
│  - AutoGPT (Python, autonomous agent)                               │
│  - CrewAI (Python, multi-agent)                                     │
└─────────────────────────────────────────────────────────────────────┘
""")

print("\n✨ Congratulations! You now understand how agents work.")
print("   The 'magic' is just a loop: model → parse → execute → repeat.")
