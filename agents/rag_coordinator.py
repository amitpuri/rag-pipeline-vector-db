"""
rag_coordinator.py
------------------
Coordinator agent for RAG pipeline.
Demonstrates integration with the RAG agent using A2A protocol.
"""

import os
import requests
import anthropic


class RAGCoordinator:
    """
    Coordinator that works with the RAG agent via A2A protocol.
    Demonstrates multi-step workflows and agent coordination.
    """
    
    def __init__(self, gateway_url: str = "http://localhost:3000"):
        """
        Initialize the coordinator.
        
        Args:
            gateway_url: URL of the Agent Gateway
        """
        self.gateway_url = gateway_url
        self.rag_agent_url = None
        self.claude = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))
        self.model = "claude-sonnet-4-20250514"
        
    def discover_rag_agent(self):
        """Discover the RAG agent via agent card."""
        try:
            response = requests.get(f"{self.gateway_url}/.well-known/agent.json")
            response.raise_for_status()
            agent_card = response.json()
            
            self.rag_agent_url = agent_card.get("url", self.gateway_url)
            print(f"Discovered RAG agent: {agent_card.get('name')}")
            print(f"Skills: {[skill['name'] for skill in agent_card.get('skills', [])]}")
            return agent_card
        except requests.RequestException as e:
            print(f"Error discovering agent: {e}")
            return None
    
    def send_task(self, user_message: str) -> dict:
        """
        Send a task to the RAG agent.
        
        Args:
            user_message: User's message/question
        
        Returns:
            Task response
        """
        if not self.rag_agent_url:
            self.discover_rag_agent()
        
        task_request = {
            "id": f"coord-task-{os.urandom(4).hex()}",
            "message": {
                "role": "user",
                "parts": [{"kind": "text", "text": user_message}]
            }
        }
        
        try:
            response = requests.post(
                f"{self.gateway_url}/tasks/send",
                json=task_request,
                headers={"Content-Type": "application/json"}
            )
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            return {"error": str(e)}
    
    def ingest_documents(self, directory: str) -> dict:
        """
        Ingest documents from a directory.
        
        Args:
            directory: Path to documents directory
        
        Returns:
            Task response
        """
        message = f"Ingest documents from {directory}"
        print(f"Ingesting documents from {directory}...")
        return self.send_task(message)
    
    def ask_question(self, question: str) -> dict:
        """
        Ask a question about the ingested documents.
        
        Args:
            question: User's question
        
        Returns:
            Task response with answer
        """
        print(f"Asking: {question}")
        return self.send_task(question)
    
    def search_documents(self, query: str) -> dict:
        """
        Search for documents without answering a question.
        
        Args:
            query: Search query
        
        Returns:
            Task response with search results
        """
        message = f"Search for {query}, do not answer"
        print(f"Searching for: {query}")
        return self.send_task(message)
    
    def interactive_session(self):
        """Run an interactive session with the RAG agent."""
        print("=" * 60)
        print("RAG Coordinator - Interactive Session")
        print("=" * 60)
        print()
        
        # Discover agent
        if not self.discover_rag_agent():
            print("Failed to discover RAG agent. Make sure Agent Gateway is running.")
            return
        
        print("\nCommands:")
        print("  ingest <directory>  - Ingest documents from directory")
        print("  ask <question>       - Ask a question about documents")
        print("  search <query>       - Search for documents")
        print("  quit                 - Exit")
        print()
        
        while True:
            try:
                user_input = input("RAG> ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() in ["quit", "exit", "q"]:
                    print("Goodbye!")
                    break
                
                # Parse command
                parts = user_input.split(maxsplit=1)
                command = parts[0].lower()
                argument = parts[1] if len(parts) > 1 else ""
                
                if command == "ingest":
                    if argument:
                        result = self.ingest_documents(argument)
                        self._display_result(result)
                    else:
                        print("Usage: ingest <directory>")
                
                elif command == "ask":
                    if argument:
                        result = self.ask_question(argument)
                        self._display_result(result)
                    else:
                        print("Usage: ask <question>")
                
                elif command == "search":
                    if argument:
                        result = self.search_documents(argument)
                        self._display_result(result)
                    else:
                        print("Usage: search <query>")
                
                else:
                    # Treat as a question by default
                    result = self.ask_question(user_input)
                    self._display_result(result)
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")
    
    def _display_result(self, result: dict):
        """Display the result from a task."""
        if "error" in result:
            print(f"Error: {result['error']}")
            return
        
        status = result.get("status", {})
        state = status.get("state", "unknown")
        
        print(f"\nStatus: {state}")
        
        if state == "completed":
            result_data = result.get("result", {})
            parts = result_data.get("parts", [])
            if parts:
                for part in parts:
                    if part.get("kind") == "text":
                        print(f"\n{part.get('text', '')}")
        elif state == "failed":
            message = status.get("message", "Unknown error")
            print(f"Failed: {message}")
        
        print()


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="RAG Coordinator")
    parser.add_argument("--gateway", default="http://localhost:3000", 
                       help="Agent Gateway URL")
    parser.add_argument("--ingest", metavar="DIRECTORY", 
                       help="Ingest documents from directory")
    parser.add_argument("--ask", metavar="QUESTION", 
                       help="Ask a question")
    parser.add_argument("--search", metavar="QUERY", 
                       help="Search for documents")
    parser.add_argument("--interactive", action="store_true",
                       help="Run interactive session")
    
    args = parser.parse_args()
    
    coordinator = RAGCoordinator(gateway_url=args.gateway)
    
    if args.ingest:
        result = coordinator.ingest_documents(args.ingest)
        coordinator._display_result(result)
    elif args.ask:
        result = coordinator.ask_question(args.ask)
        coordinator._display_result(result)
    elif args.search:
        result = coordinator.search_documents(args.search)
        coordinator._display_result(result)
    elif args.interactive:
        coordinator.interactive_session()
    else:
        # Default to interactive
        print("Starting interactive session...")
        coordinator.interactive_session()


if __name__ == "__main__":
    main()