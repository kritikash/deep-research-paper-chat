#!/usr/bin/env python
from datetime import datetime
from typing import List, Literal, Optional

from crewai import LLM, Agent, Crew, Task, Process
from crewai.flow import Flow, listen, persist, router, start
from pydantic import BaseModel, Field

# from crewai_flow_workshop1.tools.deep_research_paper import (
#     DeepResearchPaper,  # Using the local tool
# )
from crewai.knowledge.source.excel_knowledge_source import ExcelKnowledgeSource


# from deep_research_paper_tool.tool import DeepResearchPaper # Importing tool from crewai tool repository

excel_source = ExcelKnowledgeSource(
    file_paths=["itonicsMockData.xlsx"]
)
class Message(BaseModel):
    role: Literal["user", "assistant"] = "user"
    content: str
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class RouterIntent(BaseModel):
    user_intent: Literal["research", "conversation"]
    research_query: Optional[str] = None
    reasoning: str


class Source(BaseModel):
    url: str
    title: str
    relevant_content: str


class InnovationResult(BaseModel):

    summary: str
    ideas_found: int = 0
    categories_covered: List[str] = []


class FlowState(BaseModel):
    id: str = ""
    user_message: str = ""
    message_history: List[Message] = []
    innovation_query: str = ""
    innovation_result: Optional[InnovationResult] = None
    research_query: Optional[str] = None
    user_intent: str = ""


@persist()
class DeepResearchFlow(Flow[FlowState]):
    def add_message(self, role: str, content: str):
        """Add a message to the message history"""
        new_message = Message(role=role, content=content)
        self.state.message_history.append(new_message)

    @start()
    def starting_flow(self):
        # Add the user message to history
        if self.state.user_message:
            self.add_message("user", self.state.user_message)

        return self.state.user_message

    @router(starting_flow)
    def routing_intent(self):
        llm = LLM(model="gpt-4.1-mini", temperature=0.1, response_format=RouterIntent)

        prompt = f"""
        === TASK ===
        You are an intelligent router that determines user intent and generates research queries when appropriate.

        === INSTRUCTIONS ===
        Analyze the user's message and conversation history to determine the intent. Follow these specific rules:

        **RESEARCH Intent Criteria:**
        - User asks for factual information, studies, or analysis that requires external research
        - User asks follow-up questions about previous research topics mentioned in conversation history
        - User requests investigation into scientific papers, market trends, or data analysis
        - User wants in-depth exploration of complex topics that benefit from comprehensive research

        **CONVERSATION Intent Criteria:**
        - General greetings, casual conversation, or personal questions
        - Simple clarifications that don't require external research
        - Requests for explanations about the system's capabilities
        - Any interaction that is purely conversational in nature

        === INPUT DATA ===
        **Current User Message:**
        {self.state.user_message}

        **Recent Conversation History:**
        {self.state.message_history}

        === OUTPUT REQUIREMENTS ===
        1. **user_intent**: Must be either "research" or "conversation"
        2. **research_query**:
        - If intent is "research": Generate a comprehensive, specific research query that incorporates context from conversation history and current message
        - If intent is "conversation": Set to null
        3. **reasoning**: Provide clear reasoning for your classification decision

        === EXAMPLES ===
        **Research Example:**
        User: "What are the latest studies on climate change impacts?"
        → user_intent: "research", research_query: "latest scientific studies climate change environmental impacts 2024", reasoning: "User requests current research information requiring external sources"

        **Conversation Example:**
        User: "Hello, how are you today?"
        → user_intent: "conversation", research_query: null, reasoning: "General greeting requiring conversational response, no research needed"

        **Follow-up Research Example:**
        Previous context: Discussion about AI ethics
        User: "Can you find more studies about bias in machine learning?"
        → user_intent: "research", research_query: "bias machine learning algorithms studies fairness AI ethics research", reasoning: "Follow-up question on previous AI ethics discussion requiring additional research"

        === CRITICAL REQUIREMENTS ===
        - Be decisive and clear in your classification
        - For research queries, make them specific and actionable for a research agent
        - Consider conversation context when generating research queries
        - Always provide reasoning for your decision"""

        response = llm.call(prompt)

        self.state.research_query = response.research_query
        self.state.user_intent = response.user_intent

        return response.user_intent

    @listen("conversation")
    def follow_up_conversation(self):
        llm = LLM(model="gpt-4.1-mini", temperature=0.2)

        prompt = f"""
        === ROLE ===
        You are a helpful and knowledgeable conversation assistant specialized in guiding users toward valuable research opportunities when appropriate.

        === TASK ===
        Provide a natural, helpful response to the user's message while being mindful of conversation flow and context.

        === CONTEXT ===
        **Current User Message:**
        {self.state.user_message}

        **Recent Conversation History:**
        {self.state.message_history}

        === INSTRUCTIONS ===
        1. **Respond naturally**: Address the user's message directly and conversationally
        2. **Be helpful**: Provide useful information or assistance based on their request
        3. **Guide appropriately**: If the conversation naturally leads toward topics that would benefit from research, gently suggest research options
        4. **Maintain context**: Reference previous conversation points when relevant
        5. **Stay engaging**: Keep the conversation flowing and be personable

        === GUIDANCE OPPORTUNITIES ===
        You have access to an internal innovation knowledge base (Excel data with innovation ideas, trends, and insights).
        When appropriate, you may suggest the user ask research questions to explore:
        - Innovation ideas and trends from the knowledge base
        - Market trends and analysis
        - Technical deep-dives on specific topics
        - Data-driven insights from internal data
        - Categories and themes in the innovation pipeline

        === RESPONSE STYLE ===
        - Be conversational and natural
        - Show understanding of the user's needs
        - Provide actionable next steps when relevant
        - Keep responses concise but comprehensive
        - Be encouraging and supportive

        Respond to the user's message now:"""

        response = llm.call(prompt)

        # Add the conversation response to history
        self.add_message("assistant", response)

        print(f"Conversation response: {response}")
        return response

    @listen("research")
    def handle_research(self):
        print(f"Starting research with query: {self.state.research_query}")

        # Create an Agent that will use the Excel knowledge base
        analyst = Agent(
            role="Innovation & Research Analyst",
            goal="Analyze the internal knowledge base to find relevant innovation ideas, trends, and insights for the user's query",
            backstory="You are an expert analyst with deep access to an internal innovation knowledge base. "
            "You excel at finding relevant ideas, categorizing innovation trends, and providing "
            "comprehensive insights based on internal data. Always ground your answers in the data available.",
            verbose=True,
        )

        # Create a research task
        research_task = Task(
            description=f"""
            Analyze the internal knowledge base to answer the following query:
            {self.state.research_query}

            INSTRUCTIONS:
            - Search through the available knowledge base thoroughly
            - Find all relevant innovation ideas, trends, and data points
            - Synthesize the findings into a comprehensive summary
            - Mention specific ideas, categories, or entries you found
            - If the knowledge base doesn't contain relevant information, say so clearly

            OUTPUT FORMAT:
            Provide a clear, well-structured summary of your findings from the knowledge base.
            Include the number of relevant ideas found and the categories they cover.
            """,
            expected_output="A comprehensive summary of findings from the knowledge base, including relevant ideas, categories, and insights.",
            agent=analyst,
        )

        # Create a Crew with the Excel knowledge source
        research_crew = Crew(
            agents=[analyst],
            tasks=[research_task],
            knowledge_sources=[excel_source],
            process=Process.sequential,
            verbose=True,
        )

        # Execute the crew
        research_result = research_crew.kickoff()

        # Store the result
        result_text = str(research_result)
        self.state.innovation_result = InnovationResult(summary=result_text)

        # Add the research result to conversation history
        self.add_message("assistant", result_text)

        print(f"Research result: {result_text}")
        return result_text


def kickoff():
    research_flow = DeepResearchFlow(tracing=True)
    research_flow.kickoff()


def plot():
    research_flow = DeepResearchFlow()
    research_flow.plot()


if __name__ == "__main__":
    kickoff()
