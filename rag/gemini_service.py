"""
Gemini RAG Service

Production-ready RAG system using Gemini for summarization, QA, and
conversational interfaces with consent-aware processing.
"""

import google.generativeai as genai
from google.cloud import aiplatform
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
from dataclasses import dataclass
import logging
from pathlib import Path
import json

logger = logging.getLogger(__name__)


@dataclass
class RAGConfig:
    """Configuration for RAG system."""
    model_name: str = "gemini-1.5-pro"
    temperature: float = 0.2
    max_output_tokens: int = 2048
    top_p: float = 0.95
    top_k: int = 40
    embedding_model: str = "text-embedding-004"
    embedding_dimension: int = 768
    top_k_retrieval: int = 5
    hybrid_alpha: float = 0.7  # Weight for vector search vs BM25


class GeminiService:
    """
    Gemini-powered service for summarization, QA, and conversational AI.
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        config: Optional[RAGConfig] = None,
        project_id: Optional[str] = None,
        location: str = "us-central1"
    ):
        """
        Initialize Gemini service.
        
        Args:
            api_key: Google API key
            config: RAG configuration
            project_id: GCP project ID
            location: GCP location
        """
        self.config = config or RAGConfig()
        
        # Configure Gemini
        if api_key:
            genai.configure(api_key=api_key)
        
        # Initialize Vertex AI
        if project_id:
            aiplatform.init(project=project_id, location=location)
        
        # Initialize model
        self.model = genai.GenerativeModel(
            model_name=self.config.model_name,
            generation_config={
                "temperature": self.config.temperature,
                "max_output_tokens": self.config.max_output_tokens,
                "top_p": self.config.top_p,
                "top_k": self.config.top_k
            },
            safety_settings={
                "HARM_CATEGORY_HARASSMENT": "BLOCK_MEDIUM_AND_ABOVE",
                "HARM_CATEGORY_HATE_SPEECH": "BLOCK_MEDIUM_AND_ABOVE",
                "HARM_CATEGORY_SEXUALLY_EXPLICIT": "BLOCK_MEDIUM_AND_ABOVE",
                "HARM_CATEGORY_DANGEROUS_CONTENT": "BLOCK_MEDIUM_AND_ABOVE"
            }
        )
        
        # Chat session
        self.chat = None
        
        logger.info(f"Gemini service initialized with model: {self.config.model_name}")
    
    def generate_embeddings(
        self,
        texts: List[str],
        task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> np.ndarray:
        """
        Generate embeddings for texts.
        
        Args:
            texts: List of texts to embed
            task_type: Task type (RETRIEVAL_DOCUMENT, RETRIEVAL_QUERY, etc.)
            
        Returns:
            Embedding matrix
        """
        try:
            embeddings = []
            
            for text in texts:
                result = genai.embed_content(
                    model=f"models/{self.config.embedding_model}",
                    content=text,
                    task_type=task_type
                )
                embeddings.append(result['embedding'])
            
            return np.array(embeddings)
        
        except Exception as e:
            logger.error(f"Error generating embeddings: {str(e)}")
            raise
    
    def summarize_text(
        self,
        text: str,
        max_length: int = 200,
        style: str = "concise"
    ) -> str:
        """
        Summarize text using Gemini.
        
        Args:
            text: Text to summarize
            max_length: Maximum summary length in words
            style: Summary style (concise, detailed, bullet_points)
            
        Returns:
            Summary text
        """
        style_prompts = {
            "concise": "Provide a concise summary in 2-3 sentences.",
            "detailed": "Provide a detailed summary covering all key points.",
            "bullet_points": "Provide a summary as bullet points."
        }
        
        prompt = f"""
Summarize the following text. {style_prompts.get(style, style_prompts['concise'])}
Maximum length: {max_length} words.

Text:
{text}

Summary:
"""
        
        try:
            response = self.model.generate_content(prompt)
            return response.text.strip()
        
        except Exception as e:
            logger.error(f"Error summarizing text: {str(e)}")
            raise
    
    def summarize_incident_reports(
        self,
        reports: List[Dict[str, Any]],
        include_metadata: bool = True
    ) -> str:
        """
        Summarize multiple incident reports.
        
        Args:
            reports: List of incident report dictionaries
            include_metadata: Whether to include metadata in summary
            
        Returns:
            Consolidated summary
        """
        # Format reports
        formatted_reports = []
        for i, report in enumerate(reports, 1):
            formatted = f"Report {i}:\n"
            formatted += f"- Type: {report.get('type', 'Unknown')}\n"
            formatted += f"- Location: {report.get('location', 'Unknown')}\n"
            formatted += f"- Description: {report.get('description', '')}\n"
            if include_metadata:
                formatted += f"- Timestamp: {report.get('timestamp', 'Unknown')}\n"
                formatted += f"- Priority: {report.get('priority', 'Unknown')}\n"
            formatted_reports.append(formatted)
        
        reports_text = "\n\n".join(formatted_reports)
        
        prompt = f"""
You are an AI assistant for government officials. Analyze and summarize the following incident reports.
Provide:
1. Overall situation summary
2. Key patterns or trends
3. Urgent items requiring immediate attention
4. Recommended actions

Incident Reports:
{reports_text}

Summary:
"""
        
        try:
            response = self.model.generate_content(prompt)
            return response.text.strip()
        
        except Exception as e:
            logger.error(f"Error summarizing incident reports: {str(e)}")
            raise
    
    def answer_question(
        self,
        question: str,
        context: str,
        include_sources: bool = True
    ) -> Dict[str, Any]:
        """
        Answer question based on context.
        
        Args:
            question: User question
            context: Context for answering
            include_sources: Whether to include source references
            
        Returns:
            Answer with metadata
        """
        prompt = f"""
Based on the following context, answer the question accurately and concisely.
If the answer is not in the context, say "I don't have enough information to answer that."
{f"Include references to specific parts of the context." if include_sources else ""}

Context:
{context}

Question: {question}

Answer:
"""
        
        try:
            response = self.model.generate_content(prompt)
            answer = response.text.strip()
            
            return {
                "answer": answer,
                "question": question,
                "has_answer": "don't have enough information" not in answer.lower(),
                "confidence": self._estimate_confidence(answer)
            }
        
        except Exception as e:
            logger.error(f"Error answering question: {str(e)}")
            raise
    
    def start_conversation(self, system_prompt: Optional[str] = None):
        """
        Start a new conversation session.
        
        Args:
            system_prompt: System prompt for conversation
        """
        if system_prompt:
            self.chat = self.model.start_chat(history=[
                {"role": "user", "parts": [system_prompt]},
                {"role": "model", "parts": ["Understood. I'm ready to assist."]}
            ])
        else:
            self.chat = self.model.start_chat()
        
        logger.info("New conversation started")
    
    def send_message(
        self,
        message: str,
        consent_metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Send message in conversation.
        
        Args:
            message: User message
            consent_metadata: Consent metadata for data usage
            
        Returns:
            Model response
        """
        if self.chat is None:
            self.start_conversation()
        
        # Check consent if provided
        if consent_metadata and not self._check_consent(consent_metadata):
            return "I cannot process this request due to consent restrictions."
        
        try:
            response = self.chat.send_message(message)
            return response.text.strip()
        
        except Exception as e:
            logger.error(f"Error sending message: {str(e)}")
            raise
    
    def generate_recommendations(
        self,
        situation: Dict[str, Any],
        constraints: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Generate actionable recommendations.
        
        Args:
            situation: Current situation description
            constraints: Constraints for recommendations
            
        Returns:
            List of recommendations
        """
        situation_text = json.dumps(situation, indent=2)
        constraints_text = json.dumps(constraints, indent=2) if constraints else "None"
        
        prompt = f"""
You are an AI advisor for government decision-makers. Based on the following situation,
provide 3-5 specific, actionable recommendations.

For each recommendation, provide:
1. Action: What to do
2. Rationale: Why this action is recommended
3. Expected Impact: What outcomes to expect
4. Priority: High, Medium, or Low
5. Timeline: When to implement

Current Situation:
{situation_text}

Constraints:
{constraints_text}

Recommendations:
"""
        
        try:
            response = self.model.generate_content(prompt)
            recommendations_text = response.text.strip()
            
            # Parse recommendations (simplified)
            return [{
                "text": recommendations_text,
                "generated_at": "now"
            }]
        
        except Exception as e:
            logger.error(f"Error generating recommendations: {str(e)}")
            raise
    
    def explain_decision(
        self,
        decision: str,
        factors: List[Dict[str, Any]],
        target_audience: str = "citizen"
    ) -> str:
        """
        Generate explanation for a decision.
        
        Args:
            decision: Decision made
            factors: Factors that influenced the decision
            target_audience: Target audience (citizen, official, technical)
            
        Returns:
            Explanation text
        """
        factors_text = "\n".join([
            f"- {f['name']}: {f['value']} (weight: {f.get('weight', 'N/A')})"
            for f in factors
        ])
        
        audience_styles = {
            "citizen": "simple, non-technical language that a general citizen can understand",
            "official": "professional language suitable for government officials",
            "technical": "technical language with details for data scientists and engineers"
        }
        
        style = audience_styles.get(target_audience, audience_styles["citizen"])
        
        prompt = f"""
Explain the following decision in {style}.
Be transparent, factual, and helpful.

Decision: {decision}

Factors Considered:
{factors_text}

Explanation:
"""
        
        try:
            response = self.model.generate_content(prompt)
            return response.text.strip()
        
        except Exception as e:
            logger.error(f"Error explaining decision: {str(e)}")
            raise
    
    def _estimate_confidence(self, answer: str) -> float:
        """Estimate confidence in answer (simplified)."""
        uncertainty_phrases = [
            "might", "maybe", "possibly", "unclear",
            "don't know", "not sure", "uncertain"
        ]
        
        answer_lower = answer.lower()
        uncertainty_count = sum(
            phrase in answer_lower for phrase in uncertainty_phrases
        )
        
        # Simple heuristic
        confidence = max(0.5, 1.0 - (uncertainty_count * 0.15))
        return confidence
    
    def _check_consent(self, consent_metadata: Dict[str, Any]) -> bool:
        """Check if consent allows processing."""
        # Simplified consent check
        return consent_metadata.get("data_usage_allowed", False)


class HybridRetriever:
    """
    Hybrid retrieval combining vector search and BM25.
    """
    
    def __init__(
        self,
        gemini_service: GeminiService,
        alpha: float = 0.7
    ):
        """
        Initialize hybrid retriever.
        
        Args:
            gemini_service: Gemini service for embeddings
            alpha: Weight for vector search (1-alpha for BM25)
        """
        self.gemini_service = gemini_service
        self.alpha = alpha
        self.documents = []
        self.embeddings = None
    
    def index_documents(self, documents: List[Dict[str, Any]]):
        """
        Index documents for retrieval.
        
        Args:
            documents: List of documents with 'text' and 'metadata'
        """
        self.documents = documents
        
        # Generate embeddings
        texts = [doc['text'] for doc in documents]
        self.embeddings = self.gemini_service.generate_embeddings(
            texts,
            task_type="RETRIEVAL_DOCUMENT"
        )
        
        logger.info(f"Indexed {len(documents)} documents")
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents.
        
        Args:
            query: Query text
            top_k: Number of documents to retrieve
            
        Returns:
            List of relevant documents with scores
        """
        # Generate query embedding
        query_embedding = self.gemini_service.generate_embeddings(
            [query],
            task_type="RETRIEVAL_QUERY"
        )[0]
        
        # Vector search
        vector_scores = np.dot(self.embeddings, query_embedding)
        vector_scores = (vector_scores + 1) / 2  # Normalize to [0, 1]
        
        # BM25 (simplified)
        bm25_scores = self._bm25_score(query)
        
        # Hybrid scores
        hybrid_scores = (
            self.alpha * vector_scores +
            (1 - self.alpha) * bm25_scores
        )
        
        # Get top-k
        top_indices = np.argsort(hybrid_scores)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            results.append({
                **self.documents[idx],
                "score": float(hybrid_scores[idx]),
                "vector_score": float(vector_scores[idx]),
                "bm25_score": float(bm25_scores[idx])
            })
        
        return results
    
    def _bm25_score(self, query: str) -> np.ndarray:
        """Simplified BM25 scoring."""
        query_terms = set(query.lower().split())
        scores = np.zeros(len(self.documents))
        
        for i, doc in enumerate(self.documents):
            doc_terms = set(doc['text'].lower().split())
            overlap = len(query_terms & doc_terms)
            scores[i] = overlap / (len(query_terms) + 1e-8)
        
        return scores


if __name__ == "__main__":
    # Example usage
    print("=== Gemini RAG Service Examples ===\n")
    
    # Initialize service (requires API key)
    # service = GeminiService(api_key="YOUR_API_KEY")
    
    print("Note: Set up API key to run examples")
    print("\nExample capabilities:")
    print("1. Text summarization")
    print("2. Incident report summarization")
    print("3. Question answering")
    print("4. Conversational AI")
    print("5. Recommendation generation")
    print("6. Decision explanation")
    print("7. Hybrid retrieval (vector + BM25)")
