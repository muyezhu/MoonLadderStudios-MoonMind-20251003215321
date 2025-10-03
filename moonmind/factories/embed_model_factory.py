from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.embeddings.google import GeminiEmbedding
from llama_index.embeddings.openai import OpenAIEmbedding
import logging

from ..config.settings import AppSettings

logger = logging.getLogger(__name__)


def build_embed_model(settings: AppSettings):
    """Build embedding model based on the default embed provider"""
    provider = settings.default_embed_provider.lower()
    
    if provider == "ollama":
        logger.info(f"Using Ollama embeddings with model: {settings.ollama.ollama_embeddings_model}")
        return OllamaEmbedding(
            base_url=settings.ollama.ollama_base_url,
            model_name=settings.ollama.ollama_embeddings_model
        ), settings.ollama.ollama_embeddings_dimensions
    
    elif provider == "google":
        if not settings.google.google_api_key:
            raise ValueError("Google API key is not set but Google is selected as embed provider")
        logger.info(f"Using Google embeddings with model: {settings.google.google_embeddings_model}")
        return GeminiEmbedding(
            api_key=settings.google.google_api_key,
            model_name=settings.google.google_embeddings_model
        ), settings.google.google_embeddings_dimensions
    
    elif provider == "openai":
        if not settings.openai.openai_api_key:
            raise ValueError("OpenAI API key is not set but OpenAI is selected as embed provider")
        logger.info(f"Using OpenAI embeddings with model: {settings.openai.openai_embeddings_model}")
        # OpenAI embeddings have different dimensions based on the model
        # text-embedding-ada-002 has 1536 dimensions
        # text-embedding-3-small has 1536 dimensions
        # text-embedding-3-large has 3072 dimensions
        dimensions = 1536  # Default for ada-002 and 3-small
        if "large" in settings.openai.openai_embeddings_model:
            dimensions = 3072
        return OpenAIEmbedding(
            api_key=settings.openai.openai_api_key,
            model=settings.openai.openai_embeddings_model
        ), dimensions
    
    else:
        # Fallback to Google if provider is unknown
        logger.warning(f"Unknown embed provider '{provider}', falling back to Google")
        if not settings.google.google_api_key:
            raise ValueError("Google API key is not set for fallback embed provider")
        return GeminiEmbedding(
            api_key=settings.google.google_api_key,
            model_name=settings.google.google_embeddings_model
        ), settings.google.google_embeddings_dimensions
