import logging
import re

logger = logging.getLogger(__name__)


class TextQualityAnalyzer:
    """Analyze text quality and linguistic features"""

    @staticmethod
    def vocabulary_richness(text: str) -> float:
        """Calculate vocabulary richness (unique words / total words)"""
        if not text or len(text.strip()) == 0:
            return 0.0

        words = re.findall(r'\b\w+\b', text.lower())
        if len(words) == 0:
            return 0.0

        unique_words = len(set(words))
        return min(unique_words / len(words), 1.0)

    @staticmethod
    def average_sentence_length(text: str) -> float:
        """Calculate average sentence length"""
        if not text:
            return 0.0

        sentences = re.split(r'[.!?]+', text.strip())
        sentences = [s.strip() for s in sentences if s.strip()]

        if not sentences:
            return 0.0

        total_words = sum(len(re.findall(r'\b\w+\b', sentence)) for sentence in sentences)
        return total_words / len(sentences)

    @staticmethod
    def information_density(text: str) -> float:
        """Estimate information density based on word length distribution"""
        if not text:
            return 0.0

        words = re.findall(r'\b\w+\b', text.lower())
        if not words:
            return 0.0

        # Longer words generally carry more information
        informative_words = [w for w in words if len(w) > 4]
        return len(informative_words) / len(words)
