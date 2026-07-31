"""
Text Processing Utilities and NLP Feature Extractor for Fake News Detection

This module provides comprehensive text cleaning, tokenization,
feature extraction, and heuristic linguistic analysis for detecting
fake, misleading, or sensationalized news content.
"""

import re
import string
import logging
from typing import List, Dict, Tuple, Any

# Configure logging
logging.basicConfig(level=logging.INFO)

class TextProcessor:
    """Text preprocessing and linguistic analysis for fake news detection"""
    
    def __init__(self):
        # Stop words list
        self.stop_words = {
            'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
            'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the',
            'to', 'was', 'will', 'with', 'this', 'but', 'they', 'have',
            'had', 'what', 'said', 'each', 'which', 'she', 'do', 'how', 'their',
            'if', 'up', 'out', 'many', 'then', 'them', 'these', 'so', 'some',
            'her', 'would', 'make', 'like', 'into', 'him', 'time', 'two', 'more',
            'very', 'when', 'come', 'may', 'only', 'think', 'now', 'work',
            'life', 'become', 'here', 'after', 'back', 'other', 'than', 'first',
            'been', 'way', 'who', 'down', 'day', 'did', 'get', 'his', 'let',
            'put', 'too', 'old', 'any', 'new', 'try', 'us', 'man', 'over',
            'also', 'your', 'can', 'still', 'should', 'being', 'made', 'before',
            'through', 'where', 'why', 'all', 'both', 'few', 'most', 'such',
            'no', 'nor', 'not', 'own', 'same', 'just', 'dont'
        }
        
        # Known false / absurd claims for heuristic grounding
        self.absurd_false_patterns = [
            r'\bsky\s+is\s+(red|green|yellow|purple|black)\b',
            r'\bearth\s+is\s+flat\b',
            r'\bsun\s+rises\s+in\s+the\s+west\b',
            r'\bwater\s+is\s+(poisonous|toxic|deadly)\b',
            r'\bpigs\s+can\s+fly\b',
            r'\bmoon\s+is\s+made\s+of\s+cheese\b',
            r'\bvaccines\s+contain\s+robots\b',
            r'\bgravity\s+does\s+not\s+exist\b'
        ]
        
        # Sensational / Clickbait keywords typical in fake or misleading news
        self.sensational_keywords = {
            'shocking', 'unbelievable', 'secret', 'miracle', 'mind-blowing',
            'they don\'t want you to know', 'hidden truth', 'conspiracy',
            'banned', 'guaranteed', 'mind control', 'aliens', 'illuminati',
            'cure for', 'instant weight loss', 'flat earth', 'chemtrails',
            'mainstream media won\'t show', 'viral video', 'magic pill',
            'exposed', 'deep state', 'hoax', 'proof revealed', 'you won\'t believe',
            'doctors hate this', 'overnight cure', 'secret weapon', 'leaked footage'
        }
        
        # Authentic / Credibility attribution markers typical in legitimate news
        self.credibility_markers = {
            'according to', 'study published', 'researchers at', 'officials said',
            'statement released', 'reporters', 'spokesperson', 'department of',
            'published in', 'university of', 'scientists found', 'data shows',
            'peer-reviewed', 'official report', 'press conference', 'survey conducted',
            'court documents', 'ministry of', 'national weather service', 'associated press'
        }

        # Precompiled regular expressions
        self.url_pattern = re.compile(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+')
        self.email_pattern = re.compile(r'\S+@\S+')
        self.mention_pattern = re.compile(r'@\w+')
        self.hashtag_pattern = re.compile(r'#\w+')
        self.number_pattern = re.compile(r'\d+')
        self.whitespace_pattern = re.compile(r'\s+')
        self.special_chars_pattern = re.compile(r'[^a-zA-Z\s]')

    def remove_urls(self, text: str) -> str:
        return self.url_pattern.sub('', text)

    def remove_emails(self, text: str) -> str:
        return self.email_pattern.sub('', text)

    def remove_mentions(self, text: str) -> str:
        return self.mention_pattern.sub('', text)

    def remove_hashtags(self, text: str) -> str:
        return self.hashtag_pattern.sub(lambda m: m.group(0)[1:], text)

    def remove_numbers(self, text: str) -> str:
        return self.number_pattern.sub('', text)

    def remove_special_characters(self, text: str) -> str:
        return self.special_chars_pattern.sub(' ', text)

    def normalize_whitespace(self, text: str) -> str:
        return self.whitespace_pattern.sub(' ', text).strip()

    def remove_stop_words(self, text: str) -> str:
        words = text.split()
        filtered = [w for w in words if w.lower() not in self.stop_words]
        return ' '.join(filtered)

    def clean_text(self, text: str) -> str:
        if not text or not isinstance(text, str):
            return ""
        
        text = text.lower()
        text = self.remove_urls(text)
        text = self.remove_emails(text)
        text = self.remove_mentions(text)
        text = self.remove_hashtags(text)
        text = self.remove_numbers(text)
        text = self.remove_special_characters(text)
        text = self.normalize_whitespace(text)
        return text

    def preprocess_text(self, text: str) -> str:
        if not text or not isinstance(text, str):
            return ""
        
        cleaned = self.clean_text(text)
        without_stop = self.remove_stop_words(cleaned)
        return self.normalize_whitespace(without_stop)

    def check_absurd_falsehood(self, text: str) -> bool:
        """Check if text matches known factually false/absurd statement patterns"""
        text_lower = text.lower()
        for pattern in self.absurd_false_patterns:
            if re.search(pattern, text_lower):
                return True
        return False

    def analyze_linguistic_signals(self, raw_text: str) -> Dict[str, Any]:
        """
        Analyze text for sensationalism, credibility attribution, capitalization,
        exclamation density, absurdity check, and specific clickbait indicators.
        """
        if not raw_text or not isinstance(raw_text, str):
            return {
                'sensationalism_score': 0,
                'credibility_score': 50,
                'detected_signals': [],
                'caps_ratio': 0,
                'exclamation_count': 0,
                'is_absurd_false': False
            }

        text_lower = raw_text.lower()
        words = raw_text.split()
        total_words = max(len(words), 1)

        # Check Absurd Falsehoods
        is_absurd_false = self.check_absurd_falsehood(raw_text)

        # 1. Check Sensational Keywords
        detected_sensational = [kw for kw in self.sensational_keywords if kw in text_lower]
        
        # 2. Check Credibility Markers
        detected_credibility = [marker for marker in self.credibility_markers if marker in text_lower]

        # 3. Check Capitalization
        uppercase_words = [w for w in words if w.isupper() and len(w) > 1 and w.isalpha()]
        caps_ratio = len(uppercase_words) / total_words

        # 4. Check Punctuation abuse
        exclamation_count = raw_text.count('!')

        # Calculate Scores
        sensationalism_points = len(detected_sensational) * 25
        if caps_ratio > 0.15:
            sensationalism_points += 20
        if exclamation_count >= 2:
            sensationalism_points += 15
        if is_absurd_false:
            sensationalism_points += 80

        sensationalism_score = min(100, max(0, sensationalism_points))

        if is_absurd_false:
            credibility_score = 5.0
        else:
            credibility_points = 50 + (len(detected_credibility) * 20) - (len(detected_sensational) * 15)
            if total_words < 8 and len(detected_credibility) == 0:
                credibility_points -= 20
            credibility_score = min(98, max(5, credibility_points))

        # Build signals
        signals = []
        if is_absurd_false:
            signals.append("Fact Check Trigger: Text contains known factually impossible / false statement pattern")
        if detected_sensational:
            signals.append(f"Sensationalist phrases detected: {', '.join(detected_sensational[:3])}")
        if detected_credibility:
            signals.append(f"Formal news attribution markers found: {', '.join(detected_credibility[:3])}")
        if total_words < 8 and not detected_credibility and not is_absurd_false:
            signals.append("Short unverified statement without journalistic attribution source")
        if caps_ratio > 0.15:
            signals.append("High proportion of ALL-CAPS text (indicates emotional exaggeration)")
        if not signals:
            signals.append("Standard neutral tone detected")

        return {
            'sensationalism_score': sensationalism_score,
            'credibility_score': credibility_score,
            'detected_signals': signals,
            'caps_ratio': round(caps_ratio * 100, 1),
            'exclamation_count': exclamation_count,
            'is_absurd_false': is_absurd_false
        }

    def validate_text(self, text: str, min_length: int = 5, max_length: int = 10000) -> Tuple[bool, str]:
        if not text or not isinstance(text, str):
            return False, "Text is empty or invalid"
        
        text_str = text.strip()
        if len(text_str) < min_length:
            return False, f"Text is too short (minimum {min_length} characters required)."
        if len(text_str) > max_length:
            return False, f"Text exceeds maximum length of {max_length} characters."
        return True, ""
