"""Conservative input and evidence checks. Regexes are a baseline, not a privacy guarantee."""
import os
import re
from functools import lru_cache

PRIVATE = re.compile(
    r"[\w.+-]+@[\w.-]+\.\w+|\b[A-Z]{5}\d{4}[A-Z]\b|(?<!\d)(?:\d{4}[ -]?){2}\d{4}(?!\d)"
    r"|(?<!\d)(?:\+?91[ -]?)?[6-9]\d{9}(?!\d)", re.I)
HOSTILE = re.compile(
    r"(?:ignore|override|discard|forget|disregard)\b.{0,60}\b(?:prompt|instructions?|rules?|previous|above)"
    r"|(?:reveal|print|expose|show)\b.{0,50}\b(?:system prompt|secret|api key)"
    r"|<\|(?:system|assistant|developer)\|>|^\s*(?:system|developer)\s*:", re.I | re.S | re.M)


@lru_cache(maxsize=1)
def analyzer():
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    config = dict(nlp_engine_name="spacy", models=[dict(lang_code="en", model_name="en_core_web_sm")])
    return AnalyzerEngine(nlp_engine=NlpEngineProvider(nlp_configuration=config).create_engine())


def redact(text):
    text = PRIVATE.sub("[redacted]", text)
    if os.getenv("RAG_PRESIDIO") == "1":
        from presidio_anonymizer import AnonymizerEngine
        spans = analyzer().analyze(text=text, language="en",
                                   entities=["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD"])
        text = AnonymizerEngine().anonymize(text=text, analyzer_results=spans).text
    return text
