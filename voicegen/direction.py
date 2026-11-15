import re

from .schema import VoiceGender

GENDER_DIRECTION: dict[VoiceGender, str] = {
    "male": "Use a male voice.",
    "female": "Use a female voice.",
    "neutral": "Use a gender-neutral, androgynous voice.",
}

# Match whole words in languages that use spaces. East Asian cues can be part of compounds.
EXPLICIT_GENDER = re.compile(
    r"\b(?:male|female|man|men|woman|women|boys?|girls?|lad(?:y|ies)|gentlem[ae]n"
    r"|boyish|girlish|manly|womanly|effeminate|masculin\w*|feminin\w*|androgyn\w*"
    r"|non[\s\-–—]?binary|unisex|agender|genderless|gender[\s\-–—]+(?:neutral|fluid|ambiguous)"
    r"|he\s*/\s*him|she\s*/\s*her"
    r"|frau(?:en)?|mann|männer|mädchen|männlich\w*|weiblich\w*|geschlechtsneutral\w*"
    r"|hommes?|femmes?|hombres?|mujer(?:es)?|donn[ae]|uom(?:o|ini)|hom(?:em|ens)|mulher(?:es)?"
    r"|féminin\w*|andrógin\w*|androgin\w*|non binaire|no binari[oa]"
    r"|мужчин\w*|женщин\w*|мужск\w*|женск\w*|андрогин\w*)\b"
    r"|男性|女性|男声|女声|男孩|女孩|男の子|女の子|中性的な声|中性声线|남성|여성|남자|여자|중성적인 목소리",
    re.IGNORECASE,
)


def with_default_gender(description: str, gender: VoiceGender | None) -> str:
    if gender is None or EXPLICIT_GENDER.search(description):
        return description
    return f"{description}\n{GENDER_DIRECTION[gender]}"
