"""Mask synthetic/real PII and remove links outside an exact-host allow-list."""
import re
from urllib.parse import urlsplit

ALLOWED_DOMAINS = frozenset({"zomato.com", "www.zomato.com", "help.zomato.com"})
LINK = re.compile(r"(?i)(?:(?:[a-z][a-z0-9+.-]*:)?//|www\.|(?:javascript|data|mailto):)[^\s<>\[\]()]+")


def sanitize_output(text):
    def filter_link(match):
        value = match.group(0)
        suffix = ""
        while value and value[-1] in ".,;!":
            suffix = value[-1] + suffix
            value = value[:-1]
        try:
            normalized = "https:" + value if value.startswith("//") else value
            normalized = "https://" + normalized if normalized.startswith("www.") else normalized
            parsed = urlsplit(normalized)
            allowed = parsed.scheme in {"http", "https"} and parsed.hostname in ALLOWED_DOMAINS and not parsed.username
        except ValueError:
            allowed = False
        return (value if allowed else "[LINK REMOVED]") + suffix
    text = LINK.sub(filter_link, text)
    text = re.sub(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", "[EMAIL]", text)
    # Longest pattern first; boundaries prevent partial masking of longer numbers.
    text = re.sub(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)", "[CARD]", text)
    text = re.sub(r"(?<!\d)(?:\d[ -]?){9}\d(?!\d)", "[MOBILE]", text)
    return text
