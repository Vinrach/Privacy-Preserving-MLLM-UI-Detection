# This script takes the JSON output from the build_preprocessor.py step and scrubs sensitive information by replacing attribute values and text content with stable placeholders.
# It processes HTML fragments to replace attribute values and text nodes, and also updates CSS selector strings to maintain consistency. The sanitized JSON files are saved with a "_sanitized" suffix in the "sanatized file" directory.

from __future__ import annotations
import json
import re
from pathlib import Path
from typing import Dict, Iterable, Optional

from bs4 import BeautifulSoup, NavigableString

# Attributes we will canonicalize inside HTML fragments.
HTML_ATTRS = [
    "id",
    "name",
    "value",
    "placeholder",
    "aria-label",
    "title",
    "data-test-id",
    "for",
    "href",
]


class PlaceholderMap:
    """Deterministic placeholder generator per attribute."""

    def __init__(self) -> None:
        self.maps: Dict[str, Dict[str, str]] = {}

    def get(self, attr: str, original: Optional[str]) -> Optional[str]:
        if original is None:
            return None
        attr_map = self.maps.setdefault(attr, {})
        if original in attr_map:
            return attr_map[original]
        token = f"<{attr.upper()}_{len(attr_map) + 1:03}>"
        attr_map[original] = token
        return token


def sanitize_html_fragment(html: str, ph: PlaceholderMap) -> str:
    """Scrub attribute values and text content within an HTML snippet.

    Text nodes get stable synthetic ids via the shared "text" placeholder map so
    the fragment content and the extracted text fields stay in sync.
    """
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup.find_all(True):
        for attr in HTML_ATTRS:
            if attr in tag.attrs:
                val = tag.get(attr)
                if isinstance(val, list):
                    tag[attr] = [ph.get(attr, v) for v in val]
                else:
                    tag[attr] = ph.get(attr, str(val))

    for text_node in soup.find_all(string=True):
        if isinstance(text_node, NavigableString):
            original = text_node.strip()
            if original:
                token = ph.get("text", original)
                text_node.replace_with(token)

    return str(soup)


def sanitize_selector_str(selector: str, ph: PlaceholderMap) -> str:
    """Replace sensitive attribute values inside CSS selector strings using the placeholder map."""

    sanitized = selector

    def replace_attr(attr: str, text: str) -> str:
        mapping = ph.maps.get(attr, {})
        for original, token in mapping.items():
            if not original:
                continue  # skip empty strings
            esc = re.escape(original)

            if attr == "id":
                # #id selectors
                text = re.sub(rf"#(?P<v>{esc})(?![\\w-])", f"#{token}", text)
                # [id='...'] selectors
                text = re.sub(
                    rf"(\[id=['\"])(?P<v>{esc})(['\"]\])",
                    lambda m: f"{m.group(1)}{token}{m.group(3)}",
                    text,
                )
            else:
                text = re.sub(
                    rf"(\[{attr}=['\"])(?P<v>{esc})(['\"]\])",
                    lambda m: f"{m.group(1)}{token}{m.group(3)}",
                    text,
                )
        return text

    # Apply replacements per attribute to avoid cross-contamination (e.g., id vs name collisions).
    for attr in [
        "id",
        "name",
        "value",
        "placeholder",
        "aria-label",
        "title",
        "data-test-id",
        "href",
    ]:
        sanitized = replace_attr(attr, sanitized)

    return sanitized


def sanitize_value(key: str, value, ph: PlaceholderMap):
    """Apply canonicalization per key; recurse through structures."""
    if value is None:
        return None

    if isinstance(value, str):
        if key.startswith("css_selector_by_"):
            return sanitize_selector_str(value, ph)
        if key in {"id", "name", "placeholder", "value"}:
            return ph.get(key, value)
        if key in {"label_text", "text"}:
            return ph.get("text", value)
        if key in {"label_html", "html"}:
            return sanitize_html_fragment(value, ph)
        return value

    if isinstance(value, list):
        return [sanitize_value(key, v, ph) for v in value]

    if isinstance(value, dict):
        return sanitize_dict(value, ph)

    return value


def sanitize_dict(obj: Dict, ph: PlaceholderMap) -> Dict:
    sanitized = {}
    for k, v in obj.items():
        sanitized[k] = sanitize_value(k, v, ph)
    return sanitized


def iter_preprocessor_files(preprocessor_dir: Path) -> Iterable[Path]:
    for path in sorted(preprocessor_dir.glob("*.json")):
        if path.name.endswith("_sanitized.json"):
            continue
        yield path


def process_file(json_path: Path, output_dir: Path) -> None:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    ph = PlaceholderMap()
    sanitized = sanitize_dict(data, ph)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{json_path.stem}_sanitized.json"
    out_path.write_text(json.dumps(sanitized, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    pre_dir = base_dir / "Preprocessor"
    out_dir = base_dir / "sanatized file"

    files = list(iter_preprocessor_files(pre_dir))
    if not files:
        raise FileNotFoundError(f"No preprocessor JSON files found in {pre_dir}")

    for path in files:
        process_file(path, out_dir)
        print(f"Sanitized: {path.name}")


if __name__ == "__main__":
    main()
