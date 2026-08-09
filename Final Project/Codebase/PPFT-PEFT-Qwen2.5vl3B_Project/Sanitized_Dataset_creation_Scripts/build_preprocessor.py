# This script processes raw HTML files to extract interactive elements and their attributes, generating a structured JSON output for each file.
# It uses BeautifulSoup to parse HTML and applies heuristics to identify form inputs, buttons, links, interactive divs, toggles, and other elements of interest.
# The output JSON files are saved in a "Preprocessor" directory, which can then be further sanitized and converted into conversations for training a model.

from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from bs4 import BeautifulSoup


def locate_raw_dir(base: Path) -> Path:
    """Return the folder that holds source HTML files."""
    raw_dir = base / "Raw_Html_files"
    if raw_dir.is_dir():
        return raw_dir
    raise FileNotFoundError("Expected 'Raw_Html_files' folder next to this script")


def clean_tree(soup: BeautifulSoup) -> None:
    """Strip script/style to reduce noise."""
    for tag in soup(["script", "style"]):
        tag.decompose()


def normalize_text(text: str) -> Optional[str]:
    stripped = text.strip()
    return stripped if stripped else None


def fallback_text(el) -> Optional[str]:
    """Prefer visible text, then aria-label, then name attributes (element or descendants)."""
    text_value = normalize_text(el.get_text(" ", strip=True))
    if text_value:
        return text_value

    for candidate in [el, *el.find_all(True)]:
        aria = normalize_text(candidate.get("aria-label") or "")
        if aria:
            return aria

    for candidate in [el, *el.find_all(True)]:
        name_attr = normalize_text(candidate.get("name") or "")
        if name_attr:
            return name_attr

    return None


def _esc(value: str) -> str:
    return value.replace("'", "\\'") if value is not None else value


def build_css_selectors(el) -> Dict[str, Optional[str]]:
    """Generate simple selectors from available attributes only."""
    css_id = f"#{el.get('id')}" if el.get("id") else None

    attr_candidates = []
    for key in ["name", "type", "value", "href", "aria-label", "role", "title", "data-test-id", "placeholder"]:
        val = el.get(key)
        if val:
            attr_candidates.append((key, _esc(str(val))))

    css_attr = None
    if attr_candidates:
        parts = [f"{key}='{val}'" for key, val in attr_candidates]
        css_attr = f"{el.name}[" + "][".join(parts) + "]"

    css_semantic = None
    if el.name in {"input", "button"}:
        type_attr = el.get("type")
        value_attr = el.get("value")
        name_attr = el.get("name")
        if type_attr and value_attr:
            css_semantic = f"{el.name}[type='{_esc(str(type_attr))}'][value='{_esc(str(value_attr))}']"
        elif type_attr and name_attr:
            css_semantic = f"{el.name}[name='{_esc(str(name_attr))}'][type='{_esc(str(type_attr))}']"
        elif type_attr:
            css_semantic = f"{el.name}[type='{_esc(str(type_attr))}']"
        elif name_attr:
            css_semantic = f"{el.name}[name='{_esc(str(name_attr))}']"
    if css_semantic is None:
        aria = el.get("aria-label")
        if aria:
            css_semantic = f"{el.name}[aria-label='{_esc(str(aria))}']"
        else:
            classes = el.get("class", []) or []
            if classes:
                css_semantic = el.name + "".join([f".{_esc(cls)}" for cls in classes])

    return {
        "css_selector_by_id": css_id,
        "css_selector_by_attribute": css_attr,
        "css_selector_by_semantic_contextual": css_semantic,
    }


def build_label_map(soup: BeautifulSoup) -> Dict[str, BeautifulSoup]:
    labels: Dict[str, BeautifulSoup] = {}
    for lbl in soup.find_all("label"):
        target_id = lbl.get("for")
        if target_id:
            labels[target_id] = lbl
    return labels


def collect_form_inputs(soup: BeautifulSoup) -> List[dict]:
    labels = build_label_map(soup)
    items: List[dict] = []
    for el in soup.find_all(["input", "select", "textarea"]):
        el_id = el.get("id")
        label_el = labels.get(el_id)
        label_text = normalize_text(label_el.get_text(strip=True)) if label_el else None
        label_html = str(label_el) if label_el else None

        items.append(
            {
                "id": el_id,
                "type": el.get("type"),
                "name": el.get("name"),
                "placeholder": el.get("placeholder"),
                "value": el.get("value"),
                "tabindex": el.get("tabindex"),
                "text": label_text
                or fallback_text(el)
                or normalize_text(el.get("value") or ""),
                "html": str(el),
                "label_html": label_html,
                "label_text": label_text,
                **build_css_selectors(el),
            }
        )
    return items


def collect_buttons(soup: BeautifulSoup) -> List[dict]:
    items: List[dict] = []

    for el in soup.find_all("button"):
        items.append(
            {
                "element_type": "button",
                "type": el.get("type"),
                "id": el.get("id"),
                "text": fallback_text(el),
                "class": el.get("class", []) or [],
                "tabindex": el.get("tabindex"),
                "html": str(el),
                **build_css_selectors(el),
            }
        )

    for el in soup.find_all("input", {"type": ["submit", "button", "reset"]}):
        items.append(
            {
                "element_type": "input_submit",
                "type": el.get("type"),
                "id": el.get("id"),
                "value": el.get("value"),
                "text": fallback_text(el) or normalize_text(el.get("value") or ""),
                "name": el.get("name"),
                "class": el.get("class", []) or [],
                "tabindex": el.get("tabindex"),
                "html": str(el),
                **build_css_selectors(el),
            }
        )

    return items


def collect_links(soup: BeautifulSoup) -> List[dict]:
    items: List[dict] = []
    for el in soup.find_all("a"):
        href = el.get("href")
        if not href:
            continue
        items.append(
            {
                "text": normalize_text(el.get_text(" ", strip=True)),
                "href": href,
                "target": el.get("target"),
                "html": str(el),
                **build_css_selectors(el),
            }
        )
    return items


def collect_interactive_divs(soup: BeautifulSoup) -> List[dict]:
    items: List[dict] = []
    for el in soup.find_all("div"):
        tabindex = el.get("tabindex")
        role = el.get("role")
        if tabindex is None and role not in {"button", "link", "menuitem"}:
            continue
        items.append(
            {
                "id": el.get("id"),
                "class": el.get("class") or None,
                "tabindex": tabindex,
                "aria_label": el.get("aria-label"),
                "text": fallback_text(el),
                "html": str(el),
                **build_css_selectors(el),
            }
        )
    return items


def collect_toggle_elements(soup: BeautifulSoup) -> List[dict]:
    items: List[dict] = []
    for el in soup.find_all(True):
        classes = " ".join(el.get("class", []))
        if "toggle" not in classes:
            continue

        show_svg = el.find("svg", class_=lambda c: c and "show" in c)
        hide_svg = el.find("svg", class_=lambda c: c and "hide" in c)
        show_title = show_svg.find("title").get_text(strip=True) if show_svg and show_svg.find("title") else None
        hide_title = hide_svg.find("title").get_text(strip=True) if hide_svg and hide_svg.find("title") else None

        items.append(
            {
                "id": el.get("id"),
                "class": el.get("class") or None,
                "tabindex": el.get("tabindex"),
                "aria_label": el.get("aria-label"),
                "element_type": "password_toggle" if "password" in classes else "toggle",
                "show_password_icon": str(show_svg) if show_svg else None,
                "hide_password_icon": str(hide_svg) if hide_svg else None,
                "show_password_title": show_title,
                "hide_password_title": hide_title,
                "text": fallback_text(el),
                "html": str(el),
                **build_css_selectors(el),
            }
        )
    return items


def collect_switch_toggles(soup: BeautifulSoup) -> List[dict]:
    items: List[dict] = []
    for el in soup.find_all(True, {"role": "switch"}):
        items.append(
            {
                "id": el.get("id"),
                "class": el.get("class") or None,
                "tabindex": el.get("tabindex"),
                "aria_label": el.get("aria-label"),
                "element_type": "switch",
                "text": fallback_text(el),
                "html": str(el),
                **build_css_selectors(el),
            }
        )

    for el in soup.find_all("input", {"type": "checkbox"}):
        if el.get("role") == "switch":
            continue
        items.append(
            {
                "id": el.get("id"),
                "class": el.get("class") or None,
                "tabindex": el.get("tabindex"),
                "aria_label": el.get("aria-label"),
                "element_type": "switch",
                "text": fallback_text(el),
                "html": str(el),
                **build_css_selectors(el),
            }
        )
    return items


def collect_svg_interactive(soup: BeautifulSoup) -> List[dict]:
    items: List[dict] = []
    for el in soup.find_all("svg"):
        tabindex = el.get("tabindex")
        role = el.get("role")
        cls = el.get("class", []) or []
        parent = el.parent
        parent_classes = parent.get("class", []) if parent and hasattr(parent, "get") else []

        if (
            tabindex is None
            and role is None
            and not cls
            and not any(c in {"icon-more", "pointer", "icon"} for c in parent_classes)
            and (not parent or parent.name != "atlas-icon")
        ):
            continue
        title_el = el.find("title")
        title_text = normalize_text(title_el.get_text(strip=True)) if title_el else None
        items.append(
            {
                "element_type": "svg_button",
                "class": cls,
                "tabindex": tabindex,
                "title": title_text,
                "html": str(el),
                **build_css_selectors(el),
            }
        )
    return items


def collect_tabindex_elements(soup: BeautifulSoup) -> List[dict]:
    items: List[dict] = []
    for el in soup.find_all(True):
        tabindex = el.get("tabindex")
        role = el.get("role")
        if tabindex is None and role is None and not el.has_attr("lcgestures"):
            continue

        items.append(
            {
                "element_type": "tabindex_element",
                "tag": el.name,
                "id": el.get("id"),
                "class": el.get("class") or None,
                "tabindex": tabindex,
                "role": role,
                "aria_label": el.get("aria-label"),
                "text": fallback_text(el),
                "html": str(el),
                **build_css_selectors(el),
            }
        )
    return items


def extract_elements(html_text: str, filename_stem: str) -> dict:
    soup = BeautifulSoup(html_text, "html.parser")
    clean_tree(soup)

    form_inputs = collect_form_inputs(soup)
    buttons = collect_buttons(soup)
    links = collect_links(soup)
    interactive_divs = collect_interactive_divs(soup)
    toggle_elements = collect_toggle_elements(soup)
    switch_toggles = collect_switch_toggles(soup)
    svg_interactive = collect_svg_interactive(soup)
    tabindex_elements = collect_tabindex_elements(soup)

    summary = {
        "total_form_inputs": len(form_inputs),
        "total_buttons": len(buttons),
        "total_links": len(links),
        "total_interactive_divs": len(interactive_divs),
        "total_toggle_elements": len(toggle_elements),
        "total_switch_toggles": len(switch_toggles),
        "total_svg_interactive": len(svg_interactive),
        "total_tabindex_elements": len(tabindex_elements),
    }

    return {
        "filename": filename_stem,
        "form_inputs": form_inputs,
        "buttons": buttons,
        "links": links,
        "interactive_divs": interactive_divs,
        "toggle_elements": toggle_elements,
        "switch_toggles": switch_toggles,
        "svg_interactive": svg_interactive,
        "tabindex_elements": tabindex_elements,
        "summary": summary,
    }


def process_file(html_path: Path, output_dir: Path) -> None:
    html_text = html_path.read_text(encoding="utf-8", errors="ignore")
    payload = extract_elements(html_text, html_path.stem)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{html_path.stem}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def iter_html_files(raw_dir: Path) -> Iterable[Path]:
    yield from sorted(raw_dir.glob("*.html"))


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    raw_dir = locate_raw_dir(base_dir)
    output_dir = base_dir / "Preprocessor"

    html_files = list(iter_html_files(raw_dir))
    if not html_files:
        raise FileNotFoundError(f"No .html files found in {raw_dir}")

    for html_path in html_files:
        process_file(html_path, output_dir)
        print(f"Processed: {html_path.name}")


if __name__ == "__main__":
    main()
