import requests
import json
from typing import List, Dict, Any


class QwenClient:
    """Client for querying Qwen model via API"""
    
    def __init__(self, api_url: str = "http://localhost:8000/v1/chat/completions"):
        self.api_url = api_url
    
    def generate_element_selection_prompt(self, query: str, element: Dict) -> str:
        """Generate prompt for deterministic CSS selector generation from raw HTML"""
        
        element_id = element.get('element_id', 'N/A')
        element_type = element.get('element_type', 'unknown')
        text_content = element.get('text', '')
        html_content = element.get('html_content', '')
        
        prompt = f"""TASK:
Use the raw HTML snippet provided below to determine correct CSS selectors for the specified element.

SELECTOR GENERATION RULES:

1. Inspect ONLY the supplied HTML. Do not use any external knowledge.

2. Do not invent or modify attributes, ids, classes, or parent structure.

3. Generate selectors in EXACTLY THREE categories:

a) CSS Selector by ID
   - Check the HTML snippet for an id attribute (e.g., id="someValue")
   - If the element HAS an id attribute, return it using: #idValue
   - If the element does NOT have an id attribute, return: null
   - NOTE: The "Element ID for reference" above is a database identifier, NOT the HTML id attribute. Only use HTML id attributes.

b) CSS Selector by Attribute
   - Create ONE exact attribute selector using only an existing attribute from the HTML snippet.
   - Format must be strictly: tagname[attribute='value']
   - Prefer attributes in this priority order when available:
     1. data-* (data-test-id, data-id, etc.)
     2. name
     3. aria-* (aria-label, aria-checked, etc.)
     4. type (for inputs)
     5. class (if unique enough for identification)
     6. other attributes

c) CSS Selector by Semantic / Contextual
   - Construct a meaningful selector based on the element's purpose within the HTML.
   - Use only: tag names, existing classes, and limited combinators (>, +, ~).
   - Do NOT use:
     • positional selectors
     • nth-child / nth-of-type
     • deep absolute DOM paths
     • pseudo-selectors with indices
   - Examples of valid contextual selectors:
     • button.btn-primary (tag + class)
     • input[type='text'][name='username'] (tag + multiple attributes)
     • div.container > button (parent > child relationship)

4. Each produced selector must be valid CSS syntax that can be used in Selenium scripts.

5. If any category cannot be produced due to missing data, keep that field as null.

6. Return ONLY the JSON object with NO explanations, NO markdown formatting, NO code blocks.

ELEMENT TO ANALYZE:
- Purpose/Label: {text_content if text_content else 'See HTML for context'}
- Element Type: {element_type}
- Element ID (for reference): {element_id}

RAW HTML SNIPPET:
{html_content}

REQUIRED JSON OUTPUT:
{{
  "elements": [
    {{
      "type": "{element_type}",
      "text": "{text_content}",
      "css_selector_by_id": "<#id or null>",
      "css_selector_by_attribute": "<tagname[attr='value'] or null>",
      "css_selector_by_semantic_contextual": "<semantic_selector or null>"
    }}
  ]
}}

CRITICAL REQUIREMENTS:
- Each selector must be usable in Selenium: driver.find_element(By.CSS_SELECTOR, selector)
- Selectors must be unique and deterministic for the element
- Do NOT make up attributes or classes that don't exist in the HTML
- Do NOT use complex pseudo-selectors or nth-child
- If a selector cannot be created, use null instead of inventing one

OUTPUT (JSON ONLY):\n"""
        
        return prompt
    
    def query_llm(self, query: str, element: Dict, temperature: float = 0.0) -> Dict[str, Any]:
        """Query Qwen LLM for element analysis"""
        prompt = self.generate_element_selection_prompt(query, element)
        
        payload = {
            "model": "qwen2.5-vl-7b-cpu",
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": temperature
        }
        
        try:
            print(f"Querying Qwen API at {self.api_url}...")
            response = requests.post(
                self.api_url,
                headers={"Content-Type": "application/json"},
                json=payload,
                timeout=120
            )
            response.raise_for_status()
            
            result = response.json()
            content = result['choices'][0]['message']['content']
            
            # Clean up content
            content = content.strip()
            if content.startswith('```json'):
                content = content[7:]
            if content.startswith('```'):
                content = content[3:]
            if content.endswith('```'):
                content = content[:-3]
            content = content.strip()
            
            # Parse JSON
            parsed_result = json.loads(content)
            return parsed_result
            
        except requests.exceptions.ConnectionError:
            return {
                "error": f"Failed to connect to Qwen API at {self.api_url}",
                "elements": []
            }
        except json.JSONDecodeError as e:
            return {
                "error": f"Failed to parse JSON response: {str(e)}",
                "raw_response": content if 'content' in locals() else "No response",
                "elements": []
            }
        except Exception as e:
            return {
                "error": f"Error querying Qwen API: {str(e)}",
                "elements": []
            }
