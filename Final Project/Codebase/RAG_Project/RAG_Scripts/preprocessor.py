import sys
import io
from bs4 import BeautifulSoup
import json
import os
from pathlib import Path

# Set encoding to UTF-8 for output
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Get the raw_html directory path
raw_html_dir = os.path.join(
    os.path.dirname(__file__),
    '..',
    'raw_html'
)

# Get all HTML files from raw_html directory
html_files = list(Path(raw_html_dir).glob('*.html'))

if not html_files:
    print(f"No HTML files found in {raw_html_dir}")
    exit(1)

print("=" * 80)
print("BATCH PROCESSING CLICKABLE ELEMENTS EXTRACTION")
print("=" * 80)
print(f"Found {len(html_files)} HTML files to process\n")

# Process each HTML file
for html_file_path in sorted(html_files):
    filename = html_file_path.stem  # Get filename without extension
    
    print(f"\nProcessing: {html_file_path.name}")
    print("-" * 80)
    
    # Read the HTML file
    with open(html_file_path, 'r', encoding='utf-8') as f:
        html_content = f.read()
    
    # Parse with BeautifulSoup
    soup = BeautifulSoup(html_content, 'html.parser')

    # Dictionary to store clickable elements by category
    clickable_elements = {
        'form_inputs': [],
        'form_labels': [],
        'buttons': [],
        'links': [],
        'interactive_divs': [],
        'toggle_elements': [],  # For show/hide password and similar toggles
        'switch_toggles': [],   # For atlas-switch components (Archive, Automatic join, etc.)
        'svg_interactive': [],   # For SVG interactive elements (high contrast, etc.)
        'full_grouped_elements': {}
    }

    # 1. Extract input fields (username, password, etc.)
    inputs = soup.find_all('input', {'type': ['text', 'password', 'submit', 'hidden']})
    for inp in inputs:
        if inp.get('type') != 'hidden':  # Exclude hidden inputs
            element_html = str(inp)
            
            # Find associated label if exists
            label = None
            if inp.get('id'):
                label = soup.find('label', {'for': inp.get('id')})
            
            # Priority 1: Check for floating label span (visible label text)
            input_text = ''
            floating_label = inp.find_parent('label')
            if floating_label:
                label_span = floating_label.find('span', {'class': 'label'})
                if label_span:
                    input_text = label_span.get_text(strip=True)
            
            # Priority 2: Extract aria-label if no floating label found
            if not input_text:
                input_text = inp.get('aria-label', '').strip()
            
            # Priority 3: Use label text from associated label element
            if not input_text and label:
                input_text = label.get_text(strip=True)
            
            # Priority 4: Use placeholder as fallback
            if not input_text:
                input_text = inp.get('placeholder', '').strip()
            
            input_info = {
                'id': inp.get('id'),
                'type': inp.get('type'),
                'name': inp.get('name'),
                'placeholder': inp.get('placeholder'),
                'value': inp.get('value'),
                'tabindex': inp.get('tabindex'),
                'text': input_text if input_text else None,
                'html': element_html,
                'label_html': str(label) if label else None,
                'label_text': label.get_text(strip=True) if label else None
            }
            clickable_elements['form_inputs'].append(input_info)
    
    # 1b. Extract textarea fields (notes, descriptions, etc.)
    textareas = soup.find_all('textarea')
    for textarea in textareas:
        element_html = str(textarea)
        
        # Find associated label if exists
        label = None
        if textarea.get('id'):
            label = soup.find('label', {'for': textarea.get('id')})
        
        # Extract aria-label if present
        textarea_text = textarea.get('aria-label', '').strip()
        if not textarea_text and label:
            textarea_text = label.get_text(strip=True)
        if not textarea_text:
            # Check for placeholder or floating label text
            floating_label = textarea.find_parent('label')
            if floating_label:
                label_span = floating_label.find('span', {'class': 'label'})
                if label_span:
                    textarea_text = label_span.get_text(strip=True)
        
        textarea_info = {
            'id': textarea.get('id'),
            'type': 'textarea',
            'name': textarea.get('name'),
            'placeholder': textarea.get('placeholder'),
            'value': textarea.get_text(strip=True) if textarea.get_text(strip=True) else None,
            'tabindex': textarea.get('tabindex'),
            'text': textarea_text if textarea_text else None,
            'html': element_html,
            'label_html': str(label) if label else None,
            'label_text': label.get_text(strip=True) if label else None
        }
        clickable_elements['form_inputs'].append(textarea_info)

    # 2. Extract form labels
    labels = soup.find_all('label', {'class': 'pf-c-form__label'})
    for label in labels:
        clickable_elements['form_labels'].append({
            'text': label.get_text(strip=True),
            'for': label.get('for'),
            'html': str(label)
        })

    # 3. Extract buttons and submit inputs
    buttons = soup.find_all(['button', 'input'], {'type': ['submit', 'button']})
    for button in buttons:
        if button.name == 'input':
            # Treat input type="submit" as a button, not as a form input
            button_info = {
                'element_type': 'input_submit',
                'type': 'button',  # Categorize as button
                'id': button.get('id'),
                'value': button.get('value'),
                'text': button.get('value'),  # For consistency
                'name': button.get('name'),
                'class': button.get('class'),
                'tabindex': button.get('tabindex'),
                'html': str(button)
            }
        else:
            # Priority 1: Check button's own aria-label (non-empty)
            button_aria_label = button.get('aria-label', '').strip()
            if button_aria_label:
                button_text = button_aria_label
            else:
                # Priority 2: Search for aria-label in child elements
                button_text = None
                children_with_aria = button.find_all(attrs={'aria-label': True})
                for child in children_with_aria:
                    child_aria = child.get('aria-label', '').strip()
                    if child_aria:
                        button_text = child_aria
                        break
                
                # Priority 3: Extract visible text from button
                if not button_text:
                    button_text = button.get_text(strip=True)
            
            button_info = {
                'element_type': 'button',
                'type': 'button',
                'id': button.get('id'),
                'text': button_text,
                'class': button.get('class'),
                'tabindex': button.get('tabindex'),
                'html': str(button)
            }
        clickable_elements['buttons'].append(button_info)

    # 4. Extract all links
    links = soup.find_all('a')
    for link in links:
        link_info = {
            'text': link.get_text(strip=True),
            'href': link.get('href'),
            'target': link.get('target'),
            'html': str(link)
        }
        clickable_elements['links'].append(link_info)

    # 5. Extract interactive divs (like language selector, show password toggle)
    interactive_divs = soup.find_all('div', {'tabindex': '0'})
    for div in interactive_divs:
        div_text = div.get_text(strip=True)[:100]
        # Limit to first 100 chars
        if len(div_text) > 100:
            div_text = div_text[:100]
        
        # Fallback to aria-label if no visible text
        if not div_text:
            div_aria_label = div.get('aria-label', '').strip()
            # If div's own aria-label is empty, search child elements for aria-label
            if not div_aria_label:
                children_with_aria = div.find_all(attrs={'aria-label': True})
                for child in children_with_aria:
                    child_aria = child.get('aria-label', '').strip()
                    if child_aria:
                        div_text = child_aria[:100]
                        break
            else:
                div_text = div_aria_label[:100]
        
        div_info = {
            'id': div.get('id'),
            'class': div.get('class'),
            'tabindex': div.get('tabindex'),
            'aria_label': div.get('aria-label'),
            'text': div_text,
            'html': str(div)[:500]  # First 500 chars of HTML
        }
        clickable_elements['interactive_divs'].append(div_info)

    # 6. Extract show/hide password toggle divs (tabindex="2")
    password_toggles = soup.find_all('div', {'class': 'sp-toggle-password'})
    for toggle in password_toggles:
        # Get child SVG elements
        show_svg = toggle.find('svg', {'class': 'sp-show-password-icon'})
        hide_svg = toggle.find('svg', {'class': 'sp-hide-password-icon'})
        
        toggle_info = {
            'id': toggle.get('id'),
            'class': toggle.get('class'),
            'tabindex': toggle.get('tabindex'),
            'aria_label': toggle.get('aria-label'),
            'element_type': 'password_toggle',
            'show_password_icon': str(show_svg) if show_svg else None,
            'hide_password_icon': str(hide_svg) if hide_svg else None,
            'show_password_title': show_svg.find('title').get_text(strip=True) if show_svg and show_svg.find('title') else None,
            'hide_password_title': hide_svg.find('title').get_text(strip=True) if hide_svg and hide_svg.find('title') else None,
            'text': toggle.get_text(strip=True),
            'html': str(toggle)
        }
        clickable_elements['toggle_elements'].append(toggle_info)

    # 7. Extract SVG interactive elements (like high contrast button)
    svg_elements = soup.find_all('svg', {'tabindex': '0'})
    for svg in svg_elements:
        svg_title = svg.find('title')
        svg_info = {
            'element_type': 'svg_button',
            'class': svg.get('class'),
            'tabindex': svg.get('tabindex'),
            'title': svg_title.get_text(strip=True) if svg_title else None,
            'html': str(svg)[:500]  # First 500 chars of HTML
        }
        clickable_elements['svg_interactive'].append(svg_info)

    # 8. Extract atlas-switch toggle elements (Archive, Automatic join, etc.)
    switch_elements = soup.find_all('atlas-switch')
    for switch in switch_elements:
        # Get the input checkbox
        checkbox = switch.find('input', {'type': 'checkbox'})
        # Get the switch label text from the switch-label-content div
        label_span = switch.find('div', {'class': 'switch-label-content'})
        label_text = None
        if label_span:
            # Get all text from the div including nested spans
            label_text = label_span.get_text(strip=True)
        
        switch_info = {
            'element_type': 'switch_toggle',
            'class': switch.get('class'),
            'data_test_id': switch.get('data-test-id'),
            'label_text': label_text,
            'input_id': checkbox.get('id') if checkbox else None,
            'aria_label': checkbox.get('aria-label') if checkbox else None,
            'checked': checkbox.get('aria-checked') if checkbox else None,
            'html': str(switch)[:800]  # First 800 chars of HTML
        }
        clickable_elements['switch_toggles'].append(switch_info)

    # 8. Group elements with their associated labels (input + label pairs)
    for inp_info in clickable_elements['form_inputs']:
        if inp_info['id']:
            element_key = inp_info['id']
            clickable_elements['full_grouped_elements'][element_key] = {
                'input': inp_info['html'],
                'label': inp_info['label_html'],
                'combined': f"{inp_info['html']}\n{inp_info['label_html']}" if inp_info['label_html'] else inp_info['html']
            }

    # Print Results
    print("=" * 80)
    print(f"CLICKABLE ELEMENTS EXTRACTION - {filename.upper()}")
    print("=" * 80)

    print("\n\n1. FORM INPUTS WITH LABELS")
    print("-" * 80)
    for inp in clickable_elements['form_inputs']:
        print(f"\nElement ID: {inp['id']}")
        print(f"Type: {inp['type']}")
        print(f"Label Text: {inp['label_text']}")
        print(f"Input HTML:\n{inp['html']}")
        if inp['label_html']:
            print(f"Label HTML:\n{inp['label_html']}")
        print("-" * 80)

    print("\n\n2. BUTTONS")
    print("-" * 80)
    for btn in clickable_elements['buttons']:
        print(f"\nButton ID: {btn.get('id')}")
        print(f"Element Type: {btn.get('element_type')}")
        print(f"Text/Value: {btn.get('text') or btn.get('value')}")
        print(f"Class: {btn.get('class')}")
        print(f"HTML:\n{btn['html']}")
        print("-" * 80)

    print("\n\n3. LINKS (Navigation Elements)")
    print("-" * 80)
    for link in clickable_elements['links']:
        print(f"\nLink Text: {link['text']}")
        print(f"URL: {link['href']}")
        print(f"HTML:\n{link['html']}")
        print("-" * 80)

    print("\n\n4. INTERACTIVE DIVS")
    print("-" * 80)
    for div in clickable_elements['interactive_divs']:
        print(f"\nDiv ID: {div['id']}")
        print(f"Label: {div['aria_label']}")
        print(f"Content: {div['text']}")
        print(f"HTML (truncated):\n{div['html']}")
        print("-" * 80)

    print("\n\n5. GROUPED ELEMENTS (Input + Label Combined)")
    print("-" * 80)
    for element_id, combined in clickable_elements['full_grouped_elements'].items():
        print(f"\nElement ID: {element_id}")
        print(f"Combined HTML:\n{combined['combined']}")
        print("-" * 80)

    print("\n\n6. PASSWORD TOGGLE ELEMENTS (Show/Hide Password)")
    print("-" * 80)
    for toggle in clickable_elements['toggle_elements']:
        print(f"\nToggle ID: {toggle.get('id')}")
        print(f"Class: {toggle.get('class')}")
        print(f"Show Password Title: {toggle.get('show_password_title')}")
        print(f"Hide Password Title: {toggle.get('hide_password_title')}")
        print(f"Show Icon HTML:\n{toggle.get('show_password_icon')}")
        print(f"Hide Icon HTML:\n{toggle.get('hide_password_icon')}")
        print(f"Full HTML:\n{toggle['html']}")
        print("-" * 80)

    print("\n\n7. SVG INTERACTIVE ELEMENTS (High Contrast, etc.)")
    print("-" * 80)
    for svg in clickable_elements['svg_interactive']:
        print(f"\nSVG Title: {svg.get('title')}")
        print(f"Class: {svg.get('class')}")
        print(f"Tabindex: {svg.get('tabindex')}")
        print(f"HTML:\n{svg['html']}")
        print("-" * 80)

    print("\n\n8. SWITCH TOGGLE ELEMENTS (Archive, Automatic Join, etc.)")
    print("-" * 80)
    for switch in clickable_elements['switch_toggles']:
        print(f"\nSwitch Label: {switch.get('label_text')}")
        print(f"Data Test ID: {switch.get('data_test_id')}")
        print(f"Class: {switch.get('class')}")
        print(f"ARIA Label: {switch.get('aria_label')}")
        print(f"Checked: {switch.get('checked')}")
        print(f"HTML:\n{switch['html']}")
        print("-" * 80)

    # Save to JSON file with filename-based naming
    output_file_path = os.path.join(os.path.dirname(__file__), f'{filename}_extracted_clickable_elements.json')
    with open(output_file_path, 'w', encoding='utf-8') as f:
        # Convert to JSON-serializable format
        json_data = {
            'filename': filename,
            'form_inputs': clickable_elements['form_inputs'],
            'buttons': clickable_elements['buttons'],
            'links': clickable_elements['links'],
            'interactive_divs': clickable_elements['interactive_divs'],
            'toggle_elements': clickable_elements['toggle_elements'],
            'switch_toggles': clickable_elements['switch_toggles'],
            'svg_interactive': clickable_elements['svg_interactive'],
            'summary': {
                'total_form_inputs': len(clickable_elements['form_inputs']),
                'total_buttons': len(clickable_elements['buttons']),
                'total_links': len(clickable_elements['links']),
                'total_interactive_divs': len(clickable_elements['interactive_divs']),
                'total_toggle_elements': len(clickable_elements['toggle_elements']),
                'total_switch_toggles': len(clickable_elements['switch_toggles']),
                'total_svg_interactive': len(clickable_elements['svg_interactive'])
            }
        }
        json.dump(json_data, f, indent=2, ensure_ascii=False)

    print(f"\n[OK] Data for '{filename}' saved to '{output_file_path}'")

# Final Summary
print("\n\n" + "=" * 80)
print("BATCH PROCESSING COMPLETE")
print("=" * 80)
print(f"[OK] Processed {len(html_files)} HTML files:")
for html_file in sorted(html_files):
    fname = html_file.stem
    print(f"  - {fname}")
