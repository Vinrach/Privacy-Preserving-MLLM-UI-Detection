"""
RAG-based Element Extractor with MLLM Integration
Combines semantic search (FAISS) with multimodal LLM analysis to extract UI elements
"""

import json
import sys
import argparse
from pathlib import Path
from embeddings.embedder import ElementEmbedder
from retriever.retriever import ElementRetriever
from llm.qwen_client import QwenClient


class RAGElementExtractor:
    def __init__(self):
        self.json_files_dir = Path(r"Master Thesis Project\qa_master_thesis_finetuning_ai\RAG_Element_extraction_MLLM\html preprocessor")
        self.index_file = Path("data/faiss.index")
        self.mapping_file = Path("data/faiss_mapping.json")
        self.embedder = ElementEmbedder()
        self.retriever = ElementRetriever()
        self.llm_client = QwenClient()

    def build_knowledge_base(self):
        """Build the knowledge base: embed all elements and create FAISS index"""
        print("\n" + "="*50)
        print("Building Knowledge Base...")
        print("="*50 + "\n")

        # Step 1: Embed all pages
        print("[OK] Embedding all HTML pages...")
        page_mappings, embeddings, embedding_ids = self.embedder.embed_all_pages(self.json_files_dir)

        # Step 2: Build FAISS index
        print("[OK] Building FAISS index...")
        self.retriever.build_index(embeddings, page_mappings, embedding_ids, self.json_files_dir)

        # Step 3: Save index
        print("[OK] Saving FAISS index...")
        self.retriever.save_index(self.index_file, self.mapping_file)

        print("[OK] Knowledge base loaded successfully")
        print()

    def query(self, user_query: str, top_k: int = 5) -> dict:
        """
        Process a user query through the full RAG pipeline

        Pipeline:
        1. Find best matching page by keywords
        2. Embed the query
        3. Retrieve relevant elements via FAISS
        4. Send to MLLM for CSS selector generation
        5. Return structured result

        Args:
            user_query: The user's search query
            top_k: Number of top elements to retrieve

        Returns:
            Dictionary with matched page, element, and MLLM analysis
        """
        print("\n" + "="*50)
        print(f"Query: {user_query}")
        print("="*50 + "\n")

        # Step 1: Find best matching page by keywords (as initial guide)
        print("[OK] Finding best matching page...")
        with open(self.mapping_file, 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        # Keyword-based page matching for initial guidance
        pages = metadata.get('page_names', [])
        query_lower = user_query.lower()

        matched_page = None
        # Primary: explicit page mentions in query - check order matters (more specific first)
        # IMPORTANT: Check explicit page mentions FIRST (e.g., "From Home page") before generic element keywords
        if any(keyword in query_lower for keyword in ['home page', 'homepage', 'home']):
            # Explicitly match HomePage pages (higher priority than CreatePortfolio)
            for page in pages:
                if 'homepage' in page.lower() and 'createportfolio' not in page.lower():
                    matched_page = page
                    break
        elif any(keyword in query_lower for keyword in ['create', 'portfolio']):
            for page in pages:
                if 'createportfolio' in page.lower():
                    matched_page = page
                    break
        elif any(keyword in query_lower for keyword in ['invite']):
            # Check for explicit Invite page mention, fallback to any page with invite
            for page in pages:
                if 'invite' in page.lower():
                    matched_page = page
                    break
        elif any(keyword in query_lower for keyword in ['share', 'document']):
            for page in pages:
                if 'share' in page.lower():
                    matched_page = page
                    break
        elif any(keyword in query_lower for keyword in ['screen', 'whiteboard']):
            for page in pages:
                if 'screen' in page.lower() or 'whiteboard' in page.lower():
                    matched_page = page
                    break
        elif any(keyword in query_lower for keyword in ['login', 'sign in', 'password', 'email', 'credential']):
            # Check LoginPage last (generic keywords like "email" match multiple pages)
            for page in pages:
                if 'login' in page.lower():
                    matched_page = page
                    break

        # Fallback to first page if no match
        if not matched_page:
            matched_page = pages[0]

        print(f"[OK] Initial page match: {matched_page}\n")

        # Step 2: Embed the query
        print("[OK] Embedding query...")
        query_embedding = self.embedder.embed_query(user_query)

        # Step 3: Load index and retrieve elements
        print("[OK] Loading FAISS index...")
        self.retriever.load_index(self.index_file, self.mapping_file, self.json_files_dir)

        print("[OK] Retrieving relevant elements...")
        results = self.retriever.retrieve(query_embedding, 50)  # Get more results to ensure we include all buttons/forms from matched page

        # Extract specific keywords from query for better element matching
        # Sort keywords by length (shorter = more specific UI elements like "T7", "EN")
        keywords = user_query.lower().split()
        # Filter out common words but keep important short keywords like "T7", "EN", etc.
        # IMPORTANT: Keep 'show' and 'hide' for toggle_elements matching (password visibility toggle)
        keywords = [w.strip("'\"") for w in keywords if w.strip("'\"") and w.lower() not in ['from', 'page', 'provide', 'information', 'about', 'give', 'tell', 'what', 'which', 'find', 'please', 'infromation']]
        # Sort keywords by length (shorter, more specific ones first)
        keywords = sorted(keywords, key=len)
        
        # First try: direct keyword matching in embedding IDs for better accuracy
        direct_match = None
        best_match_score = -1  # Track best match score
        
        with open(self.mapping_file, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        # Check if query is looking for toggle_elements (show/hide password)
        # "show password" and "hide password" are toggle_elements keywords, not form_inputs keywords
        is_toggle_search = any(kw in ['show', 'hide'] for kw in keywords) and 'password' in query_lower
        
        # Search for elements matching keywords in their IDs (check only matched page)
        # Prioritize: exact matches over partial matches, shorter keywords (more specific) first
        for idx, embedding_id in enumerate(metadata['embedding_ids']):
            if embedding_id.startswith(matched_page) and '_PAGE' not in embedding_id:
                embedding_id_lower = embedding_id.lower()
                
                # If searching for "show password" or "hide password", prioritize toggle_elements
                # Skip form_inputs that just happen to contain "password"
                if is_toggle_search and '_form_inputs_' in embedding_id_lower:
                    continue
                
                # Check if any keyword matches in the element ID
                # Split element ID by underscore and space to check for exact word matches
                id_parts = embedding_id_lower.replace('_', ' ').split()
                
                # Calculate best match score for this element across all keywords
                element_best_score = -1
                matching_keywords = []
                has_exact_match = False
                has_form_input_exact_match = False  # Track if form_input has exact keyword match
                has_button_exact_match = False  # Track if button has exact keyword match
                num_words_in_id = len(id_parts)  # Prefer shorter IDs (more specific)
                
                # Detect if user is searching for a button
                is_button_search = 'button' in query_lower
                
                for kw in keywords:
                    # Check for exact word match first (highest priority)
                    is_exact_match = kw in id_parts
                    
                    # Check for substring match (lower priority)
                    is_substring_match = kw in embedding_id_lower and not is_exact_match
                    
                    if is_exact_match or is_substring_match:
                        matching_keywords.append(kw)
                        
                        # Track if form_inputs has exact keyword match (e.g., 'password' in form_inputs_password)
                        if is_exact_match and '_form_inputs_' in embedding_id_lower:
                            has_form_input_exact_match = True
                        
                        # Track if button has exact keyword match (e.g., 'sign in' in buttons_sign in)
                        if is_exact_match and '_buttons_' in embedding_id_lower:
                            has_button_exact_match = True
                        
                        # Score: exact word match >> substring match, shorter keywords score higher
                        if is_exact_match:
                            match_score = 10.0 * (1000 - len(kw))  # 10x multiplier for exact matches
                            has_exact_match = True
                        else:
                            match_score = 1.0 * (1000 - len(kw))  # Lower score for substring matches
                        element_best_score = max(element_best_score, match_score)
                
                # Prioritize elements with more keyword matches
                # If element has multiple matching keywords, it's more relevant
                if matching_keywords:
                    # Bonus for multiple keyword matches
                    num_keywords_matched = len(matching_keywords)
                    # Extra bonus if we have exact matches
                    exact_match_bonus = 10000 if has_exact_match else 0
                    
                    # Form input priority: Apply +35000 ONLY when:
                    # - Form input has exact keyword match AND
                    # - NOT searching for buttons AND  
                    # - NO buttons have exact match on the same keywords
                    form_input_priority_bonus = (35000 if has_form_input_exact_match and not is_button_search and not has_button_exact_match else 0)
                    
                    # Button priority:
                    # Apply +50000 when button has exact keyword match to give buttons priority when user asks for them
                    button_priority_bonus = 0
                    if has_button_exact_match:
                        button_priority_bonus = 50000
                    
                    # Penalize longer element IDs (prefer shorter/more specific ones)
                    length_penalty = num_words_in_id * 10
                    final_score = element_best_score + (num_keywords_matched * 100) + exact_match_bonus + form_input_priority_bonus + button_priority_bonus - length_penalty
                    
                    if final_score > best_match_score:
                        best_match_score = final_score
                        direct_match = (idx, embedding_id)
        
        # If direct match found, use it
        if direct_match:
            idx, embedding_id = direct_match
            matched_elem_data = {
                'id': embedding_id,
                'distance': 0.0
            }
            print(f"[OK] Found element via direct keyword match")
        else:
            # Fallback to FAISS retrieval with keyword scoring
            best_match_distance = float('inf')
            best_match_elem = None
            
            # Collect all elements from all pages with keyword scoring
            for page in results.get('pages', []):
                for elem in page.get('elements', []):
                    elem_id = elem.get('id', '').lower()
                    keyword_match_score = sum(1 for kw in keywords if kw in elem_id)
                    combined_score = elem.get('distance', float('inf')) - (keyword_match_score * 0.3)
                    
                    if combined_score < best_match_distance:
                        best_match_distance = combined_score
                        best_match_elem = elem
                        matched_page = page['name']  # Update to actual best match page
            
            matched_elem_data = best_match_elem if best_match_elem else (matched_elements[0] if matched_elements else None)

        if not matched_elem_data:
            print("[ERROR] No matching elements found!")
            return {"error": "No matching elements found"}

        print(f"[OK] Found element: {matched_elem_data.get('id', 'N/A')}\n")

        # Step 4: Get actual element details from JSON files
        print("[OK] Loading element details...")
        element_id = matched_elem_data.get('id', 'N/A')
        element_type = 'unknown'
        element_html = ''
        element_text = ''
        
        # Extract page prefix and category from element ID
        # Format: PageName_category_elementName
        json_file = None
        category_type = None
        element_identifier = None
        
        # Determine category and extract page prefix + identifier
        if '_buttons_' in element_id:
            parts = element_id.split('_buttons_', 1)
            category_type = 'buttons'
            element_identifier = parts[1]
            page_prefix = parts[0]
        elif '_form_inputs_' in element_id:
            parts = element_id.split('_form_inputs_', 1)
            category_type = 'form_inputs'
            element_identifier = parts[1]
            page_prefix = parts[0]
        elif '_interactive_divs_' in element_id:
            parts = element_id.split('_interactive_divs_', 1)
            category_type = 'interactive_divs'
            element_identifier = parts[1]
            page_prefix = parts[0]
        elif '_links_' in element_id:
            parts = element_id.split('_links_', 1)
            category_type = 'links'
            element_identifier = parts[1]
            page_prefix = parts[0]
        elif '_switch_toggles_' in element_id:
            parts = element_id.split('_switch_toggles_', 1)
            category_type = 'switch_toggles'
            element_identifier = parts[1]
            page_prefix = parts[0]
        elif '_toggle_elements_' in element_id:
            parts = element_id.split('_toggle_elements_', 1)
            category_type = 'toggle_elements'
            element_identifier = parts[1]
            page_prefix = parts[0]
        elif '_svg_interactive_' in element_id:
            parts = element_id.split('_svg_interactive_', 1)
            category_type = 'svg_interactive'
            element_identifier = parts[1]
            page_prefix = parts[0]
        
        # Load JSON file and find element
        if category_type and element_identifier:
            json_file = self.json_files_dir / f"{page_prefix}_extracted_clickable_elements.json"
            if json_file.exists():
                try:
                    with open(json_file, 'r', encoding='utf-8') as f:
                        page_data = json.load(f)
                    
                    if category_type in page_data:
                        element_list = page_data[category_type]
                        element_identifier_lower = element_identifier.lower().strip()
                        
                        for elem in element_list:
                            # Try matching by text/name/id depending on category
                            match = False
                            
                            if category_type == 'buttons':
                                # For buttons, try both id and text (buttons can be identified by id or text)
                                elem_id = (elem.get('id') or '').lower().strip()
                                elem_text = (elem.get('text') or '').lower().strip()
                                match = (elem_id == element_identifier_lower) or (elem_text == element_identifier_lower)
                            elif category_type == 'form_inputs':
                                # For form_inputs, try both id and text (since text can come from aria-label)
                                elem_id = (elem.get('id') or '').lower().strip()
                                elem_text = (elem.get('text') or '').lower().strip()
                                match = (elem_id == element_identifier_lower) or (elem_text == element_identifier_lower)
                            elif category_type == 'interactive_divs':
                                elem_text = (elem.get('text') or '').lower().strip()
                                match = elem_text == element_identifier_lower
                            elif category_type == 'links':
                                elem_text = (elem.get('text') or '').lower().strip()
                                match = elem_text == element_identifier_lower
                            elif category_type == 'switch_toggles':
                                elem_label = (elem.get('label_text') or '').lower().strip()
                                match = elem_label == element_identifier_lower
                            elif category_type == 'toggle_elements':
                                # For toggle_elements, try both show and hide titles, then text, then id
                                elem_id = (elem.get('id') or '').lower().strip()
                                elem_text = (elem.get('text') or '').lower().strip()
                                elem_show_title = (elem.get('show_password_title') or '').lower().strip()
                                elem_hide_title = (elem.get('hide_password_title') or '').lower().strip()
                                match = (elem_id == element_identifier_lower) or (elem_text == element_identifier_lower) or (elem_show_title == element_identifier_lower) or (elem_hide_title == element_identifier_lower)
                            elif category_type == 'svg_interactive':
                                # For svg_interactive, match by title (SVG buttons typically have a title attribute)
                                elem_title = (elem.get('title') or '').lower().strip()
                                match = elem_title == element_identifier_lower
                            
                            if match:
                                element_type = elem.get('element_type', category_type)
                                element_html = elem.get('html', '')
                                # Extract text based on element category type
                                if category_type == 'switch_toggles':
                                    element_text = elem.get('label_text', '')
                                elif category_type == 'toggle_elements':
                                    # For toggle_elements, extract the specific title that was matched
                                    elem_show_title = (elem.get('show_password_title') or '').lower().strip()
                                    elem_hide_title = (elem.get('hide_password_title') or '').lower().strip()
                                    if elem_hide_title == element_identifier_lower:
                                        element_text = elem.get('hide_password_title', '')
                                    elif elem_show_title == element_identifier_lower:
                                        element_text = elem.get('show_password_title', '')
                                    else:
                                        element_text = elem.get('show_password_title') or elem.get('text', '')
                                else:
                                    element_text = elem.get('text', '')
                                break
                except Exception as e:
                    print(f"[WARNING] Could not load element details: {e}")
                    import traceback
                    traceback.print_exc()

        # Step 5: Send to MLLM for analysis
        print("[OK] Analyzing with MLLM...")
        element_for_llm = {
            'element_id': element_id,
            'element_type': element_type,
            'text': element_text,
            'html_content': element_html
        }
        
        # Print what's being sent to MLLM for debugging
        print(f"\n[DEBUG] Input to MLLM:")
        print(f"  Query: {user_query}")
        print(f"  Element ID: {element_id}")
        print(f"  Element Type: {element_type}")
        print(f"  HTML Content: {element_html[:100]}..." if len(element_html) > 100 else f"  HTML Content: {element_html}")
        
        # Generate and show the prompt
        prompt = self.llm_client.generate_element_selection_prompt(user_query, element_for_llm)
        print(f"\n[DEBUG] Prompt sent to MLLM (first 500 chars):")
        print(prompt[:500] + "..." if len(prompt) > 500 else prompt)
        print()
        
        mllm_result = self.llm_client.query_llm(user_query, element_for_llm)

        if not mllm_result:
            print("[ERROR] MLLM analysis failed!")
            return {"error": "MLLM analysis failed"}

        print("[OK] MLLM analysis completed\n")

        # Step 5: Return structured result
        return {
            "query": user_query,
            "matched_page": matched_page,
            "matched_element": {
                "id": element_for_llm.get('element_id'),
                "type": element_for_llm.get('element_type'),
                "html": element_for_llm.get('html_content')
            },
            "mllm_analysis": mllm_result
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG Element Extractor")
    parser.add_argument("query", nargs="?", help="Search query")
    parser.add_argument("--build", action="store_true", help="Build knowledge base")
    args = parser.parse_args()

    extractor = RAGElementExtractor()

    if args.build:
        extractor.build_knowledge_base()
    elif args.query:
        result = extractor.query(args.query)
        print("\n" + "="*50)
        print("RESULT:")
        print("="*50)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        parser.print_help()
