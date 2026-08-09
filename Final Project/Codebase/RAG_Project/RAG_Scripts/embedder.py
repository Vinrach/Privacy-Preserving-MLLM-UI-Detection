import numpy as np
import json
import os
import pickle
from pathlib import Path
from typing import List, Dict, Tuple

# Try to use sentence-transformers, fallback to sklearn if not available
try:
    from sentence_transformers import SentenceTransformer
    USE_SENTENCE_TRANSFORMERS = True
except ImportError:
    USE_SENTENCE_TRANSFORMERS = False
    from sklearn.feature_extraction.text import TfidfVectorizer
    import scipy.sparse


class ElementEmbedder:
    """Embeddings for JSON elements extracted from HTML pages"""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.model = None
        self.vectorizer = None
        self.use_tfidf = False
        
        # Try to load saved vectorizer first
        if os.path.exists('data/tfidf_vectorizer.pkl'):
            try:
                with open('data/tfidf_vectorizer.pkl', 'rb') as f:
                    self.vectorizer = pickle.load(f)
                self.use_tfidf = True
                print("Loaded saved TF-IDF vectorizer")
                return
            except Exception as e:
                print(f"Could not load vectorizer: {e}")
        
        # Try to use sentence-transformers with error handling
        try:
            print(f"Loading embedding model: {model_name}...")
            from sentence_transformers import SentenceTransformer
            try:
                self.model = SentenceTransformer(model_name)
                print("Embedding model loaded successfully")
            except ImportError as e:
                print(f"Warning: Could not load model ({e})")
                print("Using TF-IDF embeddings instead...")
                self.vectorizer = TfidfVectorizer(max_features=384, lowercase=True, stop_words='english')
                self.use_tfidf = True
                print("TF-IDF vectorizer ready")
        except ImportError:
            print("SentenceTransformers not available, using TF-IDF embeddings...")
            self.vectorizer = TfidfVectorizer(max_features=384, lowercase=True, stop_words='english')
            self.use_tfidf = True
            print("TF-IDF vectorizer ready")
        
    def create_element_embedding_text(self, element: Dict, element_type: str = None) -> str:
        """Create text representation of an element for embedding"""
        parts = []
        
        # Add element type
        if element_type:
            parts.append(element_type)
        
        # Add relevant text content
        if element.get('text'):
            parts.append(element['text'])
        
        if element.get('label_text'):
            parts.append(element['label_text'])
        
        # Add attributes that help identify elements
        if element.get('id'):
            parts.append(element['id'])
        
        if element.get('name'):
            parts.append(element['name'])
        
        if element.get('type'):
            parts.append(element['type'])
        
        if element.get('placeholder'):
            parts.append(element['placeholder'])
        
        if element.get('value'):
            parts.append(str(element['value']))
        
        if element.get('aria-label'):
            parts.append(element['aria-label'])
        
        if element.get('href'):
            parts.append(element['href'])
        
        if element.get('class'):
            if isinstance(element['class'], list):
                parts.extend(element['class'])
            else:
                parts.append(element['class'])
        
        # Filter out None and empty strings, and join
        text = ' '.join([str(p) for p in parts if p])
        return text
    
    def embed_page_file(self, filename: str, json_data: Dict) -> Tuple[List[str], np.ndarray]:
        """Embed a single page's JSON file
        
        Returns:
            Tuple of (embedding_ids, embeddings)
        """
        embedding_ids = []
        texts = []
        
        # Create embedding for the page name itself
        page_name = json_data.get('filename', filename.replace('.json', ''))
        embedding_ids.append(f"{page_name}_PAGE")
        texts.append(page_name)
        
        # Extract all element types and their elements
        element_categories = ['form_inputs', 'form_labels', 'buttons', 'links', 'switch_toggles', 'dropdowns', 'select_options', 'svg_interactive', 'interactive_divs', 'toggle_elements']
        
        for category in element_categories:
            if category in json_data and json_data[category]:
                elements = json_data[category]
                
                for i, element in enumerate(elements):
                    # Special handling for toggle_elements: create TWO embeddings (one for show, one for hide)
                    if category == 'toggle_elements':
                        # Toggle elements can have both show and hide password titles
                        # Create separate embeddings for each to enable both queries to work
                        show_title = element.get('show_password_title')
                        hide_title = element.get('hide_password_title')
                        
                        # Create embedding for hide password (primary)
                        if hide_title:
                            element_id = hide_title
                            embedding_id = f"{page_name}_{category}_{element_id}"
                            embedding_ids.append(embedding_id)
                            text = self.create_element_embedding_text(element, category)
                            texts.append(text)
                        
                        # Create embedding for show password (secondary)
                        if show_title and show_title != hide_title:
                            element_id = show_title
                            embedding_id = f"{page_name}_{category}_{element_id}"
                            embedding_ids.append(embedding_id)
                            text = self.create_element_embedding_text(element, category)
                            texts.append(text)
                        
                        # Fallback if neither title exists
                        if not hide_title and not show_title:
                            element_id = element.get('text') or element.get('id') or f"{category}_{i}"
                            embedding_id = f"{page_name}_{category}_{element_id}"
                            embedding_ids.append(embedding_id)
                            text = self.create_element_embedding_text(element, category)
                            texts.append(text)
                    elif category == 'switch_toggles':
                        # Switch toggles use label_text as identifier
                        element_id = element.get('label_text') or element.get('input_id') or f"{category}_{i}"
                        embedding_id = f"{page_name}_{category}_{element_id}"
                        embedding_ids.append(embedding_id)
                        text = self.create_element_embedding_text(element, category)
                        texts.append(text)
                    elif category == 'interactive_divs':
                        # Interactive divs use aria_label as identifier (e.g., "language selection English")
                        element_id = element.get('aria_label') or element.get('id') or element.get('text') or f"{category}_{i}"
                        embedding_id = f"{page_name}_{category}_{element_id}"
                        embedding_ids.append(embedding_id)
                        text = self.create_element_embedding_text(element, category)
                        texts.append(text)
                    elif category == 'svg_interactive':
                        # SVG interactive elements use title as primary identifier
                        element_id = element.get('title') or element.get('id') or element.get('text') or f"{category}_{i}"
                        embedding_id = f"{page_name}_{category}_{element_id}"
                        embedding_ids.append(embedding_id)
                        text = self.create_element_embedding_text(element, category)
                        texts.append(text)
                    elif category == 'buttons':
                        # Buttons prioritize text over id (user-searchable text is more important than cryptic IDs)
                        element_id = element.get('text') or element.get('id') or element.get('title') or element.get('placeholder') or f"{category}_{i}"
                        embedding_id = f"{page_name}_{category}_{element_id}"
                        embedding_ids.append(embedding_id)
                        text = self.create_element_embedding_text(element, category)
                        texts.append(text)
                    else:
                        # Other elements use id/text/title/placeholder
                        element_id = element.get('id') or element.get('text') or element.get('title') or element.get('placeholder') or f"{category}_{i}"
                        embedding_id = f"{page_name}_{category}_{element_id}"
                        embedding_ids.append(embedding_id)
                        text = self.create_element_embedding_text(element, category)
                        texts.append(text)
        
        # Create embeddings for all texts
        if self.model is not None:
            embeddings = self.model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        else:
            # Use TF-IDF for embeddings - use transform instead of fit_transform
            embeddings = self.vectorizer.transform(texts).toarray().astype('float32')
        
        return embedding_ids, embeddings
    
    def embed_all_pages(self, json_files_dir: str) -> Tuple[Dict, np.ndarray, List[str]]:
        """Embed all page JSON files
        
        Returns:
            Tuple of (page_mappings, all_embeddings, all_embedding_ids)
        """
        all_embeddings = []
        all_embedding_ids = []
        page_mappings = {}  # Maps filename to its embedding indices
        all_texts = []  # Collect all texts first for TF-IDF
        
        # Ensure path exists and is properly handled
        json_files_dir = os.path.abspath(json_files_dir)
        json_files = [f for f in os.listdir(json_files_dir) if f.endswith('_extracted_clickable_elements.json')]
        
        if not json_files:
            raise FileNotFoundError(f"No JSON files found in {json_files_dir}")
        
        # First pass: collect all texts
        page_data_list = []
        for json_file in sorted(json_files):
            file_path = Path(json_files_dir) / json_file  # Use pathlib
            
            # Use long path prefix for Windows compatibility with long paths
            file_str = str(file_path)
            if len(file_str) > 260 and not file_str.startswith('\\\\?\\'):
                file_str = '\\\\?\\' + file_str.replace('/', '\\')
            
            with open(file_str, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
            
            page_name = json_data.get('filename', json_file.replace('_extracted_clickable_elements.json', ''))
            
            # Collect texts for this page
            page_texts = [page_name]
            element_categories = ['form_inputs', 'form_labels', 'buttons', 'links', 'switch_toggles', 'dropdowns', 'select_options', 'svg_interactive', 'interactive_divs', 'toggle_elements']
            
            for category in element_categories:
                if category in json_data and json_data[category]:
                    elements = json_data[category]
                    for elem in elements:
                        text = self.create_element_embedding_text(elem, category)
                        page_texts.append(text)
            
            page_data_list.append((json_file, json_data, page_texts))
            all_texts.extend(page_texts)
        
        # Fit TF-IDF on all texts if needed
        if self.model is None and self.vectorizer and all_texts:
            self.vectorizer.fit(all_texts)
        
        # Second pass: create embeddings
        for json_file, json_data, page_texts in page_data_list:
            page_name = json_data.get('filename', json_file.replace('_extracted_clickable_elements.json', ''))
            
            # Get embeddings for this page
            embedding_ids, embeddings = self.embed_page_file(json_file, json_data)
            
            # Track which embeddings belong to this page
            start_idx = len(all_embeddings)
            page_mappings[json_file.replace('_extracted_clickable_elements.json', '')] = {
                'start_idx': start_idx,
                'end_idx': start_idx + len(embeddings),
                'filename': json_file
            }
            
            # Add to overall arrays
            all_embeddings.extend(embeddings)
            all_embedding_ids.extend(embedding_ids)
        
        # Convert list of embeddings to numpy array - ensure consistent shape
        all_embeddings = np.array(all_embeddings, dtype='float32')
        
        # Save vectorizer if using TF-IDF
        if self.vectorizer is not None:
            os.makedirs('data', exist_ok=True)
            with open('data/tfidf_vectorizer.pkl', 'wb') as f:
                pickle.dump(self.vectorizer, f)
        
        print(f"Created embeddings for {len(page_mappings)} pages")
        print(f"Total embeddings: {len(all_embedding_ids)}")
        
        return page_mappings, all_embeddings, all_embedding_ids
    
    def embed_query(self, query: str) -> np.ndarray:
        """Embed a user query"""
        if self.model is not None:
            embedding = self.model.encode([query], show_progress_bar=False, convert_to_numpy=True)
            return embedding[0]
        elif self.vectorizer is not None:
            # Use fitted TF-IDF vectorizer
            embedding = self.vectorizer.transform([query]).toarray().astype('float32')[0]
            return embedding
        else:
            raise RuntimeError("No embedding model available")
