import faiss
import numpy as np
import json
import os
from typing import List, Dict, Tuple, Any


class ElementRetriever:
    """Retrieves relevant page and elements based on query embeddings"""
    
    def __init__(self):
        self.index = None
        self.page_mappings = {}  # Maps page names to embedding indices
        self.embedding_ids = []  # List of all embedding IDs
        self.json_data = {}  # Stores JSON data for each page
        self.page_names = []  # List of page names in order
    
    def build_index(self, embeddings: np.ndarray, page_mappings: Dict, embedding_ids: List[str], json_files_dir: str):
        """Build FAISS index from embeddings
        
        Args:
            embeddings: numpy array of embeddings
            page_mappings: dict mapping page names to embedding indices
            embedding_ids: list of embedding IDs
            json_files_dir: directory containing JSON files
        """
        # Build FAISS index
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings.astype('float32'))
        
        self.page_mappings = page_mappings
        self.embedding_ids = embedding_ids
        self.page_names = list(page_mappings.keys())
        
        # Load JSON data for each page
        for page_name, mapping in page_mappings.items():
            json_file = mapping['filename']
            file_path = os.path.join(json_files_dir, json_file)
            
            if os.path.exists(file_path):
                with open(file_path, 'r', encoding='utf-8') as f:
                    self.json_data[page_name] = json.load(f)
        
        print(f"FAISS index built with {len(embeddings)} embeddings")
        print(f"Indexed {len(page_mappings)} pages")
    
    def save_index(self, index_path: str, mapping_path: str):
        """Save FAISS index and metadata"""
        index_path = str(index_path)
        mapping_path = str(mapping_path)
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        
        faiss.write_index(self.index, index_path)
        
        # Save metadata
        metadata = {
            'page_mappings': self.page_mappings,
            'embedding_ids': self.embedding_ids,
            'page_names': self.page_names
        }
        
        with open(mapping_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        print(f"Index saved to: {index_path}")
        print(f"Metadata saved to: {mapping_path}")
    
    def load_index(self, index_path: str, mapping_path: str, json_files_dir: str):
        """Load FAISS index and metadata"""
        index_path = str(index_path)
        mapping_path = str(mapping_path)
        
        if not os.path.exists(index_path) or not os.path.exists(mapping_path):
            raise FileNotFoundError(f"Index files not found: {index_path}, {mapping_path}")
        
        self.index = faiss.read_index(index_path)
        
        with open(mapping_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        self.page_mappings = metadata['page_mappings']
        self.embedding_ids = metadata['embedding_ids']
        self.page_names = metadata['page_names']
        
        # Load JSON data for each page
        for page_name, mapping in self.page_mappings.items():
            json_file = mapping['filename']
            file_path = os.path.join(json_files_dir, json_file)
            
            if os.path.exists(file_path):
                with open(file_path, 'r', encoding='utf-8') as f:
                    self.json_data[page_name] = json.load(f)
        
        print(f"Loaded index with {len(self.embedding_ids)} embeddings")
        print(f"Loaded {len(self.page_mappings)} pages")
    
    def retrieve(self, query_embedding: np.ndarray, top_k: int = 5) -> Dict[str, Any]:
        """Retrieve top matching pages and elements
        
        Returns:
            Dict with 'page' and 'elements' keys
        """
        query_embedding = query_embedding.astype('float32').reshape(1, -1)
        
        # Search FAISS index
        distances, indices = self.index.search(query_embedding, min(top_k * 2, len(self.embedding_ids)))
        
        # Group results by page
        page_results = {}
        
        for idx, distance in zip(indices[0], distances[0]):
            if idx < len(self.embedding_ids):
                embedding_id = self.embedding_ids[idx]
                
                # Extract page name from embedding ID
                parts = embedding_id.split('_')
                
                # Find which page this embedding belongs to
                page_name = None
                for pname, mapping in self.page_mappings.items():
                    if mapping['start_idx'] <= idx < mapping['end_idx']:
                        page_name = pname
                        break
                
                if page_name:
                    if page_name not in page_results:
                        page_results[page_name] = {
                            'name': page_name,
                            'distance': float(distance),
                            'elements': []
                        }
                    
                    # If this is not a page-level embedding, add element
                    if embedding_id != f"{page_name}_PAGE":
                        page_results[page_name]['elements'].append({
                            'id': embedding_id,
                            'distance': float(distance)
                        })
        
        # Sort pages by distance and return top_k
        sorted_pages = sorted(page_results.values(), key=lambda x: x['distance'])[:top_k]
        
        return {
            'pages': sorted_pages,
            'count': len(sorted_pages)
        }
    
    def get_page_data(self, page_name: str) -> Dict:
        """Get full JSON data for a page"""
        return self.json_data.get(page_name, {})
    
    def get_element_from_page(self, page_name: str, element_id: str) -> Dict:
        """Get a specific element from a page's JSON
        
        Args:
            page_name: name of the page
            element_id: element ID to search for
            
        Returns:
            Dict with element data or empty dict if not found
        """
        page_data = self.json_data.get(page_name, {})
        
        # Search through all element categories
        categories = ['form_inputs', 'form_labels', 'buttons', 'links', 'switch_toggles', 'dropdowns', 'select_options']
        
        for category in categories:
            if category in page_data:
                for element in page_data[category]:
                    if element.get('id') == element_id or element.get('text') == element_id:
                        return element
        
        return {}
    
    def find_best_page_match(self, query: str) -> str:
        """Find the best matching page based on query keywords
        
        Args:
            query: user query string
            
        Returns:
            page name if found, None otherwise
        """
        query_lower = query.lower()
        
        # Keywords mapping to page names
        page_keywords = {
            'login': ['login', 'signin', 'sign in', 'password', 'username', 'credential'],
            'homepage': ['home', 'homepage', 'main', 'dashboard'],
            'portfolio': ['portfolio', 'create portfolio'],
            'invite': ['invite'],
        }
        
        best_match = None
        best_score = 0
        
        for page_name in self.page_names:
            score = 0
            page_name_lower = page_name.lower()
            
            # Direct page name match
            if page_name_lower in query_lower or query_lower in page_name_lower:
                score += 10
            
            # Keyword matching
            for key, keywords in page_keywords.items():
                if key.lower() in page_name_lower:
                    for kw in keywords:
                        if kw in query_lower:
                            score += 1
            
            if score > best_score:
                best_score = score
                best_match = page_name
        
        return best_match if best_score > 0 else None
