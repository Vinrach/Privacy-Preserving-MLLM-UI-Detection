import os
import sys
import json
from pathlib import Path
import io

# Fix encoding for Windows console
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


def setup_project():
    """Setup the RAG project by initializing directories and copying data"""
    
    workspace_root = r"Master Thesis Project\qa_master_thesis_finetuning_ai"
    project_root = os.path.join(workspace_root, "RAG_Element_extraction_MLLM")
    data_dir = os.path.join(project_root, "data")
    embeddings_dir = os.path.join(project_root, "embeddings")
    
    print("=" * 80)
    print("RAG ELEMENT EXTRACTION WITH MLLM - SETUP SCRIPT")
    print("=" * 80)
    
    # Create necessary directories
    print("\n[1/3] Creating directories...")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(embeddings_dir, exist_ok=True)
    print("[OK] Directories created/verified")
    
    # Verify preprocessed JSON files exist
    print("\n[2/3] Verifying preprocessed JSON files...")
    html_preprocessor_dir = os.path.join(project_root, "html preprocessor")
    json_files = [f for f in os.listdir(html_preprocessor_dir) if f.endswith('_extracted_clickable_elements.json')]
    
    if not json_files:
        print("[WARN] No extracted JSON files found in html preprocessor directory")
        print(f"   Expected location: {html_preprocessor_dir}")
        print("   Please run preprocessor.py first to generate JSON files")
    else:
        print(f"[OK] Found {len(json_files)} preprocessed JSON files:")
        for json_file in json_files:
            print(f"   - {json_file}")
    
    # Initialize embeddings marker file
    print("\n[3/3] Creating initialization marker...")
    init_file = os.path.join(data_dir, '.setup_complete')
    with open(init_file, 'w') as f:
        f.write('true')
    
    print("\n" + "=" * 80)
    print("SETUP COMPLETE")
    print("=" * 80)
    print(f"[OK] Project root: {project_root}")
    print(f"[OK] Data directory: {data_dir}")
    print(f"[OK] Embeddings directory: {embeddings_dir}")
    print(f"\nNext steps:")
    print(f"  1. Ensure all HTML files are in: {os.path.join(project_root, 'data', 'raw_html')}")
    print(f"  2. Run preprocessor: python html\\ preprocessor\\preprocessor.py")
    print(f"  3. Initialize embeddings: python main.py --build")
    print(f"  4. Query the system: python main.py 'your query'")
    print("=" * 80)


if __name__ == "__main__":
    setup_project()
