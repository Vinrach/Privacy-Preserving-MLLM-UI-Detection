# 1. Install required packages (run these in your terminal if not already installed)
# pip install pandas paramiko requests openpyxl

import os
import pandas as pd
import requests
import json
import base64

# 2. Load the CSV dataset
csv_path = r'Master Thesis Project\qa_master_thesis_finetuning_ai\Dataset_screenshots_LC5.5.0\Evaluation_Dataset\Website_Screenshots_156_LC5.5.0.csv'
df = pd.read_csv(csv_path, sep=';')

# 4. Model API endpoint (update as needed)
model_api_url = 'http://localhost:8000/v1/chat/completions'  # Update as needed

results = []
output_path = r'Master Thesis Project\qa_master_thesis_finetuning_ai\MLLM_Model_testing\Testing_Results\Qwen2.5vl7B_156_Screenshot_Output.json'

# Ensure output directory exists
os.makedirs(os.path.dirname(output_path), exist_ok=True)

try:
    for idx, row in df.iterrows():
        image_path = row['Website Images']
        prompt = row['Prompt message']

        # Skip if image_path is missing or not a string
        if not isinstance(image_path, str) or not image_path.strip():
            continue

        # Read and encode image as base64
        try:
            with open(image_path, "rb") as img_file:
                image_b64 = base64.b64encode(img_file.read()).decode('utf-8')
        except Exception as e:
            results.append({'image': image_path, 'prompt': prompt, 'output': {'error': 'image_read_failed', 'message': str(e)}})
            continue

        # Prepare content for Qwen2.5 VL 7B API (text + image_url)
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}}
        ]

        payload = {
            "model": "qwen2.5-vl-7b-cpu", # Update with your actual model name if different
            "messages": [
                {"role": "user", "content": content}
            ], 
            "temperature": 0.0
        }

        try:
            response = requests.post(model_api_url, json=payload, timeout=120)
            if response.status_code == 200:
                output = response.json()
            else:
                output = {'error': response.status_code, 'message': response.text}
        except Exception as e:
            output = {'error': 'request_failed', 'message': str(e)}

        results.append({'image': image_path, 'prompt': prompt, 'output': output})
except KeyboardInterrupt:
    print("Interrupted by user. Saving partial results...")
finally:
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)