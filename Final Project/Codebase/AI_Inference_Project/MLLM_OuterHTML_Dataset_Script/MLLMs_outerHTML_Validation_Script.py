import pandas as pd
import requests
import json

csv_path = r'Master Thesis Project\qa_master_thesis_finetuning_ai\Dataset_Live_DOM_LC5.5.0\Evaluation Dataset\Website_156_preprocessedouterHTML_01_LC5.5.0.csv'
df = pd.read_csv(csv_path, sep=';')


model_api_url = 'http://localhost:8000/v1/chat/completions' # check and Update with your actual model API URL if different


results = []
output_path = r'Master Thesis Project\qa_master_thesis_finetuning_ai\MLLM_Model_testing\Testing_Results\Qwen2.5vl7B_156_Preprocessed_outerHTML_01Updated_Output.json'

try:
    for idx, row in df.iterrows():
        html_path = row['Website outerHTML']
        prompt = row['Prompt message']

        if not isinstance(html_path, str) or not html_path.strip():
            continue

        try:
            try:
                with open(html_path, "r", encoding="utf-8") as html_file:
                    html_content = html_file.read()
            except UnicodeDecodeError:
                with open(html_path, "r", encoding="latin-1") as html_file:
                    html_content = html_file.read()
        except Exception as e:
            results.append({'html': html_path, 'prompt': prompt, 'output': {'error': 'html_read_failed', 'message': str(e)}})
            continue

        content = [
            {"type": "text", "text": prompt},
            {"type": "text", "text": html_content}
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

        results.append({'html': html_path, 'prompt': prompt, 'output': output})
except KeyboardInterrupt:
    print("Interrupted by user. Saving partial results...")
finally:
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
