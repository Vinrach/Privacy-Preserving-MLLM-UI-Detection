# qwen_lora workspace

This README summarizes the folders and files in the repository and lists the immediate contents of each folder.

## Top-level files

- ds_config.json
- inference_batch_sanitized.py
- prompts.txt
- train.log
- train.py
- train_dp.log
- train_dp.py
- train_sanitized_new.log

## Top-level folders

### .git/

- Git metadata (no project files).

### .venv/

- Python virtual environment (packages and scripts).

### __pycache__/

- Python bytecode cache files.

### data/

- dataset.json

### models/

- (empty)

### outputs/

- inference_results.json
- inference_sanitized_batch.json
- inference_sanitized_batch_800_new.json
- inference_validation_results.json
- lora_finetuned/
- lora_finetuned_dp/
- lora_finetuned_sanitized/
- lora_finetuned_sanitized_new/

### scripts/

- inference_sanitized_batch.py
- rdp_accountant.py

### Testing queries/

- Prompt_Queries.txt
- Sanitized Dataset_For_Traning/
  - Sanatized_Dataset.json

### PPFT-PEFT-Qwen2.5vl_3B/

- Model_Info/
  - Model_Download/
    - download_model.py
  - qwen2.5-vl-3b/
    - .cache/
    - .gitattributes
    - LICENSE
    - README.md
    - chat_template.json
    - config.json
    - generation_config.json
    - merges.txt
    - model-00001-of-00002.safetensors
    - model-00002-of-00002.safetensors
    - model.safetensors.index.json
    - preprocessor_config.json
    - tokenizer.json
    - tokenizer_config.json
    - vocab.json
- Model_Privacy_Test/
  - Test_A_Hallucination/
    - Hallucination prompt.txt
    - Hallucination_prompt_Output.txt
  - Test_B_Practical_Input/
    - Practical Input.txt
    - Practical_Input_Results.txt
  - Test_C_Direct_Privacy_Test/
    - Direct Privacy Attack - Extraction Test.txt
    - Direct Privacy Attact output.txt
- PEFT_Qwen2.5vl_3B-Traning/
  - Inference Script/
    - inference_sanitized.py
  - Traning Script/
    - train_sanitized.log
    - train_sanitized.py
- PEFT-Qwen2.5vl_3B-Testing/
  - Sanitized_FT_156_Queries.csv
  - Sanitized_FT_156_results.JSON
- PEFT-Qwen2.5vl_3B-Validation/
  - Input_Queries/
    - Validation_Prompt_50_Queries.txt
  - Validation_Results/
    - inference_validation_50_results_Checkpoint-1000.json
    - inference_validation_50_results_Checkpoint-600.json
    - inference_validation_50_results_Checkpoint-800.json
