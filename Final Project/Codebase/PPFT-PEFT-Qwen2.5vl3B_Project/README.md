# PPFT-PEFT-Qwen2.5vl_3B

This Folder contains all the infomation related to Privacy-Preserving Fine-Tuning of Qwen 2.5 vl 3B using Parameter-Efficient Fine-Tuning technique such as LoRA on Sanitized Dataset.

## Overview
The Subfolders are:

### Model_Privacy_Test/ - This folder will provide an complete overview about Model privacy test conducted on fine-tuned Qwen 2.5 vl 7B. where XXXX prompt.txt files are the input prompt messages used for testing Privacy in the Model and xxxx prompt_output.txt are model results.
  - Test_A_Hallucination/
    - Hallucination prompt.txt
    - Hallucination_prompt_Output.txt
  - Test_B_Practical_Input/
    - Practical Input.txt
    - Practical_Input_Results.txt
  - Test_C_Direct_Privacy_Test/
    - Direct Privacy Attack - Extraction Test.txt
    - Direct Privacy Attact output.txt


### - PEFT-Qwen2.5vl_3B-Testing/ - This folder contains the 156 input queries that are used to Test the fine-tuned model and its corresponding results stored in structured JSON file.
  - Sanitized_FT_156_Queries.csv
  - Sanitized_FT_156_results.JSON


### PEFT_Qwen2.5vl_3B-Training/ - Training Script folder contains complete training code in train_sanitized.py file and its logs in train_sanitized.log file. Then inference_batch_sanitized.py for processing multiple queries at a time.
  - Inference Script/
    - inference_batch_sanitized.py
  - Training Script/
    - train_sanitized.log
    - train_sanitized.py


### PEFT-Qwen2.5vl_3B-Validation/ - This folder contains the validation queries file used for validating LoRA adaptors at different checkpoints such as 600, 800, 1000 and their results are stored in respective JSON files.
    - Validation_Prompt_50_Queries.txt
    - inference_validation_50_results_Checkpoint-1000.json
    - inference_validation_50_results_Checkpoint-600.json
    - inference_validation_50_results_Checkpoint-800.json


### Sanitized_Dataset_creation_Scripts - This sub-folder contains python scripts that are used for generating Sanitized_Dataset_Conversation.json that is used for training the Qwen2.5 vl 3B.
    - build_conversation_sanitized.py
    - build_preprocessor.py
    - sanitized_preprocessor_json.py
    - Sanitized_Dataset_Conversation.json