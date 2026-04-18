# Qwen Assignment

## Project Overview
This project uses the foundation model **Qwen2.5-VL-7B-Instruct** to analyze an image and answer a natural language question about its contents.
The current notebook focuses on a hidden picture image and asks the model to identify the hidden objects.

Main task:
- Load an input image
- Provide a text question to the vision-language model
- Run multimodal inference with Qwen-VL
- Generate a natural language answer about the hidden objects in the image
- Display the original image in the notebook

## Repository Contents
- `qwen_vl.ipynb`: Main notebook for running Qwen2.5-VL image understanding inference

## Foundation Model Used
- Model name: `Qwen/Qwen2.5-VL-7B-Instruct`
- Model type: Vision-Language foundation model
- Framework: Hugging Face Transformers + PyTorch
- Task: Image understanding and question answering

## Installation Guide
Recommended environment:
- Python 3.10+
- Jupyter Notebook or JupyterLab
- CUDA-enabled GPU recommended

Install dependencies:

```bash
pip install torch torchvision torchaudio
pip install transformers pillow jupyter qwen-vl-utils
```

If you want GPU acceleration, install the correct PyTorch version for your CUDA environment from the official PyTorch installation guide.

## How to Run
1. Move to this project directory.
2. Open Jupyter Notebook.
3. Run `qwen_vl.ipynb` cell by cell.
4. Update the image path or question if needed.

Example configuration:

```python
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
IMAGE_PATH = "/home/autoailab/intern_spring/picture/hidden_picture_answer.png"
QUESTION = "There are hidden objects in this image. Please tell me what objects are hidden."
MAX_NEW_TOKENS = 256
DEVICE_MAP = "auto"
```

## Code Explanation

### 1. Environment Check
The first code cell checks the runtime environment:
- Prints the current Python executable path
- Prints the installed `transformers` version
- Prints the installed location of `qwen_vl_utils`

### 2. Import Section
This section imports the required libraries:
- `torch` for model inference
- `PIL` for image loading
- `IPython.display` for showing the image in the notebook
- `transformers` for loading processor and model
- `qwen_vl_utils` for handling image input formatting

### 3. Configuration Section
This section defines the main settings:
- `MODEL_ID`: Qwen-VL model name
- `IMAGE_PATH`: input image path
- `QUESTION`: user prompt for the image
- `MAX_NEW_TOKENS`: maximum answer length
- `DEVICE_MAP`: device placement option

### 4. Utility Functions

`choose_torch_dtype()`
- Uses `bfloat16` when CUDA is available
- Uses `float32` otherwise

`load_model_and_processor(model_id, device_map)`
- Loads the pretrained Qwen2.5-VL model
- Loads the corresponding processor
- Sets the model to evaluation mode

`build_messages(image_path, question)`
- Creates the multimodal chat-style input
- Combines image input and text question into one message

`run_qwen_vl_inference(model, processor, image_path, question, max_new_tokens)`
- Builds the prompt
- Preprocesses image and text input
- Runs generation
- Decodes the model output into natural language

### 5. Main Execution
The final execution block:
- Loads the model and processor
- Runs image-question inference
- Prints the question
- Prints the generated answer
- Displays the input image

## Input and Output

### Input
- Image file
- Natural language question about the image

Current input example:
- Image: `hidden_picture_answer.png`
- Question: `There are hidden objects in this image. Please tell me what objects are hidden.`

### Output
- Printed question
- Generated natural language answer
- Displayed image in the notebook

Example output from the current notebook run:

```text
=== Question ===
There are hidden objects in this image. Please tell me what objects are hidden.

=== Answer ===
The image you've provided is a black-and-white illustration that appears to be a hidden picture puzzle. Here are the hidden objects I can identify:

1. A monkey
2. A butterfly
3. A bird
```

## Example Result
When the notebook is executed, Qwen2.5-VL analyzes the hidden picture image and generates a text response describing the hidden objects it detects.
This project shows how a vision-language foundation model can answer image-based questions in natural language.

## Notes
- The first execution may take time because model files are downloaded.
- A GPU environment is recommended for smoother inference with a 7B model.
- The quality of the answer depends on image clarity and prompt wording.
