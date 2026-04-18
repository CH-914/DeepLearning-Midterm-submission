# Dino Assignment

## Project Overview
This project uses the foundation model **Grounding DINO** to detect a target object in an image.
The current notebook is designed to find a specific person in a classroom image using a text prompt.

Example target prompt used in this project:
- `student wearing glasses`

Main task:
- Load an input image
- Run zero-shot object detection with Grounding DINO
- Print detected object labels, confidence scores, and bounding boxes
- Visualize the result by drawing red bounding boxes on the image

## Repository Contents
- `dino.ipynb`: Main notebook for running Grounding DINO hidden picture / object detection

## Foundation Model Used
- Model name: `IDEA-Research/grounding-dino-base`
- Model type: Zero-shot object detection foundation model
- Framework: Hugging Face Transformers + PyTorch

## Installation Guide
Recommended environment:
- Python 3.10+
- Jupyter Notebook or JupyterLab
- CUDA-enabled GPU optional, but recommended

Install dependencies:

```bash
pip install torch torchvision torchaudio
pip install transformers pillow jupyter
```

If you want GPU support, install the appropriate PyTorch version for your CUDA environment from the official PyTorch installation guide.

## How to Run
1. Move to this project directory.
2. Open Jupyter Notebook.
3. Run `dino.ipynb` cell by cell.
4. Update the image path and object prompt if needed.

Example:

```python
MODEL_ID = "IDEA-Research/grounding-dino-base"
IMAGE_PATH = "/home/autoailab/intern_spring/picture/class.jpg"
OBJECT_NAMES = [
    "student wearing glasses"
]
BOX_THRESHOLD = 0.30
TEXT_THRESHOLD = 0.15
```

## Code Explanation

### 1. Import Section
This section imports the required libraries:
- `torch` for model inference
- `PIL` for image loading and drawing bounding boxes
- `transformers` for loading Grounding DINO processor and model
- `os`, `pathlib` for file and output directory handling

### 2. Configuration Section
This section defines the main settings:
- `MODEL_ID`: foundation model to use
- `IMAGE_PATH`: input image path
- `OUTPUT_DIR`: output folder path
- `OBJECT_NAMES`: text prompts for target object detection
- `BOX_THRESHOLD`: confidence threshold for bounding boxes
- `TEXT_THRESHOLD`: threshold for text matching
- `DEVICE`: automatically selects `cuda` if available, otherwise `cpu`

### 3. Model Loading Function
`load_model(model_id, device)`
- Loads the Grounding DINO processor
- Loads the pretrained zero-shot object detection model
- Moves the model to GPU or CPU
- Sets the model to evaluation mode

### 4. Detection Function
`detect_objects(image_path, object_names, processor, model, device)`
- Opens the image
- Converts the text prompt into model input
- Runs inference
- Applies post-processing to obtain detection scores and bounding boxes
- Stores each result as:
  - label
  - score
  - box coordinates
- Sorts detections by score

### 5. Visualization Function
`draw_boxes(image, detections)`
- Draws red bounding boxes on the image
- Adds text labels with confidence scores
- Returns the annotated image

### 6. Main Execution
The final execution block:
- Checks whether the input image exists
- Loads the model
- Detects objects from the image
- Prints detection results
- Displays the final annotated image

## Input and Output

### Input
- Image file
- Text prompt describing the object to detect

Current input example:
- Image: `class.jpg`
- Prompt: `student wearing glasses`

### Output
- Printed detection results in the notebook
- Bounding box coordinates
- Confidence score for each detection
- Annotated image with red boxes and labels

Example output from the current notebook run:

```text
Detected objects:
  - label: student wearing glasses, score: 0.548, box: [2708.6, 1266.7, 3072.7, 1650.3]
  - label: student wearing glasses, score: 0.390, box: [2829.1, 1318.9, 2957.4, 1381.2]
```

## Example Result
When the notebook is executed, the model detects the target object from the classroom image and returns one or more candidate bounding boxes.
The final output image shows the detected region highlighted with a red rectangle and a confidence label.
