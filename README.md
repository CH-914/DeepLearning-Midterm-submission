# Foundation Model Assignments

## Project Overview
This repository contains three foundation model assignments for image understanding and generation-related tasks:
- `dino_assignment`: Grounding DINO for zero-shot object detection
- `Qwen_assignment`: Qwen2.5-VL for vision-language question answering
- `sam_assignment`: Segment Anything Model (SAM) for point-based image segmentation

These assignments were prepared for GitHub link submission and include:
- Installation guide
- Brief explanation of each code
- Input, output, and example results
- Three foundation model codes

## Repository Structure
- [dino_assignment](./dino_assignment): Grounding DINO notebook and README
- [Qwen_assignment](./Qwen_assignment): Qwen-VL notebook and README
- [sam_assignment](./sam_assignment): SAM notebook/script and README

## Installation Guide
Recommended environment:
- Python 3.10+
- Jupyter Notebook or JupyterLab
- CUDA-enabled GPU recommended for faster inference

Install common dependencies:

```bash
pip install torch torchvision torchaudio
pip install transformers pillow matplotlib jupyter
pip install qwen-vl-utils
```

If GPU acceleration is needed, install the correct PyTorch version for your CUDA environment from the official PyTorch installation guide.

## 1. Grounding DINO Assignment

### File
- [dino.ipynb](./dino_assignment/dino.ipynb)

### Model
- Model name: `IDEA-Research/grounding-dino-base`
- Task: Zero-shot object detection

### Brief Code Explanation
This notebook detects a target object in an image using a text prompt.

Main code flow:
- Import `torch`, `PIL`, and `transformers`
- Set model ID, image path, object prompt, and detection thresholds
- Load Grounding DINO processor and model
- Run object detection from text prompt
- Print labels, scores, and bounding boxes
- Draw boxes on the detected image

Key functions:
- `load_model(model_id, device)`: loads processor and model
- `detect_objects(...)`: runs zero-shot object detection
- `draw_boxes(image, detections)`: visualizes bounding boxes

### Input
- Image file
- Text prompt

Current example:
- Image: `class.jpg`
- Prompt: `student wearing glasses`

### Output
- Detected labels
- Confidence scores
- Bounding box coordinates
- Annotated image with red boxes

Example output:

```text
Detected objects:
  - label: student wearing glasses, score: 0.548, box: [2708.6, 1266.7, 3072.7, 1650.3]
  - label: student wearing glasses, score: 0.390, box: [2829.1, 1318.9, 2957.4, 1381.2]
```

### Example Result
The model detects the target object from the classroom image and highlights it with bounding boxes and confidence scores.

## 2. Qwen2.5-VL Assignment

### File
- [qwen_vl.ipynb](./Qwen_assignment/qwen_vl.ipynb)

### Model
- Model name: `Qwen/Qwen2.5-VL-7B-Instruct`
- Task: Vision-language question answering

### Brief Code Explanation
This notebook uses a vision-language model to analyze an image and answer a natural language question.

Main code flow:
- Check Python environment and installed packages
- Import `torch`, `PIL`, `transformers`, and `qwen_vl_utils`
- Set model ID, image path, question, and token limit
- Load Qwen2.5-VL model and processor
- Build multimodal input with image and question
- Run inference and decode the answer
- Display the image and generated response

Key functions:
- `choose_torch_dtype()`: selects tensor dtype
- `load_model_and_processor(...)`: loads Qwen-VL model and processor
- `build_messages(...)`: creates multimodal chat input
- `run_qwen_vl_inference(...)`: runs image-question inference

### Input
- Image file
- Natural language question

Current example:
- Image: `hidden_picture_answer.png`
- Question: `There are hidden objects in this image. Please tell me what objects are hidden.`

### Output
- Printed question
- Generated natural language answer
- Displayed image in the notebook

Example output:

```text
=== Question ===
There are hidden objects in this image. Please tell me what objects are hidden.

=== Answer ===
The image you've provided is a black-and-white illustration that appears to be a hidden picture puzzle. Here are the hidden objects I can identify:

1. A monkey
2. A butterfly
3. A bird
```

### Example Result
The model analyzes the hidden picture and generates a text answer describing the hidden objects it finds.

## 3. SAM Assignment

### Files
- [sam.ipynb](./sam_assignment/sam.ipynb)
- [sam.py](./sam_assignment/sam.py)

### Model
- Model name: `facebook/sam-vit-base`
- Task: Point-based image segmentation

### Brief Code Explanation
This assignment uses SAM to segment an object or region from an image using foreground and background points.

Recommended file for submission:
- `sam.ipynb`

Main code flow:
- Import `torch`, `numpy`, `PIL`, `matplotlib`, and `transformers`
- Set image path, output directory, points, and labels
- Load the SAM model and processor
- Run segmentation using point prompts
- Select the best mask using IOU score
- Save mask, overlay image, and preview image

Key functions:
- `load_image(image_path)`: loads and resizes image
- `draw_points_on_image(...)`: visualizes prompt points
- `load_sam(model_id)`: loads SAM processor and model
- `run_sam_point_segmentation(...)`: runs segmentation inference
- `overlay_mask(...)`: overlays mask on the original image
- `save_outputs(...)`: saves result images

### Input
- Image file
- Point coordinates
- Point labels

Current example:
- Image: `hidden_picture_answer.png`
- Points: `[[120, 140], [180, 220]]`
- Labels: `[1, 0]`

Label meaning:
- `1`: foreground point
- `0`: background point

### Output
- Binary segmentation mask
- Overlay image
- Preview image
- Printed IOU scores

Example generated files:
- `outputs_notebook/hidden_picture_answer_mask.png`
- `outputs_notebook/hidden_picture_answer_overlay.png`
- `outputs_notebook/hidden_picture_answer_preview.png`

### Example Result
SAM predicts a segmentation region based on user-provided points and returns a binary mask plus a visual overlay result.

## Notes
- The first run for each model may take additional time because pretrained weights need to be downloaded.
- A GPU environment is recommended for faster and smoother inference.
- Each assignment folder also includes its own detailed `README.md`.
