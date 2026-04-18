# SAM Assignment

## Project Overview
This project uses the foundation model **Segment Anything Model (SAM)** for point-based image segmentation.
The main goal is to provide foreground/background points on an image and generate a segmentation mask for the target region.

This assignment currently includes a notebook version for easy execution:
- `sam.ipynb`: Recommended notebook version without Gradio
- `sam.py`: Earlier script version that includes Gradio-based interaction

Main task:
- Load an input image
- Provide foreground and background points
- Run SAM segmentation
- Generate a binary mask
- Save and visualize the segmentation result

## Repository Contents
- `sam.ipynb`: Main notebook for SAM point-based segmentation
- `sam.py`: Original Python script version
- `outputs_notebook/`: Example saved outputs from notebook execution

## Foundation Model Used
- Model name: `facebook/sam-vit-base`
- Model type: Image segmentation foundation model
- Framework: Hugging Face Transformers + PyTorch
- Task: Point-based object segmentation

## Installation Guide
Recommended environment:
- Python 3.10+
- Jupyter Notebook or JupyterLab
- CUDA-enabled GPU optional, but recommended

Install dependencies:

```bash
pip install torch torchvision torchaudio
pip install transformers pillow matplotlib jupyter
```

If you want GPU acceleration, install the correct PyTorch version for your CUDA environment from the official PyTorch installation guide.

## How to Run
1. Move to this project directory.
2. Open Jupyter Notebook.
3. Run `sam.ipynb` from top to bottom.
4. Edit the image path and point coordinates in the configuration cell.

Example configuration:

```python
MODEL_ID = "facebook/sam-vit-base"
IMAGE_PATH = "/home/autoailab/intern_spring/picture/hidden_picture_answer.png"
OUTPUT_DIR = "outputs_notebook"

POINTS = [
    [120, 140],
    [180, 220],
]
LABELS = [1, 0]
```

Label meaning:
- `1`: foreground point
- `0`: background point

## Code Explanation

### 1. Import Section
This section imports the required libraries:
- `torch` for model inference
- `PIL` for image loading and point drawing
- `numpy` for mask processing
- `matplotlib` for visualization and saving preview images
- `transformers` for loading the SAM model and processor

### 2. Configuration Section
This section defines:
- `MODEL_ID`: SAM model name
- `IMAGE_PATH`: input image path
- `OUTPUT_DIR`: output folder
- `POINTS`: selected coordinate points
- `LABELS`: foreground/background labels for each point

### 3. Utility Functions

`load_image(image_path)`
- Loads an image
- Converts it to RGB
- Resizes large images for easier processing

`draw_points_on_image(image, points, labels)`
- Draws foreground and background points on the image
- Helps visualize prompt points before segmentation

`overlay_mask(image, mask, points, labels)`
- Overlays the predicted mask on the original image
- Draws points again on the result image

### 4. Model Loading
`load_sam(model_id)`
- Loads the SAM processor
- Loads the pretrained SAM model
- Moves the model to GPU or CPU
- Sets the model to evaluation mode

### 5. Segmentation Function
`run_sam_point_segmentation(image, points, labels, processor, model)`
- Converts the selected points into SAM input format
- Runs segmentation inference
- Generates multiple candidate masks
- Selects the best mask based on the highest IOU score

### 6. Output Saving
`save_outputs(image_path, mask, overlay_np, output_dir)`
- Saves the binary mask
- Saves the overlay image
- Saves a preview image for reporting or submission

## Input and Output

### Input
- Image file
- Point coordinates
- Point labels

Current input example:
- Image: `hidden_picture_answer.png`
- Points: `[[120, 140], [180, 220]]`
- Labels: `[1, 0]`

### Output
- Binary segmentation mask
- Overlay image with highlighted segmented region
- Preview image for visualization
- Printed IOU scores

Generated output files in this folder:
- `outputs_notebook/hidden_picture_answer_mask.png`
- `outputs_notebook/hidden_picture_answer_overlay.png`
- `outputs_notebook/hidden_picture_answer_preview.png`

## Example Result
When the notebook is executed, SAM predicts a segmentation area based on the user-provided points.
The result includes:
- A binary mask image
- An overlay image showing the segmented region on the original image
- A preview image suitable for visual comparison

This project demonstrates how SAM can segment an object or region from an image using only a few point prompts.

## Notes
- The segmentation quality depends strongly on the point positions.
- Adding better foreground/background points can improve the result.
- The first run may take extra time because model weights are downloaded.
- For submission, `sam.ipynb` is the recommended file because it does not rely on Gradio.
