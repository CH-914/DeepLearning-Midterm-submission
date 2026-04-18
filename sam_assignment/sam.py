import argparse
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

try:
    from transformers import SamModel, SamProcessor
    from transformers.utils import is_torch_available
except Exception as e:
    raise RuntimeError(
        "Failed to import transformers. "
        "Try: pip install torch torchvision transformers"
    ) from e


if not is_torch_available():
    raise RuntimeError(
        "transformers cannot use torch in this environment. "
        "Please check torch / torchvision / transformers versions."
    )


# -----------------------------
# 모델 로드
# -----------------------------
SAM_PROCESSOR = None
SAM_MODEL = None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_sam_once(sam_model_id: str):
    global SAM_PROCESSOR, SAM_MODEL

    if SAM_PROCESSOR is None or SAM_MODEL is None:
        print(f"[INFO] Loading SAM model: {sam_model_id}")
        SAM_PROCESSOR = SamProcessor.from_pretrained(sam_model_id)
        SAM_MODEL = SamModel.from_pretrained(sam_model_id).to(DEVICE)
        SAM_MODEL.eval()
        print(f"[INFO] SAM loaded on {DEVICE}")


# -----------------------------
# 이미지 목록
# -----------------------------
def list_images(image_dir: str):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths = sorted(
        [p for p in Path(image_dir).glob("*") if p.suffix.lower() in exts]
    )
    return [str(p) for p in paths]


# -----------------------------
# 유틸
# -----------------------------
def load_image(image_path: str):
    if image_path is None or not Path(image_path).exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    image = Image.open(image_path).convert("RGB")

    # 추가: 너무 크면 줄이기
    max_size = 1024
    if max(image.size) > max_size:
        scale = max_size / max(image.size)
        new_size = (int(image.size[0] * scale), int(image.size[1] * scale))
        image = image.resize(new_size)

    return image


def draw_points_on_image(image: Image.Image, points, labels):
    img = image.copy()
    draw = ImageDraw.Draw(img)

    r = 6
    for i, (pt, lab) in enumerate(zip(points, labels)):
        x, y = pt
        x1, y1, x2, y2 = x - r, y - r, x + r, y + r

        if lab == 1:
            draw.ellipse([x1, y1, x2, y2], outline="lime", width=3)
            draw.text((x + 8, y - 8), f"{i}:fg", fill="lime")
        else:
            draw.line([x1, y1, x2, y2], fill="red", width=3)
            draw.line([x1, y2, x2, y1], fill="red", width=3)
            draw.text((x + 8, y - 8), f"{i}:bg", fill="red")

    return np.array(img)


def overlay_mask(image: Image.Image, mask: np.ndarray, points, labels):
    image_np = np.array(image).astype(np.float32)
    overlay = image_np.copy()

    color = np.array([30, 220, 180], dtype=np.float32)
    alpha = 0.45
    mask_bool = mask.astype(bool)
    overlay[mask_bool] = overlay[mask_bool] * (1 - alpha) + color * alpha
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    overlay_img = Image.fromarray(overlay)
    draw = ImageDraw.Draw(overlay_img)

    r = 6
    for i, (pt, lab) in enumerate(zip(points, labels)):
        x, y = pt
        x1, y1, x2, y2 = x - r, y - r, x + r, y + r

        if lab == 1:
            draw.ellipse([x1, y1, x2, y2], outline="lime", width=3)
            draw.text((x + 8, y - 8), f"{i}:fg", fill="lime")
        else:
            draw.line([x1, y1, x2, y2], fill="red", width=3)
            draw.line([x1, y2, x2, y1], fill="red", width=3)
            draw.text((x + 8, y - 8), f"{i}:bg", fill="red")

    return np.array(overlay_img)


def points_to_text(points, labels):
    if len(points) == 0:
        return "No points selected."

    lines = []
    for i, (pt, lab) in enumerate(zip(points, labels)):
        kind = "FG" if lab == 1 else "BG"
        lines.append(f"{i}: ({int(pt[0])}, {int(pt[1])}) [{kind}]")
    return "\n".join(lines)


# -----------------------------
# SAM 추론
# -----------------------------
def run_sam_point_segmentation(
    image: Image.Image,
    points,
    labels,
):
    if len(points) == 0:
        raise ValueError("No points selected.")

    input_points = [[points]]
    input_labels = [[labels]]

    inputs = SAM_PROCESSOR(
        images=image,
        input_points=input_points,
        input_labels=input_labels,
        return_tensors="pt",
    ).to(DEVICE)

    with torch.no_grad():
        outputs = SAM_MODEL(**inputs, multimask_output=True)

    masks = SAM_PROCESSOR.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
        binarize=False,
    )[0]

    iou_scores = outputs.iou_scores.detach().cpu()[0]

    if masks.ndim == 3:
        masks = masks.unsqueeze(0)
    if iou_scores.ndim == 1:
        iou_scores = iou_scores.unsqueeze(0)

    best_mask_idx = int(torch.argmax(iou_scores[0]).item())
    best_prob_mask = masks[0, best_mask_idx]
    best_mask = (best_prob_mask > 0).numpy().astype(np.uint8)

    return best_mask, iou_scores[0].numpy()


# -----------------------------
# 저장
# -----------------------------
def save_outputs(image_path: str, image: Image.Image, mask, overlay_np, output_dir: str):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(image_path).stem

    mask_path = output_dir / f"{stem}_mask.png"
    overlay_path = output_dir / f"{stem}_overlay.png"
    preview_path = output_dir / f"{stem}_preview.png"

    Image.fromarray((mask * 255).astype(np.uint8)).save(mask_path)
    Image.fromarray(overlay_np).save(overlay_path)

    plt.figure(figsize=(10, 8))
    plt.imshow(overlay_np)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(preview_path, dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close()

    return str(mask_path), str(overlay_path), str(preview_path)


# -----------------------------
# 이벤트 함수
# -----------------------------
def on_image_change(image_path):
    image = load_image(image_path)
    points = []
    labels = []
    preview = draw_points_on_image(image, points, labels)
    return (
        preview,
        points,
        labels,
        points_to_text(points, labels),
        None,
        "Image loaded. Click to add points."
    )


def on_image_click(image_path, click_mode, points, labels, evt: gr.SelectData):
    image = load_image(image_path)

    # Gradio SelectData는 선택 위치 정보를 담는다.
    # Image.select()에서는 index가 좌표처럼 들어오는 버전을 기준으로 처리.
    idx = evt.index

    if idx is None:
        preview = draw_points_on_image(image, points, labels)
        return preview, points, labels, points_to_text(points, labels), "Click event received, but no coordinates found."

    if isinstance(idx, (list, tuple)) and len(idx) >= 2:
        x, y = int(idx[0]), int(idx[1])
    else:
        preview = draw_points_on_image(image, points, labels)
        return preview, points, labels, points_to_text(points, labels), f"Unexpected click index format: {idx}"

    label = 1 if click_mode == "foreground" else 0
    points = list(points) + [[x, y]]
    labels = list(labels) + [label]

    preview = draw_points_on_image(image, points, labels)
    msg = f"Added point: ({x}, {y}) as {'FG' if label == 1 else 'BG'}"

    return preview, points, labels, points_to_text(points, labels), msg


def undo_last_point(image_path, points, labels):
    image = load_image(image_path)

    if len(points) > 0:
        points = list(points[:-1])
        labels = list(labels[:-1])

    preview = draw_points_on_image(image, points, labels)
    return preview, points, labels, points_to_text(points, labels), "Removed last point."


def clear_points(image_path):
    image = load_image(image_path)
    points = []
    labels = []
    preview = draw_points_on_image(image, points, labels)
    return preview, points, labels, points_to_text(points, labels), None, "Cleared all points."


def run_segmentation(image_path, points, labels, output_dir):
    if image_path is None:
        return None, None, "No image selected."

    if len(points) == 0:
        return None, None, "No points selected."

    image = load_image(image_path)

    try:
        mask, iou_scores = run_sam_point_segmentation(image=image, points=points, labels=labels)
        overlay_np = overlay_mask(image, mask, points, labels)
        mask_path, overlay_path, preview_path = save_outputs(
            image_path=image_path,
            image=image,
            mask=mask,
            overlay_np=overlay_np,
            output_dir=output_dir,
        )

        msg = (
            f"Segmentation done.\n"
            f"IOU scores: {np.round(iou_scores, 4).tolist()}\n"
            f"Saved:\n- {mask_path}\n- {overlay_path}\n- {preview_path}"
        )
        return overlay_np, (mask * 255).astype(np.uint8), msg

    except Exception as e:
        return None, None, f"Failed: {e}"


# -----------------------------
# 앱
# -----------------------------
def build_app(image_dir: str, output_dir: str, sam_model_id: str):
    load_sam_once(sam_model_id)

    image_list = list_images(image_dir)
    if len(image_list) == 0:
        raise RuntimeError(f"No images found in: {image_dir}")

    default_image = image_list[0]
    default_preview = np.array(load_image(default_image))

    with gr.Blocks(title="SAM Point-based Segmentation") as demo:
        gr.Markdown("## SAM Point-based Segmentation")
        gr.Markdown(
            "이미지를 선택하고, foreground/background 모드를 고른 뒤 이미지를 클릭하세요. "
            "그 다음 `Run SAM`을 누르면 segmentation이 실행됩니다."
        )

        with gr.Row():
            image_path_dd = gr.Dropdown(
                choices=image_list,
                value=default_image,
                label="Select image",
            )
            click_mode = gr.Radio(
                choices=["foreground", "background"],
                value="foreground",
                label="Click mode",
            )

        with gr.Row():
            image_view = gr.Image(
                value=default_preview,
                label="Click image here",
                type="numpy",
                interactive=False,
            )
            result_view = gr.Image(
                label="Segmentation result",
                type="numpy",
            )

        with gr.Row():
            mask_view = gr.Image(label="Binary mask", type="numpy")
            points_text = gr.Textbox(label="Selected points", lines=12)

        with gr.Row():
            run_btn = gr.Button("Run SAM", variant="primary")
            undo_btn = gr.Button("Undo last point")
            clear_btn = gr.Button("Clear points")

        status_box = gr.Textbox(label="Status", lines=8)

        points_state = gr.State([])
        labels_state = gr.State([])

        image_path_dd.change(
            fn=on_image_change,
            inputs=[image_path_dd],
            outputs=[image_view, points_state, labels_state, points_text, result_view, status_box],
        )

        image_view.select(
            fn=on_image_click,
            inputs=[image_path_dd, click_mode, points_state, labels_state],
            outputs=[image_view, points_state, labels_state, points_text, status_box],
        )

        undo_btn.click(
            fn=undo_last_point,
            inputs=[image_path_dd, points_state, labels_state],
            outputs=[image_view, points_state, labels_state, points_text, status_box],
        )

        clear_btn.click(
            fn=clear_points,
            inputs=[image_path_dd],
            outputs=[image_view, points_state, labels_state, points_text, result_view, status_box],
        )

        run_btn.click(
            fn=run_segmentation,
            inputs=[image_path_dd, points_state, labels_state, gr.State(output_dir)],
            outputs=[result_view, mask_view, status_box],
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="Gradio SAM point-based segmentation app")
    parser.add_argument("--image-dir", type=str, default="/home/heesun/Deeplearning/imgs")
    parser.add_argument("--output-dir", type=str, default="outputs_gradio", help="결과 저장 폴더")
    parser.add_argument("--sam-model-id", type=str, default="facebook/sam-vit-base", help="SAM model id")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Gradio host")
    parser.add_argument("--port", type=int, default=7860, help="Gradio port")
    args = parser.parse_args()

    app = build_app(
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        sam_model_id=args.sam_model_id,
    )

    app.launch(server_name=args.host, server_port=args.port, share=False)


if __name__ == "__main__":
    main()