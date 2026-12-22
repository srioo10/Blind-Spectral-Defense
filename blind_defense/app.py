"""
Gradio Web Interface for Blind Defense System

Run: python -m blind_defense.app
"""

import gc
import os
import json
import zipfile
import tempfile
from io import BytesIO
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image

from .filters import normalize
from .pipeline import BlindDefenseSystem, CLASSES
from .attacks import generate_attack, classify_image

# ── Config ───────────────────────────────────────────────────────────────────
MAX_IMAGE_SIZE  = 512
MAX_BATCH_IMAGES = 50
PROJECT_DATA_DIR = Path(__file__).parent.parent / "project_data"

system = None


# ── Lazy loader ───────────────────────────────────────────────────────────────
def load_system():
    global system
    if system is None:
        print("Loading Blind Defense System...")
        system = BlindDefenseSystem(str(PROJECT_DATA_DIR) if (PROJECT_DATA_DIR / "resnet18_cifar10.pth").exists() else None)
    return system


def _resize(img_pil):
    """Resize PIL image so its longest side ≤ MAX_IMAGE_SIZE."""
    if max(img_pil.size) > MAX_IMAGE_SIZE:
        ratio    = MAX_IMAGE_SIZE / max(img_pil.size)
        new_size = (int(img_pil.width * ratio), int(img_pil.height * ratio))
        img_pil  = img_pil.resize(new_size, Image.Resampling.LANCZOS)
    return img_pil


def _to_uint8(img_hwc_01):
    """Convert [0,1] HWC float array → uint8."""
    return (np.clip(img_hwc_01, 0, 1) * 255).astype(np.uint8)


def _ranked(scores, top=4):
    return "\n".join(f"  {k:12s} {v:6.1%}" for k, v in sorted(scores.items(), key=lambda x: -x[1])[:top])


# ── Single-image defense ──────────────────────────────────────────────────────
def defend_image(image_input):
    """
    Gradio callback for single-image tab.

    Returns: original_u8, defended_u8, metrics_text
    """
    try:
        sys = load_system()

        # Accept PIL or numpy
        if isinstance(image_input, Image.Image):
            image_input = _resize(image_input)
            img_np = np.array(image_input.convert("RGB")).astype(np.float32) / 255.0
        else:
            img_np = np.array(image_input).astype(np.float32) / 255.0

        # Ensure HWC
        if img_np.ndim == 3 and img_np.shape[0] == 3:
            img_np = img_np.transpose(1, 2, 0)

        if img_np.ndim != 3 or img_np.shape[2] != 3:
            return None, None, "❌ Invalid image — expected RGB."

        original_u8 = _to_uint8(img_np)

        # ── Run defense ──────────────────────────────────────────────────────
        result = sys.defend(img_np, image_format="hwc")

        # result["defended_image"] is already HWC [0,1]
        defended_u8 = _to_uint8(result["defended_image"])

        metrics_text = f"""Looks like: {result['label']} ({result['confidence']:.0%})

{_ranked(result['scores'])}

Cleaned with: {result['filter_selected']} (the cleanup that backs the winning class most)
Similarity to the input (SSIM): {result['metrics']['ssim']:.3f}, where 1 is identical"""

        return original_u8, defended_u8, metrics_text

    except Exception as e:
        import traceback
        return None, None, f"❌ Error: {e}\n\n{traceback.format_exc()}"

    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ── Batch defense ─────────────────────────────────────────────────────────────
def batch_defend_images_safe(file_list):
    """Wrapper with safe error handling for batch processing."""
    try:
        return _batch_defend_impl(file_list)
    except Exception as e:
        import traceback
        err_msg = f"Batch processing failed: {type(e).__name__}: {str(e)}\n\n{traceback.format_exc()}"
        print(err_msg)
        return [], f'{{"error": "{err_msg}"}}', None, f"❌ Batch processing crashed: {str(e)}"


def _batch_defend_impl(file_list):
    """
    Gradio callback for batch tab.

    Returns: gallery_images, results_json, zip_path, summary_text
    """
    if not file_list:
        return [], None, None, "❌ No files uploaded."

    # file_list may be None, empty, or list of file objects
    if isinstance(file_list, str):
        file_list = [file_list]
    elif file_list is None:
        return [], None, None, "❌ No files uploaded."
    
    file_list = [f for f in file_list if f is not None]  # Filter None values
    
    if not file_list:
        return [], None, None, "❌ No valid files uploaded."

    if len(file_list) > MAX_BATCH_IMAGES:
        return [], None, None, (
            f"❌ Maximum {MAX_BATCH_IMAGES} images per batch. Got {len(file_list)}."
        )

    sys     = load_system()
    results = []
    gallery = []

    for idx, file_obj in enumerate(file_list):
        try:
            # Handle both string paths and file-like objects from Gradio
            if isinstance(file_obj, str):
                file_path = file_obj
                filename = Path(file_path).name
            else:
                # Gradio returns file objects with .name attribute
                file_path = file_obj.name if hasattr(file_obj, 'name') else str(file_obj)
                filename = Path(file_path).name if hasattr(file_obj, 'orig_name') is False else file_obj.orig_name
            
            img_pil = Image.open(file_path).convert("RGB")
            img_pil = _resize(img_pil)
            img_np  = np.array(img_pil).astype(np.float32) / 255.0

            result = sys.defend(img_np, image_format="hwc")

            defended_u8   = _to_uint8(result["defended_image"])
            gallery_thumb = Image.fromarray(defended_u8).resize((128, 128), Image.Resampling.LANCZOS)
            gallery.append((np.array(gallery_thumb), f"[{idx+1}] {result['label']}"))

            results.append({
                "image_id":        idx,
                "filename":        filename,
                "label":           result["label"],
                "confidence":      result["confidence"],
                "filter_selected": result["filter_selected"],
                "ssim":            float(result["metrics"]["ssim"]),
            })

            del img_pil, img_np, result, defended_u8, gallery_thumb
            if (idx + 1) % 5 == 0:
                gc.collect()

        except Exception as e:
            import traceback
            err_msg = f"{type(e).__name__}: {str(e)}"
            print(f"[Batch {idx}] Error: {err_msg}\n{traceback.format_exc()}")
            results.append({
                "image_id": idx,
                "filename": filename if 'filename' in locals() else f"file_{idx}",
                "error":    err_msg,
            })

    # Summary
    ok    = [r for r in results if "error" not in r]
    fail  = [r for r in results if "error"     in r]
    summary = f"✅ Processed {len(ok)}/{len(results)} images successfully\n\n"

    if ok:
        counts = {}
        for r in ok:
            counts[r["label"]] = counts.get(r["label"], 0) + 1
        summary += "What they look like:\n"
        for fname, cnt in sorted(counts.items(), key=lambda x: -x[1]):
            summary += f"  • {fname:12s}: {cnt:3d} images\n"

    if fail:
        summary += f"\n⚠️  {len(fail)} image(s) failed processing."

    # JSON + ZIP
    results_json = json.dumps(results, indent=2)
    zip_path     = None
    try:
        # temp dir is served by Gradio; the user gets the file from the download button
        temp_dir = tempfile.gettempdir()
        zip_path = str(Path(temp_dir) / "batch_results.zip")

        buf = BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("results.json", results_json)
        buf.seek(0)
        zip_data = buf.getvalue()
        
        with open(zip_path, "wb") as f:
            f.write(zip_data)
            
        print(f"✓ Batch ZIP saved to temp: {zip_path}")
    except Exception as e:
        print(f"✗ ZIP creation failed: {e}")
        summary += f"\n⚠️  Failed to create ZIP: {e}"
        zip_path = None

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Ensure we're returning proper values even with errors
    # Gallery can be empty, JSON is always a string, zip_path should be string or None, summary is always a string
    return gallery, results_json, zip_path, summary


# ── Adversarial Defense Demo ──────────────────────────────────────────────────

# Cache CIFAR-10 test images on first load
_demo_images_cache = None

def _load_cifar10_test_images():
    """Load CIFAR-10 test images from project_data."""
    global _demo_images_cache
    if _demo_images_cache is not None:
        return _demo_images_cache
    
    try:
        if (PROJECT_DATA_DIR / "clean_tensors.npy").exists():
            test_tensors, test_labels = np.load(str(PROJECT_DATA_DIR / "clean_tensors.npy")), np.load(str(PROJECT_DATA_DIR / "clean_labels.npy"))
        else:
            from torchvision.datasets import CIFAR10
            d = CIFAR10(str(Path.home() / ".cache/blind-defense"), train=False, download=True)      # 170 MB, once
            test_tensors, test_labels = np.stack([normalize(im.astype(np.float32) / 255) for im in d.data[:20]]), d.targets[:20]
        CIFAR_CLASSES = CLASSES

        # Create index choices: "0: airplane", "1: bird", etc
        # Limit to first 20 for UI simplicity
        choices = []
        for idx in range(min(20, len(test_tensors))):
            label_idx = test_labels[idx]
            label_name = CIFAR_CLASSES[label_idx]
            choices.append((idx, f"{idx}: {label_name}"))
        
        _demo_images_cache = {
            "tensors": test_tensors,
            "labels": test_labels,
            "choices": choices,
            "class_names": CIFAR_CLASSES
        }
        return _demo_images_cache
    except Exception as e:
        print(f"⚠️ Could not load CIFAR-10 test images: {e}")
        return None


def get_demo_image(image_idx):
    """
    Get a CIFAR-10 test image by index.
    
    Returns: PIL Image or None
    """
    data = _load_cifar10_test_images()
    if data is None or image_idx >= len(data["tensors"]):
        return None
    
    # Denormalize CIFAR-10 tensor to [0,1] HWC
    tensor = data["tensors"][image_idx]  # CHW normalized
    img_chw = tensor * np.array([0.2023, 0.1994, 0.2010])[:, np.newaxis, np.newaxis] + \
              np.array([0.4914, 0.4822, 0.4465])[:, np.newaxis, np.newaxis]
    img_hwc = np.transpose(np.clip(img_chw, 0, 1), (1, 2, 0))
    
    # Convert to PIL
    img_u8 = (img_hwc * 255).astype(np.uint8)
    return Image.fromarray(img_u8)


def adversarial_defense_demo(attack_type="fgsm", test_image_idx=None):
    """
    Full adversarial defense workflow with CIFAR-10 test images.
    
    Args:
        attack_type: 'fgsm' or 'pgd'
        test_image_idx: Image index 0-19 from CIFAR-10 test set
    
    Returns: clean_u8, adv_u8, defended_u8, results_text
    """
    try:
        sys = load_system()
        
        model = sys.model

        # ──────────────────────────────────────────────────────────────────────
        # LOAD CIFAR-10 TEST IMAGE
        # ──────────────────────────────────────────────────────────────────────
        if test_image_idx is None:
            test_image_idx = 0
        
        test_idx = int(test_image_idx)
        data = _load_cifar10_test_images()
        if data is None or test_idx >= len(data["tensors"]):
            return None, None, None, "❌ Could not load CIFAR-10 test image."
        
        # Get tensor (CHW normalized) and denormalize
        tensor = data["tensors"][test_idx]  # CHW normalized
        img_chw = tensor * np.array([0.2023, 0.1994, 0.2010])[:, np.newaxis, np.newaxis] + \
                  np.array([0.4914, 0.4822, 0.4465])[:, np.newaxis, np.newaxis]
        img_np = np.transpose(np.clip(img_chw, 0, 1), (1, 2, 0))  # HWC [0,1]
        
        clean_u8 = _to_uint8(img_np)
        
        # ══════════════════════════════════════════════════════════════════════
        # 1. CLASSIFY CLEAN IMAGE
        # ══════════════════════════════════════════════════════════════════════
        clean_idx, clean_name, clean_conf, _ = classify_image(img_np, model, "cpu")
        
        # ══════════════════════════════════════════════════════════════════════
        # 2. GENERATE & CLASSIFY ADVERSARIAL IMAGE
        # ══════════════════════════════════════════════════════════════════════
        adv_img, delta = generate_attack(img_np, attack_type=attack_type, model=model, device="cpu")
        adv_u8 = _to_uint8(adv_img)
        
        adv_idx, adv_name, adv_conf, _ = classify_image(adv_img, model, "cpu")
        
        attack_success = (adv_idx != clean_idx)
        
        # ══════════════════════════════════════════════════════════════════════
        # 3. DEFEND & CLASSIFY DEFENDED IMAGE
        # ══════════════════════════════════════════════════════════════════════
        defense_result = sys.defend(adv_img, image_format="hwc")
        defended_img = defense_result["defended_image"]
        defended_u8 = _to_uint8(defended_img)
        
        def_name, def_conf = defense_result["label"], defense_result["confidence"]
        
        defense_success = (def_name == clean_name)
        
        # ══════════════════════════════════════════════════════════════════════
        # 4. BUILD RESULTS TEXT
        # ══════════════════════════════════════════════════════════════════════
        results_text = f"""1. Clean image:    {clean_name} ({clean_conf:.0%})
2. After {attack_type.upper()}:     {adv_name} ({adv_conf:.0%})   {'the classifier is fooled' if attack_success else 'the attack did nothing here'}
3. After defence:  {def_name} ({def_conf:.0%})   {'recovered' if defense_success else 'still wrong'}

The vote:
{_ranked(defense_result['scores'])}

Shown: the {defense_result['filter_selected']} cleanup. The attack type is never told to the defence."""

        return clean_u8, adv_u8, defended_u8, results_text
    
    except Exception as e:
        import traceback
        return None, None, None, f"❌ Error: {e}\n\n{traceback.format_exc()}"
    
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ── UI ────────────────────────────────────────────────────────────────────────
def create_interface():
    with gr.Blocks(title="Blind Spectral Defense", theme=gr.themes.Soft()) as demo:

        # ═══════════════════════════════════════════════════════════════════
        with gr.Tab("🔰 Single Image Defense"):
            gr.Markdown("""
            # Blind Spectral Defense
            Give it an image that may have been tampered with to fool a classifier. It cleans the image four mild ways, lets the classifier vote on
            the results, and shows the class that wins. It never needs to know which attack was used.

            The classifier knows the ten CIFAR-10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck.
            """)

            with gr.Row():
                with gr.Column(scale=1):
                    image_input     = gr.Image(label="Upload Image", type="pil",
                                               sources=["upload", "clipboard"])
                    defend_btn = gr.Button("🔰 Defend Image", variant="primary", size="lg")

            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 📷 Original")
                    image_original = gr.Image(label="Input", type="numpy", interactive=False)
                with gr.Column(scale=1):
                    gr.Markdown("### 🛡️ Defended")
                    image_output   = gr.Image(label="Output", type="numpy", interactive=False)

            gr.Markdown("### 📊 Analysis")
            metrics_output = gr.Textbox(label="Metrics & Filter Selection",
                                        lines=14, max_lines=20)

            defend_btn.click(
                fn=defend_image,
                inputs=[image_input],
                outputs=[image_original, image_output, metrics_output],
            )

        # ═══════════════════════════════════════════════════════════════════
        with gr.Tab("🎯 Adversarial Defense Demo"):
            gr.Markdown("""
            # Attack it, then defend it
            Pick a CIFAR-10 test image and an attack. You'll see what the classifier says before the attack, after it, and after the defence.
            """)

            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### Select CIFAR-10 Test Image")
                    test_image_idx = gr.Dropdown(
                        choices=list(range(20)),
                        value=5,
                        label="Image Index (0-19)",
                        info="Pick ONE image to demonstrate attack → defense"
                    )
                
                with gr.Column(scale=1):
                    demo_attack_type = gr.Radio(
                        choices=["fgsm", "pgd"],
                        value="fgsm",
                        label="Attack Type",
                        info="FGSM=fast ε=0.1, PGD=stronger ε=0.1"
                    )
                    demo_btn = gr.Button("⚔️ Run Attack → Defense", variant="primary", size="lg")
            
            demo_image_input = None  # Not used when using slider

            with gr.Row():
                with gr.Column(scale=1, min_width=300):
                    gr.Markdown("### 1️⃣ Clean Image")
                    demo_image_clean = gr.Image(label="Input", type="numpy", interactive=False)
                    
                with gr.Column(scale=1, min_width=300):
                    gr.Markdown("### 2️⃣ After Attack")
                    demo_image_adv = gr.Image(label="Adversarial", type="numpy", interactive=False)
                    
                with gr.Column(scale=1, min_width=300):
                    gr.Markdown("### 3️⃣ After Defense")
                    demo_image_def = gr.Image(label="Defended", type="numpy", interactive=False)

            gr.Markdown("### 📊 Detailed Results")
            demo_results = gr.Textbox(label="Classification & Filter Analysis",
                                      lines=20, max_lines=30)

            demo_btn.click(
                fn=adversarial_defense_demo,
                inputs=[demo_attack_type, test_image_idx],
                outputs=[demo_image_clean, demo_image_adv, demo_image_def, demo_results],
            )

        # ═══════════════════════════════════════════════════════════════════
        with gr.Tab("📦 Batch Processing"):
            gr.Markdown("""
            # 📦 Batch Processing
            Upload multiple images (max {MAX_BATCH_IMAGES}) for automated defense.
            Results exported as JSON.
            """.replace("{MAX_BATCH_IMAGES}", str(MAX_BATCH_IMAGES)))

            file_upload = gr.File(label="Upload Images", file_count="multiple",
                                  file_types=["image"])
            batch_btn   = gr.Button("⚙️ Process Batch", variant="primary", size="lg")

            summary_output = gr.Textbox(label="Processing Summary", lines=10, max_lines=15)

            gr.Markdown("### 🖼️ Gallery")
            gallery_output = gr.Gallery(label="Defended Images", columns=4, rows=2,
                                        object_fit="scale-down", height="auto")

            gr.Markdown("### 📥 Export")
            with gr.Row():
                results_json_output = gr.Textbox(label="Results JSON", lines=10, max_lines=20)
                download_btn        = gr.File(label="Download Results ZIP")

            batch_btn.click(
                fn=batch_defend_images_safe,
                inputs=[file_upload],
                outputs=[gallery_output, results_json_output, download_btn, summary_output],
            )

    return demo


def main():
    # localhost only and no public share link by default
    create_interface().launch(server_name=os.environ.get("BLIND_DEFENSE_HOST", "127.0.0.1"), server_port=7860)


if __name__ == "__main__":
    main()