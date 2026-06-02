"""
Gradio Web Interface for Blind Defense System

Run: python -m blind_defense.app
"""

import gc
import json
import zipfile
import tempfile
from io import BytesIO
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image

from .pipeline import BlindDefenseSystem, ResNet18_CIFAR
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
        system = BlindDefenseSystem(str(PROJECT_DATA_DIR), device="cpu")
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


# ── Single-image defense ──────────────────────────────────────────────────────
def defend_image(image_input, attack_type_dropdown=None):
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

        filter_name = result["filter_selected"]
        S_scores    = result["S_scores"]
        ssim_score  = result["metrics"]["ssim"]

        # Ranked scores with dynamic highlight
        ranked = sorted(S_scores.items(), key=lambda x: x[1], reverse=True)
        scores_lines = "\n      ".join(
            f"• {name:12s}: {score:.4f}" + (" ← Selected" if name == filter_name else "")
            for name, score in ranked
        )

        metrics_text = f"""
╔════════════════════════════════════════╗
║   BLIND DEFENSE RESULT                 ║
╚════════════════════════════════════════╝

✓ FILTER SELECTED:  {filter_name.upper()}

Selectivity Scores (S_sel) — ranked:
      {scores_lines}

Image Quality:
  • SSIM:  {ssim_score:.4f}  (structural similarity, 1.0 = identical)

Note: Higher S_sel = filter selectively suppresses attack
      while preserving image content.
"""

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
            gallery.append((np.array(gallery_thumb), f"[{idx+1}] {result['filter_selected'].upper()}"))

            results.append({
                "image_id":        idx,
                "filename":        filename,
                "filter_selected": result["filter_selected"],
                "S_scores":        {k: float(v) for k, v in result["S_scores"].items()},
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
            counts[r["filter_selected"]] = counts.get(r["filter_selected"], 0) + 1
        summary += "Filter Selection Distribution:\n"
        for fname, cnt in sorted(counts.items(), key=lambda x: -x[1]):
            summary += f"  • {fname:12s}: {cnt:3d} images\n"

    if fail:
        summary += f"\n⚠️  {len(fail)} image(s) failed processing."

    # JSON + ZIP
    results_json = json.dumps(results, indent=2)
    zip_path     = None
    try:
        # Save to temp directory (Gradio allows this) + also save to Downloads
        temp_dir = tempfile.gettempdir()
        zip_path = str(Path(temp_dir) / "batch_results.zip")
        
        # Also save to Downloads for user convenience
        downloads_dir = Path.home() / "Downloads"
        downloads_dir.mkdir(exist_ok=True, parents=True)
        downloads_zip = str(downloads_dir / "batch_results.zip")
        
        buf = BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("results.json", results_json)
        buf.seek(0)
        zip_data = buf.getvalue()
        
        # Save to both temp (for Gradio) and Downloads (for user)
        with open(zip_path, "wb") as f:
            f.write(zip_data)
        with open(downloads_zip, "wb") as f:
            f.write(zip_data)
            
        print(f"✓ Batch ZIP saved to temp: {zip_path}")
        print(f"✓ Batch ZIP also saved to: {downloads_zip}")
        summary += f"\n✓ ZIP also saved to: {downloads_zip}"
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
        test_tensors = np.load(str(PROJECT_DATA_DIR / "clean_tensors.npy"))
        test_labels = np.load(str(PROJECT_DATA_DIR / "clean_labels.npy"))
        
        CIFAR_CLASSES = [
            "airplane", "automobile", "bird", "cat", "deer",
            "dog", "frog", "horse", "ship", "truck"
        ]
        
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
        
        # Load model for classification
        model = ResNet18_CIFAR()
        checkpoint_path = PROJECT_DATA_DIR / "resnet18_cifar10.pth"
        if checkpoint_path.exists():
            ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
            model.model.load_state_dict(ckpt)
        model = model.to("cpu")
        model.eval()
        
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
        
        def_idx, def_name, def_conf, _ = classify_image(defended_img, model, "cpu")
        
        defense_success = (def_idx == clean_idx)
        
        # ══════════════════════════════════════════════════════════════════════
        # 4. BUILD RESULTS TEXT
        # ══════════════════════════════════════════════════════════════════════
        filter_name = defense_result["filter_selected"]
        S_scores = defense_result["S_scores"]
        
        # Ranked filter scores
        ranked = sorted(S_scores.items(), key=lambda x: x[1], reverse=True)
        scores_lines = "\n      ".join(
            f"• {name:12s}: {score:.4f}" + (" ← Selected" if name == filter_name else "")
            for name, score in ranked
        )
        
        results_text = f"""
╔═══════════════════════════════════════════════════════════════╗
║   ADVERSARIAL DEFENSE DEMONSTRATION                          ║
╚═══════════════════════════════════════════════════════════════╝

┌─ STEP 1: CLEAN IMAGE (Ground Truth) ────────────────────────┐
  Classification: {clean_name.upper():20s}  Confidence: {clean_conf:.1%}
└─────────────────────────────────────────────────────────────┘

┌─ STEP 2: ADVERSARIAL ATTACK ({attack_type.upper()}) ──────────────────────────────┐
  Attack Generated:     {'✓ YES' if attack_success else '✗ NO'}
  Predicted Class:      {adv_name.upper():20s}  Confidence: {adv_conf:.1%}
  Attack Success:       {'✅ ATTACK FOOLED CLASSIFIER' if attack_success else '❌ Attack ineffective'}
└─────────────────────────────────────────────────────────────┘

┌─ STEP 3: BLIND DEFENSE (Adaptive Filter Selection) ──────────┐
  Filter Selected:      {filter_name.upper()}

  Selectivity Scores (S_sel) — ranked:
      {scores_lines}
  
  Predicted Class:      {def_name.upper():20s}  Confidence: {def_conf:.1%}
  Defense Success:      {'✅ DEFENSE RECOVERED ACCURACY' if defense_success else '⚠️  Defense incomplete'}
└─────────────────────────────────────────────────────────────┘

╔═══════════════════════════════════════════════════════════════╗
║   KEY INSIGHT                                                 ║
╚═══════════════════════════════════════════════════════════════╝

This demo shows the core innovation:
  1. System BLINDLY estimates the attack structure from image gradients
  2. NO attack type classifier or clean image reference needed
  3. S_sel metric intelligently picks the BEST FILTER for that specific attack
  4. Result: Adaptive defense that recovers classifier accuracy

Compare to static defenses (always apply median) — this adapts per image/attack.
"""
        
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
            # 🛡️ Blind Spectral Defense System
            **Adaptive adversarial defense — no attack knowledge required.**

            Upload any image. The system will:
            1. Estimate the adversarial perturbation (blindly, without a clean reference)
            2. Score 4 defense filters using the Selectivity Ratio S_sel
            3. Apply the best filter automatically
            4. Return the defended image + analysis
            """)

            with gr.Row():
                with gr.Column(scale=1):
                    image_input     = gr.Image(label="Upload Image", type="pil",
                                               sources=["upload", "clipboard"])
                    attack_dropdown = gr.Dropdown(
                        choices=["Auto-detect", "FGSM", "PGD", "DeepFool", "CW"],
                        value="Auto-detect",
                        label="Attack Type (optional)",
                        info="Leave on Auto-detect unless you know the attack",
                    )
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

            gr.Markdown("""
            ---
            ### How it works
            **S_sel = Overlap / Destruction**
            - **Overlap** — fraction of attack energy the filter suppresses
            - **Destruction** — fraction of image energy the filter destroys
            - High S_sel 🟢 → selective (good)   |   Low S_sel 🔴 → blunt (bad)
            """)

            defend_btn.click(
                fn=defend_image,
                inputs=[image_input, attack_dropdown],
                outputs=[image_original, image_output, metrics_output],
            )

        # ═══════════════════════════════════════════════════════════════════
        with gr.Tab("🎯 Adversarial Defense Demo"):
            gr.Markdown("""
            # ⚔️ Adversarial Defense in Action
            
            See how the system defeats adversarial attacks:
            1. **Clean Image** → Classifier predicts correctly
            2. **Attack Applied** → Classifier gets fooled ❌
            3. **Blind Defense** → Classifier recovers ✅
            
            The system estimates the attack's frequency signature blindly (no clean ref, no attack knowledge) 
            and selects the optimal filter automatically.
            
            ### 📝 Model Information
            - **Model**: ResNet18_CIFAR (trained on CIFAR-10 32×32 images)
            - **10 Classes**: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
            - **Confidence**: Softmax probability (0-100%)
            - **Best Results**: Use CIFAR-10 test images (below) for reliable attack demonstration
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


if __name__ == "__main__":
    interface = create_interface()
    downloads_dir = str(Path.home() / "Downloads")
    interface.launch(share=True, server_name="0.0.0.0", server_port=7860, 
                     allowed_paths=[downloads_dir])