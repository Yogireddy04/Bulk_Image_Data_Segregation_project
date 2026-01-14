"""
Gradio Web Application for Bulk Image Classification
"""

import gradio as gr
import os
import shutil
from predict import predict_image
import pandas as pd
from datetime import datetime
import time

# Configuration
BASE_DIR = r'C:\Users\user\Desktop\Bulk_image_classification'
OUTPUT = os.path.join(BASE_DIR, 'output')
FOLDERS = ['floorplan', 'masterplan', 'gallery', 'rejected']
THRESHOLD = 0.8

# Create output folders
for f in FOLDERS:
    os.makedirs(os.path.join(OUTPUT, f), exist_ok=True)

class BulkClassifier:
    def __init__(self):
        self.results = []
        self.session_id = None
    
    def process(self, files, progress=gr.Progress()):
        """Process uploaded images"""
        if not files:
            return "❌ No files uploaded", pd.DataFrame(), ""
        
        # Reset
        self.results = []
        self.session_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        total = len(files)
        
        print("\n" + "="*80)
        print(f"🔄 Processing {total} images")
        print("="*80)
        
        start_time = time.time()
        
        # Process each file
        for idx, f in enumerate(files):
            try:
                # Update progress
                progress((idx+1)/total, desc=f"Processing {idx+1}/{total}")
                
                # Predict
                label, conf = predict_image(f.name)
                
                # Determine save folder
                if conf < THRESHOLD:
                    save_dir = 'rejected'
                    status = f"⚠️  Low confidence ({conf:.2f})"
                else:
                    save_dir = label
                    status = f"✅ {label.upper()} ({conf:.2f})"
                
                # Save image
                filename = os.path.basename(f.name)
                dst = os.path.join(OUTPUT, save_dir, filename)
                
                # Handle duplicates
                base_name = os.path.splitext(filename)[0]
                ext = os.path.splitext(filename)[1]
                counter = 1
                
                while os.path.exists(dst):
                    dst = os.path.join(OUTPUT, save_dir, f"{base_name}_{counter}{ext}")
                    counter += 1
                
                shutil.copy(f.name, dst)
                
                # Store result
                self.results.append({
                    'Filename': filename,
                    'Category': save_dir,
                    'Confidence': f"{conf*100:.2f}%",
                    'Floorplan': f"{predict_image(f.name)[1]*100:.1f}%" if label == 'floorplan' else '-',
                    'Gallery': f"{predict_image(f.name)[1]*100:.1f}%" if label == 'gallery' else '-',
                    'Masterplan': f"{predict_image(f.name)[1]*100:.1f}%" if label == 'masterplan' else '-',
                    'Saved To': dst
                })
                
                # Log progress
                if (idx+1) % 10 == 0 or (idx+1) == total:
                    print(f"   ✅ {idx+1}/{total} - {filename} → {save_dir}")
                
            except Exception as e:
                print(f"   ❌ Error: {f.name} - {e}")
                self.results.append({
                    'Filename': os.path.basename(f.name),
                    'Category': 'error',
                    'Confidence': '0%',
                    'Error': str(e)
                })
        
        elapsed = time.time() - start_time
        
        print(f"\n✅ Completed in {elapsed:.1f}s")
        print("="*80 + "\n")
        
        # Generate outputs
        summary = self.generate_summary(total, elapsed)
        df = pd.DataFrame(self.results)
        stats = self.generate_stats()
        
        return summary, df, stats
    
    def generate_summary(self, total, elapsed):
        """Generate summary text"""
        # Count categories
        counts = {
            'floorplan': 0,
            'masterplan': 0,
            'gallery': 0,
            'rejected': 0,
            'error': 0
        }
        
        for r in self.results:
            cat = r['Category']
            counts[cat] = counts.get(cat, 0) + 1
        
        summary = f"""
# ✅ Classification Complete!

## Session: `{self.session_id}`
## Time: **{elapsed:.1f} seconds** ({total/elapsed:.1f} images/sec)

---

## 📊 Results:

| Category | Count | Percentage |
|----------|-------|------------|
| 🏗️ **Floorplan** | {counts['floorplan']} | {counts['floorplan']/total*100:.1f}% |
| 🗺️ **Masterplan** | {counts['masterplan']} | {counts['masterplan']/total*100:.1f}% |
| 🖼️ **Gallery** | {counts['gallery']} | {counts['gallery']/total*100:.1f}% |
| ⚠️ **Rejected** | {counts['rejected']} | {counts['rejected']/total*100:.1f}% |
| ❌ **Errors** | {counts['error']} | {counts['error']/total*100:.1f}% |

**Total:** {total} images

---

## 📁 Saved To:

```
{OUTPUT}\\
├── floorplan\\    ({counts['floorplan']} images)
├── masterplan\\   ({counts['masterplan']} images)
├── gallery\\      ({counts['gallery']} images)
└── rejected\\     ({counts['rejected']} images)
```

---

*Confidence threshold: {THRESHOLD*100}%*
"""
        return summary
    
    def generate_stats(self):
        """Quick stats text"""
        counts = {}
        for r in self.results:
            cat = r['Category']
            counts[cat] = counts.get(cat, 0) + 1
        
        stats = "📊 Summary:\n\n"
        for cat in ['floorplan', 'masterplan', 'gallery', 'rejected']:
            count = counts.get(cat, 0)
            stats += f"• {cat.title()}: {count}\n"
        
        return stats

# Initialize classifier
classifier = BulkClassifier()

# Build Gradio UI
with gr.Blocks(
    title="Bulk Architectural Image Classifier",
    theme=gr.themes.Soft()
) as app:
    
    gr.Markdown("""
    # 🏗️ Bulk Architectural Image Classifier
    
    **Upload many images → AI classifies → Auto-saves to folders**
    
    Categories: **Floorplan** | **Masterplan** | **Gallery**
    """)
    
    with gr.Row():
        gr.Markdown(f"""
        ### ⚙️ Settings:
        - **Confidence Threshold:** {THRESHOLD*100}%
        - **Output Folder:** `{OUTPUT}`
        """)
    
    gr.Markdown("---")
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📤 Upload Images")
            
            file_input = gr.File(
                file_count="multiple",
                file_types=["image"],
                label="Select Multiple Images"
            )
            
            classify_btn = gr.Button(
                "🚀 Classify & Save",
                variant="primary",
                size="lg"
            )
            
            gr.Markdown("""
            ### 📝 How to Use:
            
            1. Click "Select Multiple Images"
            2. Choose 10, 100, or 1000+ images
            3. Click "Classify & Save"
            4. Wait for processing
            5. Check output folder!
            
            ---
            
            **Formats:** JPG, PNG, BMP, TIFF  
            **Speed:** ~3-5 images/second
            """)
            
            stats_box = gr.Textbox(
                label="Quick Stats",
                lines=6,
                interactive=False
            )
        
        with gr.Column(scale=2):
            gr.Markdown("### 📊 Results")
            summary_output = gr.Markdown("Upload images to begin...")
    
    gr.Markdown("---")
    gr.Markdown("### 📋 Detailed Results")
    
    results_table = gr.Dataframe(
        label="Classification Results",
        interactive=False,
        wrap=True
    )
    
    # Connect button
    classify_btn.click(
        fn=classifier.process,
        inputs=[file_input],
        outputs=[summary_output, results_table, stats_box]
    )
    
    gr.Markdown("---")
    
    with gr.Accordion("ℹ️ Information", open=False):
        gr.Markdown(f"""
        ## How It Works
        
        **For each uploaded image:**
        
        1. ✅ AI analyzes the image
        2. 🎯 Predicts category with confidence score
        3. ✓ Checks if confidence ≥ {THRESHOLD*100}%
        4. 💾 Saves to appropriate folder:
           - If confidence ≥ {THRESHOLD*100}% → Save to predicted category
           - If confidence < {THRESHOLD*100}% → Save to "rejected" folder
        5. 📊 Updates results table
        
        ---
        
        ## Output Folder Structure
        
        ```
        {OUTPUT}\\
        ├── floorplan\\      # Floor plan images
        ├── masterplan\\     # Master plan images
        ├── gallery\\        # Gallery images
        └── rejected\\       # Low confidence images
        ```
        
        ---
        
        ## Example
        
        **Upload 90 images:**
        
        Result:
        - ✅ 30 → floorplan/
        - ✅ 30 → masterplan/
        - ✅ 28 → gallery/
        - ⚠️ 2 → rejected/
        
        All saved automatically!
        
        ---
        
        ## Performance
        
        - **CPU Mode:** ~3-5 images/second
        - **100 images:** ~30 seconds
        - **1000 images:** ~5 minutes
        
        ---
        
        ## Tips
        
        ✅ Use clear, high-quality images  
        ✅ Ensure good lighting  
        ✅ Avoid heavily watermarked images  
        ✅ Developed by YOGIREDDY
        
        ⚠️ Rejected images need manual review  
        ⚠️ Check console for detailed progress
        """)
    
    gr.Markdown("""
    ---
    
    **Built with TensorFlow & Gradio** | **Works on CPU** | **Fully Local** | **Developed by MIDDI YOGANANDA REDDY**
    """)

if __name__ == "__main__":
    print("\n" + "="*80)
    print("🌐 LAUNCHING GRADIO APP")
    print("="*80)
    print(f"\n📂 Output folder: {OUTPUT}")
    print(f"📍 Opening: http://127.0.0.1:7860\n")
    
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        inbrowser=True
    )