# Bulk Architectural Image Classification System

**Upload 100+ images → AI classifies → Auto-saves to organized folders**

---

## 🎯 What This Does

This system automatically:
1. Analyzes each uploaded image
2. Classifies as **floorplan**, **masterplan**, or **gallery**
3. Saves to the correct output folder
4. Shows progress and results in real-time

---

## 📊 Example Result

**Upload 90 mixed images:**

```
output/
├── floorplan/     → 30 images ✅
├── masterplan/    → 30 images ✅
├── gallery/       → 28 images ✅
└── rejected/      → 2 images ⚠️
```

**All done automatically!**

---

## 🚀 Complete Setup Guide

### Prerequisites

- Windows 10/11
- Python 3.8 or higher
- 4GB RAM minimum

### Step 1: Install Dependencies

Open Command Prompt and run:

```bash
cd C:\Users\user\Desktop\Bulk_image_classification
pip install -r requirements.txt
```

### Step 2: Organize Your Training Data

**Option A: Use Existing Dataset**

If you already have a `dataset` folder with this structure:

```
C:\Users\user\Desktop\Bulk_image_classification\
└── dataset/
    ├── train/
    │   ├── floorplan/    (your training images)
    │   ├── masterplan/   (your training images)
    │   └── gallery/      (your training images)
    └── val/
        ├── floorplan/    (your validation images)
        ├── masterplan/   (your validation images)
        └── gallery/      (your validation images)
```

**Skip to Step 3** ✅

---

**Option B: Prepare Raw Images**

If you have raw, unsorted images:

1. Create this structure:

```
C:\Users\user\Desktop\Bulk_image_classification\
└── raw_images/
    ├── floorplan/     ← Put your floorplan images here
    ├── masterplan/    ← Put your masterplan images here
    └── gallery/       ← Put your gallery images here
```

2. Run preprocessing:

```bash
python preprocess.py
```

This will:
- Validate all images
- Split into train (85%) and validation (15%)
- Create the `dataset/` folder structure automatically

**Requirements:**
- Minimum: 15 images per category
- Recommended: 50-100 images per category

### Step 3: Train the Model

```bash
python train.py
```

**What happens:**
- Loads images from `dataset/train/` and `dataset/val/`
- Trains for 10 epochs (~10-20 minutes on CPU)
- Saves model as `arch_classifier.h5`

**Expected output:**
```
Training Accuracy: 95.00%
Validation Accuracy: 87.50%
Model saved: arch_classifier.h5
```

### Step 4: Run the Web App

```bash
python app.py
```

**Browser opens automatically at:** http://127.0.0.1:7860

---

## 🌐 Using the Web Interface

### Upload and Classify

1. **Click "Select Multiple Images"**
   - Choose 10, 100, or 1000+ images
   - Hold Ctrl to select multiple files

2. **Click "Classify & Save"**
   - Watch the progress bar
   - See real-time updates in console

3. **View Results**
   - Summary table shows classification for each image
   - Images automatically saved to output folders

### Check Output Folders

Navigate to:
```
C:\Users\user\Desktop\Bulk_image_classification\output\
```

You'll find:
- `floorplan/` - Floor plan images
- `masterplan/` - Master plan images
- `gallery/` - Gallery images
- `rejected/` - Low confidence images (review manually)

---

## 📁 Complete File Structure

```
C:\Users\user\Desktop\Bulk_image_classification\
│
├── raw_images/              # (Optional) Put raw images here
│   ├── floorplan/
│   ├── masterplan/
│   └── gallery/
│
├── dataset/                 # Training data
│   ├── train/
│   │   ├── floorplan/
│   │   ├── masterplan/
│   │   └── gallery/
│   └── val/
│       ├── floorplan/
│       ├── masterplan/
│       └── gallery/
│
├── output/                  # Classification results
│   ├── floorplan/
│   ├── masterplan/
│   ├── gallery/
│   └── rejected/
│
├── arch_classifier.h5       # Trained model
│
├── preprocess.py            # Data preparation
├── train.py                 # Model training
├── predict.py               # Prediction logic
├── app.py                   # Web interface
│
├── requirements.txt
└── README.md
```

---

## 🔧 How It Works

### Classification Process

For each uploaded image:

```
1. Load Image
   ↓
2. Preprocess
   - Resize to 224×224
   - Convert to RGB
   - Normalize (0-1)
   ↓
3. AI Prediction
   - Run through MobileNetV2 model
   - Get probabilities:
     [floorplan: 85%, gallery: 10%, masterplan: 5%]
   ↓
4. Confidence Check
   - Max probability: 85%
   - Threshold: 60%
   - 85% ≥ 60% → Category: "floorplan" ✅
   - If < 60% → Category: "rejected" ⚠️
   ↓
5. Save to Folder
   - Save to output/floorplan/image.jpg
   - Handle duplicate names automatically
   ↓
6. Update Results Table
```

---

## 📊 Configuration

### Confidence Threshold

In `app.py`:
```python
THRESHOLD = 0.6  # 60% default

# Higher (0.75): Stricter - more rejected images
# Lower (0.50): Lenient - fewer rejected images
```

### Training Parameters

In `train.py`:
```python
IMG_SIZE = 224    # Image size
BATCH = 16        # Batch size
EPOCHS = 10       # Training epochs

# More epochs = potentially better accuracy
# Larger batch = faster but needs more RAM
```

---

## 📈 Performance

### Processing Speed (CPU)

| Images | Time | Speed |
|--------|------|-------|
| 10 | ~3 sec | 3.3 img/s |
| 100 | ~30 sec | 3.3 img/s |
| 1000 | ~5 min | 3.3 img/s |

### Expected Accuracy

| Training Images per Class | Accuracy |
|---------------------------|----------|
| 15 (minimum) | 70-80% |
| 50 | 80-85% |
| 100+ | 85-92% |

---

## 🐛 Troubleshooting

### Problem: "Model not found"

```bash
# Train the model first
python train.py
```

### Problem: "Dataset not found"

**If you have raw images:**
```bash
python preprocess.py
```

**If you have dataset folder:**
- Verify structure matches Step 2
- Ensure images are in correct folders

### Problem: Low accuracy

**Solutions:**
1. Add more diverse training images
2. Ensure images are correctly labeled
3. Train for more epochs (change EPOCHS in train.py)
4. Use higher quality images

### Problem: "Out of memory"

In `train.py`, reduce batch size:
```python
BATCH = 8  # Instead of 16
```

### Problem: Slow processing

**Normal speeds:**
- Training: ~1-2 min/epoch
- Classification: ~3 images/second on CPU

**To speed up:**
- Use GPU (requires tensorflow-gpu)
- Reduce image size (change IMG_SIZE)

---

## 💡 Tips for Best Results

### ✅ Do

- Use clear, high-quality images
- Ensure good lighting and focus
- Label training data correctly
- Use diverse examples (different styles, angles)
- Review rejected images manually
- Keep original images backed up

### ❌ Avoid

- Blurry or pixelated images
- Heavily watermarked images
- Mislabeled training data
- Too few training samples
- Corrupted image files

---

## 🎓 Real-World Example

### Architecture Firm Workflow

**One-Time Setup (30 minutes):**
```
1. Collect 150 training images (50 per category)
2. Organize into raw_images/ folders
3. Run: python preprocess.py
4. Run: python train.py
5. Model ready!
```

**Daily Use (2 minutes for 100 images):**
```
1. Receive 500 project images via email
2. Run: python app.py
3. Upload all 500 images in web interface
4. Click "Classify & Save"
5. Wait ~3 minutes
6. Check output folders
7. Images automatically sorted!
```

**Time Saved:** 2-3 hours of manual sorting per batch

---

## 🔄 Workflow Summary

```
┌──────────────────────────────────┐
│ Do you have dataset/ folder      │
│ with train/ and val/?            │
└────────┬─────────────────────────┘
         │
    ┌────┴────┐
   YES        NO
    │          │
    │    ┌─────────────────────────┐
    │    │ Create raw_images/      │
    │    │ with your images        │
    │    └──────┬──────────────────┘
    │           │
    │    ┌──────┴──────────────────┐
    │    │ python preprocess.py    │
    │    └──────┬──────────────────┘
    │           │
    └───────┬───┘
            │
    ┌───────┴──────────────────────┐
    │ python train.py              │
    │ (15-20 minutes)              │
    └───────┬──────────────────────┘
            │
    ┌───────┴──────────────────────┐
    │ python app.py                │
    │ (Opens browser)              │
    └───────┬──────────────────────┘
            │
    ┌───────┴──────────────────────┐
    │ Upload images in web UI      │
    │ Click "Classify & Save"      │
    └───────┬──────────────────────┘
            │
    ┌───────┴──────────────────────┐
    │ Images saved to:             │
    │ output/floorplan/            │
    │ output/masterplan/           │
    │ output/gallery/              │
    │ output/rejected/             │
    └──────────────────────────────┘
```

---

## 🔒 Privacy & Security

- ✅ All processing is **100% local**
- ✅ No cloud/internet required (after initial setup)
- ✅ Your images **never leave** your computer
- ✅ No data collection
- ✅ No external API calls

---

## 📦 What's Included

1. **Data Preprocessor** (`preprocess.py`)
   - Image validation
   - Automatic train/val split
   - Statistics generation

2. **Training Script** (`train.py`)
   - MobileNetV2 transfer learning
   - Automatic model saving
   - Progress tracking

3. **Prediction Module** (`predict.py`)
   - Image preprocessing
   - Batch prediction support
   - Confidence scoring

4. **Web Application** (`app.py`)
   - Gradio interface
   - Bulk upload
   - Real-time progress
   - Results table
   - Auto-folder creation

5. **Complete Documentation**
   - Setup guide
   - Usage instructions
   - Troubleshooting
   - Configuration tips

---

## 🎯 Quick Start Commands

```bash
# Navigate to project
cd C:\Users\user\Desktop\Bulk_image_classification

# Install
pip install -r requirements.txt

# Prepare data (if needed)
python preprocess.py

# Train model
python train.py

# Run web app
python app.py
```

**That's it!** Open http://127.0.0.1:7860 and start classifying!

---

## 📞 Support

**Common Issues:**

| Problem | Solution |
|---------|----------|
| Model not found | Run `python train.py` |
| Dataset not found | Run `python preprocess.py` or check folder structure |
| Low accuracy | Add more training images |
| Slow processing | Normal on CPU (~3 img/sec) |
| Out of memory | Reduce BATCH size in train.py |

---

## 🏆 Features

✅ Bulk upload (unlimited images)  
✅ Real-time progress tracking  
✅ Automatic folder creation  
✅ Duplicate filename handling  
✅ Confidence-based filtering  
✅ Detailed results table  
✅ Statistics summary  
✅ Error handling  
✅ Console logging  
✅ CPU optimized  
✅ Fully local processing  

---
** 🚀 ✅  DEVELOPED BY MIDDI YOGANANDA REDDY 

**Built with TensorFlow, Keras & Gradio**

**Production Ready • Easy to Use • Privacy First** 🚀