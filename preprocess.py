"""
Data Preprocessing Script
Validates and organizes images into train/val splits
"""

import os
import shutil
from pathlib import Path
from PIL import Image
import random

# Your dataset path
BASE_DIR = r'C:\Users\user\Desktop\Bulk_image_classification'
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
RAW_DIR = os.path.join(BASE_DIR, 'raw_images')  # Put your raw images here first

TRAIN_DIR = os.path.join(DATASET_DIR, 'train')
VAL_DIR = os.path.join(DATASET_DIR, 'val')

CATEGORIES = ['floorplan', 'masterplan', 'gallery']
TRAIN_SPLIT = 0.85  # 85% train, 15% validation

class DatasetPreprocessor:
    def __init__(self):
        self.stats = {
            'total': 0,
            'valid': 0,
            'invalid': 0,
            'categories': {}
        }
    
    def validate_image(self, img_path):
        """Check if image is valid"""
        try:
            with Image.open(img_path) as img:
                img.verify()
            
            # Re-open for size check
            with Image.open(img_path) as img:
                w, h = img.size
                if w < 32 or h < 32:
                    return False
                # Convert to RGB if needed
                if img.mode not in ['RGB', 'RGBA', 'L']:
                    return False
            return True
        except:
            return False
    
    def process_category(self, category):
        """Process images for one category"""
        raw_cat_dir = os.path.join(RAW_DIR, category)
        
        if not os.path.exists(raw_cat_dir):
            print(f"⚠️  Skipping {category} - folder not found")
            return
        
        print(f"\n📂 Processing {category}...")
        
        # Get all image files
        valid_ext = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        all_files = [f for f in os.listdir(raw_cat_dir) 
                    if Path(f).suffix.lower() in valid_ext]
        
        print(f"   Found {len(all_files)} files")
        
        # Validate images
        valid_images = []
        for fname in all_files:
            fpath = os.path.join(raw_cat_dir, fname)
            self.stats['total'] += 1
            
            if self.validate_image(fpath):
                valid_images.append(fpath)
                self.stats['valid'] += 1
            else:
                self.stats['invalid'] += 1
                print(f"   ⚠️  Invalid: {fname}")
        
        if not valid_images:
            print(f"   ❌ No valid images found")
            return
        
        print(f"   ✅ Valid images: {len(valid_images)}")
        
        # Shuffle and split
        random.shuffle(valid_images)
        split_idx = int(len(valid_images) * TRAIN_SPLIT)
        
        train_imgs = valid_images[:split_idx]
        val_imgs = valid_images[split_idx:]
        
        # Create directories
        train_cat = os.path.join(TRAIN_DIR, category)
        val_cat = os.path.join(VAL_DIR, category)
        os.makedirs(train_cat, exist_ok=True)
        os.makedirs(val_cat, exist_ok=True)
        
        # Copy training images
        for idx, img_path in enumerate(train_imgs):
            ext = Path(img_path).suffix
            dst = os.path.join(train_cat, f"{category}_{idx:04d}{ext}")
            shutil.copy2(img_path, dst)
        
        # Copy validation images
        for idx, img_path in enumerate(val_imgs):
            ext = Path(img_path).suffix
            dst = os.path.join(val_cat, f"{category}_val_{idx:04d}{ext}")
            shutil.copy2(img_path, dst)
        
        # Update stats
        self.stats['categories'][category] = {
            'total': len(valid_images),
            'train': len(train_imgs),
            'val': len(val_imgs)
        }
        
        print(f"   📊 Train: {len(train_imgs)}, Val: {len(val_imgs)}")
    
    def run(self):
        """Execute preprocessing"""
        print("="*60)
        print("🚀 DATA PREPROCESSING")
        print("="*60)
        
        # Check if raw_images exists
        if not os.path.exists(RAW_DIR):
            print(f"\n❌ Raw images folder not found: {RAW_DIR}")
            print("\n📋 Please create this structure:")
            print("raw_images/")
            print("├── floorplan/")
            print("├── masterplan/")
            print("└── gallery/")
            print("\nAdd your images there and run again.")
            
            # Create the folder structure
            os.makedirs(RAW_DIR, exist_ok=True)
            for cat in CATEGORIES:
                os.makedirs(os.path.join(RAW_DIR, cat), exist_ok=True)
            print(f"\n✅ Created folder structure at: {RAW_DIR}")
            return False
        
        # Clean existing dataset
        if os.path.exists(DATASET_DIR):
            print(f"\n🗑️  Cleaning existing dataset...")
            shutil.rmtree(DATASET_DIR)
        
        # Process each category
        for category in CATEGORIES:
            self.process_category(category)
        
        # Summary
        print("\n" + "="*60)
        print("📊 SUMMARY")
        print("="*60)
        print(f"\nTotal files: {self.stats['total']}")
        print(f"✅ Valid: {self.stats['valid']}")
        print(f"❌ Invalid: {self.stats['invalid']}")
        
        if self.stats['categories']:
            print("\n📚 Dataset Distribution:")
            for cat, counts in self.stats['categories'].items():
                print(f"\n{cat.upper()}:")
                print(f"  Total: {counts['total']}")
                print(f"  Train: {counts['train']}")
                print(f"  Val: {counts['val']}")
            
            print("\n✅ Preprocessing complete!")
            print(f"📂 Dataset saved to: {DATASET_DIR}")
            print("\n📋 Next step: python train.py")
        else:
            print("\n⚠️  No valid images found!")
            print("Please add images to raw_images/ folders")
        
        print("="*60)
        
        return True


def main():
    print("\n📸 Architectural Image Dataset Preprocessor\n")
    
    # Check if we should use existing dataset
    if os.path.exists(TRAIN_DIR) and os.path.exists(VAL_DIR):
        # Count existing images
        train_count = sum([len(os.listdir(os.path.join(TRAIN_DIR, cat))) 
                          for cat in CATEGORIES if os.path.exists(os.path.join(TRAIN_DIR, cat))])
        val_count = sum([len(os.listdir(os.path.join(VAL_DIR, cat))) 
                        for cat in CATEGORIES if os.path.exists(os.path.join(VAL_DIR, cat))])
        
        if train_count > 0 or val_count > 0:
            print(f"✅ Existing dataset found:")
            print(f"   Train: {train_count} images")
            print(f"   Val: {val_count} images")
            
            response = input("\nUse existing dataset? (y/n): ")
            if response.lower() == 'y':
                print("\n✅ Using existing dataset")
                print("📋 Next step: python train.py")
                return
    
    # Run preprocessing
    random.seed(42)
    preprocessor = DatasetPreprocessor()
    preprocessor.run()


if __name__ == "__main__":
    main()