import os
import random
import shutil
from tqdm import tqdm

def sample_images(source_root, target_root, sample_size=1000):
    os.makedirs(target_root, exist_ok=True)

    for class_name in os.listdir(source_root):
        class_path = os.path.join(source_root, class_name)
        if not os.path.isdir(class_path):
            continue

        images = os.listdir(class_path)
        if len(images) < sample_size:
            print(f"[Skipped] '{class_name}' has only {len(images)} images.")
            continue

        sampled_images = random.sample(images, sample_size)

        target_class_path = os.path.join(target_root, class_name)
        os.makedirs(target_class_path, exist_ok=True)

        for img in tqdm(sampled_images, desc=f"{source_root}/{class_name}"):
            src = os.path.join(class_path, img)
            dst = os.path.join(target_class_path, img)
            shutil.copy2(src, dst)

# Paths
sample_size = 1000
sample_images("test", "test_subset", sample_size)
