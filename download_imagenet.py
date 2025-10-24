"""Script to download and prepare ImageNet-1k dataset.

Multiple methods are provided depending on your access/credentials.
"""

import os
import subprocess
import sys
from pathlib import Path


def download_via_kaggle(output_dir: str = "./ImageNet-S"):
    """
    Download ImageNet via Kaggle API.

    Prerequisites:
    1. Kaggle account
    2. Kaggle API credentials in ~/.kaggle/kaggle.json
    3. Accept competition rules

    Get credentials from: https://www.kaggle.com/account
    """
    print("=" * 70)
    print("METHOD 1: Download via Kaggle")
    print("=" * 70)

    os.makedirs(output_dir, exist_ok=True)

    print("\nChecking for Kaggle credentials...")
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"

    if not kaggle_json.exists():
        print("\n❌ Kaggle credentials not found!")
        print("Please:")
        print("1. Go to https://www.kaggle.com/account")
        print("2. Click 'Create New API Token'")
        print("3. Save kaggle.json to ~/.kaggle/kaggle.json")
        print("4. Run: chmod 600 ~/.kaggle/kaggle.json")
        return False

    print("✓ Kaggle credentials found")

    # Install kaggle if needed
    try:
        import kaggle
        print("✓ Kaggle package installed")
    except ImportError:
        print("\nInstalling kaggle package...")
        subprocess.run([sys.executable, "-m", "pip", "install", "kaggle"], check=True)

    print("\nDownloading ImageNet-1k from Kaggle...")
    print("Note: You must accept the competition rules first:")
    print("https://www.kaggle.com/competitions/imagenet-object-localization-challenge/rules")

    cmd = [
        "kaggle", "competitions", "download",
        "-c", "imagenet-object-localization-challenge",
        "-p", output_dir
    ]

    try:
        subprocess.run(cmd, check=True)
        print("\n✓ Download complete!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Download failed: {e}")
        print("\nMake sure you:")
        print("1. Have accepted the competition rules")
        print("2. Have verified your Kaggle account")
        return False


def download_via_academic_torrents(output_dir: str = "./ImageNet-S"):
    """
    Download ImageNet via Academic Torrents.

    This is often faster than direct download.
    """
    print("=" * 70)
    print("METHOD 2: Download via Academic Torrents")
    print("=" * 70)

    os.makedirs(output_dir, exist_ok=True)

    # Install academic torrents
    try:
        import academictorrents as at
        print("✓ Academic Torrents installed")
    except ImportError:
        print("\nInstalling academictorrents...")
        subprocess.run([sys.executable, "-m", "pip", "install", "academictorrents"], check=True)
        import academictorrents as at

    print("\nDownloading ImageNet Training Set...")
    print("This will take a while (~138 GB)...")

    try:
        # Download training set
        train_path = at.get(
            "CLS-LOC/ILSVRC2012_img_train.tar",
            datastore=output_dir
        )
        print(f"✓ Training set downloaded to: {train_path}")

        # Download validation set
        print("\nDownloading ImageNet Validation Set...")
        val_path = at.get(
            "CLS-LOC/ILSVRC2012_img_val.tar",
            datastore=output_dir
        )
        print(f"✓ Validation set downloaded to: {val_path}")

        return True
    except Exception as e:
        print(f"\n❌ Download failed: {e}")
        return False


def download_manual_instructions():
    """
    Provide manual download instructions.
    """
    print("=" * 70)
    print("METHOD 3: Manual Download (Most Reliable)")
    print("=" * 70)

    print("\n1. Register at ImageNet:")
    print("   https://image-net.org/download.php")

    print("\n2. Request access to ILSVRC2012")

    print("\n3. Once approved, download these files:")
    print("   - ILSVRC2012_img_train.tar (138 GB)")
    print("   - ILSVRC2012_img_val.tar (6.3 GB)")
    print("   - ILSVRC2012_devkit_t12.tar.gz (2.5 MB)")

    print("\n4. Extract the files:")
    print("   mkdir -p ImageNet-S/train ImageNet-S/val")
    print("   tar -xvf ILSVRC2012_img_train.tar -C ImageNet-S/train")
    print("   tar -xvf ILSVRC2012_img_val.tar -C ImageNet-S/val")

    print("\n5. The training set contains 1000 tar files (one per class)")
    print("   Extract each class:")
    print("   cd ImageNet-S/train")
    print("   for f in *.tar; do")
    print("     mkdir ${f%.tar}")
    print("     tar -xf $f -C ${f%.tar}")
    print("     rm $f")
    print("   done")


def download_via_huggingface():
    """
    Download via Hugging Face datasets.

    Note: Still requires ImageNet credentials for manual download.
    """
    print("=" * 70)
    print("METHOD 4: Hugging Face Datasets")
    print("=" * 70)

    print("\nNote: Hugging Face requires you to manually download ImageNet first")
    print("due to licensing restrictions.")

    print("\nInstalling datasets library...")
    try:
        from datasets import load_dataset
        print("✓ Datasets library installed")
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "datasets"], check=True)
        from datasets import load_dataset

    print("\nYou'll need to:")
    print("1. Download ImageNet manually from image-net.org")
    print("2. Provide the path to the downloaded files")
    print("3. Use load_dataset('imagenet-1k', data_dir='path/to/imagenet')")


def check_existing_dataset(data_dir: str = "./ImageNet-S"):
    """Check if ImageNet dataset already exists."""
    print("=" * 70)
    print("Checking for Existing Dataset")
    print("=" * 70)

    train_dir = Path(data_dir) / "train"
    val_dir = Path(data_dir) / "val"

    if train_dir.exists() and val_dir.exists():
        num_train_classes = len(list(train_dir.iterdir()))
        num_val_images = len(list(val_dir.glob("*.JPEG")))

        print(f"\n✓ Found existing ImageNet dataset:")
        print(f"  Training classes: {num_train_classes}")
        print(f"  Validation images: {num_val_images}")

        if num_train_classes == 1000:
            print("\n✓ Dataset appears complete!")
            return True
        else:
            print("\n⚠ Dataset appears incomplete")
            return False
    else:
        print(f"\n❌ No dataset found at {data_dir}")
        return False


def main():
    """Main function to guide user through download options."""
    print("\n" + "=" * 70)
    print("ImageNet-1k Download Helper")
    print("=" * 70)

    # Check if dataset already exists
    if check_existing_dataset():
        print("\nDataset already exists. No download needed.")
        return

    print("\n\nAvailable download methods:\n")
    print("1. Kaggle (Easiest, requires Kaggle account)")
    print("2. Academic Torrents (Fast, good for large datasets)")
    print("3. Manual Download (Most reliable, from image-net.org)")
    print("4. Hugging Face (Requires manual download first)")

    print("\n" + "=" * 70)
    print("RECOMMENDATION")
    print("=" * 70)

    print("\nFor most users, we recommend:")
    print("1. Try Kaggle first (if you have an account)")
    print("2. Fall back to manual download if Kaggle doesn't work")

    print("\n" + "=" * 70)

    choice = input("\nWhich method would you like instructions for? (1-4): ").strip()

    if choice == "1":
        download_via_kaggle()
    elif choice == "2":
        download_via_academic_torrents()
    elif choice == "3":
        download_manual_instructions()
    elif choice == "4":
        download_via_huggingface()
    else:
        print("\nShowing all methods...")
        download_via_kaggle()
        print("\n")
        download_via_academic_torrents()
        print("\n")
        download_manual_instructions()
        print("\n")
        download_via_huggingface()


if __name__ == "__main__":
    main()
