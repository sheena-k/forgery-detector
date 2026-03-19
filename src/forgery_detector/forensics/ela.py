from PIL import Image, ImageChops, ImageEnhance
import os

def run_ela_analysis(image_path, quality=90):
    """Detects areas of an image with different compression levels."""
    temp_file = "temp_resaved.jpg"
    original = Image.open(image_path).convert('RGB')
    
    # Resave and reopen to find compression differences
    original.save(temp_file, 'JPEG', quality=quality)
    resaved = Image.open(temp_file)
    
    diff = ImageChops.difference(original, resaved)
    
    # Auto-scale the brightness so human eyes can see the noise
    extrema = diff.getextrema()
    max_diff = max([ex[1] for ex in extrema])
    scale = 255.0 / (max_diff if max_diff != 0 else 1)
    hitmap = ImageEnhance.Brightness(diff).enhance(scale)
    
    os.remove(temp_file)
    return hitmap, max_diff