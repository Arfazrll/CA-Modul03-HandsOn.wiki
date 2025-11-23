<html>
<body>
<!--StartFragment--><html><head></head><body><h1>3. Data Preparation</h1>
<p>Data is the main component before CNN models are trained. Good and structured data will help models learn patterns more effectively and reduce the risk of overfitting. This section discusses how datasets are organized, divided, and how models utilize that structure in the training process.</p>
<h2>3.1 Preprocessing</h2>
<p>Preprocessing is the initial stage in data preparation performed to standardize the quality, size, and format of images before being used in the model training process. At this stage, images are processed to have uniform conditions so that CNN models can read and recognize visual patterns more effectively.</p>
<p>Through preprocessing:</p>
<ul>
<li>Unnecessary variations like noise or lighting differences can be minimized</li>
<li>Image sizes and formats can be made uniform</li>
<li>Adjusted to the input shape required by the model</li>
<li>Image visual quality can be improved for optimal feature extraction</li>
</ul>
<h3>Important Preprocessing Processes</h3>

No | Common Process | Main Purpose
-- | -- | --
1 | Resize Image | Standardize image dimensions (e.g., 224×224 or 256×256) to match model input architecture, such as CNN
2 | Pixel Normalization | Change pixel value range (usually 0–255) to a smaller range (e.g., 0–1) to stabilize and speed up model training process
3 | Quality Improvement | Improve image clarity through techniques like noise reduction, brightness adjustment, or contrast adjustment if needed
4 | Color Space Conversion | Change color model (e.g., from RGB to Grayscale or HSV) if different color representation is needed to extract certain features


<h3>Example Code: Data Augmentation</h3>
<pre><code class="language-python">from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Create augmentation configuration
datagen = ImageDataGenerator(
    rotation_range=20,           # Rotate up to 20 degrees
    width_shift_range=0.2,       # Horizontal shift
    height_shift_range=0.2,      # Vertical shift
    horizontal_flip=True,        # Random horizontal flip
    zoom_range=0.2,              # Random zoom
    brightness_range=[0.8, 1.2], # Brightness adjustment
    fill_mode='nearest'          # Fill mode for empty pixels
)

# Apply to image
augmented_images = datagen.flow(x_train, y_train, batch_size=32)
</code></pre>
<h3>Why Data Augmentation is Important</h3>
<ol>
<li><strong>Prevents Overfitting</strong>: Model doesn't memorize specific images but learns general patterns</li>
<li><strong>Increases Dataset Variety</strong>: Creates more training variations without additional collection</li>
<li><strong>Improves Generalization</strong>: Model becomes more robust to variations in real data</li>
<li><strong>Cost-Effective</strong>: No need to collect more data manually</li>
</ol>
<h3>Best Practices</h3>
<ul>
<li>Use augmentation that makes sense for your domain (e.g., don't flip medical images if orientation matters)</li>
<li>Don't over-augment - keep images realistic</li>
<li>Apply augmentation only to training data, not validation/test data</li>
<li>Monitor if augmentation actually improves performance</li>
</ul>
<h2>3.3 Dataset Splitting</h2>
<p>Typical dataset split:</p>
<ul>
<li><strong>Training Set</strong>: 70-80% - for model learning</li>
<li><strong>Validation Set</strong>: 10-15% - for hyperparameter tuning</li>
<li><strong>Test Set</strong>: 10-15% - for final evaluation</li>
</ul>
<pre><code class="language-python">from sklearn.model_selection import train_test_split

# Split into train and temp (validation + test)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Split temp into validation and test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)
</code></pre>
<hr>
<p><a href="https://claude.ai/chat/Digital-Image-Representation">← Back: Digital Image Representation</a> | <a href="https://claude.ai/chat/Convolution-and-CNN-Components">Next: Convolution and CNN Components →</a></p></body></html><!--EndFragment-->
</body>
</html># 3. Data Preparation

Data is the main component before CNN models are trained. Good and structured data will help models learn patterns more effectively and reduce the risk of overfitting. This section discusses how datasets are organized, divided, and how models utilize that structure in the training process.

## 3.1 Preprocessing

Preprocessing is the initial stage in data preparation performed to standardize the quality, size, and format of images before being used in the model training process. At this stage, images are processed to have uniform conditions so that CNN models can read and recognize visual patterns more effectively.

Through preprocessing:
- Unnecessary variations like noise or lighting differences can be minimized
- Image sizes and formats can be made uniform
- Adjusted to the input shape required by the model
- Image visual quality can be improved for optimal feature extraction

### Important Preprocessing Processes

| No | Common Process | Main Purpose |
|----|---------------|--------------|
| 1 | **Resize Image** | Standardize image dimensions (e.g., 224×224 or 256×256) to match model input architecture, such as CNN |
| 2 | **Pixel Normalization** | Change pixel value range (usually 0–255) to a smaller range (e.g., 0–1) to stabilize and speed up model training process |
| 3 | **Quality Improvement** | Improve image clarity through techniques like noise reduction, brightness adjustment, or contrast adjustment if needed |
| 4 | **Color Space Conversion** | Change color model (e.g., from RGB to Grayscale or HSV) if different color representation is needed to extract certain features |

### Example Code: Image Preprocessing

```python
import cv2
import numpy as np

def preprocess_image(image_path, target_size=(224, 224)):
    # Read image
    img = cv2.imread(image_path)
    
    # Resize
    img_resized = cv2.resize(img, target_size)
    
    # Normalize pixel values to 0-1
    img_normalized = img_resized / 255.0
    
    # Convert to RGB (if needed)
    img_rgb = cv2.cvtColor(img_normalized, cv2.COLOR_BGR2RGB)
    
    return img_rgb
```

## 3.2 Data Augmentation

**Data Augmentation** is a technique to expand dataset size and variation without collecting new data. Its main purpose is to prevent overfitting and improve model generalization capabilities, especially on small datasets.

### Common Augmentation Techniques

| Technique | Description |
|-----------|-------------|
| **Flipping** | Flip image horizontally or vertically |
| **Rotation** | Rotate image at certain angles |
| **Zoom & Random Crop** | Take random crops or enlarge parts of the image |
| **Color Jittering** | Randomly change Brightness and Contrast parameters |
| **Geometric Distortion** | Apply Shear (shift) transformation or other distortions |

### Example Code: Data Augmentation

```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Create augmentation configuration
datagen = ImageDataGenerator(
    rotation_range=20,           # Rotate up to 20 degrees
    width_shift_range=0.2,       # Horizontal shift
    height_shift_range=0.2,      # Vertical shift
    horizontal_flip=True,        # Random horizontal flip
    zoom_range=0.2,              # Random zoom
    brightness_range=[0.8, 1.2], # Brightness adjustment
    fill_mode='nearest'          # Fill mode for empty pixels
)

# Apply to image
augmented_images = datagen.flow(x_train, y_train, batch_size=32)
```

### Why Data Augmentation is Important

1. **Prevents Overfitting**: Model doesn't memorize specific images but learns general patterns
2. **Increases Dataset Variety**: Creates more training variations without additional collection
3. **Improves Generalization**: Model becomes more robust to variations in real data
4. **Cost-Effective**: No need to collect more data manually

### Best Practices

- Use augmentation that makes sense for your domain (e.g., don't flip medical images if orientation matters)
- Don't over-augment - keep images realistic
- Apply augmentation only to training data, not validation/test data
- Monitor if augmentation actually improves performance

## 3.3 Dataset Splitting

Typical dataset split:
- **Training Set**: 70-80% - for model learning
- **Validation Set**: 10-15% - for hyperparameter tuning
- **Test Set**: 10-15% - for final evaluation

```python
from sklearn.model_selection import train_test_split

# Split into train and temp (validation + test)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Split temp into validation and test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)
```

---
