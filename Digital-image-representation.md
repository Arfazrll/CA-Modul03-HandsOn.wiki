# 2. Digital Image Representation and Image Processing Basics

Unlike analog images, digital images are stored as a collection of numbers representing each pixel. By understanding how images are structured from pixels, color matrices, to color spaces, various processes can be performed such as quality enhancement, image restoration, and compression.

## 2.1 Pixels and Image Resolution

Digital images are composed of small elements called **pixels** (picture element). Each pixel stores intensity or color information. The more pixels in an image, the higher the detail that can be displayed.

**Resolution** states the number of pixels in horizontal and vertical dimensions, for example 1920 × 1080. Higher resolution generally provides better visual quality but requires larger storage capacity.

Besides the number of pixels, pixel size (pixel density) also affects image sharpness, often measured in **PPI (pixels per inch)**.

## 2.2 Color Representation (RGB, HSV, HSL)

Colored images are generally represented in certain color space systems. Each color space has different characteristics and uses.

### a. RGB (Red, Green, Blue)

The RGB color model represents color by combining three components: red, green, and blue. These three components are combined through the additive color principle, where mixing all three produces white. This model is used in digital devices such as cameras, monitors, and image sensors.

**Key Features:**
- Additive color mixing
- Range: 0-255 for each channel
- Used in most digital displays
- Three separate matrices for R, G, B

### b. HSV (Hue, Saturation, Value)

The HSV model describes color based on how humans recognize and differentiate colors. This color space separates color information into three main components:

- **Hue**: Determines the type of color, such as red, blue, or green. Value ranges from 0°–360°
- **Saturation**: Shows the level of saturation or how "pure" the color is. Low values make colors look pale, while high values make colors appear stronger
- **Value**: Represents the brightness level of the color, from dark to very bright

**Advantages:**
- More stable to lighting changes
- Excellent for color segmentation
- Better for object tracking
- Intuitive color manipulation

**Applications:**
- Color segmentation
- Object detection
- Tracking
- Area recognition based on color

### c. HSL (Hue, Saturation, Lightness)

HSL is a color space whose structure is similar to HSV, but represents brightness levels differently. In this model, **Lightness** shows how bright or dark a color is, from black (0), pure color in the middle, to white (1).

**Usage:**
- Graphic design applications
- Color adjustment tools
- Less popular in computer vision than HSV
- Higher sensitivity to lighting changes

## 2.3 RGB Matrix in Digital Images

In digital images, images are stored as two-dimensional matrices containing pixel values. For RGB color images, data is stored in three separate matrices, each representing:

- **Matrix R**: Red intensity
- **Matrix G**: Green intensity  
- **Matrix B**: Blue intensity

Each matrix element has a value of 0–255 (8-bit) or in decimal form 0–1. When an image is processed by a computer, the system reads all three channels simultaneously to produce the final color on the screen.

## 2.4 Basic Image Processing Techniques

Image processing techniques are used to improve image quality, restore damaged images, change color characteristics, and reduce file size.

### 2.4.1 Image Enhancement

This technique aims to **improve visual quality** of images for easier analysis. Examples:

- **Histogram equalization**: Improves contrast
- **Sharpening**: Increases edge sharpness of objects
- **Noise reduction**: Uses Gaussian or median filter

Enhancement does not restore the original image but improves it subjectively.

### 2.4.2 Image Restoration

Image restoration aims to **restore damaged images** such as blur, noise, or distortion. Unlike enhancement which is subjective, the restoration process uses a **mathematical approach** based on the damage model that occurred in the image.

Common techniques:
- **Deblurring**: Removes blur effect using methods like inverse filtering or Wiener filter
- **Noise removal**: Reduces noise in images by utilizing the distribution model of noise that appears

Because it utilizes information about the type of damage, image restoration is more objective, aiming to produce images closer to the original condition.

### 2.4.3 Color Image Processing

Color image processing focuses on processing images based on the color information they possess. This process is done by utilizing various color spaces to understand, separate, or modify color components in images.

Includes:
- **Color space conversion**: Such as changing RGB to HSV or RGB to Grayscale
- **Color correction**: Adjusting colors to make images look more natural or meet standards
- **Color segmentation**: Separating certain objects or areas based on color

**Applications:**
- Object detection
- Fruit identification
- Facial skin recognition
- Camera-based monitoring systems

### 2.4.4 Image Compression

Image compression aims to **reduce storage size** without reducing important information. There are two types:

- **Lossless**: No information is lost, example: PNG
- **Lossy**: Some information is removed to reduce file size, example: JPEG

Compression techniques enable images to be easily sent, stored, and displayed on devices with memory limitations.

---

