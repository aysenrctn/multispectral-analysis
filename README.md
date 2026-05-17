# Multispectral Image Analysis and Land Cover Classification

This repository contains a Python-based remote sensing project that performs **Land Cover Classification** on a multispectral image using the **K-Means clustering algorithm**. The project processes a 4-band image (Red, Green, Blue, and Near-Infrared) to extract valuable geographical insights, including vegetation health and band correlation.

## 🚀 Features

- **Band Separation:** Extracts and visualizes individual Red, Green, Blue, and NIR bands.
- **Natural Color Composition:** Dynamically normalizes and stacks bands to generate a true-color (RGB) representation.
- **Land Cover Classification:** Implements Scikit-Learn's K-Means clustering (using Euclidean distance) to classify the image into 5 distinct land cover categories.
- **NDVI Calculation:** Computes the Normalized Difference Vegetation Index (NDVI) safely, highlighting areas with dense vegetation.
- **Correlation Matrix:** Calculates and plots the statistical correlation between all spectral bands.
- **Comprehensive Visualization:** Generates an 8-panel dashboard displaying all intermediate and final analytical outputs.

## 🛠️ Technologies & Libraries

- **Python 3.x**
- **NumPy:** For matrix operations and NDVI calculations.
- **Matplotlib:** For rendering the final analytical dashboard.
- **Scikit-Learn:** For implementing the K-Means clustering algorithm.
- **Tifffile:** For robust parsing of `.tif` format geospatial images.

## 📦 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/multispectral-analysis.git
   cd multispectral-analysis
   ```

2. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. **Install the required dependencies:**
   ```bash
   pip install numpy matplotlib scikit-learn tifffile
   ```

4. **Ensure the dataset is present:**
   Place your 4-band `.tif` image (e.g., `multispectral.tif`) in the root directory.

## 🖥️ Usage

Run the main analysis script:
```bash
python multispectral_analysis.py
```

Upon successful execution, the script will:
1. Process the `multispectral.tif` image.
2. Display a Matplotlib window with an 8-panel dashboard.
3. Automatically save the dashboard locally as `dashboard_sonuclari.png` in high resolution.

## 📊 Outputs

The generated dashboard includes:
1. **Red Band**
2. **Green Band**
3. **Blue Band**
4. **NIR Band**
5. **RGB Combined (True Color)**
6. **K-Means Clustering (k=5)**
7. **Band Correlation Matrix**
8. **NDVI Map**

## 🤝 Contributing
Contributions, issues, and feature requests are welcome. Feel free to check the issues page if you want to contribute.

## 📝 License
This project is open-source and available under the MIT License.
