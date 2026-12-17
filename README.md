# Q-XAI – Explainable AI-Based Deforestation Detection Platform

> **Q-XAI Forest Intelligence** is a satellite-imagery analysis application that combines a ResNet18-based feature extractor, a variational quantum-classical classification layer, feature-map visualizations, and estimated forest/carbon impact indicators in an interactive Streamlit dashboard.

## Overview

Deforestation monitoring requires analysis of large areas and visual evidence that can be difficult to interpret manually. Q-XAI provides an experimental workflow for acquiring or uploading satellite imagery, running a trained image-classification model, viewing an activation-based heatmap, and reviewing derived environmental indicators.

The application supports two image sources:

- **Google Earth Engine:** retrieves a Sentinel-2 surface-reflectance image tile for user-entered geographic coordinates.
- **Local upload:** accepts a satellite image in JPG, JPEG, or PNG format.

The resulting image is resized and normalized before being passed to the trained model. The dashboard presents the predicted forest status, class probability, an activation heatmap overlay, estimated forest-loss area, and an estimated CO₂ impact. Additional tabs show a synthetic image-based SAR-style visualization and the configured Qiskit circuit topology.

## Main Features

- **Satellite image acquisition:** retrieve Sentinel-2 imagery using Google Earth Engine and geographic coordinates.
- **Image upload:** analyze JPG, JPEG, or PNG satellite images.
- **Forest classification:** classify an input image into the model's two output classes.
- **Hybrid quantum-classical architecture:** use a pretrained ResNet18 feature extractor followed by a four-feature quantum circuit layer and a classical output layer.
- **Explainability visualization:** create an activation-based heatmap from the ResNet feature maps and overlay it on the input image.
- **Environmental indicators:** calculate an estimated forest-loss area and CO₂ impact from the heatmap-derived ratio.
- **Noise experiment controls:** optionally apply simulated perturbations to the quantum-layer output, with a separate ZNE-labelled setting.
- **SAR-style visualization:** display an image-processing visualization derived from the input image.
- **Quantum circuit view:** display the four-qubit feature map and variational ansatz configured in Qiskit.
- **Training script:** train the model using an ImageFolder-compatible train/validation dataset structure.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming language | Python |
| User interface | Streamlit |
| Deep learning | PyTorch, Torchvision |
| Feature extraction | ResNet18 with pretrained ImageNet weights |
| Quantum machine learning | Qiskit, Qiskit Machine Learning |
| Image processing | OpenCV, Pillow, NumPy |
| Satellite imagery | Google Earth Engine Python API, Sentinel-2 SR Harmonized collection |
| HTTP image retrieval | Requests |
| Optional GeoTIFF conversion | Rasterio (needed by `convert_tif.py`, but not currently listed in `requirements.txt`) |
| Visualization | Streamlit, Matplotlib dependency |

## System Workflow

1. Select a satellite-image source in the Streamlit sidebar.
2. Enter latitude and longitude to request a Sentinel-2 tile, or upload a local image.
3. Convert the image to RGB, resize it to 224 × 224, convert it to a tensor, and apply ImageNet normalization.
4. Pass the tensor through the ResNet18 feature extractor.
5. Reduce the extracted feature vector to four values and encode them for the quantum layer.
6. Pass the values through a Qiskit `ZZFeatureMap` and `RealAmplitudes` circuit wrapped with `SamplerQNN` and `TorchConnector`.
7. Pass the quantum-layer output to a classical linear classifier to obtain two class scores.
8. Apply softmax and use the configured 0.60 threshold on the second class probability to determine the displayed forest status.
9. Generate a heatmap from the mean of the extracted feature maps, resize it to the input dimensions, and blend it with the original image.
10. Derive a heatmap-intensity ratio and use it to calculate estimated forest-loss and CO₂ indicators.

## Model Architecture

The model is implemented in `model.py` as `HybridQXAIModel`.

### 1. ResNet18 feature extractor

- Loads Torchvision's ResNet18 architecture with default pretrained weights (`ResNet18_Weights.DEFAULT`).
- Freezes the pretrained ResNet parameters.
- Removes the final pooling/classification layers and uses the convolutional feature maps.
- For a 224 × 224 input, the implementation expects a 512 × 7 × 7 feature tensor.

### 2. Feature reduction

A fully connected layer maps the flattened ResNet feature tensor (512 × 7 × 7 values) to four values. A sigmoid function scales these values into the range from 0 to π before they are passed to the quantum layer.

### 3. Quantum layer

The Qiskit circuit contains:

- Four qubits.
- A `ZZFeatureMap` with feature dimension 4 and one repetition.
- A `RealAmplitudes` variational ansatz with four qubits and one repetition.
- A `SamplerQNN` connected to PyTorch through `TorchConnector`.

The quantum layer produces the output consumed by the final classifier. The application also provides a circuit-topology view. Displaying this circuit does not mean that the application is running on quantum hardware; the code configures a Qiskit circuit and sampler-based quantum neural network.

### 4. Classification layer

A final linear layer maps the quantum-layer output to two class scores. The application applies softmax and treats the second output class as the deforested class when its probability exceeds 0.60. Confirm that the training dataset's class-to-index mapping matches this assumption before relying on predictions.

## Explainability and Heatmap Generation

The function `generate_qxai_heatmap()` in `model.py`:

1. Computes the mean of the returned ResNet feature maps across channels.
2. Clips negative values to zero and normalizes the resulting activation map when its maximum is greater than zero.
3. Resizes the map to the original image dimensions.
4. Counts pixels with normalized activation greater than 0.60 and calculates their proportion.
5. Applies an OpenCV JET colour map and blends it with the original image.

The result is an **activation-based feature-map visualization**. Although the interface labels it as a Grad-CAM visualization, the current implementation does not perform the gradient-weighted channel calculation used by standard Grad-CAM. It should therefore not be described as a validated Grad-CAM implementation without further changes.

## Environmental Impact Calculations

The `calculate_carbon_loss()` function in `model.py` uses the following configured assumptions:

- Default monitored area: **100 km²**.
- Hectares per square kilometre: **100**.
- Fixed CO₂ factor: **150 tonnes per hectare**.

The calculations are:

```text
estimated_hectares = total_area_sq_km × deforested_ratio × 100
estimated_CO2_tonnes = estimated_hectares × 150
```

These values are model-derived estimates based on fixed assumptions in the source code. They are not direct measurements of forest area or verified carbon emissions. The current application uses the default 100 km² area and does not derive the actual ground area from satellite metadata.

## SAR Visualization: Important Implementation Note

The SAR tab calls `process_sar_fusion()` in `model.py`. The current function converts the optical input image to grayscale, applies a Laplacian filter, converts the result to an 8-bit image, and applies a VIRIDIS colour map.

This is a **synthetic SAR-style image-processing visualization**, not an analysis of actual Sentinel-1 SAR radar data and not a true optical–SAR fusion pipeline. Real radar-based analysis would require Sentinel-1 input data and suitable SAR preprocessing.

## Repository Structure

```text
qxai-deforestation-app/
├── app.py                    # Streamlit application and dashboard
├── model.py                  # Hybrid model, heatmap, impact and SAR-style functions
├── train.py                  # Model training script
├── gee_engine.py             # Google Earth Engine initialization and Sentinel-2 retrieval
├── convert_tif.py            # Optional GeoTIFF-to-PNG conversion utility
├── qxai_model_weights.pth    # Saved PyTorch model state dictionary
├── requirements.txt          # Python package dependencies
├── README.md                 # Project documentation
└── .gitignore                # Files and folders excluded from Git
```

## Installation and Setup

### Prerequisites

- Python installed on your system.
- Git (if cloning the repository).
- Internet access for package installation and pretrained ResNet18 weights when they are not already cached.
- A Google Earth Engine-enabled Google Cloud project and service-account credentials if you want to use live Sentinel-2 acquisition.

### 1. Clone the repository

```bash
git clone https://github.com/MarjunaMarjuna/qxai-deforestation-app.git
cd qxai-deforestation-app
```

Alternatively, download the repository ZIP and extract it.

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**

```bat
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`convert_tif.py` imports Rasterio, but Rasterio is not currently included in `requirements.txt`. If you intend to use that optional conversion script, install Rasterio separately using the installation method appropriate for your operating system.

### 4. Configure Google Earth Engine (live imagery only)

The live imagery integration in `gee_engine.py` expects a Streamlit secret named `GCP_SERVICE_ACCOUNT` containing the service-account JSON as a JSON string. The code initializes Earth Engine using the project ID `earthengine-512413`.

Create the local file `.streamlit/secrets.toml` and configure the secret in the format below, replacing the placeholder with your own authorized service-account JSON:

```toml
GCP_SERVICE_ACCOUNT = '''{"type":"service_account","project_id":"YOUR_PROJECT_ID","private_key_id":"YOUR_PRIVATE_KEY_ID","private_key":"YOUR_PRIVATE_KEY","client_email":"YOUR_SERVICE_ACCOUNT_EMAIL","client_id":"YOUR_CLIENT_ID","token_uri":"https://oauth2.googleapis.com/token"}'''
```

Use your actual complete service-account JSON content. Do not commit `secrets.toml`, private keys, or credentials to GitHub. The repository's `.gitignore` excludes `.streamlit/secrets.toml`.

The Google Earth Engine service account must have the required Earth Engine access and permissions for the configured project. If you only want to test uploaded images, the live Earth Engine configuration is still imported by the current application module, so the Earth Engine initialization in `gee_engine.py` may need to be configured or adjusted before the app can start successfully.

### 5. Run the application

```bash
streamlit run app.py
```

Streamlit will print a local URL in the terminal. Open that URL in your browser.

## Using the Application

### Option A: Acquire a Sentinel-2 tile

1. Open the application and locate **Data acquisition** in the sidebar.
2. Select **Google Earth Engine (Live GPS)**.
3. Enter the latitude and longitude of the area to inspect.
4. Click **Acquire Sentinel-2 Tile**.
5. Wait for the satellite tile to load into the monitoring workspace.

The current Earth Engine function uses the `COPERNICUS/S2_SR_HARMONIZED` collection, filters by the requested region and date range, filters images with `CLOUDY_PIXEL_PERCENTAGE` below 20, and takes a median composite. It requests a 512-pixel thumbnail using the B4, B3 and B2 bands. The default date range in the function is 2025-01-01 to 2026-10-01, with a 3 km buffer around the entered point.

### Option B: Upload an image

1. Select **Upload Satellite Image File** in the sidebar.
2. Upload a JPG, JPEG or PNG image.
3. The uploaded image is converted to RGB and loaded into the monitoring workspace.

### Explore the dashboard tabs

- **Forest & Carbon:** shows the source image, activation heatmap overlay, predicted forest status, class probability, estimated forest loss and estimated CO₂ impact. If the model predicts the deforested class, a demo alert confirmation can be generated.
- **SAR Analysis:** displays the synthetic Laplacian-based SAR-style visualization described above.
- **Quantum Circuit:** displays the configured four-qubit `ZZFeatureMap` and `RealAmplitudes` circuit.

### Quantum configuration controls

- **Simulate hardware noise:** enables the noise perturbation branch in the model's quantum-layer output.
- **Apply ZNE error mitigation:** selects the alternative perturbation settings when noise simulation is enabled.

These are simulation controls in the current code; they do not connect to quantum hardware or implement a complete experimental zero-noise extrapolation workflow.

## Training the Model

The training pipeline is implemented in `train.py`. It expects a dataset organized for `torchvision.datasets.ImageFolder`.

Create the following structure:

```text
data/
├── train/
│   ├── class_0_name/
│   │   ├── image_001.jpg
│   │   └── image_002.jpg
│   └── class_1_name/
│       ├── image_001.jpg
│       └── image_002.jpg
└── val/
    ├── class_0_name/
    │   └── image_001.jpg
    └── class_1_name/
        └── image_001.jpg
```

The folder names are examples. `ImageFolder` assigns class indices according to alphabetical folder-name order. The application assumes output index `1` represents **Deforested**; arrange and verify the class folders accordingly. The current training script does not save the class mapping separately.

Run training with:

```bash
python train.py
```

The script:

- Selects CUDA when available; otherwise it uses CPU.
- Resizes images to 224 × 224.
- Applies random horizontal and vertical flips to training images.
- Applies ImageNet normalization.
- Uses a batch size of 8.
- Uses cross-entropy loss and the AdamW optimizer with learning rate `0.0003` and weight decay `1e-4`.
- Runs for 5 epochs.
- Prints training and validation loss and accuracy for each epoch.
- Saves the trained state dictionary as `qxai_model_weights.pth` in the project root.

The `data/` directory is excluded by `.gitignore`. Keep private or large datasets outside the public repository unless you have the rights and a reason to publish them.

## GeoTIFF Conversion Utility

`convert_tif.py` is a separate utility for converting `.tif` images to PNG previews. It currently reads TIFF files from the hard-coded Windows directory `D:/IMAGE_16_GRID` and writes PNG files to `./preview_images`.

Before using it:

1. Install Rasterio.
2. Change `tif_folder` in `convert_tif.py` to the directory containing your TIFF files.
3. Run:

```bash
python convert_tif.py
```

The script reads the first three bands when at least three bands are present; otherwise it repeats the first band into three channels. It normalizes the values to an 8-bit range for preview output. These PNGs are display previews, not a replacement for geospatially correct multispectral processing.

## Configuration and Important Notes

- The model weights file `qxai_model_weights.pth` is included in the repository and is approximately 45 MB.
- If the weights file is absent, `load_trained_model()` creates the model with the pretrained ResNet feature extractor and a newly initialized quantum/classification head; this is not equivalent to loading a trained Q-XAI model.
- The ResNet18 default pretrained weights may be downloaded by Torchvision if they are not cached locally.
- The current code uses a fixed confidence threshold of 0.60 for the second output class.
- The displayed confidence is the probability of the selected class, not a separately calibrated confidence score.
- The heatmap activation ratio and environmental impact values are heuristic estimates and should not be treated as field-validated measurements.
- The alert button displays a demo confirmation only. It does **not** contact authorities or send an external notification.
- The live Earth Engine integration initializes credentials at module import time. Valid Streamlit secrets and Earth Engine access are required for the current startup path.
- The quantum circuit is configured through Qiskit; the dashboard's circuit display is a topology visualization and does not demonstrate execution on a physical quantum processor.

## Current Limitations and Future Improvements

Potential next steps for improving the project include:

1. Add a documented, reproducible dataset and publish its source, license, class definitions and split strategy.
2. Save and report the `ImageFolder` class-to-index mapping with the trained model.
3. Evaluate the model on a held-out test set and report precision, recall, F1-score, confusion matrix and class-wise performance.
4. Implement gradient-based Grad-CAM if a true Grad-CAM explanation is intended.
5. Replace the synthetic SAR-style filter with actual Sentinel-1 SAR acquisition and preprocessing.
6. Derive area estimates from geospatial metadata, pixel resolution and a clearly defined region of interest.
7. Validate the carbon conversion assumptions against suitable domain references and report uncertainty.
8. Implement a real notification integration if authority alerts are required.
9. Add automated tests for image preprocessing, model loading, predictions and impact calculations.
10. Pin compatible dependency versions and document the tested Python, PyTorch, Torchvision, Qiskit and Qiskit Machine Learning versions.
11. Add a safe configuration path so uploaded-image analysis can be run independently of Earth Engine credentials.

## Security

- Never upload service-account JSON, private keys, API credentials, `.streamlit/secrets.toml`, or local `.env` files.
- Keep credentials in Streamlit secrets or an appropriate secret manager.
- Review files before committing them to a public repository.

## Author

**Marzuna M A**  
GitHub: [@MarjunaMarjuna](https://github.com/MarjunaMarjuna)  
Project repository: [qxai-deforestation-app](https://github.com/MarjunaMarjuna/qxai-deforestation-app)

## Disclaimer

Q-XAI is an experimental AI and image-analysis project intended for learning, research and demonstration. Model classifications, heatmaps, forest-loss estimates and CO₂ indicators require independent validation before they are used for environmental, scientific, regulatory or operational decisions. The current SAR-style output is generated from optical-image processing and is not actual radar data. The alert interface is demonstrative and does not notify external authorities.
