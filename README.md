# DocuRestore — SCARB Document Shadow Removal

**CSC649 Group Project | Universiti Teknologi MARA (UiTM)**

DocuRestore is a Streamlit-based document restoration application that reduces uneven illumination from document images using classical image processing. Its proposed method, Selective Content-Aware Rolling-Ball Correction (SCARB), aims to reduce shadow degradation while protecting graphical content such as photographs, charts and shaded regions.

## Features

- Single-document restoration with four classical research methods and heuristic method recommendations.
- Automatic page detection with adjustable corner handles for perspective cropping, manual cropping and 90-degree image rotation.
- Colour or grayscale output, adjustable restoration strength and optional sharpening for single-document restoration.
- Gentle Lighting as an additional option for less aggressive single-document correction.
- Batch processing with colour or grayscale output, adjustable restoration strength, and image, PDF and report exports.
- OCR extraction using Tesseract, editable extracted text and confidence analysis. Restored images can be passed directly to OCR.
- Optional Gemini-powered document summarisation, key information extraction, question answering, translation and OCR correction suggestions.
- Research benchmark dashboard with experimental results, ablation studies and visual comparisons.

The restoration pipeline does not use machine learning. OCR and Gemini are separate downstream services; FSENet is an external research comparator, not a restoration option in the application. Ground-truth images are used for reference-based research evaluation, not required for ordinary document restoration.

## Methodology

SCARB performs the following operations:

1. Convert the input to grayscale.
2. Estimate the background using rolling-ball processing (radius 10 pixels).
3. Correct illumination using the 90th percentile of the estimated background as the target.
4. Detect candidate graphical regions using Gaussian smoothing, Sobel edges, thresholding, morphological closing and hole filling.
5. Filter connected regions using area, bounding-box thickness, distance-transform thickness, aspect ratio and extent. The minimum thickness is 30 pixels.
6. Smooth the selected mask with a Gaussian filter (sigma 3).
7. Blend the corrected image with the original grayscale image using the soft mask and protection strength 0.50.

The blend is `output = rolling * (1 - 0.5 * mask) + original * (0.5 * mask)`, clipped to the 8-bit intensity range.

The four research restoration methods are uniform brightening (factor 1.10), rolling-ball R10, morphological K11 and proposed SCARB.

### Application-level image preparation and output

The core SCARB algorithm remains grayscale. In the application, colour output transfers the brightness correction to the original RGB image. The user-facing restoration strength controls the amount of correction and is separate from SCARB's fixed graphical protection strength of 0.50.

Cropping, rotation, colour reconstruction, adjustable restoration strength, optional sharpening and Gentle Lighting are application features. They are not part of the original SCARB research configuration and have not been included in the reported benchmark comparisons.

## Installation

The development environment uses Windows, Python 3.12.10 and Tesseract 5.4.0.20240606. A clean installation on another computer has not yet been verified.

Download or clone this repository, then open PowerShell in its root folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

`requirements-lock.txt` records the original development environment's installed packages.

### Optional OCR setup

Install Tesseract OCR separately using the instructions at https://tesseract-ocr.github.io/tessdoc/Installation.html. Install the English language data. The development installation uses `C:\Program Files\Tesseract-OCR\tesseract.exe`. If your executable is elsewhere, check the OCR configuration in `docurestore/ocr.py`.

### Optional Gemini setup

Obtain your own Gemini API key from https://aistudio.google.com/apikey.

```powershell
Copy-Item .env.example .env
```

Edit `.env` locally:

```dotenv
GEMINI_API_KEY=your_own_key_here
```

Never commit your real API key. Gemini requires internet access and is subject to provider availability and quotas. Only submit document text you are authorised to share with the external service. Restoration does not require Gemini.

### Launch the application

```powershell
python -m streamlit run app.py
```

Open the local URL displayed in the terminal (normally http://localhost:8501).

## User guide

| Page | Purpose |
|---|---|
| Overview | Application introduction and navigation |
| Restore Document | Upload, optionally rotate or crop, select restoration and output settings, compare results, export or send to OCR |
| Batch Processing | Restore multiple documents with shared settings and export results |
| OCR Extraction | Extract and edit text from an uploaded or previously restored document |
| AI Assistant | Analyse document text using the optional Gemini service |
| Research Benchmark | Inspect experimental metrics, charts and visual examples |
| About SCARB | Understand the methodology, architecture and limitations |

### Single-document workflow

1. Upload a document image.
2. If needed, rotate the image or crop it. For automatic cropping, detect the page, adjust the four corners and apply the crop after checking the preview.
3. Select a recommended or preferred restoration method, colour or grayscale output, and a suitable restoration strength. Gentle Lighting can be used when a milder adjustment is preferred.
4. Restore the document, inspect the result and compare methods if necessary.
5. Download the restored image or PDF, or send the restored document to OCR Extraction.

For batch processing, crop and rotate individual photographs in Restore Document if necessary. The batch workspace applies shared restoration and output settings to multiple images.

### Optional AI workflow

After OCR, review the extracted text and send it to the AI Assistant if needed. The assistant processes text separately from image restoration. Review responses for accuracy, and do not submit confidential documents to external AI services without authorisation.

## Dataset and reproducibility

The research uses the Fully Synthetic Document Shadow Removal Dataset (FSDSRD), associated with ICIP 2022.

- Kaggle source: https://www.kaggle.com/datasets/xuhangc/icip-2022-fsdsrd/data
- Kaggle uploader: xuhangc
- Kaggle licence listing: MIT (as displayed on the dataset page). Original image redistribution rights have not been independently verified.

The original dataset and external model weights are not bundled. Obtain the data from its source and preserve applicable attribution and licence notices. The dataset manifest and preparation scripts document the selected subsets. The local folder convention is:

```text
data/
  val/{img,gt}/
  test/{img,gt}/
  final_test/{img,gt}/
  clean_dataset/
    val/{img,gt}/
    test/{img,gt}/
    final_test/{img,gt}/
```

Each input must have a matching reference filename. The initial subsets contain 10 validation, 50 exploratory and 50 final-test pairs. After document-variant screening, the retained subsets contain 10, 42 and 37 pairs respectively. This screening reduces known duplication risks but does not establish complete content independence.

Research scripts require their corresponding local data and, in some cases, generated intermediate images. FSENet reproduction additionally requires its separate external environment and model assets. The main application does not require those assets. Published CSV summaries support the benchmark dashboard; visual examples depend on the corresponding figure files being available.

## Experimental results

### Full-image evaluation — 37 retained final-test images

Lower RMSE and higher SSIM indicate better reference agreement. Values below are mean grayscale metrics from the standardised benchmark, matching the Research Benchmark dashboard.

| Method | RMSE ↓ | SSIM ↑ |
|---|---:|---:|
| Original | 63.79 | 0.8767 |
| Uniform brightening | 58.46 | 0.8733 |
| Rolling-ball R10 | 8.57 | 0.9623 |
| Morphological K11 | 6.79 | 0.9757 |
| FSENet | 18.91 | 0.9345 |
| SCARB | 7.94 | 0.9626 |

SCARB reduces mean RMSE by 7.35% relative to standard rolling-ball correction and by 58.01% relative to FSENet in this benchmark. Morphological correction achieves better overall RMSE and SSIM than SCARB in this evaluation.

### Graphical preservation — exploratory ROI evaluation

Eleven annotated graphical regions across seven documents were aggregated into six known content groups to reduce the influence of a repeated page.

| Method | Mean group RMSE ↓ | Mean group SSIM ↑ |
|---|---:|---:|
| Original | 71.1208 | 0.7710 |
| Uniform brightening | 68.8286 | 0.7827 |
| Rolling-ball R10 | 34.1231 | 0.8445 |
| Morphological K11 | 43.9264 | 0.8560 |
| FSENet | 21.3650 | 0.9216 |
| SCARB | 22.7690 | 0.8666 |

SCARB reduces graphical RMSE by 33.27% relative to rolling-ball and 48.17% relative to morphological correction in this small exploratory evaluation. These are grayscale intensity-preservation results, not colour-preservation results. FSENet performs better than SCARB on the extended graphical benchmark.

### OCR evaluation — eight documents

Character error rate (CER) measures transcription errors relative to manually checked reference text. Lower is better.

| Method | Mean CER ↓ |
|---|---:|
| Original | 50.10% |
| Uniform brightening | 45.77% |
| Rolling-ball R10 | 13.07% |
| Morphological K11 | 14.92% |
| FSENet | 20.22% |
| SCARB | 13.14% |

SCARB achieves a 34.98% relative CER reduction against FSENet on these eight documents, but is slightly worse than standard rolling-ball. This is not evidence of universal superiority over deep-learning methods.

### Additional experiments

- Six-configuration ablation study on 37 images: the complete SCARB configuration achieves the best full-image RMSE among the tested ablations.
- Degradation-group analysis using original-image RMSE as a proxy for severity.
- Controlled synthetic shadow stress test: ten reference documents at three shadow strengths (30 generated inputs).
- Standardised comparison with FSENet, with results recorded in the corresponding benchmark folders.
- Real-world smartphone photograph evaluation: completed separately from the standardised dataset benchmark (see below).

### Real-world smartphone photograph evaluation

Four document types were photographed under three lighting conditions: a lower-shadow reference, a moderate shadow and a severe shadow. Shadow severity was assigned visually, not measured. The eight shadowed inputs were evaluated using the same four fixed classical research settings, giving 32 method-input evaluations.

| Document | Moderate inputs | Severe inputs | Lower-shadow references |
|---|---:|---:|---:|
| Pie chart | 1 | 1 | 1 |
| Receipt | 1 | 1 | 1 |
| Assignment rubric | 1 | 1 | 1 |
| Timetable | 1 | 1 | 1 |
| **Total** | **4** | **4** | **4** |

No cropping, resizing, sharpening or image-specific parameter tuning was applied during this experiment. The primary comparisons use grayscale outputs. Colour reconstructions are provided separately for visualisation only.

| Method | Images | Mean processing time (s) |
|---|---:|---:|
| Uniform brightening | 8 | 0.0044 |
| Rolling-ball R10 | 8 | 0.7188 |
| Morphological K11 | 8 | 0.0790 |
| Proposed SCARB | 8 | 0.8967 |

These are observed mean algorithm processing times from one local run, excluding loading, colour reconstruction, figure generation and export. They are not end-to-end application timings or repeated-run performance estimates.

**Qualitative observations**

- Uniform brightening left substantial shadows, while the three background-correction methods visibly reduced uneven illumination.
- For moderately shadowed receipts and rubrics, text became more visible after local illumination correction. Morphological correction sometimes produced a smoother background than rolling-ball or SCARB.
- On the moderately shadowed timetable, SCARB retained more of the original grayscale shading in several timetable blocks than rolling-ball or morphological correction, although residual shadow and edge artefacts remained.
- Severe shadows reduced fine-text readability and introduced block-like artefacts, residual shadows or low contrast. SCARB did not consistently outperform the baselines.
- Reconstructed colour outputs exhibited visible colour casts and saturation changes in some shadowed areas. They do not demonstrate accurate colour preservation.

The lower-shadow references were captured separately and are not pixel-aligned with the shadowed inputs. Therefore RMSE and SSIM were not calculated, OCR accuracy was not assessed, and no quantitative image-quality superiority is claimed for this experiment. FSENet was not included. The findings are supplementary qualitative evidence, not a replacement for the standardised dataset benchmark.

To reproduce the experiment locally, place the private smartphone dataset in `smartphone_test/` (including its manifest and reference and shadowed images), then run:

```powershell
python evaluate_smartphone.py
```

Results are saved in `smartphone_results/`, including grayscale outputs, colour visualisations, comparison figures, `smartphone_details.csv` and `smartphone_summary.csv`. Keep the original smartphone photographs and generated figures private unless authorised to share them.

## Project structure

```text
app.py                         # Streamlit entry point
selective_content_aware.py      # Proposed SCARB algorithm
morphological_shadow.py         # Morphological baseline
validate_settings.py            # Baseline parameter validation
prepare_clean_dataset.py        # Dataset preparation
clean_dataset_manifest.csv      # Retained subset records
evaluate_*.py                   # Experimental evaluation scripts
evaluate_smartphone.py          # Fixed-settings smartphone experiment
analyse_*.py                    # Analysis and figure generation
docurestore/                    # Modular application package
  processing.py                # Restoration and quality evaluation
  recommendation.py            # Heuristic method selection
  export.py                    # Export utilities
  ocr.py                       # OCR integration
  ai_service.py                # Optional Gemini integration
  benchmark_data.py            # Research result loading
  views/                       # Application pages
.streamlit/config.toml          # Interface configuration
requirements.txt               # Main dependencies
requirements-lock.txt          # Development dependency snapshot
.env.example                   # Optional API configuration template
```

## Limitations

- The core research engine operates on grayscale images. Optional colour reconstruction can change colour intensity or cause clipping; exact colour preservation is not guaranteed.
- Automatic cropping may misidentify page boundaries; users should review and adjust the corner positions. Perspective correction may introduce resampling blur.
- Rolling-ball and SCARB can produce halos around dense text and table lines. Gentle Lighting, lower correction strength or a different method may give a better visual result.
- The newer application-level features are not covered by the original benchmark metrics.
- Fixed pixel-scale parameters may behave differently at other resolutions.
- Graphical detection may incorrectly protect text, table lines or unwanted shadows.
- SCARB does not outperform every baseline on every image or metric.
- Graphical ROI and OCR samples are small and exploratory.
- FSENet training-data overlap has not been established; comparisons should be interpreted cautiously.
- The small supplementary smartphone experiment provides qualitative evidence only. Unaligned references, visually assigned severity, residual artefacts and severe-shadow detail loss limit conclusions about real-world robustness.
- OCR confidence is not equivalent to transcription accuracy.
- Gemini output may contain errors and depends on external service availability.


## Contributors

This project was developed as part of the CSC649
group project at Universiti Teknologi MARA (UiTM).

| Name | Student ID |
|---|---|
| NURUL AINA FARISHA BINTI YUSOF | 2024694508 |
| NUR AISHA BINTI NORALIMIN | 2024800846 |
| NUR LIYANA DHAMIRAH BINTI AMINUDDIN | 2024804414 |
| AINA ELYSSA BINTI SHAFARI | 2024699416 |


## Acknowledgements and references

- FSDSRD dataset and associated ICIP 2022 research: https://www.kaggle.com/datasets/xuhangc/icip-2022-fsdsrd/data
- scikit-image rolling-ball background estimation: https://scikit-image.org/docs/stable/auto_examples/segmentation/plot_rolling_ball.html
- Streamlit: https://streamlit.io/
- Tesseract OCR: https://github.com/tesseract-ocr/tesseract
- Google Gemini API: https://ai.google.dev/

Third-party datasets, libraries and models retain their respective licences. The Kaggle dataset licence does not automatically establish a licence for this group's source code. No separate open-source licence is asserted for DocuRestore in this README.
