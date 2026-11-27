# Crowd Detection and Stampede Prevention Using Fixed CCTV

**A Computer Vision-Based Framework for Crowd Density Estimation, Pedestrian Tracking, Motion Analysis, Short-Term Forecasting and Explainable Crowd-Risk Assessment.**

---

## 1. Project Overview

Crowded public places such as railway stations, shopping malls, streets, event venues and public gatherings can become unsafe when crowd density increases or people begin moving in unusual patterns.

This project develops an integrated computer vision framework that analyses fixed-CCTV video footage to monitor crowd conditions and identify indicators associated with potentially unsafe situations.

The system combines deep learning, object detection, multi-object tracking, optical flow, density forecasting and regional risk assessment.

Instead of relying only on the number of people in a scene, the framework analyses multiple factors, including:

- Crowd density and density changes.
- Number and distribution of detected pedestrians.
- Pedestrian movement and direction.
- Unusual movement patterns.
- Counterflow and convergence.
- Short-term forecasted crowd density.

The objective is to support early identification of potentially risky crowd conditions and provide understandable information that can assist preventive decision-making.

**Important:** The system identifies crowd-risk indicators. It is a decision-support framework and does not guarantee stampede prediction or prevention.

---

## 2. Project Objectives

1. Estimate crowd density from CCTV images and video frames.
2. Detect individual pedestrians using an object detection model.
3. Track pedestrians across consecutive video frames.
4. Analyse movement patterns using optical flow.
5. Divide the CCTV scene into adaptive monitoring regions.
6. Estimate short-term changes in regional crowd density.
7. Calculate regional crowd-risk scores.
8. Generate understandable risk levels and explanations.
9. Produce annotated CCTV videos and structured result files.

---

## 3. System Architecture

The framework is organised into four major analytical stages, followed by an integrated CCTV monitoring pipeline.

| Component | Main Function |
|---|---|
| C1 – Crowd Density Estimation | Estimate crowd density and regional density distribution using CSRNet |
| C2 – Detection and Motion Analysis | Detect pedestrians, track movement and calculate motion indicators |
| C3 – Density Forecasting | Estimate short-term future regional density |
| C4 – Explainable Risk Assessment | Combine indicators and generate regional risk levels and explanations |
| Final CCTV Integration | Combine the analytical components into an annotated monitoring video |

### Overall workflow

1. CCTV video is supplied as input.
2. Frames are processed using the trained crowd-density model.
3. YOLO detects pedestrians.
4. ByteTrack maintains pedestrian identities across frames.
5. Farneback Optical Flow analyses regional movement.
6. The scene is divided into adaptive monitoring zones.
7. Density and motion indicators are calculated for each zone.
8. Forecasting estimates future regional density.
9. C4 evaluates risk indicators and generates explainable alerts.
10. Results are saved as annotated video and CSV files.

---

## 4. Technologies and Models Used

| Technology / Model | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning model training and inference |
| CSRNet | Crowd density estimation |
| YOLO26n | Pedestrian detection in the final integrated pipeline |
| YOLO11n | Compared against YOLO26n during benchmarking |
| ByteTrack | Multi-object pedestrian tracking |
| Farneback Optical Flow | Motion and movement-pattern analysis |
| NumPy | Numerical operations and density-map processing |
| Pandas | Data processing and result storage |
| OpenCV | Video processing, image operations and visualisation |
| Matplotlib | Training graphs and result visualisation |
| Kaggle | Model training, experimentation and execution |

---

## 5. Methodology

### 5.1 Dataset Preparation

JHU-CROWD++ was used for crowd-density model development.

The dataset was organised into training and validation splits, and head annotations were processed to generate density maps.

Recorded dataset split:

| Split | Number of Images |
|---|---:|
| Training | 2,272 |
| Validation | 500 |

UMN crowd-anomaly video data was also used in the video-analysis workflow. An Avenue01 testing video was used for a separate integrated demonstration recorded in the implementation report.

### 5.2 Gaussian Density Map Generation

CSRNet learns to estimate crowd density rather than directly detecting every head.

The annotated head bounding boxes are converted into Gaussian density maps.

For every accepted head annotation:

1. Calculate the centre of the head bounding box.
2. Place a Gaussian kernel around the centre.
3. Normalise the kernel so that its sum equals one.
4. Add the kernel to the density map.
5. Convert the density map to one-eighth spatial resolution using stride-8 block summation.

The Gaussian function is:

$$
G(x,y)=\frac{1}{2\pi\sigma^2}
\exp\left(
-\frac{(x-x_i)^2+(y-y_i)^2}{2\sigma^2}
\right)
$$

Where:

- \(x,y\) represent a pixel location.
- \(x_i,y_i\) represent the centre of the annotated head.
- \(\sigma\) controls the spread of the Gaussian kernel.

The density-map count is calculated as:

$$
C=\sum_{u=1}^{H}\sum_{v=1}^{W}D(u,v)
$$

Where:

- \(D(u,v)\) is the density value at location \((u,v)\).
- \(H\) is density-map height.
- \(W\) is density-map width.
- \(C\) is the estimated crowd count.

Each accepted head annotation contributes one unit to the density map through kernel normalisation. Therefore, the density-map sum preserves the annotated crowd count.

### 5.3 C1 – Crowd Density Estimation Using CSRNet

CSRNet is a convolutional neural network designed for crowd counting.

The model extracts image features and generates a density map. Summing the density-map values provides an estimated crowd count.

Two versions were evaluated:

- **Original CSRNet:** Baseline model.
- **Improved CSRNet:** Modified model selected for subsequent implementation.

The improved CSRNet was selected because it achieved lower validation MAE and RMSE in the recorded comparison.

The evaluation metrics are:

**Mean Absolute Error (MAE)**

$$
MAE=\frac{1}{N}\sum_{i=1}^{N}|y_i-\hat{y}_i|
$$

**Root Mean Squared Error (RMSE)**

$$
RMSE=\sqrt{
\frac{1}{N}\sum_{i=1}^{N}(y_i-\hat{y}_i)^2
}
$$

Where:

- \(N\) is the number of evaluated samples.
- \(y_i\) is the ground-truth crowd count.
- \(\hat{y}_i\) is the predicted crowd count.

MAE measures the average absolute counting error. RMSE gives larger errors greater influence because the errors are squared before averaging.

### 5.4 C2 – Pedestrian Detection, Tracking and Motion Analysis

**Pedestrian detection using YOLO26n**

YOLO26n identifies pedestrians in each processed frame and produces bounding boxes around detected people.

**Tracking using ByteTrack**

ByteTrack associates detections across consecutive frames and maintains tracking IDs. This helps analyse pedestrian movement over time.

**Motion analysis using Farneback Optical Flow**

Farneback Optical Flow calculates pixel-level movement between consecutive frames.

The optical-flow magnitude is calculated as:

$$
M(x,y)=\sqrt{u(x,y)^2+v(x,y)^2}
$$

Where:

- \(u(x,y)\) represents horizontal motion.
- \(v(x,y)\) represents vertical motion.
- \(M(x,y)\) represents the magnitude of movement.

The system derives regional motion indicators such as:

- Mean flow magnitude.
- Flow variation.
- Directional entropy.
- Counterflow ratio.
- Convergence.

These indicators help identify unusual movement conditions that may require further attention.

**Abnormal movement analysis**

The tracking component also examines:

- Rapid movement.
- Sudden acceleration.
- Sudden stopping.
- Significant direction changes.

These are heuristic movement indicators, not verified dangerous-event classifications.

### 5.5 Adaptive Regional Monitoring

The CCTV frame is divided into regions according to the detected pedestrian count.

The implemented adaptive grid selection is:

| Detected People | Grid |
|---|---|
| 10 or fewer | 1 × 1 |
| 11–30 | 2 × 2 |
| More than 30 | 3 × 3 |

Each region is analysed independently to identify differences in crowd density and movement.

The final integrated implementation keeps the selected grid fixed within each processed video segment to maintain consistent regional boundaries.

### 5.6 C3 – Short-Term Crowd Density Forecasting

The forecasting stage analyses regional crowd-density observations and estimates future density.

Two forecasting approaches were compared:

1. **Persistence forecasting:** Assumes the current value continues into the next time step.
2. **Linear extrapolation:** Estimates future values using the recent trend.

Forecast results are compared using Mean Absolute Error (MAE).

The persistence forecasting approach can be represented as:

$$
\hat{y}_{t+h}=y_t
$$

Where:

- \(y_t\) is the current observed value.
- \(\hat{y}_{t+h}\) is the predicted value at future horizon \(h\).

The linear extrapolation approach uses the recent trend to estimate future values.

### 5.7 C4 – Explainable Crowd-Risk Assessment

C4 combines regional density, density changes, movement indicators and forecast information to produce understandable risk assessments.

**Threshold calculation**

The 75th and 90th percentiles of training observations are used to establish indicator thresholds.

$$
T_{75}=P_{75}(X)
$$

$$
T_{90}=P_{90}(X)
$$

Where:

- \(X\) represents the training observations for an indicator.
- \(P_{75}\) represents the 75th percentile.
- \(P_{90}\) represents the 90th percentile.

The indicator levels are interpreted as:

- Below the 75th percentile: Normal indicator.
- At or above the 75th percentile: Elevated indicator.
- At or above the 90th percentile: High indicator.

**Risk assessment indicators**

The final integrated pipeline combines pedestrian-count and seven regional indicators:

1. Person count.
2. Weighted density.
3. Positive density change.
4. Mean flow magnitude.
5. Flow variation.
6. Directional entropy.
7. Counterflow ratio.
8. Convergence.

The indicators are converted into numerical levels and combined to calculate a regional risk score.

The final integrated implementation assigns three risk levels:

- **NORMAL:** No significant combination of elevated indicators.
- **CAUTION:** Elevated crowd or movement indicators require attention.
- **HIGH:** Several indicators show unusually high values.

The system also records contributing indicators and produces explanations for the assigned risk levels.

---

## 6. Experimental Results

The following results are taken from the recorded model comparisons, benchmarking experiments and implementation report. Results from separate experiments are identified separately.

### 6.1 CSRNet Original vs Improved

The following table presents the recorded best validation results.

| Metric | Original CSRNet | Improved CSRNet |
|---|---:|---:|
| Best validation MAE | 69.4284 | 67.0832 |
| Best validation RMSE | 242.3058 | 235.0972 |
| Best MAE epoch | 18 | 16 |
| Best RMSE epoch | 19 | 12 |

**Recorded improvements:**

- MAE improvement: 3.3779%.
- RMSE improvement: 2.9750%.

The improved CSRNet achieved lower validation errors than the original baseline and was selected as the primary crowd-density model.

These metrics describe CSRNet validation performance, not the accuracy of the complete crowd-risk framework.

### 6.2 YOLO11n vs YOLO26n Benchmark

Both models were benchmarked using 40 frames.

| Measurement | YOLO11n | YOLO26n |
|---|---:|---:|
| Frames benchmarked | 40 | 40 |
| Average detected persons per frame | 12.92 | 11.25 |
| Total detections | 517 | 450 |

**Selected model: YOLO26n**

YOLO26n was selected for the integrated CCTV pipeline based on the recorded benchmarking and implementation evaluation.

The difference in detection counts does not independently establish which model is more accurate. Detection accuracy requires comparison with ground-truth annotations.

### 6.3 Density Map Count-Preservation Test

A sample annotation containing 161 accepted head annotations was used to verify density-map generation.

| Measurement | Result |
|---|---:|
| Ground-truth head count | 161 |
| Density-map sum | 161.000000 |
| Gaussian sigma | 4 |
| Invalid annotations | 0 |
| Clipped annotations | 2 |
| Density-map shape before stride-8 conversion | 513 × 730 |
| Count difference | 0.000000 |

**Result:** The count-preservation test passed.

Each accepted head annotation contributed one unit to the generated density map.

### 6.4 Forecasting Comparison

The offline regional forecasting experiment contained 1,071 matched zone observations.

The recorded MAE values were:

| Forecast Horizon | Persistence MAE | Linear Extrapolation MAE |
|---|---:|---:|
| 1 | 0.0426 | 0.0469 |
| 2 | 0.0451 | 0.0549 |
| 3 | 0.0466 | 0.0660 |
| 4 | 0.0491 | 0.0760 |
| 5 | 0.0502 | 0.0866 |
| **Average** | **0.0467** | **0.0661** |

Persistence forecasting achieved lower average MAE in this experiment.

This indicates that carrying the current regional score forward was a stronger baseline for the tested video. It does not establish that persistence will perform better for every camera or dataset.

### 6.5 C4 Explainability and Risk Assessment

The recorded offline C4 analysis used:

| Measurement | Result |
|---|---:|
| Aligned observations | 516 |
| Training observations | 415 |
| Test observations | 101 |
| Regions | 4 |
| Indicators per region | 7 |

A total of 408 regional alert records were generated.

| Record Type | Risk Level | Number of Records |
|---|---|---:|
| Test | Normal | 37 |
| Test | Caution | 205 |
| Test | High Risk | 162 |
| Future Forecast | Normal | 3 |
| Future Forecast | Caution | 1 |

The C4 explanation check reproduced the calculated risk scores with a maximum difference of approximately \(7.3 \times 10^{-9}\).

This verifies numerical consistency of the implemented feature-contribution calculation for that experiment. It is not an independent validation of real-world risk detection accuracy.

### 6.6 Integrated CCTV Video Demonstration

The implementation report records a separate integrated demonstration using Avenue testing video 01.

The pipeline ran on an NVIDIA Tesla T4 GPU.

| Measurement | Recorded Result |
|---|---:|
| Frames processed | 300 |
| YOLO person detections | 1,516 |
| Unique tracking IDs | 28 |
| Fast-movement candidate observations | 67 |
| Regional observations | 2,700 |
| Forecast records | 13,500 |
| Average CSRNet estimated count | Approximately 4.07 |
| Average regional risk score | Approximately 0.457 |
| Maximum regional risk score | 1.00 |
| GPU | NVIDIA Tesla T4 |

The 67 fast-movement observations are heuristic candidates and should not be interpreted as 67 confirmed dangerous events.

---

## 7. Final CCTV Monitoring Output

The final integrated implementation combines:

- Improved CSRNet for density estimation.
- YOLO26n for pedestrian detection.
- ByteTrack for multi-object tracking.
- Farneback Optical Flow for regional movement analysis.
- Adaptive monitoring zones.
- Regional crowd-risk scoring.
- Abnormal movement indicators.
- Annotated video generation.
- CSV-based regional risk results.

The optimised implementation uses GPU inference optimisation, mixed precision when CUDA is available, sequential video decoding and output verification.

**Generated output files include:**

- `Final_CCTV_Crowd_Monitoring_Optimised.webm`
- `Final_CCTV_Regional_Risk_Results_Optimised.csv`
- `C4_Regional_Risk_Thresholds.csv`
- `C4_Regional_Person_Count_Thresholds.csv`
- `C4_Regional_Person_Counts.csv`
- `C4_Explainable_Crowd_Risk_Alerts.csv`
- `C4_Regional_Crowd_Risk_Sample.png`

The optimised final video and CSV are saved after processing and verified for successful creation. The final-run measurements should be taken from the corresponding saved run output rather than assumed from the separate 300-frame demonstration.

---

## 8. Datasets

The project uses multiple crowd-related datasets for model development, evaluation and video-based experimentation.

### 8.1 Datasets for Training and Development

| Dataset | Purpose |
|---|---|
| JHU-CROWD++ | Primary dataset for CSRNet crowd-density model training and validation |
| UMN Crowd Anomaly Dataset | Crowd video analysis and abnormal movement experimentation |

### 8.2 Additional Datasets for Evaluation

The following datasets were also used for additional evaluation and experimentation. Their evaluation details are not fully expanded in the main notebook to keep the implementation concise.

| Dataset | Purpose |
|---|---|
| ShanghaiTech Crowd Counting Dataset | Additional crowd-density evaluation |
| PETS2009 | Crowd behaviour, pedestrian movement and surveillance evaluation |

### 8.3 Dataset References

## Datasets

| Dataset | Usage | Dataset Link |
|---|---|---|
| **JHU-CROWD++** | Primary training and validation | [Kaggle](https://www.kaggle.com/datasets/thavaneshkrishnamattegunta/jhu-crowd-dataset) · [Official Website](https://www.crowd-counting.com/) |
| **UMN Crowd Anomaly** | Crowd video experimentation | [Kaggle](https://www.kaggle.com/datasets/thavaneshkrishna/umn-crowd-anomaly-dataset) · [Original Source](http://mha.cs.umn.edu/movies/crowdactivity-all.avi) |
| **ShanghaiTech** | Additional evaluation | [Official Repository](https://github.com/desenzhou/ShanghaiTechDataset) · [Research Paper](https://www.cv-foundation.org/openaccess/content_cvpr_2016/papers/Zhang_Single-Image_Crowd_Counting_CVPR_2016_paper.pdf) |
| **PETS2009** | Additional evaluation | [Official Website](http://www.cvg.rdg.ac.uk/PETS2009/a.html) |

**Note:** JHU-CROWD++ is the primary dataset used for CSRNet training and validation. ShanghaiTech and PETS2009 are documented as additional evaluation datasets, not as primary training datasets. Dataset-specific evaluation results should only be reported where corresponding measurements are available.

Dataset files are not included in the normal Git repository. Users should obtain them from the original sources and follow the applicable dataset terms and conditions.
---

## 9. Repository Structure

The repository is organised to provide access to the main project deliverables.

```text
Crowd-Detection-and-Stampede/
│
├── README.md
├── CrowdRisk.ipynb
├── Project_Report.pdf
│
├── interface/
│   └── Final monitoring interface
│
└── Complete project backup
    └── Available under GitHub Releases
```

The complete backup contains the larger implementation artefacts, model checkpoints, generated outputs and supporting files.

---

## 10. How to Run the Project

The main implementation notebook is `CrowdRisk.ipynb`.

General execution requirements:

1. Open the notebook in Kaggle or Google Colab.
2. Select a GPU runtime when available.
3. Configure the required dataset paths.
4. Install the required Python packages.
5. Load the trained CSRNet checkpoint and YOLO model.
6. Execute the notebook sections in the documented order.
7. Provide the required CCTV or test video.
8. Run the integrated monitoring pipeline.
9. Review the generated video and CSV results.

The trained CSRNet checkpoints and generated density maps are provided in the complete backup rather than the normal source repository.

---

## 11. Limitations

- Crowd counts may be overestimated or underestimated, particularly in challenging high-density scenes.
- Detection and tracking performance depend on video quality, camera position, occlusion and lighting.
- Optical-flow indicators can be affected by camera movement, visual noise and scene conditions.
- Forecasting performance may vary between different videos and camera locations.
- Percentile-based risk thresholds are data-dependent and may require calibration for a new CCTV installation.
- The current framework has been evaluated through the recorded datasets and video demonstrations; broader real-world deployment requires further validation.

The risk levels should be interpreted as monitoring indicators for human review, not as definitive predictions of stampedes.

---

## 12. Future Scope

Potential improvements include:

- Testing on additional fixed-CCTV environments.
- Evaluating the framework on larger and more diverse crowd datasets.
- Improving crowd-density estimation under severe occlusion.
- Calibrating regional thresholds for individual camera locations.
- Improving forecasting using additional temporal models.
- Evaluating alert reliability with independently labelled real-world events.
- Deploying the monitoring interface for live CCTV streams.
- Extending the research to UAV-based crowd monitoring as a separate future direction.

---

## 13. Project Deliverables

The repository will provide:

1. **Implementation notebook:** Model development, experiments and integrated CCTV workflow.
2. **Project report:** Technical methodology, mathematical formulations, experiments and findings.
3. **Monitoring interface:** User-facing interface for crowd analysis.
4. **Complete backup:** Full project archive, including model checkpoints and generated outputs.

The complete backup will be attached to the GitHub Releases section.

---

## 14. Acknowledgement

This project was developed as an undergraduate research project in Computer Science and Engineering (Artificial Intelligence and Machine Learning).

The work combines established computer vision and deep learning techniques into an integrated fixed-CCTV crowd-monitoring and risk-assessment framework.

---

## Author

**Thavanesh Krishna Mattegunta**  
B.Tech – Computer Science and Engineering (AI & ML)

GitHub: https://github.com/thavaneshkrishnamattegunta

---
