

\# Colon Cancer CT Image Classification Using CNN



\## Project Overview



This project explores binary classification of abdominal CT images into:



\- Cancer

\- Non-Cancer



A custom Convolutional Neural Network (CNN) was developed using Python and PyTorch.



\*\*Important:\*\* This is an academic research project. It is not a medical diagnostic system and must not be used to make healthcare decisions.



\## Technologies Used



\- Python

\- PyTorch

\- Torchvision

\- NumPy

\- Pandas

\- Matplotlib

\- Scikit-learn

\- ReportLab

\- CUDA GPU acceleration



\## Hardware



Development environment:



\- Laptop: HP Victus

\- GPU: NVIDIA RTX 4050 Laptop GPU

\- RAM: 16 GB



\## Dataset



Dataset: ColonCancerCT-2025 – A Dataset of Abdominal CT Scans.



The locally prepared dataset contains:



| Split | Images |

|---|---:|

| Training | 7,631 |

| Validation | 1,545 |

| Testing | 1,557 |

| Total | 10,733 |



The images are organized into Cancer and Non-Cancer folders.



The dataset is not included in this project repository. Obtain it from its original source and follow its licence and usage conditions.



\## Project Structure



```text

ColonCancerResearch/

│

├── dataset/

│   ├── raw/

│   └── quarantine/

│

├── models/

│   ├── best\_model.pth

│   └── best\_model\_history.pth

│

├── outputs/

│   ├── dataset\_visualization.png

│   ├── training\_accuracy.png

│   ├── training\_loss.png

│   ├── confusion\_matrix.png

│   ├── confusion\_matrix\_new\_model.png

│   ├── roc\_curve.png

│   ├── roc\_curve\_new\_model.png

│   ├── model\_comparison.png

│   ├── model\_comparison.csv

│   └── gradcam/

│

├── src/

│   ├── prepare\_dataset.py

│   ├── model.py

│   ├── train.py

│   ├── evaluate.py

│   ├── plot\_roc\_curve.py

│   ├── gradcam.py

│   ├── compare\_models.py

│   └── create\_report\_pdf.py

│

├── docs/

│   ├── Colon\_Cancer\_CT\_Research\_Report.md

│   └── Colon\_Cancer\_CT\_Research\_Report.pdf

│

└── README.md

```



\## Preprocessing



The CT images are:



1\. Converted to grayscale.

2\. Resized to 224 × 224 pixels.

3\. Converted into tensors.

4\. Normalized using mean 0.5 and standard deviation 0.5.



\## CNN Architecture



The custom CNN uses four convolutional blocks:



\- 1 → 32 channels

\- 32 → 64 channels

\- 64 → 128 channels

\- 128 → 256 channels



The network also uses batch normalization, ReLU activation, max pooling, adaptive average pooling, and fully connected layers.



Total parameters: 421,954.



\## Training Configuration



| Parameter | Value |

|---|---|

| Framework | PyTorch |

| Optimizer | Adam |

| Learning rate | 0.001 |

| Batch size | 16 |

| Epochs | 10 |

| Loss function | Cross-Entropy Loss |

| Image size | 224 × 224 |



\## Model Results



| Metric | Original Model | New Model |

|---|---:|---:|

| Accuracy | 96.72% | 96.98% |

| Precision | 99.06% | 93.66% |

| Recall | 93.38% | 99.85% |

| F1-score | 96.14% | 96.65% |

| ROC-AUC | 0.9988 | 0.9989 |



These are preliminary image-level test results.



Patient-level independence has not been verified. Therefore, these results do not establish patient-level or clinical diagnostic performance.



\## Visualizations



The project generates:



\- Dataset sample visualization

\- Training accuracy graph

\- Training loss graph

\- Confusion matrices

\- ROC curves

\- Grad-CAM heatmap

\- Model comparison graph



All generated visualizations are saved in the `outputs` directory.



\## Research Limitations



\- Image-to-patient mapping is unavailable.

\- Patient-level independence between dataset splits cannot be confirmed.

\- Independent external validation has not been performed.

\- Grad-CAM is an explanation aid, not proof of a medical finding.

\- The test set has already been used for model comparison.



\## Future Work



\- Obtain verified patient-level image identifiers.

\- Perform patient-level data splitting.

\- Validate on an independent dataset.

\- Explore additional CNN architectures.

\- Investigate model calibration and explainability.



\## Research Report



The full project report is available at:



`docs/Colon\_Cancer\_CT\_Research\_Report.pdf`



\## Conclusion



This project demonstrates a CNN-based workflow for experimental abdominal CT image classification using PyTorch.



The results are intended for academic research and learning only, not clinical diagnosis.



