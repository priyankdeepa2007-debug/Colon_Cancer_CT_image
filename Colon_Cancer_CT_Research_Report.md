

# COLON CANCER CT IMAGE CLASSIFICATION USING CONVOLUTIONAL NEURAL NETWORKS



## Abstract



This project investigates the use of a Convolutional Neural Network (CNN) to classify abdominal computed tomography (CT) images into two dataset categories: Cancer and Non-Cancer. The ColonCancerCT-2025 dataset was used to develop an experimental image-classification workflow using Python and PyTorch. The images were preprocessed and used to train a custom CNN. Model performance was evaluated using accuracy, precision, recall, F1-score, receiver operating characteristic area under the curve (ROC-AUC), and confusion matrices.



Two trained model checkpoints were compared. The new model achieved 96.98% image-level test accuracy and 99.85% recall for the cancer-labelled image class. Gradient-weighted Class Activation Mapping (Grad-CAM) was also used to visualize image regions that influenced model predictions. These findings are preliminary image-level research results. Patient-level independence and external clinical validity have not been established. The system is not intended for clinical diagnosis or medical decision-making.



**Index Terms—** Abdominal CT, convolutional neural network, deep learning, image classification, medical image analysis, Grad-CAM.



## I. INTRODUCTION



Medical image analysis is an important research area in artificial intelligence. Deep learning techniques, particularly Convolutional Neural Networks (CNNs), are widely investigated for image classification because they can learn visual features such as edges, textures, and shapes from image data.



Previous research has investigated deep learning approaches for colorectal cancer detection using abdominal CT images [1], [2]. Broader reviews have also examined the use of deep learning in colorectal cancer classification across different data types [3].



This project develops a CNN-based research model to classify abdominal CT images into Cancer and Non-Cancer categories using the ColonCancerCT-2025 dataset [5].



## II. PROBLEM STATEMENT



Manual examination of medical images requires specialized expertise and can be time-consuming. This project investigates whether a CNN can learn image patterns associated with the two labels provided in the dataset and produce preliminary image-classification results.



The developed model is an experimental research tool. It is not designed to replace medical professionals or provide clinical diagnoses.



## III. OBJECTIVES



The main objectives of this project are:



1. Prepare and inspect the abdominal CT image dataset.

2. Preprocess images for CNN training.

3. Develop a CNN using PyTorch.

4. Train the model using GPU acceleration.

5. Evaluate the model using classification metrics.

6. Compare two trained model checkpoints.

7. Generate ROC curves and confusion matrices.

8. Visualize model predictions using Grad-CAM.



## IV. DATASET DESCRIPTION



**Dataset:** ColonCancerCT-2025: A Dataset of Abdominal CT Scans [5].



The locally extracted dataset contains two image classes:



- Cancer

- Non-Cancer



The active image distribution after duplicate quarantine is shown in Table I.



**TABLE I. LOCAL DATASET DISTRIBUTION**



| Dataset Split | Cancer | Non-Cancer | Total |

|---|---:|---:|---:|

| Training | 3,163 | 4,468 | 7,631 |

| Validation | 677 | 868 | 1,545 |

| Testing | 680 | 877 | 1,557 |

| **Total** | **4,520** | **6,213** | **10,733** |



The images are stored in PNG format. A metadata CSV file was also found, but a verified mapping between individual image filenames and patient IDs was unavailable.



The locally extracted dataset differs from the published dataset description. The published record reports 40 patients and 11,340 images, with 7,937 training images, 1,701 validation images, and 1,702 test images [5]. The local CSV contains 41 metadata records, and the locally prepared active dataset contains 10,733 images. The reason for these differences has not been established.



Therefore, local dataset counts are reported separately, and no unverified patient-level relationship is assumed.



## V. DATA PREPROCESSING



The following preprocessing operations were applied:



1. Images were converted to grayscale.

2. Images were resized to 224 × 224 pixels.

3. Images were converted into PyTorch tensors.

4. Pixel values were normalized using a mean of 0.5 and a standard deviation of 0.5.

5. Images were loaded using PyTorch ImageFolder.



The resulting image tensor shape is:



`(1, 224, 224)`



The batch size used during training was 16.



Duplicate image inspection was performed using SHA-256 hashes. Duplicate copies were moved to quarantine folders rather than permanently deleted. After duplicate quarantine, the active dataset contained 10,733 images, with no remaining duplicate image hashes detected in the active dataset.



## VI. CNN ARCHITECTURE



A custom Convolutional Neural Network was developed for binary image classification.



The architecture contains four convolutional blocks with the following channel progression:



- First block: 1 input channel to 32 output channels.

- Second block: 32 to 64 channels.

- Third block: 64 to 128 channels.

- Fourth block: 128 to 256 channels.



The network also uses:



- Batch normalization.

- ReLU activation.

- Max pooling.

- Adaptive average pooling.

- Fully connected classification layers.

- Dropout for regularization.



The final classification layer produces two class scores corresponding to Non-Cancer and Cancer.



The network contains **421,954 trainable and non-trainable parameters in total**.



## VII. TRAINING METHODOLOGY



The model was implemented using Python and PyTorch. Training was performed using the NVIDIA RTX 4050 GPU.



The training configuration is shown in Table II.



**TABLE II. TRAINING CONFIGURATION**



| Parameter | Value |

|---|---|

| Framework | PyTorch |

| Programming language | Python |

| Optimizer | Adam |

| Learning rate | 0.001 |

| Batch size | 16 |

| Epochs | 10 |

| Loss function | Cross-Entropy Loss |

| Image size | 224 × 224 |

| Device | NVIDIA RTX 4050 GPU |



The training run saved its best validation-loss checkpoint as:



`models/best_model_history.pth`



The lowest validation loss during this training run was approximately 0.0656 at epoch 10. The training history presented in the next section belongs to this checkpoint and training run.



## VIII. TRAINING RESULTS



The training run produced the results shown in Table III.



**TABLE III. TRAINING AND VALIDATION ACCURACY**



| Epoch | Training Accuracy | Validation Accuracy |

|---:|---:|---:|

| 1 | 68.43% | 48.09% |

| 2 | 80.16% | 74.76% |

| 3 | 86.70% | 90.29% |

| 4 | 90.33% | 81.94% |

| 5 | 91.93% | 93.27% |

| 6 | 93.45% | 76.44% |

| 7 | 94.71% | 85.31% |

| 8 | 95.41% | 91.97% |

| 9 | 95.74% | 95.28% |

| 10 | 96.34% | 96.89% |



Training accuracy increased across the ten epochs. Validation accuracy fluctuated during training and did not improve consistently at every epoch. The best checkpoint was selected based on validation loss rather than training accuracy alone.



## IX. MODEL EVALUATION



The two trained checkpoints were evaluated using the image-level test set. The class mapping was:



- Non-Cancer = 0

- Cancer = 1



### A. Original Model



The original model checkpoint was:



`models/best_model.pth`



Its evaluation results are shown in Table IV.



**TABLE IV. ORIGINAL MODEL PERFORMANCE**



| Metric | Result |

|---|---:|

| Accuracy | 96.72% |

| Cancer precision | 99.06% |

| Cancer recall | 93.38% |

| Cancer F1-score | 96.14% |

| ROC-AUC | 0.9988 |



The confusion matrix is shown in Table V.



**TABLE V. ORIGINAL MODEL CONFUSION MATRIX**



| Actual Class | Predicted Non-Cancer | Predicted Cancer |

|---|---:|---:|

| Non-Cancer | 871 | 6 |

| Cancer | 45 | 635 |



### B. New Model



The new model checkpoint was:



`models/best_model_history.pth`



Its evaluation results are shown in Table VI.



**TABLE VI. NEW MODEL PERFORMANCE**



| Metric | Result |

|---|---:|

| Accuracy | 96.98% |

| Cancer precision | 93.66% |

| Cancer recall | 99.85% |

| Cancer F1-score | 96.65% |

| ROC-AUC | 0.9989 |



The confusion matrix is shown in Table VII.



**TABLE VII. NEW MODEL CONFUSION MATRIX**



| Actual Class | Predicted Non-Cancer | Predicted Cancer |

|---|---:|---:|

| Non-Cancer | 831 | 46 |

| Cancer | 1 | 679 |



The test set contained 1,557 images: 877 Non-Cancer images and 680 Cancer images.



## X. MODEL COMPARISON



The evaluation results of the two checkpoints are compared in Table VIII.



**TABLE VIII. COMPARISON OF THE TWO MODEL CHECKPOINTS**



| Metric | Original Model | New Model |

|---|---:|---:|

| Accuracy | 96.72% | 96.98% |

| Precision | 99.06% | 93.66% |

| Recall | 93.38% | 99.85% |

| F1-score | 96.14% | 96.65% |

| ROC-AUC | 0.9988 | 0.9989 |



The new model achieved higher recall, while the original model achieved higher precision. The new model produced fewer false negatives on this test set but more false positives.



These differences represent a trade-off between the two checkpoints. They do not establish that either model is clinically superior. The comparison is exploratory and is limited by the available image-level evaluation data.



## XI. ROC CURVE ANALYSIS



ROC curves were generated for both models. The resulting ROC-AUC values were:



- Original model: 0.9988.

- New model: 0.9989.



ROC-AUC measures how well model scores distinguish between two classes across different classification thresholds.



The high values are preliminary results obtained on this particular image-level test set. They require further evaluation using patient-level splits and independent external data before broader conclusions can be drawn.



## XII. GRAD-CAM VISUALIZATION



Gradient-weighted Class Activation Mapping (Grad-CAM) was used to visualize image regions that contributed to a CNN prediction. Grad-CAM provides a visual explanation technique for examining regions that influence a model's output [4].



The generated visualization contains:



1. Original CT image.

2. Grad-CAM heatmap.

3. Heatmap overlay on the original image.



The Grad-CAM visualization was generated using the original model checkpoint:



`models/best_model.pth`



The predicted class was used as the target class for generating the heatmap.



Grad-CAM helps inspect which image regions influenced a prediction. However, the heatmap does not prove that a highlighted region contains cancer. It is a qualitative explanation aid for model behaviour and does not establish clinical localization or diagnostic validity.



## XIII. PROJECT OUTPUT FILES



Important generated files include:



- `outputs/dataset_visualization.png`

- `outputs/training_accuracy.png`

- `outputs/training_loss.png`

- `outputs/confusion_matrix.png`

- `outputs/confusion_matrix_new_model.png`

- `outputs/roc_curve.png`

- `outputs/roc_curve_new_model.png`

- `outputs/model_comparison.png`

- `outputs/model_comparison.csv`

- `outputs/model_comparison_report.txt`

- `outputs/training_history.csv`

- `outputs/gradcam/gradcam_result.png`



The model checkpoints are:



- `models/best_model.pth`

- `models/best_model_history.pth`



## XIV. LIMITATIONS



The study has the following limitations:



1. The dataset does not provide a verified mapping between every image and its patient.

2. Patient-level independence between training, validation, and test images therefore cannot be confirmed.

3. The results are image-level results and must not be interpreted as patient-level diagnostic performance.

4. The model has not been validated on an independent external dataset.

5. Grad-CAM visualizations do not establish clinical explanations.

6. The test set has already been used to compare the two models. Further model tuning should use a separate validation set rather than repeated optimization on this test set.

7. The locally available PNG files and metadata do not provide enough information to establish a complete patient-level evaluation.

8. The locally extracted image count and metadata record count differ from the published dataset description. The reason for this discrepancy has not been established.

9. The study does not establish clinical usefulness, diagnostic reliability, or suitability for medical decision-making.



## XV. FUTURE IMPROVEMENTS



Future work may include:



1. Obtaining verified patient-level image identifiers.

2. Performing patient-level training, validation, and testing splits.

3. Evaluating the model on an independent external dataset.

4. Exploring data augmentation and regularization.

5. Investigating alternative CNN architectures.

6. Evaluating calibration and performance at different classification thresholds.

7. Conducting further expert review of model explanations.

8. Investigating reproducibility through multiple training runs and documented random seeds.



## XVI. CONCLUSION



This project developed a CNN-based image-classification system using the ColonCancerCT-2025 abdominal CT image dataset.



The models were trained using PyTorch and evaluated using accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrices.



The new model achieved 96.98% image-level test accuracy and 99.85% cancer-class recall. Grad-CAM visualizations were also generated using the original model checkpoint to inspect regions influencing model predictions.



The project demonstrates a practical deep-learning image-classification workflow. However, patient-level independence and external clinical validity have not been established. Therefore, the system is intended only for academic research and experimentation, not clinical diagnosis or treatment decisions.



## REFERENCES



[1] Y. E. Han, Y. Cho, B. J. Park, M. J. Kim, K. C. Sim, D. J. Sung, N. Y. Han, J. Lee, Y. S. Park, S. K. Yeom, J. Kim, H. An, and K. Oh, “Development and multicenter validation of deep convolutional neural network-based detection of colorectal cancer on abdominal CT,” *European Radiology*, vol. 34, no. 9, pp. 6182–6192, 2024, doi: 10.1007/s00330-023-10452-2.



[2] L. Yao *et al*., “Deep learning for colorectal cancer detection in contrast-enhanced CT without bowel preparation: A retrospective, multicentre study,” *EBioMedicine*, vol. 104, Art. no. 105183, 2024, doi: 10.1016/j.ebiom.2024.105183.



[3] R. Alalwani, A. Lucas, M. Alzubaidi, H. A. Shah, T. Alam, Z. Shah, and M. Househ, “Deep learning in colorectal cancer classification: A scoping review,” *Studies in Health Technology and Informatics*, vol. 305, pp. 616–619, 2023, doi: 10.3233/SHTI230573.



[4] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, “Grad-CAM: Visual explanations from deep networks via gradient-based localization,” in *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 2017, pp. 618–626, doi: 10.1109/ICCV.2017.74.



[5] M. T. Islam *et al*., “ColonCancerCT-2025: A dataset of abdominal CT scans,” *Mendeley Data*, Version 3, May 2025, doi: 10.17632/sz87vvc875.3.

