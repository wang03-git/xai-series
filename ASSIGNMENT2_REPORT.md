# Assignment 2: Explainable AI on Brain MRI Data

## 1. Objective and data

Building on the project's original `05_lrp.py`, this project classifies brain MRI images into four dataset labels: glioma tumor, meningioma tumor, no tumor, and pituitary tumor. The image folders are in `data/brain_mri/Training` and `data/brain_mri/Testing`. The training split contains 2,870 images and the held-out test split contains 394 images. Class counts are shown below.

| Class | Training | Testing |
|---|---:|---:|
| Glioma tumor | 826 | 100 |
| Meningioma tumor | 822 | 115 |
| No tumor | 395 | 105 |
| Pituitary tumor | 827 | 74 |
| **Total** | **2,870** | **394** |

The script uses the `Training` folder for learning and an internal validation split. The `Testing` folder is reserved for the final evaluation. Images are resized to 224 by 224 pixels and normalized using the VGG16 ImageNet input statistics. A pretrained VGG16 feature extractor is used, and its last two classifier layers are adapted to the four classes.

## 2. Model and evaluation

The classifier outputs one score for each class. The predicted label is the class with the largest score. Training selects the checkpoint with the best validation accuracy. On this run the best validation accuracy was 90.0% at epoch 5. The held-out test set accuracy was 70.3% (277 of 394 images), with macro F1 of 0.676 and weighted F1 of 0.672. The validation to test gap indicates that validation performance did not carry over well to the held-out images. The checkpoint and measured metrics are in `outputs/brain_mri_xai/`.

| Class | Precision | Recall | F1 | Correct / support |
|---|---:|---:|---:|---:|
| Glioma tumor | 0.958 | 0.230 | 0.371 | 23 / 100 |
| Meningioma tumor | 0.547 | 0.965 | 0.698 | 111 / 115 |
| No tumor | 0.798 | 0.905 | 0.848 | 95 / 105 |
| Pituitary tumor | 1.000 | 0.649 | 0.787 | 48 / 74 |

The largest error pattern was glioma classified as meningioma (63 cases); 77 of 100 glioma cases were missed as glioma. The model also missed 26 of 74 pituitary tumors. Meningioma recall was high, but precision was 0.547, so many images assigned that label were false positives. The full confusion matrix, using the class order above, is `[[23, 63, 14, 0], [1, 111, 3, 0], [0, 10, 95, 0], [0, 19, 7, 48]]`.

These results are weak for clinical use, especially the low glioma recall. The softmax score is a model score, not a calibrated probability that a patient has a tumor.

## 3. Explainability methods

### Layer-wise Relevance Propagation (LRP)

LRP starts from the score for the predicted class and propagates relevance back through the VGG16 layers to the input pixels. The implementation uses an epsilon stabilizer to limit unstable division and a positive-weight emphasis in the early layers. The heatmap highlights pixels that contributed positively to the selected class score. In the generated figure, warmer colors mark higher positive relevance. LRP helps inspect whether the classification is associated with image regions that appear relevant, but the map does not establish a tumor boundary or prove that the prediction is correct.

### Grad-CAM

Grad-CAM uses the gradient of the selected class score with respect to the final convolutional feature maps. It combines those feature maps into a coarse spatial heatmap and overlays it on the MRI. The highlighted regions indicate image areas that influenced the selected score at the final convolutional stage. Its resolution is coarser than the input image and it should not be interpreted as a segmentation mask.

### Comparing explanations

Each example figure places the MRI, positive LRP relevance, and Grad-CAM side by side. The generated results table includes the spatial correlation of the two maps and the intersection-over-union of their positive top-decile pixels. Across the eight displayed examples, mean spatial correlation was 0.014 and mean top-decile overlap was 0.060. These are agreement measures between explanation maps, not measures of diagnostic correctness or clinical validity. In the inspected examples, LRP is speckled and Grad-CAM sometimes emphasizes the skull or eye regions rather than the apparent lesion. The maps therefore do not provide consistently lesion-focused explanations in this run.

For example, case 0001 is a glioma image predicted as meningioma with a 74.7% softmax score. Its Grad-CAM emphasizes areas beyond the apparent lesion, while LRP is diffuse. This is a useful failure example: the model's confidence and the presence of a heatmap do not guarantee a reliable explanation.

![Correct glioma example with MRI, LRP and Grad-CAM](outputs/brain_mri_xai/case_0000_glioma_tumor.png)

![Glioma misclassified as meningioma](outputs/brain_mri_xai/case_0001_meningioma_tumor.png)

## 4. Communication to a patient

“The computer's suggested category is shown with the scan. The colored overlays show which parts of the image most influenced that computer result. They are a guide to how the software reached its suggestion; they do not confirm a diagnosis or show the exact edges of a tumor. A radiologist and your treating doctor need to interpret the scan together with your symptoms, medical history, and any other tests. If the computer result does not fit the full clinical picture, the care team should investigate further rather than rely on the software alone.”

For an incorrectly classified example, explain clearly that the model made an error and use the case to show why human review is necessary. Do not present a model score as an individual patient's chance of having cancer.

## 5. Communication to a doctor

The model is a four-class image classifier evaluated on the provided held-out split. Test accuracy was 70.3% and macro F1 was 0.676. Glioma recall was only 23.0%; 63 glioma images were classified as meningioma and another 14 as no tumor. Pituitary recall was 64.9%. Meningioma recall was 96.5%, but its precision was 54.7%, consistent with substantial over-prediction of that class. False negatives may delay specialist review; false positives may cause avoidable anxiety and additional investigations. Neither error type should be managed on the basis of this model alone.

For each reviewed case, compare the predicted class and softmax score with the LRP and Grad-CAM overlays. LRP provides pixel-level signed relevance propagated from the class score; the displayed map retains positive relevance. Grad-CAM provides a coarser class-discriminative localization at the final convolutional layer. In the eight sampled test cases, the explanation maps show little spatial agreement (mean pixel correlation 0.014; mean top-decile overlap 0.060), and visual inspection shows diffuse LRP relevance and some non-lesion Grad-CAM activation. The current maps do not support dependable lesion localization. The agreement measures do not demonstrate lesion localization, calibration, generalization, or causal reasoning.

The dataset is limited in size and comes from a single curated source with folder labels. The experiment does not establish performance across scanners, institutions, patient populations, or acquisition protocols. Before clinical use, the model would need external validation, calibration and threshold assessment, subgroup analysis, review of label quality and data leakage, and prospective evaluation under appropriate clinical governance. It is a teaching prototype and must not be used to diagnose or triage patients.

## 6. Reproduction

Install compatible versions of PyTorch, torchvision, scikit-learn, Matplotlib, NumPy, and Pillow. On the first training run, the default VGG16 ImageNet weights may be downloaded by torchvision.

```bash
python 06_brain_mri_xai.py run --epochs 8
```

To use an existing checkpoint and regenerate test metrics and explanation figures:

```bash
python 06_brain_mri_xai.py explain --checkpoint outputs/brain_mri_xai/best_model.pt
```

Artifacts are saved in `outputs/brain_mri_xai/`: best checkpoint, training history, test metrics, result summary, and case figures. A CPU can run the script but may take substantially longer than a supported GPU.
