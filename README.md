# Multimodal Chest X-ray Disease Prediction

Dự án xây dựng mô hình **Deep Learning đa phương thức (Multimodal Deep Learning)** cho bài toán **dự đoán đa nhãn các bệnh vùng ngực** từ ảnh X-quang và báo cáo lâm sàng.

Mô hình kết hợp thông tin hình ảnh từ hai góc chụp **Frontal** và **Lateral** với thông tin ngữ nghĩa từ báo cáo lâm sàng. Image encoder được xây dựng dựa trên **Multi-Scale DenseNet**, trong khi văn bản được chuyển thành embedding bằng **Sentence Transformer**. Các đặc trưng sau đó được kết hợp bằng chiến lược **Late Fusion**.

> Toàn bộ quá trình xử lý dữ liệu, xây dựng mô hình, huấn luyện và đánh giá được thực hiện trên **Kaggle Notebook**. Repository này tập trung chia sẻ ý tưởng, quy trình thực hiện và kết quả thực nghiệm.

---

## 1. Tổng quan

Trong bài toán phân tích X-quang ngực, thông tin hình ảnh và báo cáo lâm sàng có thể bổ sung cho nhau. Dự án khai thác đồng thời hai loại thông tin này để xây dựng mô hình dự đoán bệnh.

### Đầu vào

* Ảnh X-quang **Frontal**
* Ảnh X-quang **Lateral**
* Báo cáo lâm sàng dạng **Text**

### Đầu ra

Mô hình thực hiện **Multi-label Classification** với 9 nhãn bệnh:

* Cardiac Abnormality
* Pulmonary Opacity
* Pleural Abnormality
* Lung Lesion
* Emphysema
* Fibrotic Change
* Pneumothorax
* Hernia
* No Finding

Một mẫu có thể đồng thời thuộc nhiều lớp.

---

## 2. Dataset

Dự án sử dụng bộ dữ liệu **Indiana University Chest X-ray (IU X-ray)**.

Dataset được sử dụng từ Kaggle:

```text
/kaggle/input/datasets/raddar/chest-xrays-indiana-university
```

Dữ liệu bao gồm ảnh X-quang ngực cùng các thông tin lâm sàng và báo cáo X-quang tương ứng.

### Xây dựng nhãn

Dữ liệu chẩn đoán ban đầu chứa nhiều cách biểu diễn và thuật ngữ y khoa khác nhau. Vì vậy, một quy trình lọc và nhóm nhãn được xây dựng để chuyển dữ liệu gốc thành 9 nhóm bệnh mục tiêu.

Quy trình tổng quát:

```text
Dữ liệu y tế gốc
       ↓
Đọc và chuẩn hóa thông tin
       ↓
Lọc theo keyword / logic y khoa
       ↓
Trích xuất bệnh
       ↓
Nhóm thành các disease category
       ↓
Multi-label encoding
```

---

## 3. Xử lý dữ liệu

### 3.1. Tiền xử lý ảnh

Ảnh X-quang được chuyển sang grayscale và resize về kích thước:

```text
512 × 512 × 1
```

Pipeline xử lý:

```text
Grayscale
   ↓
CLAHE
   ↓
Resize 512 × 512
   ↓
Normalize [0, 1]
   ↓
Augmentation
   ↓
Standardization
```

CLAHE được sử dụng để cải thiện độ tương phản cục bộ của ảnh.

Đối với tập training, áp dụng augmentation nhẹ:

* Rotation: `[-5°, +5°]`
* Brightness scaling: `[0.92, 1.08]`

Ảnh sau đó được standardize với:

```text
Mean = 0.5
STD  = 0.25
```

### Trực quan quá trình xử lý ảnh

![Image preprocessing](results/figures/image_preprocessing.png)

---

### 3.2. Xử lý văn bản

Báo cáo lâm sàng được xử lý và tổ chức thành các phần thông tin chính như:

* `Indication`
* `Findings`
* `Impression`

Mỗi phần được chuyển thành semantic embedding bằng:

```text
sentence-transformers/all-MiniLM-L6-v2
```

Embedding của mỗi phần có kích thước 384:

```text
Indication   → 384
Findings     → 384
Impression   → 384
                   ↓
Concatenate  → 1152
```

Sau đó vector 1152 chiều được đưa qua một projection network để đưa về không gian đặc trưng 768 chiều.

### Trực quan dữ liệu văn bản về khả năng phát hiện bệnh

![Text visualization](results/figures/text_visualization_pca.png)

---

## 4. Kiến trúc mô hình

Mô hình sử dụng kiến trúc **Multimodal Late Fusion**.

![Kiến trúc mô hình](results/figures/architecture.png)

### 4.1. Image Encoder

Image encoder được xây dựng dựa trên ý tưởng của **DenseNet**, kết hợp với các convolution ở nhiều spatial scale.

Mỗi Multi-Scale Layer gồm:

* `1×1` convolution bottleneck
* Depthwise Separable `3×3` convolution
* Depthwise Separable `5×5` convolution
* Dilated `3×3` convolution
* Dense connection

Image encoder tạo ra vector đặc trưng 768 chiều.

Hai ảnh Frontal và Lateral sử dụng **chung một Image Encoder**:

```text
Frontal X-ray ──┐
                ├── Shared Image Encoder ──→ 768
Lateral X-ray ──┘
```

---

### 4.2. Text Encoder

Báo cáo được chuyển thành embedding 1152 chiều bằng Sentence Transformer.

Sau đó được đưa qua projection network:

```text
1152
 ↓
Dense 768
 ↓
Batch Normalization
 ↓
Dropout
 ↓
Dense 768
```

Kết quả là vector text 768 chiều.

---

### 4.3. Multimodal Fusion

Ba vector đặc trưng được nối lại:

```text
Frontal image = 768
Lateral image = 768
Text          = 768
────────────────────
Fusion        = 2304
```

Sau đó được đưa qua MLP classifier:

```text
2304
 ↓
Dense 1024
 ↓
Dense 512
 ↓
Dense 256
 ↓
Dense 9 + Sigmoid
```

Sigmoid được sử dụng ở lớp cuối vì đây là bài toán **multi-label classification**.

---

## 5. Huấn luyện

### Loss Function

Do dữ liệu có sự mất cân bằng giữa các lớp, mô hình sử dụng **Binary Focal Loss**:

```text
gamma = 2.0
alpha = 0.25
```

Focal Loss giúp tập trung nhiều hơn vào các mẫu khó phân loại và giảm ảnh hưởng của các mẫu dễ.

### Training Configuration

* Optimizer: **Adam**
* Loss: **Binary Focal Loss**
* Metric: **Multi-label AUC**
* Image size: `512 × 512`
* Text embedding: `1152 → 768`
* Number of classes: `9`

---

## 6. Kết quả

### 6.1. Quá trình huấn luyện

Các biểu đồ dưới đây thể hiện sự thay đổi của Loss và AUC trong quá trình training.

![Training Loss](results\figures\training_history.png)

---

### 6.2. Kết quả trên tập Test

| Metric       |      Score |
| ------------ | ---------: |
| Macro AUC    | **0.9050** |
| Micro AUC    | **0.9647** |
| Micro F1     | **0.7860** |
| Precision    | **0.6162** |
| Recall       | **0.4211** |
| Hamming Loss | **0.0484** |

### F1-score theo từng lớp

| Disease             | F1-score |
| ------------------- | -------: |
| Cardiac Abnormality |     0.75 |
| Emphysema           |     0.57 |
| Fibrotic Change     |     0.26 |
| Hernia              |     0.00 |
| Lung Lesion         |     0.71 |
| No Finding          |     0.90 |
| Pleural Abnormality |     0.54 |
| Pneumothorax        |     0.00 |
| Pulmonary Opacity   |     0.70 |

---

### 6.3. Khả năng phát hiện bệnh

Một phần kết quả được trực quan hóa để quan sát khả năng phân biệt giữa trường hợp **có bệnh** và **không phát hiện bệnh**.

![Disease detection](results/figures/disease_detection.png)

Kết quả cho thấy mô hình có khả năng phân biệt tương đối tốt trên các lớp có số lượng mẫu đủ lớn. Các lớp hiếm như **Hernia** và **Pneumothorax** vẫn gặp nhiều khó khăn.

---

## 7. Nhận xét

Một số kết luận chính từ quá trình thực nghiệm:

* Việc kết hợp ảnh X-quang và thông tin văn bản tạo ra một mô hình đa phương thức cho bài toán dự đoán bệnh.
* Multi-Scale DenseNet cho phép image encoder khai thác đặc trưng ở nhiều spatial scale.
* Sentence Transformer cung cấp biểu diễn ngữ nghĩa cho báo cáo lâm sàng.
* Focal Loss hỗ trợ xử lý class imbalance.
* Các lớp có nhiều dữ liệu đạt kết quả tốt hơn các lớp hiếm.
* AUC tổng thể cao, tuy nhiên Recall vẫn còn thấp ở một số lớp.

Do đó, mô hình hiện tại phù hợp hơn với mục tiêu **hỗ trợ sàng lọc / hỗ trợ chẩn đoán**, không nên được xem là một hệ thống chẩn đoán độc lập.

---

## 8. Hạn chế

* Mất cân bằng dữ liệu giữa các lớp.
* Một số bệnh có rất ít mẫu.
* Recall thấp ở một số lớp thiểu số.
* Late Fusion chưa mô hình hóa trực tiếp tương tác giữa đặc trưng hình ảnh và văn bản.
* Dataset còn hạn chế về quy mô đối với các bệnh hiếm.

---

## 9. Hướng phát triển

Một số hướng phát triển tiếp theo:

* Cải thiện chiến lược xử lý class imbalance.
* Sử dụng class-aware loss hoặc dynamic class weighting.
* Thử nghiệm **Cross-Attention / Multimodal Transformer**.
* Khảo sát Vision Transformer cho image encoder.
* Cải thiện khả năng tương tác giữa image và text representation.
* Bổ sung dữ liệu cho các nhóm bệnh hiếm.

---

## 10. Cấu trúc repository

Repository được giữ ở mức tối giản, tập trung vào việc chia sẻ **quy trình xây dựng mô hình và kết quả thực nghiệm**.

```text
multimodal-chest-xray/
│
├── README.md
│
├── notebooks/
│   ├── 01_label_extraction_embedding.ipynb
│   └── 02_model_training_evaluation.ipynb
│
└── results/
    └── figures/
        ├── architecture.png
        ├── image_preprocessing.png
        ├── text_visualization.png
        ├── training_history.png
        └── disease_detection.png
```

Dataset, model weights, checkpoint và các file trung gian không được đưa vào repository.

Toàn bộ quá trình xử lý dữ liệu, huấn luyện và đánh giá được thực hiện trên **Kaggle Notebook**.
