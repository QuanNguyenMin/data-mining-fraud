# Phát hiện gian lận trong giao dịch thẻ tín dụng

Đồ án môn **Data Mining** về bài toán phân loại giao dịch thẻ tín dụng có khả năng gian lận. Dữ liệu sử dụng là [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) trên Kaggle.

Sản phẩm của đồ án gồm:

- Quy trình khám phá và tiền xử lý dữ liệu.
- So sánh các mô hình Logistic Regression, Random Forest, LightGBM và Isolation Forest.
- Đánh giá bằng PR-AUC, ROC-AUC, Precision, Recall và F1-score.
- Ứng dụng Streamlit cho phép tải file CSV và dự đoán giao dịch.

## 1. Yêu cầu môi trường

- Python 3.10 trở lên.
- Git (tùy chọn, nếu tải project bằng Git).
- Khoảng trống ổ đĩa đủ để lưu bộ dữ liệu IEEE-CIS và các file mô hình.

## 2. Cài đặt project

Mở PowerShell hoặc Terminal tại thư mục gốc của project:

~~~powershell
git clone <URL_REPOSITORY>
cd data-mining-fraud
~~~

Khuyến nghị tạo môi trường ảo:

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
~~~

Nếu PowerShell không cho phép kích hoạt script, có thể dùng Command Prompt:

~~~bat
.venv\Scripts\activate.bat
~~~

## 3. Chuẩn bị dữ liệu

Tải bộ dữ liệu IEEE-CIS Fraud Detection từ Kaggle và đặt hai file sau vào thư mục data/raw/:

~~~text
data/raw/train_transaction.csv
data/raw/train_identity.csv
~~~

Hai file được nối bằng khóa TransactionID bằng phép left join, nhờ đó giữ lại toàn bộ giao dịch trong train_transaction.csv. Cột mục tiêu là isFraud với:

- 0: giao dịch bình thường.
- 1: giao dịch gian lận.

Không đưa dữ liệu gốc lên Git vì các file CSV có dung lượng lớn.

## 4. Quy trình xử lý dữ liệu và mô hình

1. Đọc và nối train_transaction.csv với train_identity.csv.
2. Sắp xếp theo TransactionDT và chia train/validation/test theo thời gian với tỷ lệ 70%/15%/15%, hạn chế data leakage từ tương lai.
3. Phân tích tỷ lệ thiếu, giữ tín hiệu thiếu có ích và loại bỏ nhóm cột nhiễu.
4. Điền giá trị thiếu bằng thống kê học từ tập train, mã hóa biến phân loại và tạo đặc trưng tần suất.
5. Huấn luyện Logistic Regression, Random Forest, LightGBM và Isolation Forest.
6. Chọn threshold trên validation bằng Youden's J, sau đó giữ cố định threshold để đánh giá trên test.

Các notebook nằm trong notebooks/:

| Notebook | Nội dung |
|---|---|
| 01_eda.ipynb | Khám phá dữ liệu và phân tích giá trị thiếu |
| 02_preprocessing.ipynb | Tiền xử lý, chia tập và tạo đặc trưng |
| 03_modeling.ipynb | Huấn luyện và so sánh mô hình |
| 04_evaluation.ipynb | Đánh giá, chọn threshold và vẽ biểu đồ |

## 5. Kết quả trên tập test

Kết quả được lưu trong reports/evaluation_metrics.csv. Random Forest cho PR-AUC cao nhất:

| Mô hình | PR-AUC | ROC-AUC | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.477417 | 0.879071 | 0.151398 | 0.746675 | 0.251750 |
| LightGBM | 0.268961 | 0.835265 | 0.122458 | 0.718780 | 0.209264 |
| Logistic Regression | 0.169715 | 0.814797 | 0.121442 | 0.660071 | 0.205141 |
| Isolation Forest | 0.110735 | 0.777458 | 0.094811 | 0.672073 | 0.166179 |

Do dữ liệu mất cân bằng, PR-AUC, Precision, Recall và F1-score được ưu tiên thay vì chỉ dựa vào Accuracy. Biểu đồ nằm trong reports/figures/.

## 6. Chạy ứng dụng Streamlit

Project đã cung cấp sẵn:

~~~text
reports/fraud_model.joblib
reports/preprocessing.joblib
~~~

Từ thư mục gốc, chạy:

~~~powershell
streamlit run app.py
~~~

Mở http://localhost:8501 nếu trình duyệt không tự mở.

### Cách sử dụng

1. Nhấn **Browse files** và chọn file .csv.
2. Chọn số dòng tối đa cần xử lý ở thanh bên (mặc định 10.000).
3. Nhấn **Chạy dự đoán**.
4. Xem thống kê và bảng kết quả.
5. Nhấn **Tải kết quả CSV** để tải kết quả.

File đầu vào có thể là dữ liệu thô hoặc dữ liệu đã tiền xử lý. Kết quả gồm:

| Cột | Ý nghĩa |
|---|---|
| TransactionID | Mã giao dịch nếu có trong file đầu vào |
| fraud_probability | Xác suất gian lận |
| threshold | Ngưỡng phân loại |
| prediction | Fraud hoặc Normal |
| model | Tên mô hình |

## 7. Chạy dự đoán bằng dòng lệnh

~~~powershell
python -m src.predict --input data/processed/test_clean.csv --output reports/predictions_cli.csv
~~~

Chạy nhanh trên 1.000 dòng đầu:

~~~powershell
python -m src.predict --input data/processed/test_clean.csv --limit 1000
~~~

## 8. Tái tạo artifact tiền xử lý

Nếu muốn tạo lại artifact từ dữ liệu gốc:

~~~powershell
python -m src.save_preprocessing_artifact --raw-dir data/raw --output reports/preprocessing.joblib
~~~

Sau khi thay đổi tiền xử lý hoặc huấn luyện lại model, cần lưu lại cả fraud_model.joblib và preprocessing.joblib để hai artifact có cùng schema đặc trưng.

## 9. Cấu trúc thư mục

~~~text
data-mining-fraud/
├── app.py                         # Giao diện Streamlit
├── requirements.txt               # Thư viện Python
├── README.md
├── data/
│   ├── raw/                       # Dữ liệu Kaggle, không commit
│   └── processed/                 # Dữ liệu sau tiền xử lý
├── src/
│   ├── load_data.py               # Đọc, nối và chia dữ liệu
│   ├── preprocessing.py           # Tiền xử lý và tạo đặc trưng
│   ├── models.py                  # Huấn luyện mô hình
│   ├── evaluate.py                # Metric và biểu đồ
│   ├── predict.py                 # Dự đoán CLI và cho app
│   └── save_preprocessing_artifact.py
├── notebooks/                     # Các bước thực nghiệm
└── reports/
    ├── fraud_model.joblib         # Model đã huấn luyện
    ├── preprocessing.joblib       # Trạng thái tiền xử lý
    ├── evaluation_metrics.csv     # Kết quả đánh giá
    └── figures/                   # Biểu đồ PR và ROC
~~~

## 10. Xử lý lỗi thường gặp

- **Không tìm thấy artifact:** kiểm tra reports/fraud_model.joblib và reports/preprocessing.joblib, rồi chạy từ thư mục gốc.
- **Không đọc được CSV:** kiểm tra file có đuôi .csv, đúng định dạng và không rỗng.
- **Thiếu package:** kích hoạt .venv rồi chạy lại pip install -r requirements.txt.
- **Thiếu dữ liệu khi tái tạo pipeline:** kiểm tra train_transaction.csv và train_identity.csv trong data/raw/.
- **Streamlit không mở trình duyệt:** truy cập thủ công http://localhost:8501.

## 11. Hạn chế

- Dữ liệu gian lận mất cân bằng nên Precision còn hạn chế; threshold cần được điều chỉnh theo chi phí của false positive và false negative trong thực tế.
- Nếu thay đổi cách tiền xử lý, cần huấn luyện và lưu lại cả model lẫn preprocessing artifact.
- Đây là mô hình phục vụ mục đích học tập, chưa nên dùng trực tiếp cho quyết định tài chính thực tế nếu chưa kiểm định thêm.
