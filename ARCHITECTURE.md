# Kiến trúc MLOps cho Telco Customer Churn

## 1. Phạm vi Phase 1

Hệ thống dự đoán churn nhị phân với **CatBoostClassifier**, nhãn `1` là churn và `0` là tiếp tục sử dụng. V1 dùng **11 đặc trưng** cho nhóm khách hàng sử dụng Internet theo [MLOps-CatBoost.md](MLOps-CatBoost.md). Kế hoạch ưu tiên nhập mô hình V1 đã huấn luyện, cùng schema, quy tắc tiền xử lý và ngưỡng phân loại chính xác. Nếu thiếu artifact, tái lập lần train gốc khi đã có dữ liệu, cách chia và cấu hình gốc.

Dữ liệu đầu vào là snapshot **hàng tháng trên Google Drive**. **Evidently AI tính PSI riêng cho 11 đặc trưng V1 với ngưỡng 0,1 mỗi cột.** MinIO lưu dữ liệu và artifacts, PostgreSQL lưu trạng thái và metadata, ZenML điều phối pipeline. Tài liệu này chốt thiết kế và cây thư mục dự kiến cho Phase 1.

## 2. Kiến trúc tổng thể

```mermaid
flowchart LR
    Drive["Google Drive · CSV theo tháng"] --> Scheduler["APScheduler · quét và tiếp nhận"]
    Scheduler --> Collect["ZenML · collection pipeline"]
    Collect --> Raw[("MinIO · raw")]
    Collect --> DB[("PostgreSQL · metadata ứng dụng")]
    Raw --> Validate["ZenML · Pandera và tiền xử lý"]
    Validate -->|Lỗi| Quarantine[("MinIO · quarantine và báo cáo chất lượng")]
    Validate -->|Đạt| Data[("MinIO · production và processed")]
    Validate --> DB
    Data --> Monitor["ZenML · chấm điểm và monitoring Evidently"]
    DVC["DVC · phiên bản train và reference"] <-->|push và pull| DVCStore[("MinIO · DVC remote")]
    DVC --> Monitor
    DVC --> Train["ZenML · CatBoost training và retraining"]
    Monitor --> Reports[("MinIO · báo cáo và số liệu monitoring")]
    Monitor --> DB
    Monitor --> Review["Kiểm tra tiêu chí retraining và nhãn"]
    Review -->|Đủ điều kiện| Train
    Train --> MLflow["MLflow Tracking và Model Registry"]
    MLflow --> Artifacts[("MinIO · model artifacts")]
    MLflow --> MLDB[("PostgreSQL · metadata MLflow")]
    MLflow -->|Phiên bản đã duyệt| API["FastAPI · Pydantic và CatBoost"]
    MLflow -->|Cùng phiên bản cho baseline và dữ liệu tháng| Monitor
    API --> DB
    CI["GitHub Actions · test, build và deploy"] --> API
```

| Thành phần | Trách nhiệm và giao diện |
|---|---|
| Google Drive API + Google API Python Client | Đọc metadata và tải CSV từ thư mục incoming đã cấu hình. |
| APScheduler | Quét định kỳ, đề xuất mỗi ngày để nhận cả tệp đến muộn. Nhận diện tệp cần đồng bộ và bàn giao cho collection pipeline. |
| ZenML | Điều phối collection, validation, training, inference theo lô, monitoring và retraining. Các bước trao đổi ID và URI dữ liệu có phiên bản. |
| Pandera + Pandas/NumPy | Kiểm tra schema và chất lượng batch, chuẩn hóa dữ liệu theo feature contract. Preprocessing dùng chung cho training, chấm điểm theo lô và API. |
| MinIO + DVC | MinIO lưu bản gốc, dữ liệu dẫn xuất và artifacts. DVC quản lý các tập dữ liệu được chọn để tái lập model và baseline. |
| PostgreSQL | Quản lý đồng bộ, trạng thái batch, prediction logs, monitoring và retraining. MLflow có database riêng trên cùng server. |
| CatBoost + Scikit-learn | CatBoostClassifier huấn luyện và chấm điểm. Scikit-learn hỗ trợ chia tập và tính metric. |
| MLflow | Theo dõi lần chạy, tham số, chỉ số và phiên bản model. Registry chỉ định bản được duyệt, MinIO lưu model artifacts. |
| Evidently AI | Tạo báo cáo data drift, prediction drift và hiệu suất khi có nhãn. |
| FastAPI + Pydantic | Xác thực request, trả xác suất và nhãn dự đoán, thông tin phiên bản, ghi log. |
| GitHub Actions + Docker Compose | Kiểm thử, build image bất biến và triển khai trên Linux VPS. |

## 3. Google Drive, tiếp nhận và validation

1. **Hợp đồng dữ liệu.** Folder incoming dùng CSV UTF-8. Tệp `churn_features_YYYY-MM.csv` cung cấp 11 đặc trưng V1 và nhãn `Churn` ngay trong cùng lô. Tên tệp xác định tháng.
2. **Truy cập và quét.** Dùng service account với quyền đọc folder nếu cấu hình chia sẻ cho phép, hoặc OAuth 2.0 với credential được quản lý trên VPS. Quét theo folder ID, xử lý phân trang và lọc tệp trong thùng rác. Ghi `fileId`, tên, MIME type, kích thước, thời điểm tạo và sửa, checksum có sẵn và thời điểm đồng bộ. [Tìm tệp Google Drive](https://developers.google.com/workspace/drive/api/guides/search-files) · [Tải nội dung tệp](https://developers.google.com/workspace/drive/api/guides/manage-downloads).
3. **Chống trùng và chịu lỗi.** `fileId` định danh tệp. Phiên bản Drive hoặc metadata giúp bỏ qua bản đã tải. Xác nhận nội dung bằng checksum của tệp, gắn `batch_id` và dùng khóa duy nhất trong PostgreSQL để tránh xử lý lặp khi có retry. Dùng retry có backoff cho lỗi tạm thời, ghi lỗi cố định để rà soát. Nếu tệp sửa trong khi tải, kiểm tra lại metadata trước khi nhận batch. Tệp sửa có nội dung mới được lưu thành bản mới. Khi nhiều bản cho cùng một tháng, chỉ công bố kết quả từ bản đã được chọn và giữ lịch sử các bản trước.
4. **Lưu raw rồi kiểm tra.** Chốt trạng thái đã tiếp nhận khi object raw và checksum đã được xác nhận. Với CSV feature, kỳ lấy từ tên tệp và Pandera kiểm tra 11 đặc trưng V1 để xuất bản chuẩn hóa. Với CSV nhãn, Pandera kiểm tra thêm ngày trong kỳ và tính duy nhất của cặp `(customer_id, snapshot_date)`. Báo cáo chất lượng ghi cả batch đạt và batch lỗi. Batch lỗi có trạng thái quarantined, ghi manifest cách ly trỏ tới raw và chi tiết lỗi. Downstream chỉ đọc batch được duyệt từ manifest.
5. **Công bố batch.** Tiền xử lý theo schema đã ghim và lưu production snapshot. Chỉ chuyển batch sang trạng thái sẵn sàng khi object và metadata đủ để chạy lại. Monitoring có thể chạy thủ công cho một kỳ cụ thể. Quá hạn nhận snapshot hoặc thiếu cỡ mẫu tạo trạng thái riêng. Tệp đến muộn được xử lý khi xuất hiện.

## 4. MinIO và PostgreSQL

```mermaid
flowchart LR
    Ops["Collection, validation và inference"] --> Datasets[("MinIO · datasets")]
    Ops --> OpsDB[("PostgreSQL · churn_ops")]
    DVC["DVC"] -->|S3-compatible remote| Datasets
    ZenML["ZenML"] -->|S3 Artifact Store riêng| ZenArtifacts[("MinIO · artifacts / zenml")]
    Tracking["MLflow Tracking và Registry"] -->|Artifact Store| ModelArtifacts[("MinIO · artifacts / experiments")]
    Tracking -->|Backend Store| TrackingDB[("PostgreSQL · mlflow")]
    Monitor["Evidently qua monitoring pipeline"] --> Reports[("MinIO · monitoring và reports")]
    Monitor --> OpsDB
```

### MinIO buckets và object prefixes

| Bucket | Prefix dự kiến | Bên ghi chính |
|---|---|---|
| `mlops-datasets` | `raw/<kind>/<period>/<batch_id>/`, `processed/`, `reference/`, `production/<period>/<batch_id>/`, `quarantine/<batch_id>/`, `dvc/` | Collection ghi raw. Validation ghi manifest cách ly và dữ liệu được duyệt. DVC quản lý nội dung remote dưới `dvc/`. |
| `mlops-artifacts` | `training/`, `evaluation/`, `experiments/`, `zenml/` | Training/evaluation ghi dữ liệu dẫn xuất cần lưu. MLflow quản lý `experiments/`. ZenML quản lý `zenml/`. |
| `mlops-monitoring` | `data-drift/<period>/<run_id>/`, `prediction-drift/<period>/<run_id>/`, `model-performance/<period>/<run_id>/` | Monitoring ghi số liệu máy đọc được và snapshot kết quả. |
| `mlops-reports` | `evidently/<period>/<run_id>/`, `data-quality/<batch_id>/`, `evaluation/<run_id>/` | Validation, monitoring và evaluation ghi báo cáo phục vụ người đọc. |

Raw bất biến và đường dẫn có `batch_id`. Validation và ZenML truyền URI khi có thể để hạn chế bản sao. Artifact CatBoost, schema, signature và ngưỡng theo phiên bản được ghi qua MLflow. Metadata trong PostgreSQL lưu URI, checksum và quan hệ để truy vết. DVC remote dùng `s3://mlops-datasets/dvc/` với endpoint MinIO. Git lưu metadata DVC, training run ghi dataset version và Git revision. Chính sách DVC ưu tiên training, reference và snapshot production đã chọn để tái lập một lần train. [DVC remote S3-compatible](https://doc.dvc.org/user-guide/data-management/remote-storage/amazon-s3).

### PostgreSQL metadata

| Nhóm bảng ứng dụng đề xuất | Khóa và thông tin chính |
|---|---|
| `drive_files`, `drive_file_versions`, `sync_attempts` | `file_id`, phiên bản/metadata Drive, checksum, tên, MIME, kích thước, thời điểm và trạng thái từng lượt đồng bộ. |
| `data_batches`, `validation_runs` | `batch_id`, khóa nguồn và checksum, loại batch, kỳ, schema version, số dòng, URI raw/processed/quarantine, trạng thái kiểm tra và URI báo cáo. |
| `prediction_logs` | ID dự đoán, ID khách hoặc khóa đối soát, kỳ, thời điểm, `batch_id` nếu có, model version, xác suất, nhãn và ngưỡng phân loại. Job chấm điểm dùng khóa duy nhất theo batch, khách, kỳ và phiên bản model. |
| `monitoring_runs` | Run ID, batch đầu vào và batch nhãn nếu có, reference version, model version, phiên bản cấu hình, kết quả tổng hợp, trạng thái và URI báo cáo. |
| `retraining_runs` | Lý do, dữ liệu và mốc thời gian, model hiện hành, MLflow run ID, phiên bản ứng viên, kết quả đánh giá và quyết định triển khai. |

Ứng dụng quản lý database `churn_ops` và migration của mình. MLflow dùng database `mlflow` với tài khoản riêng. ZenML quản lý metadata qua backend của ZenML Server, chọn backend bền vững được phiên bản ZenML hỗ trợ trong Phase 2. MinIO lưu file và step artifacts. PostgreSQL ứng dụng chỉ lưu metadata vận hành và dữ liệu dạng bảng phục vụ truy vấn. Quy trình sao lưu giữ khả năng khôi phục cả object và các bản ghi trỏ tới chúng.

## 5. Pipeline ZenML và MLflow

| Pipeline | Đầu vào → đầu ra |
|---|---|
| Collection | Metadata tệp từ APScheduler → raw object, checksum, batch ID và trạng thái đồng bộ. |
| Validation và xử lý | Raw URI + schema version → báo cáo chất lượng, manifest cách ly hoặc production snapshot được duyệt. |
| Training | Bản dữ liệu DVC đã duyệt + cấu hình → CatBoost, metrics, ngưỡng phân loại và MLflow run. |
| Inference theo lô | Batch đã duyệt + model version đã ghim cho lượt chạy → prediction logs theo khách và kỳ. |
| Monitoring | Batch hiện tại + reference + phiên bản model + nhãn nếu có → kết quả Evidently, báo cáo và cảnh báo. |
| Retraining | Yêu cầu đủ điều kiện + dữ liệu có nhãn → kết quả so sánh với model hiện hành và ứng viên nếu đạt tiêu chí. |

ZenML dùng S3 Artifact Store trỏ riêng tới MinIO, với quyền truy cập giới hạn. Step phụ thuộc nguồn thay đổi như quét tệp hoặc ghi trạng thái phải luôn kiểm tra phiên bản đầu vào và xử lý idempotent. Step thuần có thể tái sử dụng kết quả theo phiên bản dữ liệu, schema và cấu hình. [ZenML Artifact Store cho MinIO](https://docs.zenml.io/stacks/stack-components/artifact-stores/minio).

MLflow Tracking dùng PostgreSQL cho backend và `s3://mlops-artifacts/experiments/` cho artifacts qua endpoint MinIO. Đề xuất để Tracking Server phục vụ artifacts, giúp FastAPI tải qua MLflow. Mỗi run ghi dữ liệu DVC, Git revision, schema, siêu tham số, seed, chu kỳ dữ liệu, Accuracy, Precision, Recall, F1, ROC-AUC, AP và confusion matrix. Với V1 có sẵn, ghi nguồn gốc metrics và kết quả kiểm tra model khi nhập. [MLflow artifact store](https://mlflow.org/docs/latest/self-hosting/architecture/artifact-store/) · [MLflow backend store](https://mlflow.org/docs/latest/tracking/backend-stores/).

```mermaid
flowchart LR
    Dataset["Dataset DVC được duyệt"] --> Checks["Pandera và tiền xử lý dùng chung"]
    Checks --> Split["Chia train, validation và test theo thời gian khi có lịch sử"]
    Split --> Fit["CatBoostClassifier"]
    Fit --> Metrics["Chọn ngưỡng trên validation và đánh giá trên test"]
    Metrics --> Log["MLflow Tracking"]
    Log --> Gate{"Đạt tiêu chí đăng ký?"}
    Gate -->|Có| Registry["Đăng ký phiên bản ứng viên"]
    Gate -->|Không| History["Lưu lần chạy và kết quả"]
```

FastAPI chạy liên tục. Khi khởi động, API phân giải alias `production` thành model version cụ thể. Khi alias chưa có, API dùng phiên bản ghim trong cấu hình. API cung cấp `GET /health`, `POST /predict`, `GET /model-info` và `GET /model-version`. Đầu vào qua Pydantic và tiền xử lý dùng chung. Kết quả gồm xác suất, nhãn, thời điểm và phiên bản thực sự phục vụ, đồng thời được ghi vào PostgreSQL. Lệnh promotion xác minh phê duyệt gắn với đúng artifact, rồi lưu phiên bản trước khi đổi alias. Smoke thất bại kích hoạt khôi phục alias, khởi động lại API và kiểm tra lại dự đoán. [Lệnh promotion và khôi phục](README.md#phê-duyệt-và-promotion).

## 6. Monitoring theo tháng và retraining

```mermaid
flowchart TD
    Batch["Snapshot tháng đã duyệt"] --> Compare["Evidently · PSI từng đặc trưng"]
    Ref["Reference V1 · cùng cohort và preprocessing"] --> Compare
    Compare --> Output["MinIO · báo cáo HTML và số liệu JSON"]
    Batch --> Score["Chấm điểm batch bằng phiên bản model đã ghim"]
    Ref --> Score
    Score --> Prediction["PSI xác suất churn và phân phối nhãn dự đoán"]
    Prediction --> Output
    Batch --> Labels["Churn quan sát trong cùng lô"]
    Labels --> Performance["So sánh nhãn thật và dự đoán theo từng dòng"]
    Score --> Performance
    Performance --> Output
    Output --> History["PostgreSQL · lịch sử và trạng thái cảnh báo"]
    History --> Trigger["Rà soát điều kiện retraining"]
```

| Nội dung | Thiết kế |
|---|---|
| Reference feature drift | Dùng tập train V1 sau tiền xử lý, với cùng quy tắc lọc khách sử dụng Internet. Ghim version DVC, schema và cấu hình PSI. Baseline cố định qua các tháng của V1. Khi đổi model hoặc schema, đăng ký baseline tương ứng và ghi dấu mốc thay đổi. |
| Data drift | Cấu hình tường minh `psi` cho đúng **11 đặc trưng V1**, khai báo kiểu số và phân loại theo schema. **PSI ≥ 0,1** đánh dấu drift từng cột. Mã khách, thời gian, nhãn và xác suất nằm ngoài phép tính PSI của 11 đặc trưng. [Cấu hình data drift trong Evidently](https://docs.evidentlyai.com/metrics/customize_data_drift). |
| Quy tắc cảnh báo | Đề xuất MVP cảnh báo khi ít nhất **1 trong 11** cột chạm ngưỡng, đồng thời lưu số cột drift, tỷ lệ, PSI từng cột và cỡ mẫu. Dùng ngưỡng trên giá trị chưa làm tròn. Batch thiếu dữ liệu hoặc cột không tính được có trạng thái riêng và lý do. Giữ kết quả theo batch, reference và phiên bản cấu hình để chạy lại và chống gửi cảnh báo trùng. |
| Prediction drift | Chấm điểm reference và lô tháng bằng cùng một model version. So sánh PSI cho xác suất churn và theo dõi tỷ lệ nhãn dự đoán. Ghi nhận thay đổi phiên bản model khi đối chiếu các tháng. |
| Hiệu suất có nhãn | So sánh dự đoán từ model đã ghim với `Churn` cùng dòng trong lô. Ghi AP, ROC-AUC, Accuracy, F1, Precision, Recall và confusion matrix trong JSON. |
| Truy vết báo cáo | Metadata nối run ID, kỳ, batch ID, schema, reference, model version và URI báo cáo. Ghi yêu cầu retraining theo batch khi một đặc trưng có PSI lớn hơn 0,1 và cohort có cả hai lớp. |

```mermaid
flowchart LR
    Signal["Drift, suy giảm hiệu suất, lịch hoặc yêu cầu rà soát"] --> Eligibility{"Đủ nhãn, chất lượng và độ đại diện?"}
    Eligibility -->|Chưa đủ| Wait["Ghi lý do và chờ dữ liệu"]
    Eligibility -->|Đạt| Snapshot["DVC · lưu CSV đã chuẩn hóa vào MinIO"]
    Snapshot -->|Đã lưu| Train["ZenML · huấn luyện CatBoost"]
    Train --> Compare["So sánh ứng viên và model hiện hành trên cùng test holdout"]
    Compare --> Gate{"Đạt tiêu chí so sánh?"}
    Gate -->|Không| Keep["Lưu kết quả đánh giá"]
    Gate -->|Có| Staging["Kiểm thử API và rollback trong môi trường cách ly"]
    Staging --> Approve{"Đủ tiêu chí phê duyệt?"}
    Approve -->|Có| Rollout["Ghi đủ điều kiện promotion"]
    Approve -->|Chưa| Hold["Ghi lý do và giữ phiên bản hiện hành"]
```

Tải tệp kích hoạt tiếp nhận và xử lý dữ liệu. Phase 8 lấy một lượt monitoring đã yêu cầu retraining, đẩy đúng CSV đã chuẩn hóa và có nhãn vào DVC trước khi huấn luyện, rồi ghi con trỏ và checksum trong MLflow và `retraining_runs`. Với lô tháng đơn lẻ, tập test chung chỉ lấy bộ đặc trưng V1 chưa thấy khi train hoặc chọn ngưỡng. Chia theo nhóm bộ đặc trưng nhằm giữ các dòng trùng trong cùng một phần. Chọn ngưỡng ứng viên trên validation. Tiêu chí phê duyệt yêu cầu AP tăng có bằng chứng trên test chung, Recall và Precision ít nhất bằng phiên bản hiện hành, đồng thời đạt kiểm tra artifact, API và rollback. [Tiêu chí phê duyệt Phase 8](README.md#tiêu-chí-phê-duyệt-phase-8)

## 7. Cây thư mục dự kiến

```text
churn_mlops/
├── ARCHITECTURE.md
├── MLOps-CatBoost.md
├── README.md
├── pyproject.toml
├── .env.example
├── .gitignore
├── .dvc/
│   └── config
├── dvc.yaml
├── configs/
│   ├── google_drive.yaml
│   ├── data.yaml
│   ├── schema_v1.json
│   ├── model.yaml
│   ├── storage.yaml
│   ├── monitoring.yaml
│   └── retraining.yaml
├── src/
│   └── churn_mlops/
│       ├── data_collection/
│       │   ├── google_drive.py
│       │   ├── ingestion.py
│       │   └── scheduler.py
│       ├── data/
│       │   ├── validation.py
│       │   ├── preprocessing.py
│       │   ├── feature_engineering.py
│       │   └── splitting.py
│       ├── storage/
│       │   ├── minio_client.py
│       │   ├── datasets.py
│       │   └── metadata.py
│       ├── model/
│       │   ├── train.py
│       │   ├── evaluate.py
│       │   ├── predict.py
│       │   └── registry.py
│       ├── pipelines/
│       │   ├── collection.py
│       │   ├── validation.py
│       │   ├── training.py
│       │   ├── inference.py
│       │   ├── monitoring.py
│       │   └── retraining.py
│       ├── monitoring/
│       │   ├── data_drift.py
│       │   ├── prediction_drift.py
│       │   ├── performance.py
│       │   ├── reports.py
│       │   └── alerts.py
│       └── api/
│           ├── main.py
│           ├── schemas.py
│           └── routes.py
├── infrastructure/
│   ├── compose.yaml
│   ├── Dockerfile
│   ├── minio/
│   ├── postgres/
│   │   └── migrations/
│   ├── mlflow/
│   └── zenml/
├── .github/
│   └── workflows/
├── scripts/
├── tests/
│   ├── fixtures/
│   ├── unit/
│   ├── integration/
│   └── pipeline/
└── docs/
```

- `src/churn_mlops/` là package dùng chung cho worker, API và CLI. `data_collection/` phụ trách biên Google Drive và lịch quét, `data/` nắm hợp đồng dữ liệu, `storage/` quản lý truy cập object và metadata, `model/` quản lý logic CatBoost và giao tiếp MLflow.
- `pipelines/` nối các bước ZenML. `monitoring/` nắm phép đo, báo cáo và cảnh báo. `api/` nắm giao diện HTTP và dùng chung giới hạn schema, tiền xử lý và chấm điểm với pipeline.
- `configs/` chứa cấu hình được review và version hóa. Folder ID, credential, endpoint theo môi trường và DSN đến từ secrets hoặc biến môi trường. `.env.example` liệt kê tên biến và giá trị mẫu an toàn.
- `infrastructure/` chứa Docker, Compose, provisioning và migration. `.github/workflows/` chứa CI/CD. `scripts/` là điểm gọi thủ công cùng pipeline. `tests/` chứa unit, integration và kiểm thử pipeline với fixture nhỏ giả lập. `docs/` chứa hướng dẫn vận hành, backup và khôi phục.
- `pyproject.toml` quản lý dependency và cấu hình công cụ Python. `.dvc/config` giữ cấu hình remote công khai, còn `dvc.yaml` và các tệp theo dõi DVC mô tả dữ liệu hoặc bước tái lập đã chọn. Local workspace phục vụ cache DVC và tệp tạm. Dữ liệu thật, model, báo cáo sinh ra và secrets được loại khỏi Git.

## 8. Hạ tầng, triển khai và vận hành

Một Linux VPS chạy Docker Compose, gồm **FastAPI**, **collection scheduler**, **pipeline worker với ZenML**, **ZenML Server**, **MLflow**, **PostgreSQL** và **MinIO**. Đề xuất chạy pipeline trên worker CPU cùng VPS trong giai đoạn đầu. API phục vụ dự đoán đồng bộ, pipeline thực hiện inference theo lô. Giới hạn CPU/RAM và số lượt chạy đồng thời của worker để API còn tài nguyên khi training. Scheduler chạy một instance, PostgreSQL vẫn bảo vệ quy trình nhận batch khi có retry hay chạy tay.

FastAPI đi qua reverse proxy HTTPS. Database, các giao diện quản trị và kết nối object storage nằm trên mạng nội bộ hoặc kênh quản trị được kiểm soát. Dùng tài khoản dịch vụ và quyền theo bucket/prefix. Cài health checks, restart policy, volume bền vững riêng cho MinIO và PostgreSQL. Log có cấu trúc theo file ID, batch ID, pipeline run ID và model version. Hạn chế ghi thông tin khách hàng vào log vận hành.

GitHub Actions chạy kiểm tra chất lượng, unit tests, integration tests và kiểm thử pipeline. Image được gắn commit và triển khai bằng tag bất biến hoặc digest. Deployment thực hiện smoke test và kiểm tra phiên bản thực sự phục vụ. Backup MinIO và PostgreSQL ra vị trí ngoài VPS, sau đó diễn tập khôi phục một batch, một báo cáo và một model đã duyệt từ các bản backup liên quan.

## 9. Rủi ro kỹ thuật và cách kiểm chứng

| Rủi ro | Thiết kế và tiêu chí kiểm chứng |
|---|---|
| Tệp đến muộn, đổi nội dung, retry sau khi ghi raw | Dùng file ID, phiên bản và checksum. Kiểm thử tệp trùng tên, upload trễ, sửa nội dung và khôi phục từ trạng thái sau khi ghi object. |
| PSI nhiễu ở lô nhỏ hoặc nhiều giá trị thiếu | Chốt cỡ mẫu tối thiểu và quy tắc dữ liệu thiếu. Ghim phiên bản Evidently và kiểm thử lô ổn định, lô drift, giá trị thiếu, nhóm categorical mới và biên PSI 0,1. |
| Ghép nhãn sai hoặc rò rỉ theo thời gian | Ghim kỳ quan sát, horizon và model version. Test khóa ghép và mốc chia thời gian. Giữ riêng các tháng giả lập khi đọc kết quả đánh giá. |
| Phiên bản stack hoặc cấu hình S3 không tương thích | Ghim phiên bản và kiểm tra riêng đường ghi/đọc của DVC, MLflow và ZenML với MinIO. Kiểm tra cả dependency của client và worker trước khi tích hợp. |
| Trạng thái sai lệch giữa MinIO và PostgreSQL | Xuất bản manifest sau khi xác nhận object và checksum. Khi retry, đối soát object với trạng thái batch trước khi tiếp tục. |
| Một VPS hỏng hoặc quá tải | Giới hạn worker, tách volume, sao lưu ngoài máy chủ và kiểm chứng khôi phục. Kiểm tra API dưới tải khi theo dõi hoặc huấn luyện. |

Các đầu vào cần xác nhận khi chuyển sang triển khai gồm quyền truy cập folder Drive, tài sản V1 và dataset train gốc, schema thực tế của 11 đặc trưng, thời hạn nhận từng kỳ, cỡ mẫu tối thiểu, kênh cảnh báo và tiêu chí chấp nhận ứng viên. Phiên bản và cấu hình backend ZenML được kiểm chứng trong Phase 2.

## 10. Lộ trình thực hiện

| Phase | Bàn giao và điều kiện hoàn thành |
|---|---|
| **1. Thiết kế** | Sơ đồ, luồng dữ liệu, trách nhiệm, MinIO/PostgreSQL, pipeline ZenML, MLflow, monitoring, retraining, cây thư mục và các quyết định cần xác nhận. |
| 2. Khởi tạo hạ tầng | Thiết lập môi trường Python và Compose. Kiểm tra kết nối PostgreSQL, MinIO, MLflow và ZenML, volume bền vững và quyền ghi/đọc object. |
| 3. Thu thập Drive | Tích hợp Drive và APScheduler. Kiểm tra tệp mới/sửa, chống trùng, retry và lịch sử đồng bộ. |
| 4. Validation và lưu trữ | Pandera, báo cáo chất lượng, cách ly, production snapshot và DVC remote. Kiểm tra khôi phục đúng phiên bản dataset. |
| 5. Training | Nhập hoặc tái lập V1, xây dựng training CatBoost và kiểm tra truy vết đến dữ liệu và Registry. |
| 6. Serving | FastAPI tải phiên bản đã duyệt, ghi log PostgreSQL và kiểm chứng xác suất với model gốc. |
| 7. Monitoring | Chạy luồng tháng với PSI 0,1 trên 11 đặc trưng, prediction drift, cập nhật hiệu suất khi nhãn về và lưu báo cáo. |
| 8. Retraining | Kiểm tra điều kiện dữ liệu, so sánh model, phê duyệt và thử promotion/rollback. |
| 9. CI/CD và VPS | Chạy kiểm thử tự động, deploy Compose, kiểm tra HTTPS, secrets, backup, restore và luồng end-to-end. |

Điểm chốt Phase 1 là duyệt thiết kế trước khi khởi tạo hạ tầng ở Phase 2.
