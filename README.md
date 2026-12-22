# Customer Churn MLOps

Dự án dự đoán churn bằng CatBoost. [ARCHITECTURE.md](ARCHITECTURE.md) mô tả các pipeline và lộ trình. Phase 2 chuẩn bị package Python, credential cục bộ và các dịch vụ hạ tầng.

## Khởi động Phase 2

Yêu cầu Python 3.11 hoặc 3.12 và Docker Engine đang chạy với Docker Compose v2 trở lên. Image ZenML Server được ghim ở kiến trúc Linux amd64, nên Docker Desktop trên Apple Silicon chạy dịch vụ đó qua giả lập. Chạy các lệnh từ thư mục gốc dự án.

```sh
python3.11 -m venv .venv
.venv/bin/python scripts/init_local_env.py
.venv/bin/python -m pip install -e .
docker compose --env-file .env -f infrastructure/compose.yaml config --quiet
docker compose --env-file .env -f infrastructure/compose.yaml up -d --build --wait postgres minio mlflow zenml
docker compose --env-file .env -f infrastructure/compose.yaml build zenml-init
docker compose --env-file .env -f infrastructure/compose.yaml run --rm smoke
docker compose --env-file .env -f infrastructure/compose.yaml ps -a
```

Lệnh tạo `.env` sinh credential cục bộ và giữ nguyên tệp nếu đã có. `.env.example` liệt kê các biến và cổng. Khi đổi port, dùng cổng tương ứng để mở giao diện.

| Dịch vụ | Địa chỉ mặc định | Lưu trữ |
|---|---|---|
| MinIO | S3 API `http://127.0.0.1:9000`, Console `http://127.0.0.1:9001` | Named volume `minio_data`. `minio-init` tạo 4 bucket và quyền ghi theo prefix cho MLflow và ZenML. |
| PostgreSQL | `postgres:5432` trong mạng Compose | Named volume `postgres_data`, database `churn_ops` và `mlflow` với role riêng. |
| MLflow | `http://127.0.0.1:5500` | Metadata trên PostgreSQL, artifact qua proxy của MLflow đến `mlops-artifacts/experiments/`. |
| ZenML | `http://127.0.0.1:8080` | Metadata SQLite trong named volume `zenml_data`, artifact trên `mlops-artifacts/zenml/`. |

Đăng nhập ZenML với tài khoản `admin` và `ZENML_ADMIN_PASSWORD` trong `.env`. Console MinIO dùng `MINIO_ROOT_USER` và `MINIO_ROOT_PASSWORD`. Port host được bind vào loopback. Bản MinIO Community được build từ tag mã nguồn upstream vì upstream phân phối bản này qua mã nguồn. [MinIO upstream release](https://github.com/minio/minio/releases/tag/RELEASE.2025-10-15T17-29-55Z) · [ZenML Docker deployment](https://docs.zenml.io/deploying-zenml/deploying-zenml/deploy-with-docker).

## Kiểm tra kết nối

- `minio-init` phải hoàn thành với exit code 0 sau khi tạo bucket và quyền.
- `zenml-init` đăng ký stack `churn-local` qua ZenML Server và kiểm tra ghi, đọc, xóa một object tổng hợp qua artifact store của stack.
- `smoke` kiểm tra PostgreSQL qua role ứng dụng, ghi và đọc tham số MLflow, tải lên và tải xuống artifact thông qua MLflow, và kiểm tra ZenML qua mạng Compose. Lượt kiểm tra để lại một run thử trong experiment `phase-2-smoke`.

```sh
docker compose --env-file .env -f infrastructure/compose.yaml logs minio-init zenml-init
docker compose --env-file .env -f infrastructure/compose.yaml logs postgres minio mlflow zenml
```

Dừng stack và giữ các named volume.

```sh
docker compose --env-file .env -f infrastructure/compose.yaml down
```

Credential bootstrap PostgreSQL và ZenML được áp dụng khi các volume tương ứng được khởi tạo lần đầu. Khi đã có dữ liệu, đổi credential qua cơ chế quản trị của dịch vụ rồi đồng bộ cấu hình ứng dụng.

## Phase 3 · Đồng bộ Google Drive

Collector quét một thư mục Google Drive khi khởi động, sau đó theo lịch APScheduler. Mặc định quét mỗi 1.440 phút để nhận cả file tải lên muộn. **Kỳ dữ liệu là tháng trong tên tệp**, độc lập với lịch quét. Quy ước là `churn_features_YYYY-MM.csv` và `churn_labels_YYYY-MM.csv` với tháng từ 01 đến 12. Upload CSV vào thư mục incoming bằng đúng tên này.

### Kết nối Drive

Bật Google Drive API cho dự án Google Cloud. Cấp quyền xem thư mục incoming cho service account, hoặc dùng tệp OAuth authorized-user có refresh token và scope `drive.readonly`. Đặt tệp credential bên ngoài repo. Đặt các biến sau trong `.env` đã tạo ở Phase 2.

| Biến | Giá trị |
|---|---|
| `GOOGLE_DRIVE_FOLDER_ID` | ID thư mục incoming lấy từ URL Google Drive. |
| `GOOGLE_DRIVE_CREDENTIALS_FILE` | Đường dẫn tuyệt đối trên máy tới tệp JSON credential. Docker mount tệp ở chế độ chỉ đọc. |
| `GOOGLE_DRIVE_AUTH` | `service_account` mặc định, hoặc `oauth` cho credential authorized-user. |
| `GOOGLE_DRIVE_SHARED_DRIVE_ID` | Điền ID Shared Drive nếu folder thuộc Shared Drive và cần quét theo corpus đó. |
| `DRIVE_SCAN_INTERVAL_MINUTES` | Số phút giữa hai lần quét, mặc định 1440. |

[Google Drive API · tìm tệp](https://developers.google.com/workspace/drive/api/guides/search-files) · [Tải nội dung tệp](https://developers.google.com/workspace/drive/api/guides/manage-downloads).

### Chạy và kiểm tra

```sh
docker compose --env-file .env -f infrastructure/compose.yaml build collector
docker compose --env-file .env -f infrastructure/compose.yaml run --rm collector --once
docker compose --env-file .env -f infrastructure/compose.yaml --profile drive up -d collector
docker compose --env-file .env -f infrastructure/compose.yaml logs -f collector
```

Chọn `--once` để chạy thử theo yêu cầu, hoặc bật `collector` để chạy theo lịch. CLI tự áp dụng migration Phase 3 cho database `churn_ops`. Có thể áp dụng migration riêng bằng `run --rm collector --migrate`. Khi tải lỗi, Drive API client retry lỗi tạm thời và collector tiếp tục với tệp khác. Lượt tiếp theo xử lý lại các tệp lỗi. Khóa PostgreSQL bảo đảm chỉ một collector ghi vào spool tại một thời điểm.

Collector định danh tệp bằng `fileId`, tận dụng checksum hoặc version trên Drive để bỏ qua bản đã tải, và tính SHA-256 cho nội dung nhận được. Mỗi bản đã đồng bộ được ghi ở `<kind>/<YYYY-MM>/<hash-file-id>/<sha256>.csv` trong volume `drive_spool`. Hai tệp trùng tên được theo dõi theo từng ID. Bản nội dung cũ vẫn giữ trong spool khi tệp được sửa. Collector kiểm tra lại metadata sau khi tải và để tệp thay đổi giữa chừng cho lượt quét tiếp theo. Phase 4 sẽ đưa dữ liệu từ spool sang MinIO, kiểm tra schema và xử lý cách ly.

Xem lịch sử đồng bộ trong PostgreSQL.

```sh
docker compose --env-file .env -f infrastructure/compose.yaml exec -T postgres \
  psql -U postgres -d churn_ops -c \
  "SELECT attempt_id, file_id, period, status, error, finished_at FROM drive_sync_attempts ORDER BY attempt_id DESC LIMIT 20;"
```

Kiểm thử với transport Google Drive giả lập và PostgreSQL thật. Integration test tạo schema tạm riêng trong database ứng dụng, rồi dọn schema đó khi kết thúc.

```sh
docker compose --env-file .env -f infrastructure/compose.yaml run --rm \
  -e DRIVE_TEST_POSTGRES=1 -v "$PWD/tests:/tests:ro" --entrypoint sh collector \
  -c 'python -m unittest discover -s /tests/unit -p test_google_drive.py -v && python -m unittest discover -s /tests/integration -p test_drive_ingestion.py -v'
```

## Phase 4 · Kiểm tra chất lượng và phiên bản dữ liệu

File Telco gốc nằm trong `data/raw/training/`. Lệnh training kiểm tra 21 cột gốc bằng Pandera, giữ nhãn `Churn` và chuẩn hóa kiểu số. `TotalCharges` được phép trống ở khách có tenure bằng 0. Toàn bộ dữ liệu đủ điều kiện được duyệt để làm nguồn phân tích. Lọc nhóm khách dùng Internet, chia tập và chọn 11 đặc trưng thuộc pha huấn luyện.

```sh
docker compose --env-file .env -f infrastructure/compose.yaml build data
docker compose --env-file .env -f infrastructure/compose.yaml run --rm data \
  training data/raw/training/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

Dùng đường dẫn `DVC input` do lệnh in ra. Với bản Telco đã được nạp ở Phase 4, đường dẫn là `data/versioned/training/telco-3281639149f21b9a.csv`.

```sh
docker compose --env-file .env -f infrastructure/compose.yaml run --rm --entrypoint dvc data \
  add data/versioned/training/telco-3281639149f21b9a.csv
docker compose --env-file .env -f infrastructure/compose.yaml run --rm --entrypoint dvc data \
  push data/versioned/training/telco-3281639149f21b9a.csv.dvc
```

Pointer `.dvc` trong `data/versioned/` ghi mã nội dung. Có thể dùng `dvc pull <pointer>.dvc` qua cùng service để phục hồi file. Remote là `s3://mlops-datasets/dvc` trên MinIO. Workspace hiện dùng `no_scm`; Git có thể quản lý pointer và cấu hình remote khi repo được khởi tạo. `.env` cần `CHURN_DATA_ACCESS_KEY`, `CHURN_DATA_SECRET_KEY`, `DVC_ACCESS_KEY` và `DVC_SECRET_KEY`. Với `.env` có sẵn từ phase cũ, thêm các biến này theo `.env.example` và cấp secret riêng cho hai tài khoản.

### Xử lý lô đã tải từ Drive

```sh
docker compose --env-file .env -f infrastructure/compose.yaml run --rm data staged --kind labels
docker compose --env-file .env -f infrastructure/compose.yaml run --rm data staged --kind features
```

CSV `churn_features_YYYY-MM.csv` cần đủ 11 đặc trưng V1. Thêm cột `Churn` ngay trong cùng tệp để đánh giá hiệu suất và xét retraining. Pandera chấp nhận `Yes`/`No` hoặc `1`/`0`, chuẩn hóa nhãn thành `1`/`0` và giữ nhãn cùng 11 đặc trưng. Nếu có cột `Churn`, mọi dòng phải có nhãn hợp lệ. Tháng lấy từ tên tệp. `TotalCharges` được phép trống khi `tenure` bằng 0 và được điền 0 khi chuẩn bị đầu vào Evidently.

CSV nhãn tháng dùng `customer_id`, `snapshot_date`, `Churn` (0 hoặc 1) và `label_source` tùy chọn (`actual` hoặc `synthetic`). Pandera kiểm tra ngày thuộc tháng trong tên tệp và cặp `(customer_id, snapshot_date)` duy nhất.

MinIO lưu nội dung gốc ở `mlops-datasets/raw/`, bản hợp lệ ở `processed/`, manifest lô lỗi ở `quarantine/` và báo cáo chất lượng ở `mlops-reports/data-quality/`. PostgreSQL lưu linkage và trạng thái trong `data_batches`. Chỉ các tập được chọn để tái lập huấn luyện hoặc làm reference mới đưa vào DVC. Snapshot vận hành của mỗi lượt nhận giữ lịch sử theo batch.

Kiểm thử Pandera và MinIO/PostgreSQL bằng fixture tổng hợp. Test tích hợp dọn những bản ghi và object thử mà nó tạo ra.

```sh
docker compose --env-file .env -f infrastructure/compose.yaml run --rm \
  -e DATA_TEST_SERVICES=1 -v "$PWD/tests:/tests:ro" --entrypoint sh data \
  -c 'python -m unittest discover -s /tests/unit -p test_data_validation.py -v && python -m unittest discover -s /tests/integration -p test_dataset_publishing.py -v'
```

## Phase 5 · Huấn luyện CatBoost V1

`configs/model_v1.json` ghim pointer DVC và SHA-256 của tập Telco đã qua Pandera. Pipeline kéo dữ liệu từ MinIO vào cache DVC mới, lọc nhóm khách có Internet và chia train, validation, test theo tỷ lệ 60/20/20 với phân tầng nhãn và seed 42. Danh sách 11 đặc trưng trong `configs/schema_v1.json` tương ứng với V1 được huấn luyện ở Phase 5. Chọn đặc trưng dựa trên hành vi dịch vụ, gói cước và thuộc tính khách hàng, rồi ghi rõ thứ tự, kiểu và tiền xử lý trong schema.

Validation chọn ngưỡng tối đa hóa F1, ưu tiên ngưỡng cao hơn khi đồng điểm. Test holdout đo AP, ROC-AUC, Accuracy, Precision, Recall, F1 và confusion matrix. Điều kiện đăng ký ứng viên là AP trên test cao hơn tỷ lệ churn, ROC-AUC cao hơn 0,5 và artifact tải lại khớp kết quả chấm điểm. Model Registry nhận phiên bản với trạng thái phê duyệt `pending`. Tập reference dùng các hàng train đã tiền xử lý và được ghi phiên bản DVC riêng cho monitoring.

```sh
docker compose --env-file .env -f infrastructure/compose.yaml --profile training build training
docker compose --env-file .env -f infrastructure/compose.yaml --profile training run --rm training
```

ZenML chạy trên stack `churn-local`. Run MLflow thuộc experiment `telco-churn-training` và model đăng ký có tên `telco-churn-catboost`. Run lưu bản schema, tham số, ngưỡng đầy đủ, chỉ mục hàng của từng tập và pointer của tập train nguồn lẫn reference. Kết quả Phase 5 là một lần train mới dựa trên siêu tham số đã ghi trong checklist. Các con số trong checklist mô tả báo cáo huấn luyện trước đó.

```sh
docker compose --env-file .env -f infrastructure/compose.yaml --profile training run --rm \
  --no-deps -v "$PWD/tests:/tests:ro" --entrypoint python training \
  -m unittest discover -s /tests/unit -p test_training_v1.py -v
```

## Phase 6 · FastAPI dự đoán churn

FastAPI tải CatBoost và hợp đồng dữ liệu từ MLflow khi khởi động. Schema, thứ tự cột, kiểu categorical và ngưỡng phải khớp artifact huấn luyện trước khi API sẵn sàng. Docker Compose dùng alias `production` của `CHURN_MODEL_NAME`. Khi chưa có alias, API dùng `CHURN_MODEL_VERSION`, mặc định là V1. Cổng mặc định `8000` chỉ bind vào loopback.

```sh
docker compose --env-file .env -f infrastructure/compose.yaml --profile serving up -d --build --wait api
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/model-info
```

API có `POST /predict`, `GET /health`, `GET /model-info` và `GET /model-version`. Mở [Swagger UI](http://127.0.0.1:8000/docs) để xem hợp đồng hoặc gửi request mẫu.

```sh
curl -fsS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "tenure": 12, "MonthlyCharges": 68.5, "TotalCharges": 822,
    "Contract": "Month-to-month", "InternetService": "DSL",
    "PaymentMethod": "Electronic check", "PaperlessBilling": "Yes",
    "OnlineSecurity": "No", "TechSupport": "No", "SeniorCitizen": 0,
    "Dependents": "No", "customer_id": "demo-001", "snapshot_date": "2026-03-01"
  }'
```

11 đặc trưng là bắt buộc. `TotalCharges` nhận `null` khi `tenure` bằng 0 và được xử lý giống training. `customer_id` và `snapshot_date` là metadata tùy chọn để đối soát. PostgreSQL ghi ID, thời điểm, xác suất, nhãn, ngưỡng và phiên bản model. Response thành công được trả sau khi ghi log. Lỗi đầu vào trả `422`. PostgreSQL không sẵn sàng hoặc ghi log thất bại trả `503`.

Kiểm thử qua HTTP thật, tải model độc lập từ Registry và đối chiếu bản ghi PostgreSQL. Dữ liệu thử sử dụng fixture tổng hợp.

```sh
docker compose --env-file .env -f infrastructure/compose.yaml --profile serving run --rm --no-deps \
  -e SERVING_TEST_SERVICES=1 -v "$PWD/tests:/tests:ro" --entrypoint python api \
  -m unittest discover -s /tests/integration -p test_serving_phase6.py -v
```

## Phase 7 · Evidently đo data drift theo tháng

Job lấy batch tháng có trạng thái `validated` trong PostgreSQL và đọc object đã xử lý trên MinIO. Reference là 3.309 dòng train của CatBoost V1 sau tiền xử lý, được kéo từ DVC và kiểm tra SHA-256. [Cấu hình giám sát](configs/monitoring.yaml) ghim URI model, pointer reference, ngưỡng PSI và cỡ mẫu tối thiểu.

Evidently tính **PSI cho 11 đặc trưng** với kiểu cột trong schema V1. Job so sánh trong cohort khách hàng có Internet và ghi số dòng bị loại khỏi cohort. **`PSI ≥ 0,1`** đánh dấu drift trên một cột. Kỳ báo `drift` khi ít nhất một cột chạm ngưỡng. Batch có dưới 100 dòng đủ điều kiện được ghi là `insufficient_data`.

**Prediction drift** chấm điểm reference và batch tháng bằng đúng model version trên MLflow. Evidently thêm PSI của `churn_probability` vào báo cáo HTML và JSON. `summary.prediction_drift` ghi trạng thái riêng và tỷ lệ dự đoán churn của hai tập theo ngưỡng phân loại trong Registry. `drifted_columns` tiếp tục đếm trong 11 đặc trưng.

```sh
docker compose --env-file .env -f infrastructure/compose.yaml --profile monitoring build monitoring
docker compose --env-file .env -f infrastructure/compose.yaml --profile monitoring run --rm monitoring --month 2026-12
```

Nếu một tháng có nhiều batch feature hợp lệ, chọn snapshot qua `--batch-id`. Job dùng lại run có cùng đầu vào. Phiên bản lô hoặc cấu hình mới tạo run mới và giữ báo cáo trước đó.

```sh
docker compose --env-file .env -f infrastructure/compose.yaml --profile monitoring up -d monitoring
docker compose --env-file .env -f infrastructure/compose.yaml --profile monitoring logs -f monitoring
```

Chế độ theo lịch quét các tháng có batch feature đã validation khi khởi động, rồi mỗi 24 giờ. Collector và lệnh `data staged --kind features` chuẩn bị đầu vào.

**Đánh giá hiệu suất** so sánh dự đoán của model đã ghim với nhãn `Churn` cùng dòng trong lô tháng. JSON ghi AP, ROC-AUC, Accuracy, F1, Precision, Recall, confusion matrix và số dòng theo lớp. AP và ROC-AUC để trống khi chỉ có một lớp. Lô thiếu `Churn` vẫn đo drift và ghi `performance.status = missing_labels`.

**Tín hiệu retraining.** `summary.retraining.status = requested` khi ít nhất một trong 11 đặc trưng có PSI **lớn hơn 0,1** và lô có nhãn thuộc cả hai lớp sau khi lọc cohort. Run gắn với `batch_id` và đường dẫn CSV chuẩn hóa có nhãn để pipeline Phase 8 lấy đúng dữ liệu.

MinIO lưu HTML và JSON dưới `mlops-reports/evidently/data-drift/<YYYY-MM>/<run_id>/`. Kết quả chưa đủ điều kiện tính PSI lưu JSON chẩn đoán. PostgreSQL lưu `monitoring_runs` với kỳ, batch ID, model URI, reference, PSI từng cột, trạng thái và URI báo cáo.

```sh
docker compose --env-file .env -f infrastructure/compose.yaml exec -T postgres \
  psql -U postgres -d churn_ops -c \
  "SELECT period,batch_id,status,drifted_columns,report_html_uri FROM monitoring_runs ORDER BY created_at DESC LIMIT 20;"
```

Kiểm thử drift, batch lỗi, chạy lại và đánh giá trên nhãn cùng lô bằng fixture tổng hợp cùng model Registry, MinIO và PostgreSQL thật. Kiểm thử dọn dữ liệu mà nó tạo.

```sh
docker compose --env-file .env -f infrastructure/compose.yaml --profile monitoring run --rm \
  -e MONITORING_TEST_SERVICES=1 -v "$PWD/tests:/tests:ro" --entrypoint sh monitoring \
  -c 'python -m unittest discover -s /tests/unit -p test_monthly_drift.py -v && python -m unittest discover -s /tests/integration -p test_monitoring_phase7.py -v'
```

## Phase 8 · Huấn luyện lại và so sánh với V1

Truyền `run_id` của lượt monitoring có `summary.retraining.status = requested`. Pipeline ZenML kiểm tra lại batch đã validation, revision CSV và model V1 mà lượt monitoring đã dùng, rồi đọc đúng CSV có nhãn từ MinIO. Trước khi fit ứng viên, pipeline đẩy nguyên bản CSV đã chuẩn hóa vào DVC remote trên MinIO. Nếu không đẩy được snapshot, lần huấn luyện dừng trước bước fit. Kết quả phê duyệt không ảnh hưởng đến việc giữ snapshot.

```sh
docker compose --env-file .env -f infrastructure/compose.yaml build training
docker compose --env-file .env -f infrastructure/compose.yaml run --rm training \
  --monitoring-run-id b164da56-b74a-4538-9bb0-99211af7bf1d
```

Pipeline chia lô theo nhóm bộ 11 đặc trưng để các dòng có cùng đặc trưng ở cùng một phần. Tập test loại các bộ đặc trưng xuất hiện trong train hoặc validation của V1 dựa trên manifest từ MLflow và dữ liệu V1 đã ghim qua DVC. Với một lô tháng, pipeline dùng seed cố định và tỷ lệ mục tiêu 60/20/20 cho train, validation và test. Nếu số dòng đủ điều kiện thấp hơn mục tiêu, tập test dùng toàn bộ số dòng đủ điều kiện còn lại. Cả hai model chấm cùng test. V1 dùng ngưỡng Registry. Ứng viên chọn ngưỡng tối đa F1 trên validation trước khi chấm test.

MLflow lưu tệp `.dvc` trong `dataset/`, ghi đường dẫn `dataset_dvc_pointer` và SHA-256 đã kiểm tra trong run. Tải tệp `.dvc` về một workspace có cùng cấu hình DVC rồi dùng `dvc pull` để lấy lại CSV. `evaluation/comparison.json` lưu con trỏ, checksum, model ứng viên, ngưỡng và các chỉ số. Chỉ mục dòng theo phần chia nằm trong `dataset/partitions.csv`. PostgreSQL lưu mối liên hệ với batch và lượt monitoring trong `retraining_runs`. Chạy lại cùng tín hiệu và cấu hình dùng lại model đã hoàn tất. Pipeline tự đánh giá model đã lưu nếu run chưa có kết quả theo chính sách hiện hành.

### Tiêu chí phê duyệt Phase 8

Chỉ phê duyệt ứng viên khi đạt cả ba nhóm tiêu chí sau.

1. **Tập test chung đủ điều kiện.** Cả hai model dùng đúng cùng dòng, cùng nhãn và cùng cohort. Test có cả hai lớp và tách khỏi dữ liệu dùng để fit hoặc chọn ngưỡng của hai model. Model đang phục vụ dùng ngưỡng đã ghim. Ứng viên chọn ngưỡng trên validation trước khi mở test. Ghi batch, checksum, chỉ mục chia tập, model version và ngưỡng trong MLflow.
2. **AP tăng, chất lượng ở ngưỡng vận hành đạt ít nhất mức hiện hành.** Yêu cầu cận dưới khoảng tin cậy 95% của `AP_ứng_viên − AP_hiện_hành` lớn hơn 0. Tính bootstrap ghép cặp trên cùng nhóm bộ đặc trưng, dùng 2.000 lượt với seed `42` và bỏ lượt chỉ có một lớp. Yêu cầu đồng thời `Recall_ứng_viên ≥ Recall_hiện_hành` và `Precision_ứng_viên ≥ Precision_hiện_hành` trên cùng test, ở hai ngưỡng đã chốt. Báo thêm F1, ROC-AUC, Accuracy và confusion matrix để đọc tác động. So sánh trên giá trị chưa làm tròn.
3. **Artifact và đường triển khai qua kiểm tra.** Tải lại đúng artifact và xác nhận schema, ngưỡng và kết quả chấm khớp báo cáo. Khi các kiểm tra chất lượng đạt, pipeline thử `/health`, `/model-version`, `/predict` và ghi log dự đoán bằng một instance FastAPI thử nghiệm với schema PostgreSQL tạm. Sau đó pipeline khởi động lại môi trường thử với V1 và lặp lại các kiểm tra để xác minh rollback.

Xem `evaluation/approval.json` trong run MLflow để đọc trạng thái, lý do và số liệu của từng kiểm tra. Tag `model.approval` nhận `rejected`, `blocked` hoặc `eligible_for_promotion`. Pipeline giữ V1 phục vụ. Ứng viên `eligible_for_promotion` đã qua các kiểm tra và có thể được đưa sang bước promotion riêng.

PSI lớn hơn 0,1 tạo yêu cầu huấn luyện lại. Quyết định promotion dựa trên các tiêu chí ở trên. Khi điều chỉnh model hoặc ngưỡng sau khi đã xem test, dùng tập test có nhãn mới cho quyết định phê duyệt tiếp theo.

### Phê duyệt và promotion

Chạy trên máy quản lý Docker Compose. Build image FastAPI hỗ trợ alias `production` trước lần promotion đầu tiên. Dùng `run_id` của **run MLflow ứng viên** có `model.approval = eligible_for_promotion`.

```sh
docker compose --env-file .env -f infrastructure/compose.yaml build api
python3 scripts/promote_model.py approve <mlflow-run-id> --reason "Đã rà soát báo cáo và đồng ý triển khai"
python3 scripts/promote_model.py promote <mlflow-run-id>
```

`approve` là hành động riêng của người vận hành có quyền trên máy và MLflow. Lệnh lưu tài khoản hệ điều hành, thời gian, lý do, model ID và checksum báo cáo đánh giá trong tag `promotion.approval`. `promote` kiểm tra lại phê duyệt, đối chiếu phiên bản đang phục vụ với baseline trong báo cáo và thử tải cả hai phiên bản từ image API trước khi đổi alias.

Sau khi đổi alias và khởi động lại API, smoke test kiểm tra `/health`, `/model-version`, `/model-info`, `/predict` và bản ghi dự đoán PostgreSQL. Nếu thất bại, lệnh trả alias về phiên bản trước, khởi động lại và kiểm tra lại API cũ. Mỗi lần chạy lưu kết quả trong `deployment/<id>.json` và tag `promotion.status` trên MLflow. Nếu tiến trình bị ngắt hoặc chưa xác minh được rollback, chạy `python3 scripts/promote_model.py recover` với cùng địa chỉ dịch vụ để xử lý nhật ký `.promotion/pending.json`. Với cổng tùy chỉnh, truyền `--mlflow-url` và `--api-url` trước tên lệnh.

## Phase 9 · CI và VPS

[Xem hướng dẫn kiểm thử, triển khai HTTPS và phục hồi](docs/operations.md).
