# Checklist triển khai MLOps — Telco Churn (CatBoost 11 đặc trưng)

**Mục tiêu:** Đưa mô hình đã huấn luyện lên VPS và demo đầy đủ vòng đời MLOps: quản lý dữ liệu, quản lý mô hình, triển khai, giám sát và tái huấn luyện.

**Tiến độ ban đầu:** 3/51 đầu việc — Pipeline 0 đã hoàn thành. Bắt đầu từ Pipeline 1.

## 1. Sơ đồ tổng thể

```mermaid
flowchart TD
    A[0. Data Preparation & Training - Hoàn thành] --> B[1. Model Export - CatBoost]
    B --> C[2. Data Versioning - DVC + S3]
    C --> D[3. Experiment Tracking & Registry - MLflow]
    D --> E[4. Model Serving - FastAPI]
    E --> F[5. Testing]
    F --> G[6. Containerization - Docker Compose]
    G --> H[7. CI/CD - GitHub + Jenkins]
    H --> I[8. Deployment - VPS]
    I --> J[9. Production Data - Dữ liệu theo tháng]
    J --> K[10. Monitoring - Evidently AI]
    K --> L{Đủ dữ liệu có nhãn và cần cập nhật model?}
    L -->|Không| J
    L -->|Có| M[11. Retraining & Evaluation]
    M --> N{Model mới đạt tiêu chí phê duyệt?}
    N -->|Có| D
    N -->|Không| J
    classDef completed fill:#d1fae5,stroke:#15803d,color:#14532d;
    class A completed;
```

## 2. Thông tin mô hình V1

| Thông tin | Giá trị từ báo cáo |
|---|---|
| Thuật toán | CatBoostClassifier |
| Số đặc trưng | 11 |
| Dữ liệu Internet | 5.517 khách hàng |
| Train / Validation / Test | 3.309 / 1.104 / 1.104 |
| AP cross-validation | 0,6898 |
| AP validation | 0,6733 |
| AP test | 0,6554 |
| ROC-AUC test | 0,8037 |
| Precision / Recall / F1 test | 0,6136 / 0,6154 / 0,6145 |
| Ngưỡng phân loại (làm tròn) | 0,4393 |
| Siêu tham số đã chọn | iterations=330, depth=5, learning_rate=0.035, l2_leaf_reg=10, random_strength=2 |

**Lưu ý:** Dùng ngưỡng chính xác và danh sách tham số đầy đủ từ lần huấn luyện gốc, không chỉ giá trị làm tròn trong báo cáo. File `.cbm` lưu cấu trúc mô hình và các giá trị đã học; không cần trích xuất trọng số riêng. Không train lại chỉ vì deploy; nếu không còn model artifact, tái lập lần huấn luyện bằng cấu hình và cách chia tập gốc.

---

# A. Trước khi triển khai lên VPS

## Pipeline 0 — Data Preparation & Training
**Công cụ:** Python, CatBoost

- [x] Thu thập, thống kê và phân tích dữ liệu Telco; lọc khách sử dụng Internet.
- [x] Tiền xử lý và lựa chọn đặc trưng; chia train/validation/test.
- [x] Huấn luyện, đánh giá các thuật toán và lựa chọn CatBoost 11 đặc trưng để deploy.

## Pipeline 1 — Model Export
**Công cụ:** CatBoost

- [ ] Lưu mô hình đã huấn luyện thành `model.cbm`.
- [ ] Lưu siêu tham số, random seed, ngưỡng phân loại chính xác và kết quả đánh giá (`params.json`, `metrics.json`).
- [ ] Lưu schema 11 đặc trưng, thứ tự, kiểu dữ liệu, cột categorical, quy tắc tiền xử lý và mapping nhãn (`schema.json`).
- [ ] Gán phiên bản V1; ghi phiên bản thư viện và xác minh model load lại cho kết quả khớp với model gốc.

**Đầu ra:** Model artifact + cấu hình + metadata có thể tái sử dụng.

## Pipeline 2 — Data Versioning
**Công cụ:** Git, DVC, S3 hoặc S3-compatible

- [ ] Khởi tạo Git và DVC; không commit dữ liệu lớn hoặc secrets vào Git.
- [ ] Quản lý phiên bản dữ liệu gốc, dữ liệu xử lý và danh sách khách của từng tập train/validation/test.
- [ ] Cấu hình remote storage S3 hoặc S3-compatible (ví dụ MinIO); cấp quyền và cấu hình credential an toàn.
- [ ] Đẩy dữ liệu lên remote storage và kiểm tra có thể khôi phục đúng phiên bản.

**Đầu ra:** Dataset V1 có thể truy vết và tái lập.

## Pipeline 3 — Experiment Tracking & Model Registry
**Công cụ:** MLflow

- [ ] Thiết lập MLflow Tracking và nơi lưu metadata/artifact.
- [ ] Ghi nhận siêu tham số, metrics và ngưỡng của mô hình đã chọn; phân biệt kết quả đã có với run huấn luyện mới.
- [ ] Lưu model artifact, schema và liên kết với phiên bản dữ liệu DVC, mã nguồn Git.
- [ ] Đăng ký model V1 vào Model Registry và chỉ định phiên bản được duyệt để triển khai.

**Đầu ra:** Một phiên bản model có thể truy vết và lấy lại.

## Pipeline 4 — Model Serving
**Công cụ:** Python, FastAPI

- [ ] Xây dựng pipeline validate và tiền xử lý đầu vào giống lúc huấn luyện.
- [ ] Load model một lần khi ứng dụng khởi động, xác minh đúng phiên bản và ngưỡng.
- [ ] Xây dựng `POST /predict` trả xác suất churn, nhãn dự đoán và model version.
- [ ] Xây dựng `POST /predict/batch` nếu cần dự đoán theo lô.
- [ ] Tạo `GET /health` và tài liệu API Swagger/OpenAPI.

**Đầu ra:** API dự đoán hoạt động tại local.

## Pipeline 5 — Testing
**Công cụ:** Pytest, Postman

- [ ] Viết unit test kiểm tra schema, tiền xử lý và ngưỡng phân loại.
- [ ] Kiểm thử API, bao gồm dữ liệu thiếu/sai kiểu, lỗi load model và trường hợp dự đoán theo lô.
- [ ] So sánh xác suất/nhãn từ API với model gốc trên cùng mẫu; không dùng mock để che lỗi thực tế.
- [ ] Đo thời gian dự đoán, CPU, RAM trong môi trường local.

**Đầu ra:** Test suite và API đã được kiểm chứng.

## Pipeline 6 — Containerization
**Công cụ:** Docker, Docker Compose

- [ ] Khóa phiên bản Python và các thư viện.
- [ ] Viết Dockerfile cho FastAPI và CatBoost chạy CPU.
- [ ] Viết Docker Compose cho các dịch vụ MLOps cần thiết.
- [ ] Cấu hình volume, network, giới hạn CPU/RAM, port và biến môi trường; bảo vệ credential.
- [ ] Build và kiểm thử stack tại local, xác minh model và dữ liệu lưu bền khi container khởi động lại.

**Đầu ra:** Docker image và Compose đã chạy ổn định tại local.

## Pipeline 7 — CI/CD
**Công cụ:** GitHub, Jenkins (hoặc GitHub Actions)

- [ ] Đưa mã nguồn và các file cấu hình lên GitHub, bảo vệ secrets.
- [ ] Thiết lập CI chạy test và build image; không deploy khi test thất bại.
- [ ] Đẩy Docker image lên registry với tag bất biến gắn với phiên bản model và mã nguồn.
- [ ] Thiết lập CD triển khai phiên bản được phê duyệt và phương án rollback.

**Đầu ra:** Pipeline build/test/deploy có thể tái lập.

---

# B. Triển khai lên VPS

## Pipeline 8 — VPS Deployment
**Công cụ:** Docker Compose, VPS

- [ ] Kiểm tra CPU, RAM, dung lượng trống và các dịch vụ hiện tại của VPS.
- [ ] Triển khai Compose MLOps với project name, network, port và volume độc lập với SmartHealthcare nếu dùng chung VPS.
- [ ] Cấu hình domain/HTTPS nếu cần; giới hạn truy cập các dịch vụ nội bộ như MLflow và storage.
- [ ] Smoke test API từ máy cá nhân bằng Postman; xác minh model version và kết quả dự đoán.
- [ ] Kiểm tra container, log, tài nguyên, khả năng restart và rollback.

**Đầu ra:** API CatBoost V1 chạy trên máy chủ từ xa.

---

# C. Vận hành MLOps sau triển khai

## Pipeline 9 — Production Data
**Công cụ:** Python, Storage

- [ ] Xây dựng quy trình tiếp nhận dữ liệu theo tháng, ghi ID khách và thời điểm quan sát.
- [ ] Xây dựng Data Simulator: giữ khách còn hoạt động, cập nhật tenure/phí/gói dịch vụ hợp lý, thêm khách mới tùy kịch bản; sinh nhãn cuối tháng bằng cơ chế độc lập với model.
- [ ] Lưu xác suất, nhãn dự đoán, thời điểm, dữ liệu đầu vào cần thiết và model version; liên kết với phiên bản dữ liệu từng tháng.
- [ ] Ghép kết quả churn cuối tháng theo ID/thời điểm; loại khách đã churn khỏi tập hoạt động tháng sau nhưng giữ lịch sử. Phân biệt rõ nhãn thực với nhãn giả lập.

**Đầu ra:** Dữ liệu tháng 2, 3... và nhật ký dự đoán có thể dùng để monitoring.

## Pipeline 10 — Model Monitoring
**Công cụ:** Evidently AI

- [ ] Thiết lập reference dataset từ dữ liệu V1 và tiêu chí kiểm tra chất lượng dữ liệu.
- [ ] Theo dõi Data Drift và Prediction Drift theo tháng, không cần nhãn để phát hiện thay đổi đầu vào.
- [ ] Khi có nhãn, theo dõi AP, ROC-AUC, F1, Recall, Precision và dấu hiệu suy giảm hiệu suất hoặc concept drift.
- [ ] Tạo báo cáo/cảnh báo và ngưỡng xem xét retraining; chạy theo lịch hoặc thủ công để demo.

**Đầu ra:** Báo cáo drift và chất lượng model theo từng tháng.

## Pipeline 11 — Model Retraining
**Công cụ:** Python, DVC, MLflow, CI/CD

- [ ] Thiết lập điều kiện kích hoạt huấn luyện lại: đủ dữ liệu có nhãn và có lý do cập nhật; drift đơn thuần không bắt buộc retrain.
- [ ] Huấn luyện CatBoost V2 bằng dữ liệu lịch sử và dữ liệu mới phù hợp; chia theo thời gian, tránh rò rỉ nhãn tương lai.
- [ ] Đánh giá V2 và V1 trên cùng tập đánh giá mới giữ riêng; xác định ngưỡng trên validation, không tối ưu trên test.
- [ ] Phê duyệt và đăng ký V2 nếu đạt tiêu chí; giữ V1 để rollback.
- [ ] Chạy CI/CD để triển khai phiên bản mới và tiếp tục monitoring theo tháng.

**Đầu ra:** Vòng đời MLOps khép kín, có thể cập nhật và rollback mô hình.

---

## 3. Docker container dự kiến

| Dịch vụ | Vai trò | Chế độ |
|---|---|---|
| FastAPI + CatBoost | Model serving | Chạy liên tục |
| MLflow | Experiment Tracking, Model Registry | Chạy khi cần truy cập |
| PostgreSQL | Backend metadata MLflow nếu chọn dùng | Theo cấu hình MLflow |
| MinIO | Remote S3-compatible, nếu tự host thay vì dùng S3 | Theo cấu hình storage |
| Monitoring job | Evidently AI, tạo báo cáo | Chạy theo lịch hoặc thủ công |
| Training job | Tái huấn luyện và đánh giá | Chạy khi cần |

DVC không cần một container chạy liên tục. Không cần GPU, Kubernetes hoặc Redis cho phạm vi demo này. Docker Compose trên VPS là lựa chọn đơn giản hơn AWS ECS, không phải bản tương đương hoàn toàn.

## 4. Kịch bản demo đề xuất

1. Tháng 1: triển khai V1 và gửi request dự đoán.
2. Tháng 2: đưa dữ liệu giả lập mới vào, dự đoán trước khi mở nhãn; chạy monitoring.
3. Tháng 3: mô phỏng một thay đổi đáng kể về dữ liệu hoặc hành vi khách hàng; kiểm tra cảnh báo, đối chiếu dự đoán với nhãn mô phỏng cuối tháng.
4. Khi đủ điều kiện: chạy retraining, so sánh V1/V2, phê duyệt và deploy nếu đạt yêu cầu; chứng minh khả năng rollback.

**Giới hạn:** Dữ liệu Telco Kaggle là ảnh chụp tại một thời điểm. Các tháng sau là dữ liệu giả lập để chứng minh quy trình MLOps hoạt động, không phải bằng chứng rằng model chính xác với khách hàng thực trong tương lai. Không dùng dự đoán V1 làm nhãn thật để train V2.
