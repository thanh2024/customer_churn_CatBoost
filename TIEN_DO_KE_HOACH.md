# Tiến độ kế hoạch MLOps Customer Churn

Cập nhật ngày **22/12/2026** theo [lộ trình 9 phase](ARCHITECTURE.md#10-lộ-trình-thực-hiện). **Phase 1–7 đã được xác minh ở môi trường cục bộ. Phase 8 đã triển khai huấn luyện lại, đánh giá tự động, phê duyệt và promotion có rollback. Promotion trên dịch vụ đang chạy chờ một ứng viên đạt chuẩn. Phase 9 đã có workflow CI, CD thủ công và cấu hình VPS, chưa nghiệm thu triển khai.**

**Mới nhất về Google Drive.** Đã xác minh quyền đọc bằng API thật và tải `churn_features_2026-12.csv`. Batch `5232873a-868b-4378-889a-0c0ffcce9021` đã qua Pandera với 7.043 dòng. Evidently dùng 5.931 dòng thuộc cohort có Internet.

Ở lần kiểm tra hiện tại, FastAPI, MinIO, PostgreSQL, MLflow và ZenML đều `healthy`. Job monitoring theo lịch đang chạy. Collector đã quét thành công và chạy mỗi 24 giờ. FastAPI đang phục vụ `models:/telco-churn-catboost/1`. Registry chưa gán alias `production`.

## Tiến độ theo phase

| Phase | Trạng thái | Kết quả và bằng chứng |
|---|---|---|
| **1 · Kiến trúc** | Đã xác nhận | Chốt kiến trúc Google Drive → validation và lưu trữ → training và serving → monitoring và retraining, cùng sơ đồ, trách nhiệm dịch vụ và cây thư mục. [Kiến trúc](ARCHITECTURE.md) |
| **2 · Hạ tầng** | Đã xác nhận | Docker Compose có MinIO, PostgreSQL, MLflow và ZenML. Smoke test xác nhận PostgreSQL, ghi và đọc metadata MLflow, cùng vòng ghi và đọc artifact từ MLflow và ZenML qua MinIO. |
| **3 · Thu thập Drive** | Đã xác minh với CSV thật | Collector đã tải `churn_features_2026-12.csv` và ghi lịch sử đồng bộ. Bộ kiểm thử Drive đạt 7 bài với Drive giả lập và PostgreSQL thật. Khi bật collector theo lịch, APScheduler quét lúc khởi động và mỗi 24 giờ theo mặc định. |
| **4 · Validation và DVC** | Đã xác nhận | Pandera xác nhận 7.043 dòng Telco. Bản gốc, bản chuẩn hóa và báo cáo đã lưu trên MinIO. Có luồng quarantine và trạng thái batch trong PostgreSQL. DVC pull từ cache trống khớp nội dung. 4 bài kiểm thử đã đạt. [Pointer dữ liệu huấn luyện](data/versioned/training/telco-3281639149f21b9a.csv.dvc) |
| **5 · Huấn luyện CatBoost V1** | Đã xác nhận | ZenML huấn luyện V1 với schema 11 đặc trưng. MLflow lưu mô hình, siêu tham số, ngưỡng, kết quả đánh giá và chỉ mục chia tập. Registry có `telco-churn-catboost/1`, trạng thái `READY`. 3 bài kiểm thử đã đạt. [Run MLflow](http://127.0.0.1:5500/#/experiments/2/runs/0de41b82acd14fa08c6ba25fccb85fb9) |
| **6 · FastAPI serving** | Đã xác nhận | API cục bộ ghim `models:/telco-churn-catboost/1`. Có `POST /predict`, `GET /health`, `GET /model-info` và `GET /model-version`. Ghi kết quả và phiên bản model vào PostgreSQL trước khi trả thành công. 4 bài kiểm thử đã đạt. [Swagger UI](http://127.0.0.1:8000/docs) |
| **7 · Monitoring** | Đã xác minh với CSV có nhãn | Run `c1651b72-0739-4465-b11d-ee8ffd9d3b80` ghi 3/11 đặc trưng drift ở ngưỡng PSI `0,1` gồm `Contract` (`0,238`), `tenure` (`0,215`) và `TotalCharges` (`0,174`). PSI xác suất churn là `0,302`. ROC-AUC `0,804` và F1 `0,721` trên 5.931 dòng có nhãn. Lô có tín hiệu `retraining.requested`. [Cấu hình và lệnh chạy](README.md#phase-7--evidently-đo-data-drift-theo-tháng) |
| **8 · Retraining và promotion** | Đã triển khai, chờ ứng viên đạt chuẩn để promotion | Pipeline đã huấn luyện ứng viên tháng 12 và đánh giá trên 1.146 dòng test chung. AP tăng `0,0091`, với khoảng tin cậy 95% từ `−0,0163` đến `+0,0338`. Recall và Precision đều giảm. MLflow ghi `rejected` cho cả ba tiêu chí. Đã kiểm chứng lệnh promotion từ chối ứng viên này, xác minh alias bằng Registry cách ly và chạy 5 bài unit test, gồm rollback khi smoke test thất bại. [Run MLflow](http://127.0.0.1:5500/#/experiments/3/runs/dca202b6e6a040c1a337591b5a839249) · [Cách vận hành](README.md#phê-duyệt-và-promotion) |
| **9 · CI/CD và VPS** | Đang triển khai | Đã chạy 22 unit test, 4 kiểm thử Drive và 4 kiểm thử API thành công tại máy local. Còn xác minh CI trên GitHub, triển khai VPS và kiểm tra HTTPS, sao lưu, khôi phục cùng luồng end-to-end. |

## Trạng thái CatBoost V1

- **Dữ liệu** gồm 5.517 khách hàng có Internet, chia thành 3.309 train, 1.104 validation và 1.104 test theo seed `42`. Đây là lần huấn luyện V1 mới tại Phase 5, sử dụng [schema 11 đặc trưng đã chốt](configs/schema_v1.json).
- **Kết quả test** gồm AP **0,6601**, ROC-AUC **0,8203**, Accuracy **0,7645**, Precision **0,6123**, Recall **0,7066** và F1 **0,6561**.
- **Ngưỡng phân loại** là `0.41213058389176027`, chọn trên validation theo F1. API trả `prediction = 1` khi xác suất churn lớn hơn ngưỡng.
- **Reference monitoring** gồm 3.309 dòng train sau tiền xử lý, có thể khôi phục từ MinIO qua DVC. [Pointer reference](data/versioned/reference/catboost-v1-18ad4ac26d26e161.csv.dvc)

## Phần còn lại

1. **Nghiệm thu promotion trên dịch vụ đang chạy.** Khi có ứng viên đạt tiêu chí và có quyết định phê duyệt, chạy promotion qua alias `production` và xác minh phiên bản phục vụ bằng smoke test. [Cách vận hành](README.md#phê-duyệt-và-promotion)
2. **Phase 9.** Xác minh CI và cấu hình môi trường production, triển khai lên VPS và nghiệm thu vận hành.

Xem [README](README.md) để chạy lại hạ tầng, pipeline và bộ kiểm thử của từng phase.

Đã diễn tập phục hồi PostgreSQL cục bộ cho churn_ops và mlflow, kiểm tra số dòng prediction_logs và model_versions. Chưa có bản sao lưu VPS. [Hướng dẫn Phase 9](docs/operations.md)
