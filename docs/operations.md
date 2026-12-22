# Vận hành Phase 9

GitHub Actions chạy 19 unit test không cần CSV khi push hoặc mở pull request. Chạy `bash scripts/ci.sh --build` sau khi tạo .env. Khi máy có image training và CSV đúng checksum, chạy `bash scripts/ci.sh --with-data` để kiểm tra cả 22 bài. Script dùng image cục bộ nếu không truyền --build.

## VPS

1. Trên VPS Linux có Docker Compose, Python 3, curl và Caddy 2.8+, checkout commit đã qua CI. Tạo .env quyền 600 ngoài Git. Dùng thông tin đăng nhập khớp volume nếu khôi phục. Chỉ mở SSH cho quản trị viên và 80/443 cho Caddy. Giữ nguyên binding loopback cho dịch vụ nội bộ.
2. Khởi tạo hạ tầng theo README, khôi phục hoặc huấn luyện V1 và xác minh MLflow có model, MinIO có reference đúng checksum. Chỉ bật một collector cho cùng nguồn. Chuyển khóa Drive qua kênh riêng, đặt ngoài thư mục configs.
3. Trỏ DNS và đặt CHURN_DOMAIN cùng CHURN_PASSWORD_HASH (tạo bằng caddy hash-password) trong môi trường dịch vụ Caddy. Kiểm tra bằng `caddy validate --config infrastructure/Caddyfile --adapter caddyfile` trước khi nạp cấu hình trên host. Cấu hình mẫu chỉ mở ba endpoint có xác thực. Tạo tệp netrc quyền 600 với machine là tên miền, login churn và password tương ứng.
4. Đặt CHURN_DOMAIN, CHURN_NETRC (đường dẫn netrc), EXPECTED_VERSION=1 trong shell. Chạy `bash scripts/deploy.sh` để cập nhật API và monitoring sau khi dịch vụ phụ thuộc đã sẵn sàng. Script dừng khi HTTPS hoặc phiên bản sai. Nếu lỗi, checkout commit tốt trước đó và chạy lại. Đây là triển khai thủ công. Kiểm tra POST /predict bằng mẫu README, đối chiếu prediction_logs và chạy lại kiểm thử Phase 6 cho V1. Cập nhật monitoring.yaml cùng reference trước khi đổi phiên bản khỏi V1.

## Sao lưu và diễn tập phục hồi

Trong cửa sổ bảo trì, tạm ngừng nhận request, đợi pipeline kết thúc và chạy `docker compose --env-file .env -f infrastructure/compose.yaml --profile '*' stop`. Tạo snapshot mã hóa của ổ chứa Docker volumes postgres_data, minio_data, zenml_data, drive_spool cùng thời điểm. Lưu commit Git, .env và khóa cần thiết trong kho bí mật riêng. Sao chép snapshot ra ngoài VPS rồi bật lại các dịch vụ đã chạy. Không dùng down -v.

Phục hồi trên máy cách ly cùng phiên bản Docker và PostgreSQL, giữ collector tắt. Khôi phục volume và cấu hình tương ứng, chạy smoke Phase 2, kiểm tra DVC, phiên bản MLflow, API và bản ghi dự đoán. Ghi thời gian khôi phục, checksum và kết quả trước khi chuyển DNS.

Để thử riêng PostgreSQL khi hệ thống ít ghi, chạy `bash scripts/check_restore.sh`. Lệnh stream từng database vào PostgreSQL tạm không có mạng (tmpfs 1 GiB), kiểm tra số dòng prediction_logs và model_versions rồi hủy container. Nếu có ghi đồng thời, số dòng có thể lệch. Lệnh không tạo bản sao lưu lâu dài hoặc phục hồi MinIO.

## CD theo yêu cầu

Trên VPS đã có dịch vụ phụ thuộc, clone repo vào /opt/churn. Cài scripts/churn-release.sh thành /opt/churn-release.sh do quản trị viên quản lý. Đặt ba biến ở bước 4 trong /etc/churn/deploy.env, chỉ tài khoản triển khai được đọc. Giữ checkout sạch. Git chỉ cập nhật fast-forward đến đúng SHA đã kiểm thử và còn là đầu nhánh main.

Trong GitHub Environment production, giới hạn nhánh main và bật duyệt trước khi triển khai. Đặt secrets VPS_TARGET (user@host), VPS_PORT (mặc định 22), VPS_KEY (khóa riêng chuyên dụng) và VPS_KNOWN_HOSTS (dòng host key đã xác minh độc lập). Không đưa khóa vào Git hoặc chat. Chọn Actions → Churn CI → Run workflow trên main và bật deploy. Push thông thường chỉ chạy kiểm thử.
