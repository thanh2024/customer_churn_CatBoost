# Vận hành Phase 9

GitHub Actions chạy các unit test không cần CSV khi push hoặc mở pull request. Chạy `bash scripts/ci.sh --build` sau khi tạo `.env`. Khi máy có image training và CSV đúng checksum, chạy `bash scripts/ci.sh --with-data` để kiểm tra thêm tập huấn luyện V1. Script dùng image cục bộ nếu không truyền `--build`.

## VPS

1. Trên VPS Linux có Docker Compose, Python 3 và curl, checkout commit đã qua CI. Tạo `.env` quyền 600 ngoài Git. Dùng thông tin đăng nhập khớp volume nếu khôi phục. Giữ nguyên binding loopback cho dịch vụ nội bộ.
2. Khởi tạo hạ tầng theo README, khôi phục hoặc huấn luyện V1 và xác minh MLflow có model, MinIO có reference đúng checksum. Chỉ bật một collector cho cùng nguồn. Chuyển khóa Drive qua kênh riêng, đặt ngoài thư mục configs.
3. Khi có tên miền, cài Caddy 2.8+, trỏ DNS và đặt `CHURN_DOMAIN` cùng `CHURN_PASSWORD_HASH` (tạo bằng `caddy hash-password`) trong môi trường dịch vụ Caddy. Kiểm tra bằng `caddy validate --config infrastructure/Caddyfile --adapter caddyfile` trước khi nạp cấu hình trên host. Cấu hình mẫu cho phép ba endpoint có xác thực. Tạo tệp netrc quyền 600 với machine là tên miền, login churn và password tương ứng.
4. Đặt `EXPECTED_VERSION=1` cho V1. Khi HTTPS đã sẵn sàng, thêm `CHURN_DOMAIN` và `CHURN_NETRC` để kiểm tra cả đường truy cập qua Caddy. Chạy `bash scripts/deploy.sh` để build API và image training, cập nhật API, rồi cập nhật collector hoặc monitoring nếu chúng đang chạy. Script kiểm tra `/health` và `/model-version` qua loopback, dùng cổng từ Docker Compose. Kiểm tra `POST /predict` bằng mẫu README, đối chiếu `prediction_logs` và chạy lại kiểm thử Phase 6 cho V1. Cập nhật `monitoring.yaml` cùng reference trước khi đổi phiên bản khỏi V1.

## Sao lưu và diễn tập phục hồi

Trong cửa sổ bảo trì, tạm ngừng nhận request, đợi pipeline kết thúc và chạy `docker compose --env-file .env -f infrastructure/compose.yaml --profile '*' stop`. Tạo snapshot mã hóa của ổ chứa Docker volumes postgres_data, minio_data, zenml_data, drive_spool cùng thời điểm. Lưu commit Git, .env và khóa cần thiết trong kho bí mật riêng. Sao chép snapshot ra ngoài VPS rồi bật lại các dịch vụ đã chạy. Không dùng down -v.

Phục hồi trên máy cách ly cùng phiên bản Docker và PostgreSQL, giữ collector tắt. Khôi phục volume và cấu hình tương ứng, chạy smoke Phase 2, kiểm tra DVC, phiên bản MLflow, API và bản ghi dự đoán. Ghi thời gian khôi phục, checksum và kết quả trước khi chuyển DNS.

Để thử riêng PostgreSQL khi hệ thống ít ghi, chạy `bash scripts/check_restore.sh`. Lệnh stream từng database vào PostgreSQL tạm không có mạng (tmpfs 1 GiB), kiểm tra số dòng prediction_logs và model_versions rồi hủy container. Nếu có ghi đồng thời, số dòng có thể lệch. Lệnh không tạo bản sao lưu lâu dài hoặc phục hồi MinIO.

## CD khi push lên main

GitHub chạy CI khi push. Khi bật `CHURN_AUTO_DEPLOY`, push lên `main` chỉ gọi VPS sau khi CI đạt. VPS cập nhật fast-forward đến đúng commit đã kiểm thử nếu commit đó còn là đầu nhánh `main`. Các lần triển khai chạy lần lượt. CI trên pull request phục vụ kiểm thử, còn thao tác Run workflow với tùy chọn `deploy` cho phép chạy lại triển khai theo yêu cầu.

### Thiết lập một lần trên VPS

1. Dùng tài khoản SSH dành riêng cho triển khai, có quyền Git trong `/opt/churn` và được dùng Docker. Đảm bảo tài khoản này đọc được `.env` và checkout sạch. Cài script do quản trị viên quản lý sau khi lấy commit chứa cấu hình CD mới.

   ```bash
   cd /opt/churn
   sudo install -m 0755 -o root -g root scripts/churn-release.sh /opt/churn-release.sh
   ```

2. Tạo `/etc/churn/deploy.env` với nội dung `EXPECTED_VERSION=1` để dùng với CatBoost V1. Cho tài khoản triển khai quyền đọc tệp. Thêm hai biến HTTPS ở bước VPS 4 khi đã cài Caddy.
3. Tạo cặp khóa SSH riêng cho GitHub Actions. Thêm khóa công khai vào `~/.ssh/authorized_keys` của tài khoản triển khai với tiền tố sau, trên cùng một dòng. `ssh-ed25519 ...` biểu thị nội dung tệp `.pub`.

   ```text
   restrict,command="bash /opt/churn-release.sh" ssh-ed25519 ...
   ```

### Thiết lập một lần trên GitHub

1. Tạo environment `production` và giới hạn triển khai từ `main`. Nếu thiết lập người duyệt bắt buộc, GitHub sẽ chờ họ duyệt mỗi lần triển khai.
2. Thêm các environment secrets `VPS_TARGET` (`user@host`), `VPS_PORT` (mặc định `22`), `VPS_KEY` (khóa riêng chuyên dụng) và `VPS_KNOWN_HOSTS` (dòng host key đã xác minh từ phiên SSH tin cậy). Dùng cùng host và cổng như khi đăng nhập VPS. Đặt khóa riêng trực tiếp trong Secrets của GitHub.
3. Trên `main`, chạy **Actions → Churn CI → Run workflow** với `deploy` được bật. Xác nhận bước `Deploy tested commit` và kiểm tra sức khỏe API đều đạt.
4. Trong **Settings → Secrets and variables → Actions → Variables**, tạo biến cấp repository `CHURN_AUTO_DEPLOY` với giá trị `true`. Từ lần push tiếp theo lên `main`, CI đạt sẽ kích hoạt CD.

## Vòng lặp ML tự động trên VPS

Trước khi bật timer, API V1, các dịch vụ phụ thuộc, tài khoản `churn-deploy` và Collector `--once` phải hoạt động. Chuyển riêng một gói `v1-lineage.tar.gz` gồm snapshot CSV huấn luyện và reference gốc, manifest `partitions.csv` gốc và `lineage.json` ghi source run ID và checksum. Dữ liệu trong gói ở ngoài Git. Đăng nhập VPS bằng tài khoản quản trị rồi chạy:

```bash
cd /opt/churn
bash scripts/install_pipeline.sh /root/v1-lineage.tar.gz
systemctl list-timers churn-pipeline.timer
journalctl -u churn-pipeline.service -f
```

Installer xác minh gói thuộc phiên bản V1 đang đăng ký, phục hồi DVC từ cache trống và bổ sung manifest vào đúng run MLflow trên VPS. Nó chuyển kiểm tra model trong CD sang phiên bản đang phục vụ, thay các scheduler Collector và monitoring riêng bằng timer chạy mỗi năm phút sau khi lượt trước kết thúc.

Mỗi lượt tải file, kiểm tra batch mới, chạy drift theo model đang phục vụ và gọi ZenML khi tín hiệu là `requested`. CSV phải chứa `Churn` với đủ hai lớp mới có thể kích hoạt retrain. Snapshot đầu vào được lưu ở DVC trước khi huấn luyện. PostgreSQL lưu đầu ra và ứng viên đang chờ promotion trong `pipeline_batches`. Nếu có lỗi hạ tầng, batch chưa hoàn tất sẽ được thử lại. Model bị từ chối hoặc rollback được ghi lại và vòng sau tiếp tục với batch khác.

Chính sách Phase 8 tự cấp phê duyệt khi tất cả kiểm tra đạt. Aliasing, smoke test và rollback dùng chung luồng `scripts/promote_model.py`. Monitor lấy tập train của model mới từ con trỏ DVC và manifest MLflow. Khi muốn tạm dừng, chạy `systemctl disable --now churn-pipeline.timer`. Lượt đang chạy có thể hoàn thành trước khi thử lại.
