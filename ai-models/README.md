# Huấn luyện mô hình

Cài môi trường Python bằng `python -m pip install -r ai-models/requirements.txt`. Hai lệnh chạy độc lập từ thư mục gốc.

| Nơi chạy mô hình | Lệnh huấn luyện |
|---|---|
| Firmware | `python ai-models/train_soil_trend.py kolkata_unified_dataset.csv --header soil_trend.hpp` |
| Gateway | `python ai-models/train_anomaly.py data.txt.gz intel_anomaly.json` |

Firmware dùng ADC của EcoIrrigate để học mức thay đổi sau 60 phút. Đặt header tại `firmware/include/soil_trend.hpp` trước khi build. Board cần một giờ dữ liệu liên tục sau khi khởi động. Sai số trên phần kiểm tra của hai farm là 10,238 và 11,377 đơn vị ADC. Dự báo giữ nguyên có sai số lần lượt 12,034 và 13,107. Sai số trên đất và cảm biến thực tế cần đánh giá riêng.

Gateway học biến động của nhiệt độ và độ ẩm không khí từ Intel Berkeley. Đặt tệp JSON tại `gateway/monitoring/intel_anomaly.json` trước khi khởi động Gateway. Dữ liệu từ ngày 20/03/2004 được giữ lại để đánh giá. Mô hình đánh dấu 2,66% mẫu gốc. Dữ liệu này thiếu nhãn sự cố.

Trên Kaggle, gắn dataset có đúng tệp tương ứng rồi chạy notebook trong `ai-models/notebooks`. Notebook clone nhánh `ai-models`, in commit được sử dụng và ghi kết quả vào `/kaggle/working`.

Dữ liệu gốc: [EcoIrrigate V1](https://data.mendeley.com/datasets/8x4v7yy3ds/1) và [Intel Berkeley](https://db.csail.mit.edu/labdata/labdata.html).
