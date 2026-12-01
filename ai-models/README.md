# Mô hình trạm tưới

Cài phụ thuộc bằng `python -m pip install -r ai-models/requirements.txt`.

| Tác vụ | Dữ liệu công khai | Lệnh đánh giá |
| --- | --- | --- |
| Dự báo ẩm đất sau 60 phút | [EcoIrrigate V1](https://data.mendeley.com/datasets/8x4v7yy3ds/1) | `python ai-models/evaluate_public.py forecast kolkata_unified_dataset.csv` |
| Phát hiện diễn biến bất thường ở Gateway | [Intel Berkeley Lab Data](https://db.lcs.mit.edu/labdata/labdata.html) | `python ai-models/evaluate_public.py anomaly data.txt.gz` |

EcoIrrigate báo độ ẩm thể tích VWC và nhiệt độ khí quyển. Dự báo hồi quy trên hai farm có MAE 0,0873 và 0,1091 điểm VWC, so với 0,0725 và 0,1040 của dự báo giữ nguyên. Các hệ số này dùng đơn vị của dataset và không xuất vào firmware.

Intel Lab chỉ đánh giá được nhiệt độ và ẩm không khí cho bài này. Bộ đánh giá chạy cùng phương pháp median/MAD với Gateway và báo tỷ lệ đánh dấu trên số đo gốc cùng độ nhạy với lỗi tăng 10 °C chủ động chèn. Dữ liệu gốc thiếu nhãn sự cố, do đó tỷ lệ đánh dấu không phải tỷ lệ báo sai.

## Xuất mô hình cho board

Dùng CSV từ một trạm đã chạy thực tế, gồm `ts,soil,temp,air,pump`. Chạy `python ai-models/train_forecast.py duong-dan.csv`. Lệnh này lọc cửa sổ tưới hoặc mất mẫu, đánh giá theo thời gian và chỉ cập nhật `firmware/include/fitted.hpp` khi vượt đường cơ sở. Build lại firmware sau khi xuất.
