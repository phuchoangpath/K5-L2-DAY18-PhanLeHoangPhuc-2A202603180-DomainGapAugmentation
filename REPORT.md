# Báo cáo Day 18

Mã số: 2A202603180
Link fork GitHub: https://github.com/phuchoangpath/K5-L2-DAY18-PhanLeHoangPhuc-2A202603180-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab — T4 GPU (`device: 0`)

## 1. Dữ liệu và rà nhãn

Sau khi rà từng ảnh bằng công cụ `offline/label_test.html` và `offline/label_train.html` rồi xuất bằng `python scripts/lab.py labels`, số liệu thay đổi so với nhãn YOLO26x gán sẵn như sau:

- Tập `test_real` (24 ảnh): tổng `99 car`, `26 person` — **giữ nguyên 122, chỉnh 0, thêm 3, xóa 21**.
- Tập `real_train` (30 ảnh): tổng `138 car`, `14 person` — **giữ nguyên 149, chỉnh 0, thêm 3, xóa 28**.

Lỗi phổ biến nhất của YOLO26x là **gán thừa (false positive)** phần nắp capo và bảng táp-lô của chính xe gắn camera (ego-vehicle) ở mép dưới khung hình thành 1–2 hộp `car`, xuất hiện lặp lại trên nhiều ảnh như `r067.jpg`, `r047.jpg`, `r061.jpg` (tập train) và `r031.jpg`, `r011.jpg`, `r020.jpg` (tập test). Ngoài ra, YOLO26x còn gán nhầm người đang đi xe đạp/xe máy thành `person` và bỏ sót người đi bộ cỡ nhỏ hoặc đứng gần nhau — điển hình như ảnh `r058.jpg` ở tập train bị sót 3 `person` trên vỉa hè bên phải (đã vẽ bổ sung) và ảnh `r027.jpg` ở tập test.

Trường hợp khó quyết định nhất là các vật thể ở rất xa hoặc bị che khuất một phần gần ngưỡng kích thước tối thiểu `12×12` pixel (ví dụ các xe con ở xa giữa đường trên `r067.jpg` hay xe đỗ khuất sau xe phía trước trên `r028.jpg`). Tôi xử lý nhất quán theo đúng quy tắc của bài: chỉ giữ những vật thể nhìn rõ và đủ ngưỡng diện tích, vẽ khung ôm sát phần nhìn thấy, không đoán phần bị che khuất, và xóa toàn bộ box nắp capo xe gắn camera để tránh mô hình học sai đặc trưng ở mép dưới ảnh.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 56.6

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 47.2 | 64.4 | 29.9 | 80.2 |
| synth_only | 43.4 | 52.6 | 34.1 | 100.0 |

Baseline `synth_only` đạt hoàn hảo `100.0` AP50 trên `test_synth` nhưng tụt mạnh xuống chỉ còn `43.4` AP50 trên `test_real` (`car: 52.6`, `person: 34.1`, `Recall: 38.4`), tạo ra **domain gap lên tới 56.6 điểm AP50**. Trong khi đó `real_only` chỉ có 30 ảnh thật (chỉ 14 box `person` ở tập train) nên `AP50 person` rất thấp (`29.9`), còn `AP50 thật` đạt `47.2`.

Quan sát ảnh `results/synth_only_misses.jpg`, ở ảnh `r028.jpg` mô hình chỉ phát hiện được chiếc xe bán tải trắng lớn ở cận cảnh và một xe phía sau, nhưng bỏ sót gần như toàn bộ các xe con đỗ xa bị che khuất một phần và cả 3 người đi bộ ở phần giữa và bên trái ngã tư. Tương tự ở ảnh `r020.jpg`, nhiều xe ở làn đối diện và xe van trắng bên trái bị bỏ sót, còn ở ảnh đường phố nhiều cây có xe tải hộp, mô hình thậm chí dự đoán nhầm một phần nắp capo xe gắn camera ở mép dưới. Nguyên nhân đến từ sự khác biệt rõ rệt giữa miền mô phỏng CARLA và ảnh đường phố thật: ảnh CARLA có bề mặt và ánh sáng render sạch, độ tương phản đồng đều, ít xe đỗ san sát che khuất nhau và không có nắp capo/phản chiếu kính lái, trong khi ảnh thật có nhiều bóng râm phức tạp, chói sáng bầu trời, nhiễu cảm biến camera và mật độ vật thể nhỏ bị che khuất rất cao.

## 3. Quá trình thử nghiệm

Ngoài hai baseline, tôi thực hiện 5 thử nghiệm có kiểm soát (thay đổi từng yếu tố từ trộn dữ liệu, lọc synthetic, augmentation đơn giản đến augmentation nâng cao và tinh chỉnh tham số huấn luyện):

- **Lượt 1 — `thu1` (`real: 1`, `synth: 200`, không augmentation):**
  - *Giả thuyết:* Bổ sung 200 ảnh mô phỏng vào 30 ảnh thật sẽ cung cấp thêm đa dạng mẫu `car` và `person` (vốn rất ít trong `real_train`), giúp cải thiện AP50 trên ảnh thật so với `real_only`.
  - *Kết quả:* `AP50 thật` tăng từ `47.2` lên `53.4` (+6.2 điểm; `car: 68.1`, `person: 38.7`, `Recall: 58.4`). Tuy nhiên lượng ảnh mô phỏng (200) áp đảo ảnh thật (30) và vẫn bao gồm ảnh đêm, mưa, sương mù vốn lệch xa bối cảnh ban ngày của `test_real`.
  - *Quyết định:* Giảm số lượng ảnh mô phỏng xuống 100, lọc chỉ lấy ảnh ban ngày trời quang và tăng số lần lặp ảnh thật để cân bằng tỷ lệ hai miền.

- **Lượt 2 — `thu2` (`real: 3` = 90 lượt ảnh thật, `synth: 100` lọc `night: 0, rain: 0, fog: 0` từ 112 ảnh phù hợp, không augmentation):**
  - *Giả thuyết:* Loại bỏ ảnh mô phỏng ban đêm/mưa/sương mù và cân bằng tỷ lệ ảnh thật:mô phỏng gần 1:1 (`90:100`) sẽ giảm tác động domain gap và cải thiện thêm AP50.
  - *Kết quả:* `AP50 thật` tiếp tục tăng lên `54.1` (+6.9 so với `real_only`, +0.7 so với `thu1`), đặc biệt `AP50 person` tăng từ `38.7` lên `40.7` và `Precision` tăng lên `73.3`. Soi `results/thu2_batch.jpg` cho thấy dữ liệu đầu vào đồng nhất hơn về ánh sáng ban ngày.
  - *Quyết định:* Giữ cố định bộ dữ liệu đã lọc và cân bằng của `thu2` làm nền để kiểm tra riêng tác động của augmentation đơn giản.

- **Lượt 3 — `thu3` (nền `thu2` + chỉ augmentation đơn giản online: `fliplr: 0.5`, `hsv_h: 0.015`, `hsv_s: 0.5`, `hsv_v: 0.4`, `scale: 0.3`, `translate: 0.1`):**
  - *Giả thuyết:* Các phép biến đổi nhẹ về hình học (lật ngang, dịch chuyển, thu phóng) và màu sắc (HSV) giúp mô hình học bất biến hơn với góc nhìn, kích thước vật thể và điều kiện sáng thực tế mà không phá vỡ cấu trúc ảnh.
  - *Kết quả:* `AP50 thật` tăng đột biến lên **`65.3`** (+18.1 điểm so với `real_only`, +11.2 điểm so với `thu2`), với `car: 75.2`, `person: 55.4`, `Recall: 63.2`, `Precision: 74.5`. Quan sát `results/thu3_batch.jpg` (các ảnh `m068.jpg`, `r061.jpg`, `r057.jpg`, `r052.jpg`), hình ảnh sau biến đổi rất tự nhiên, vật thể rõ nét và box ôm khít. So sánh `results/thu3_misses.jpg` với `results/synth_only_misses.jpg` thấy tiến bộ rõ rệt: cả 3 người đi bộ trên `r028.jpg` vốn bị bỏ sót trước đó đều đã được phát hiện chính xác.
  - *Quyết định:* Giữ augmentation đơn giản của `thu3`, thử thêm augmentation nâng cao offline (đổi phong cách màu và dán vật thể nhỏ) để xem có thu hẹp domain gap thêm nữa không.

- **Lượt 4 — `thu4` (nền `thu3` + augmentation nâng cao offline: `copies: 1`, `apply_to: "synth"`, `style: "fda"`, `paste_person: 2`, `paste_car: 1`, `blur: 0.8`, `jpeg: 35`):**
  - *Giả thuyết:* Chuyển phong cách màu bằng `fda` từ `real_train` sang ảnh synthetic kết hợp dán thêm người/xe cỡ nhỏ và nén/làm mờ nhẹ sẽ làm ảnh CARLA giống camera thật hơn và cải thiện phát hiện vật nhỏ.
  - *Kết quả:* `AP50 thật` lại giảm xuống `59.7` (-5.6 điểm so với `thu3`), trong đó `person` giảm mạnh từ `55.4` xuống `44.9`. Kiểm tra trực tiếp ảnh đối chiếu `results/thu4_augmented.jpg` giải thích rất rõ nguyên nhân: phép `fda` tạo ra các vùng loang màu tần số thấp (xanh dương, vàng, tím gắt) phủ lên bầu trời, thân xe buýt và mặt đường; đồng thời `paste_car` và `paste_person` dán vật thể cắt sẵn đè lên vị trí thiếu tự nhiên (ví dụ xe đỏ dán ngay lên bánh sau xe buýt CARLA, người cỡ nhỏ dán đè lên bánh xe) khiến mô hình học tín hiệu nhiễu về bối cảnh và độ tương phản.
  - *Quyết định:* Thử kết hợp thêm augmentation nâng cao dạng ghép ảnh (`mosaic`, `mixup`) cùng tăng `iterations`, `imgsz` và giảm `freeze` xem khả năng học sâu hơn có khắc phục được nhiễu của bản sao offline hay không.

- **Lượt 5 — `thu5` (nền `thu4` + `mosaic: 0.8`, `mixup: 0.1`, `scale: 0.4`, `iterations: 800`, `imgsz: 640`, `freeze: 5`):**
  - *Giả thuyết:* Tăng độ phân giải đầu vào lên `640`, kéo dài huấn luyện lên `800` bước, mở khóa thêm backbone (`freeze: 5`) và thêm `mosaic`/`mixup` sẽ giúp phát hiện vật thể nhỏ tốt hơn.
  - *Kết quả:* `AP50 thật` phục hồi từ `59.7` lên `62.6` (+2.9 so với `thu4`, +15.4 so với `real_only`), đạt mức cao nhất ở `car` (`76.7`) và `Recall` (`66.4`). Tuy nhiên soi `results/thu5_batch.jpg` (như `m068_c1.jpg`, `train-s-03-0012_c1.jpg`, `train-s-03-0010.jpg`) cho thấy ảnh vẫn mang lỗi loang màu `fda`, vật thể dán chồng lên thân xe và hiệu ứng bóng mờ nền của `mixup`, làm `Precision` giảm xuống `66.4` và `person` chỉ đạt `48.5` — vẫn thấp hơn cấu hình sạch `thu3` (`65.3`).

## 4. Kết quả và kết luận

Bảng kết quả đầy đủ từ `python scripts/lab.py compare`:

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 47.2 | 64.4 | 29.9 | 52.8 | 69.5 | 80.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 43.4 | 52.6 | 34.1 | 38.4 | 87.3 | 100.0 |
| thu3 | 90+100+0 | 400 | 480 | 10 | 65.3 | 75.2 | 55.4 | 63.2 | 74.5 | 100.0 |
| thu5 | 90+100+100 | 800 | 640 | 5 | 62.6 | 76.7 | 48.5 | 66.4 | 66.4 | 99.9 |
| thu4 | 90+100+100 | 400 | 480 | 10 | 59.7 | 74.5 | 44.9 | 62.4 | 71.6 | 100.0 |
| thu2 | 90+100+0 | 400 | 480 | 10 | 54.1 | 67.5 | 40.7 | 59.2 | 73.3 | 97.6 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 53.4 | 68.1 | 38.7 | 58.4 | 72.3 | 100.0 |

Cấu hình được chọn là **`thu3`** (`real: 3`, `100` ảnh synthetic ban ngày không mưa sương, bật augmentation đơn giản online gồm `fliplr`, `HSV`, `scale`, `translate`, `400` bước, `imgsz: 480`, `freeze: 10`). So với baseline `real_only` (`47.2`), **`thu3` cải thiện +18.1 điểm AP50** trên tập `test_real` (đạt `65.3`), trong đó `car` tăng `+10.8` điểm (`64.4 → 75.2`) và `person` tăng mạnh `+25.5` điểm (`29.9 → 55.4`), đồng thời đạt `Precision` cao nhất trong các thử nghiệm trộn (`74.5`). Bài học quan trọng rút ra là việc chọn lọc dữ liệu mô phỏng sát điều kiện ánh sáng thực tế, cân bằng tỷ lệ ảnh thật/mô phỏng và dùng augmentation nhẹ, bảo toàn độ chân thực của ảnh đem lại hiệu quả vượt trội hơn so với việc lạm dụng các phép biến đổi mạnh (`fda`, dán vật thể thiếu tự nhiên, `mixup`) khi chúng làm méo màu và bối cảnh.

**Giới hạn của bằng chứng:** Việc so sánh và chọn cấu hình tốt nhất ở đây được thực hiện trên cùng một tập `test_real` rất nhỏ gồm **24 ảnh** (chỉ có 26 nhãn `person` và 99 nhãn `car`). Vì kích thước mẫu nhỏ nên phương sai ước lượng AP50 cao — chênh lệch vài điểm phần trăm có thể chịu ảnh hưởng của ngẫu nhiên khi chọn mẫu ảnh mô phỏng hoặc quá trình huấn luyện (seed mặc định `0`). Quan trọng hơn, việc chạy nhiều cấu hình và chọn cấu hình có điểm cao nhất trên cùng 24 ảnh tạo ra thiên lệch chọn lọc (selection bias / overfitting nhẹ vào tập so sánh), do đó mức cải thiện thực tế trên tập ảnh chấm riêng chưa từng nhìn thấy của Coach có thể khác hoặc thấp hơn mức `+18.1` điểm ghi nhận trên `test_real`.
