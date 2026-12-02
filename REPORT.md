# Báo cáo Day 18

Mã số: 2A202603180
Link fork GitHub: https://github.com/phuchoangpath/K5-L2-DAY18-PhanLeHoangPhuc-2A202603180-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU T4

## 1. Dữ liệu và rà nhãn

Sau khi xem lại từng ảnh bằng công cụ rà nhãn và chạy lệnh labels để xuất dữ liệu, kết quả thay đổi so với bộ nhãn YOLO26x gợi ý sẵn khá rõ rệt. Ở tập test_real gồm 24 ảnh, mình thu được 99 car và 26 person, trong đó giữ nguyên 122 box, chỉnh 0, thêm 3 và xóa 21. Ở tập real_train gồm 30 ảnh, tổng cộng có 138 car và 14 person, trong đó giữ nguyên 149 box, chỉnh 0, thêm 3 và xóa 28.

Lỗi xuất hiện nhiều nhất khi YOLO26x tự gán nhãn là nhận nhầm phần nắp capo và mặt táp lô của chính xe gắn camera ở sát mép dưới ảnh thành 1 hoặc 2 chiếc car. Lỗi này lặp lại ở rất nhiều ảnh, chẳng hạn như r067.jpg, r047.jpg, r061.jpg trong tập train và r031.jpg, r011.jpg, r020.jpg trong tập test. Bên cạnh đó, mô hình cũng hay gán nhầm người đang chạy xe đạp hoặc xe máy thành person và bỏ sót người đi bộ đứng gần nhau hoặc ở xa, ví dụ như ảnh r058.jpg trong tập train bị thiếu 3 người đi bộ ở lề đường bên phải và ảnh r027.jpg trong tập test.

Trường hợp khiến mình cân nhắc nhiều nhất là những chiếc xe nằm khá xa hoặc bị xe khác che khuất một phần, kích thước sát ngưỡng 12x12 pixel như ở ảnh r067.jpg và r028.jpg. Để bộ nhãn đồng nhất, mình tuân thủ đúng quy tắc của bài là chỉ giữ những vật thể nhìn rõ và đủ lớn, vẽ box ôm sát phần nhìn thấy thay vì đoán phần bị che, đồng thời xóa toàn bộ các box gắn nhầm vào nắp capo xe quay phim.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 56.6

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 47.2 | 64.4 | 29.9 | 80.2 |
| synth_only | 43.4 | 52.6 | 34.1 | 100.0 |

Khi so sánh hai baseline, hiện tượng domain gap thể hiện rất rõ. Mô hình synth_only đạt trọn vẹn 100.0 điểm AP50 trên tập ảnh mô phỏng test_synth, nhưng khi mang sang đo trên 24 ảnh đường phố thật test_real thì điểm số tụt xuống còn 43.4, chênh lệch đúng 56.6 điểm AP50. Trong khi đó, real_only chỉ có 30 ảnh huấn luyện với vỏn vẹn 14 nhãn person nên AP50 của lớp person chỉ đạt 29.9 và tổng AP50 đạt 47.2.

Mở ảnh results/synth_only_misses.jpg để xem các ca bỏ sót, có thể thấy rõ ở ảnh r028.jpg mô hình chỉ bắt được chiếc bán tải màu trắng ở rất gần và một chiếc xe ngay phía sau, còn lại bỏ sót gần hết các xe đỗ xa bị che khuất và cả 3 người đi bộ ở khu vực ngã tư. Tương tự ở ảnh r020.jpg, mô hình bỏ sót chiếc xe van trắng bên trái cùng nhiều xe ở làn đối diện. Sự chênh lệch này xuất phát từ khác biệt lớn giữa ảnh mô phỏng CARLA và ảnh camera ngoài đời thực. Ảnh CARLA có bề mặt và ánh sáng render đều, tương phản rõ, ít cảnh xe đỗ san sát che khuất nhau và không có nắp capo hay bóng kính lái ở mép dưới. Ngược lại, ảnh đường phố thật có bóng râm phức tạp, vùng trời chói sáng, nhiễu cảm biến và mật độ vật thể nhỏ bị che khuất cao hơn nhiều.

## 3. Quá trình thử nghiệm

Ngoài hai baseline, mình chạy thêm 5 cấu hình thử nghiệm và thay đổi từng yếu tố một để dễ theo dõi nguyên nhân tăng giảm điểm số.

Ở lượt thu1, mình đặt giả thuyết rằng bổ sung 200 ảnh mô phỏng vào 30 ảnh thật sẽ giúp tăng đa dạng mẫu cho cả hai lớp, nhất là lớp person đang rất thiếu dữ liệu. Kết quả AP50 trên ảnh thật tăng từ 47.2 lên 53.4, trong đó car đạt 68.1 và person đạt 38.7. Tuy nhiên số ảnh mô phỏng lúc này nhiều gấp gần 7 lần ảnh thật và vẫn còn lẫn nhiều ảnh ban đêm, trời mưa, sương mù vốn khác xa điều kiện ban ngày của tập test_real. Vì vậy mình quyết định giảm lượng ảnh mô phỏng và lọc bớt các điều kiện thời tiết lệch miền ở lượt tiếp theo.

Ở lượt thu2, mình giảm số ảnh mô phỏng xuống còn 100 và chỉ lọc ảnh ban ngày không mưa, không sương mù từ 112 ảnh thỏa điều kiện trong dữ liệu, đồng thời lặp lại 30 ảnh thật 3 lần để tỷ lệ ảnh thật và mô phỏng cân bằng hơn ở mức 90 và 100. Kết quả AP50 ảnh thật nhích lên 54.1, riêng lớp person tăng từ 38.7 lên 40.7 và Precision đạt 73.3. Quan sát ảnh results/thu2_batch.jpg cho thấy đầu vào đồng đều hơn về ánh sáng ban ngày. Mình giữ nguyên bộ dữ liệu đã lọc và cân bằng này để thử nghiệm riêng tác động của augmentation đơn giản.

Ở lượt thu3, mình giữ dữ liệu của thu2 và chỉ bật các phép augmentation đơn giản lúc train gồm lật ngang fliplr 0.5, biến đổi màu nhẹ HSV, dịch chuyển translate 0.1 và thu phóng scale 0.3. Giả thuyết của mình là các biến đổi nhẹ về hình học và ánh sáng sẽ giúp mô hình tổng quát hóa tốt hơn mà không làm hỏng hình dạng vật thể. Kết quả vượt mong đợi khi AP50 ảnh thật nhảy vọt lên 65.3, tăng 18.1 điểm so với real_only và tăng 11.2 điểm so với thu2, trong đó car đạt 75.2, person đạt 55.4 và Precision đạt 74.5. Khi kiểm tra results/thu3_batch.jpg trên các ảnh như m068.jpg, r061.jpg, r057.jpg và r052.jpg, hình ảnh vẫn tự nhiên, vật thể rõ nét và box ôm sát. Đối chiếu results/thu3_misses.jpg với synth_only_misses.jpg, cả 3 người đi bộ ở ảnh r028.jpg trước đó bị bỏ sót nay đều được nhận diện đúng.

Ở lượt thu4, mình muốn kiểm tra xem augmentation nâng cao tạo bản sao offline có thu hẹp domain gap thêm nữa hay không nên bổ sung 1 bản sao cho ảnh mô phỏng với đổi phong cách màu fda, dán thêm tối đa 2 người và 1 xe cỡ nhỏ, kèm làm mờ nhẹ blur 0.8 và nén jpeg 35. Tuy nhiên AP50 ảnh thật lại giảm từ 65.3 xuống còn 59.7, đặc biệt lớp person tụt mạnh từ 55.4 xuống 44.9. Mở ảnh so sánh results/thu4_augmented.jpg cho thấy nguyên nhân rất rõ: phép fda tạo ra các mảng loang màu xanh dương, vàng và tím khá gắt phủ lên bầu trời, thân xe buýt và mặt đường; còn việc dán thêm vật thể nhiều khi đặt xe hoặc người cắt sẵn đè thẳng lên bánh xe buýt với tỷ lệ và ánh sáng không ăn nhập, làm nhiễu đặc trưng mà mô hình cần học.

Ở lượt thu5, mình thử kết hợp thêm augmentation nâng cao mosaic 0.8 và mixup 0.1, đồng thời tăng số bước lên 800, nâng kích thước ảnh imgsz lên 640 và giảm freeze xuống 5 với kỳ vọng độ phân giải cao hơn và thời gian học lâu hơn sẽ giúp bắt vật thể nhỏ tốt hơn. Kết quả AP50 ảnh thật phục hồi từ 59.7 lên 62.6, đưa AP50 của lớp car lên cao nhất trong tất cả các lượt là 76.7 và Recall đạt 66.4. Dẫu vậy, khi xem results/thu5_batch.jpg trên các ảnh như m068_c1.jpg, train-s-03-0012_c1.jpg và train-s-03-0010.jpg, ảnh huấn luyện vẫn mang vết loang màu từ fda, vật thể dán chồng lên thân xe và nền bị bóng mờ do mixup. Điều này kéo Precision giảm xuống 66.4 và AP50 person chỉ dừng ở 48.5, vẫn thấp hơn cấu hình sạch thu3.

## 4. Kết quả và kết luận

Bảng tổng hợp từ lệnh python scripts/lab.py compare:

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 47.2 | 64.4 | 29.9 | 52.8 | 69.5 | 80.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 43.4 | 52.6 | 34.1 | 38.4 | 87.3 | 100.0 |
| thu3 | 90+100+0 | 400 | 480 | 10 | 65.3 | 75.2 | 55.4 | 63.2 | 74.5 | 100.0 |
| thu5 | 90+100+100 | 800 | 640 | 5 | 62.6 | 76.7 | 48.5 | 66.4 | 66.4 | 99.9 |
| thu4 | 90+100+100 | 400 | 480 | 10 | 59.7 | 74.5 | 44.9 | 62.4 | 71.6 | 100.0 |
| thu2 | 90+100+0 | 400 | 480 | 10 | 54.1 | 67.5 | 40.7 | 59.2 | 73.3 | 97.6 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 53.4 | 68.1 | 38.7 | 58.4 | 72.3 | 100.0 |

Cấu hình mình chọn là thu3 với tỷ lệ lặp ảnh thật 3 lần, 100 ảnh mô phỏng ban ngày trời quang và augmentation đơn giản gồm fliplr, HSV, scale và translate. So với baseline real_only đạt 47.2, cấu hình thu3 đạt 65.3 điểm AP50 trên ảnh thật, tức cải thiện 18.1 điểm AP50. Trong đó lớp car tăng từ 64.4 lên 75.2 và lớp person tăng từ 29.9 lên 55.4, đồng thời Precision đạt 74.5 cao nhất trong nhóm thử nghiệm trộn dữ liệu. Qua chuỗi thử nghiệm, có thể thấy việc lọc ảnh mô phỏng sát điều kiện thực tế, cân bằng tỷ lệ giữa hai nguồn ảnh và dùng các phép biến đổi nhẹ giữ nguyên tính tự nhiên của khung hình mang lại hiệu quả rõ rệt hơn so với các phép biến đổi mạnh làm méo màu sắc và bối cảnh.

Tuy nhiên, kết luận này vẫn có giới hạn nhất định về mặt bằng chứng. Tập test_real dùng để so sánh chỉ có 24 ảnh với 99 nhãn car và 26 nhãn person, nên mức dao động do lấy mẫu ảnh mô phỏng hoặc quá trình khởi tạo huấn luyện ở một seed duy nhất có thể làm lệch vài điểm AP50. Quan trọng hơn, vì tất cả các lượt đều được đối chiếu và chọn lọc dựa trên cùng một tập 24 ảnh này nên khó tránh khỏi thiên lệch chọn lọc vào tập so sánh. Do đó, khi đưa cấu hình thu3 sang chấm trên tập ảnh riêng chưa từng nhìn thấy của Coach, mức cải thiện thực tế có thể khác và thấp hơn con số 18.1 điểm AP50 ghi nhận được ở đây.
