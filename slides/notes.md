# Lời thoại cho slides.pdf

14 trang, thời lượng khoảng 12 phút (trung bình khoảng 50 giây mỗi trang), tập trung mạnh vào so sánh các phương pháp
và kết quả cuối cùng. Gợi ý chia cho nhóm 4 thành viên:
- Thành viên 1 (trang 1–4): Tiêu đề, bối cảnh & hướng tiếp cận, dữ liệu & tiền xử lý, sparse dictionary learning.
- Thành viên 2 (trang 5–7): So sánh PCA/VQ/NMF, sơ lược GMM & 4 biến thể, stability theo k.
- Thành viên 3 (trang 8–10): Bảng so sánh 3 thuật toán clustering, GridSearchCV và hai segment cuối cùng.
- Thành viên 4 (trang 11–14): Association rule, nhận diện heat pump/EV, ứng dụng Streamlit và kết luận/hạn chế.

Ví dụ xuyên suốt là hộ 2222 (meter 2222 trong `app/samples/`): hộ có heat pump và EV, không có PV. Các đoạn in nghiêng
là gợi ý thao tác chỉ vào hình hoặc bảng trên slide.

## 1. Tiêu đề (15 giây)

Em chào thầy và các bạn. Hôm nay nhóm em xin trình bày bài tập lớn môn Khai phá dữ liệu với đề tài phân nhóm hộ gia đình
ở vùng Flanders theo hành vi dùng điện, sử dụng sparse dictionary learning và Gaussian Mixture Model.

## 2. Bối cảnh và hướng tiếp cận (60 giây)

Trước đây thói quen dùng điện của hộ gia đình khá đều đặn, nhưng gần đây khi nhiều hộ lắp bơm nhiệt (heat pump), sạc xe
điện (EV) tại nhà và điện mặt trời áp mái (PV), phụ tải thay đổi mạnh cả về tổng lượng điện lẫn giờ dùng. Tại vùng
Flanders của Bỉ, từ năm 2023 phí dùng lưới tính theo công suất đỉnh hằng tháng (capacity tariff), nên công ty vận hành
lưới phân phối Fluvius cần phân nhóm các hộ để quy hoạch lưới và chạy chương trình demand response.

Nếu gom cụm trực tiếp đường cong phụ tải 48 nửa giờ thì dữ liệu rất nhiễu, lại ép cả ngày rơi vào một khuôn mẫu duy nhất,
và đường cong liên tục cũng không đưa thẳng vào khai phá luật kết hợp được. Vì vậy nhóm học từ dữ liệu 48 "activity atom"
không âm rồi viết mỗi ngày thành tổng của khoảng 5 atom. *Chỉ sơ đồ:* từ dữ liệu 15 phút thô, mỗi ngày được tách thành
mức dùng và hình dạng, mã hoá bằng vài atom, gộp lên cấp hộ thành atom fingerprint rồi đưa vào GMM phân nhóm; cùng bộ
atom đó dùng luôn cho association rule và nhận diện thiết bị. Xuyên suốt bài nhóm bám sát một ví dụ là hộ 2222.

## 3. Dữ liệu và tiền xử lý (50 giây)

Nhóm dùng bộ dữ liệu mở năm 2024 của Fluvius gồm 2.400 hộ, ghi điện lấy từ lưới mỗi 15 phút với tổng cộng 84,3 triệu
dòng. Fluvius chọn đều 300 hộ cho mỗi tổ hợp của heat pump, EV và PV, nên mẫu không đại diện toàn Flanders nhưng rất tiện
để kiểm tra liên hệ giữa phân khúc và thiết bị.

Nhóm bổ sung nhiệt độ trung bình ngày từ Open-Meteo (ERA5) cùng 10 ngày lễ Bỉ, và loại cột điện phát lên lưới để tránh
lộ nhãn PV. Sau khi giữ giờ địa phương, bỏ 2 ngày đổi giờ, ngày dưới 0,1 kWh và 10 hộ dưới 180 ngày sạch (giữ lại các
outlier thật theo Tukey), còn lại 2.390 hộ với 857.022 ngày. Tập dữ liệu được chia 70/30 theo hộ và phân tầng theo tám
nhóm thiết bị: 1.673 hộ train và 717 hộ test. *Chỉ hình:* hộ có heat pump tăng từ khoảng 11 kWh lúc trời ấm lên 48 kWh
khi trời quanh âm 3 độ.

## 4. Sparse dictionary learning không âm (55 giây)

Sau khi gộp hai khoảng 15 phút thành nửa giờ, mỗi ngày được tách thành tổng điện năng T và hình dạng tương đối r bằng 48
nhân x chia T (trung bình bằng 1) để tách giờ dùng khỏi lượng điện. Tiếp đó nhóm giải bài toán sparse dictionary learning
với ràng buộc không âm trên cả từ điển D và hệ số thưa C: chuẩn L1 ép phần lớn hệ số về 0, còn ràng buộc không âm giúp
các atom chỉ cộng thêm tải chứ không triệt tiêu nhau, nên mỗi atom đọc ra như một hoạt động có khung giờ cụ thể.

Thử nghiệm trên tập train theo quy tắc ghi trước (trung bình 3 đến 6 atom mỗi ngày, lấy K nhỏ nhất có R bình phương cách
tốt nhất không quá 0,01) chọn được K = 48 và alpha = 2. *Chỉ hình:* trên ngày 13/01 của hộ 2222 (35,6 kWh, ngày dùng
nhiều), đường đen thực tế được tái tạo sát chỉ bằng 5 atom, trong đó riêng atom A01 quanh nửa đêm giải thích 43% điện
năng.

## 5. So sánh feature extraction: PCA, VQ, NMF (55 giây)

Bước so sánh đầu tiên kiểm tra xem sparse dictionary learning có hiệu quả hơn các phương pháp giảm chiều quen thuộc hay
không.

*Chỉ bảng:* trên 100.000 ngày của tập test ở cùng mức khoảng 5 hệ số mỗi ngày, sparse code giải thích 70,0% phương sai
hình dạng ngày, vượt xa PCA 5 thành phần (39,3%) và VQ 48 tâm cụm (46,0%). NMF 48 thành phần tuy đạt 99,6% nhưng phải
dùng tới 43 trên 48 hệ số mỗi ngày nên chỉ để tham chiếu chứ không phải biểu diễn thưa.

Về độ tập trung theo thời gian (locality trong cửa sổ 3 giờ), median của atom đạt 0,528, cao hơn PCA 48 thành phần
(0,253) là 0,276 và vượt ngưỡng 0,20. *Chỉ hình:* 4 atom phía trên đều không âm và gọn trong vài tiếng, trong khi 4 thành
phần PCA phía dưới vừa âm vừa dương và trải dài cả ngày nên khó diễn giải thành từng hoạt động.

## 6. Sơ lược GMM và bốn dạng covariance (55 giây)

Sang bài toán phân cụm hộ, thay vì chỉ gán cứng như k-means, nhóm dùng Gaussian Mixture Model (GMM) mô hình hoá dữ liệu
thành hỗn hợp k phân bố Gaussian học bằng EM, trả về xác suất hậu nghiệm posterior gamma cho biết mức độ chắc chắn của
từng hộ.

*Chỉ hình 2x2 bên phải:* bốn biến thể của GMM khác nhau ở hình dạng ma trận hiệp phương sai Sigma. Spherical chỉ tạo cụm
hình tròn; diag tạo elip song song trục nên bỏ qua tương quan giữa các chiều; tied cho phép elip xoay để giữ tương quan
nhưng dùng chung một Sigma cho mọi cụm; còn full cho mỗi cụm một elip xoay riêng. *Chỉ bảng:* với 48 chiều, các atom có
tương quan rõ (ví dụ các atom đêm cùng tăng ở hộ heat pump), nhưng nếu dùng full thì mỗi cụm tốn tới 1.176 tham số
covariance (rất dễ overfit khi k = 10 mỗi cụm chỉ khoảng 167 hộ train). Vì vậy dạng tied là điểm cân bằng hợp lý: giữ
tương quan atom nhưng chỉ học chung một Sigma từ cả 1.673 hộ.

## 7. So sánh stability theo k: tuần lẻ và tuần chẵn (50 giây)

Để gom nhóm ở cấp hộ, mỗi hộ được tóm tắt bằng atom fingerprint 48 chiều (lấy căn bậc hai tỉ lệ điện năng trung bình của
từng atom để atom hiếm không bị lấn át, rồi chuẩn hoá z-score theo train), đối chiếu thêm với load curve fingerprint.

Vì không có nhãn đúng sẵn, nhóm đánh giá bằng độ ổn định khi gán lại: mô hình học trên 1.673 hộ train sẽ gán nhãn hai
lần cho mỗi hộ test từ các ngày thuộc tuần ISO lẻ và tuần ISO chẵn. Độ trùng khớp đo bằng Adjusted Rand Index (ARI, bằng
1 khi khớp hẳn và gần 0 khi ngẫu nhiên), lấy trung bình qua k từ 2 đến 10 và 5 seed kèm paired bootstrap CI 95%. *Chỉ
hình:* đường đỏ của GMM full tụt thấp nhất ở mọi k từ 3 trở lên.

## 8. So sánh định lượng ba thuật toán clustering (60 giây)

*Chỉ bảng:* ở đây nhóm so sánh ba họ thuật toán clustering là k-means, GMM (với bốn dạng covariance) và phân cụm phân cấp
Agglomerative (với bốn kiểu linkage) trên 717 hộ test. GMM full kém ổn định nhất, thấp hơn k-means tới 0,176. GMM tied
đạt 0,778, nhỉnh hơn k-means 0,015 và toàn bộ khoảng tin cậy nằm trên âm 0,05; cả hai dạng bỏ tương quan là spherical
(0,751) và diag (0,748) đều thấp hơn tied. Ward linkage kém nhẹ k-means 0,020 (khoảng tin cậy từ âm 0,0501 đến dương
0,012). Còn average và single linkage bị chaining nặng khi một cụm gom 93% đến 100% số hộ, nên luôn phải đọc ARI kèm cột
kích thước cụm lớn nhất.

Đáng chú ý nhất, ở GMM tied có 77% hộ test đạt posterior từ 0,9 trở lên và nhóm này chỉ đổi cụm đúng 1,4% số lần giữa
tuần lẻ và tuần chẵn, so với 42% ở phần còn lại. Ngoài ra, nếu chấm BIC/ICL ngay trên tập train thì cả hai đều chọn nhầm
GMM full.

## 9. So sánh cấu hình GMM qua GridSearchCV (50 giây)

Vì BIC trên tập train chọn nhầm GMM full, nhóm tinh chỉnh k từ 2 đến 10 và bốn dạng covariance bằng GridSearchCV 5-fold
trên 1.673 hộ train, chấm bằng BIC trên held-out fold.

*Chỉ hình:* đường đỏ GMM full tăng dốc theo k do phần phạt 1.176 tham số mỗi cụm. GridSearchCV chọn GMM tied với k = 2.
Tuy nhiên ngay tại k = 2, độ ổn định ARI của GMM tied chỉ đạt 0,665, thấp hơn khá nhiều so với mức 0,870 của k-means.
Hơn nữa BIC của k = 3 và k = 4 cách k = 2 dưới một độ lệch chuẩn giữa các fold, cho thấy số cụm không tách rõ.

## 10. Kết quả phân khúc: hai nhóm hành vi dùng điện (45 giây)

Với mô hình GridSearchCV chọn là GMM tied (k = 2), nhóm thu được hai nhóm hành vi rất dễ hình dung. Nhóm S0 (trên hình
ghi là Morning and evening peaks) là nhóm dùng nhiều vào buổi sáng và buổi tối, chiếm 57% số hộ với mức tiêu thụ trung
bình 11,8 kWh mỗi ngày: phụ tải tạo đỉnh lúc 7 giờ sáng và 6 đến 9 giờ tối, ban đêm xuống thấp; có tới 68% hộ trong nhóm
này lắp PV nên buổi trưa tự dùng điện mặt trời, ít mua điện lưới. Nhóm S1 (Late-night load) là nhóm dùng nhiều về đêm,
chiếm 43% số hộ và dùng tới 19,4 kWh mỗi ngày: tải tăng mạnh từ 9 giờ tối tới nửa đêm, gắn với tỉ lệ hộ dùng heat pump
(58%) và sạc xe điện EV (56%) cao hơn hẳn.

Dù chia làm hai nhóm như vậy, thực tế chỉ 57% số hộ đạt độ chắc chắn posterior từ 0,9 trở lên, nên hai nhóm này giống hai
đầu của một dải hành vi liên tục hơn là hai cụm tách rời hẳn. *Chỉ hình:* hộ 2222 (đường đen) thuộc nhóm S1 dùng nhiều về
đêm với độ chắc chắn bằng 1,00.

## 11. Kết quả association rule và targeting rule (45 giây)

Để xác định loại ngày dễ gây tải cao, nhóm khai phá association rule với các atom giải thích từ 10% điện năng ngày kèm
bối cảnh và thiết bị. Apriori và FP-Growth cho ra trùng khớp đúng 2.880 itemset (Apriori nhanh hơn ở quy mô này: 2,4 giây
so với 3,9 giây), và có tới 98,2% rule lặp lại trên tập test.

Rule mạnh nhất là mùa đông có khối đêm A02 thì là ngày dùng nhiều với confidence 0,83 và lift 2,39. *Chỉ hình:* trên hộ
2222, 7 trong 12 ngày khớp là ngày dùng nhiều (58% so với nền 17%). Khi rút ra targeting rule cho từng nhóm, S0 nhắm ngày
có atom 08:00 ở hộ lắp PV (confidence 0,77), còn S1 nhắm ngày có atom 00:30 ở hộ không lắp PV (confidence 0,61).

## 12. So sánh nhận diện heat pump và EV theo tập feature (50 giây)

Vì NMI giữa hai segment và tám nhóm thiết bị chỉ đạt 0,079, nhóm dùng ba classifier (logistic regression, random forest,
gradient boosting) tinh chỉnh bằng GridSearchCV 5-fold trên train và đo AUC một lần trên 717 hộ test để xem feature nào
giúp nhận diện thiết bị tốt nhất.

*Chỉ hình:* thêm atom vào mức dùng nâng AUC heat pump từ 0,866 lên 0,943 và EV từ 0,767 lên 0,813, cả hai khoảng tin cậy
đều nằm hẳn trên 0. Ghép thêm 10 feature thủ công đạt kết quả tốt nhất: 0,963 cho heat pump và 0,838 cho EV. Ngược lại, thêm posterior của
hai segment hầu như không thay đổi gì (+0,004 và +0,001), chứng tỏ thông tin thiết bị nằm ở thời điểm tiêu thụ chi tiết.
Với hộ 2222, mô hình dự đoán heat pump 99% và EV 61%, khớp nhãn Fluvius.

## 13. Sản phẩm ứng dụng minh hoạ (35 giây)

Toàn bộ các mô hình tốt nhất được đóng gói vào ứng dụng web viết bằng Streamlit. Người dùng chọn hộ mẫu hoặc tải lên tệp
CSV 15 phút chuẩn Fluvius để nhận 5 phần: tóm tắt làm sạch, phân tích atom, segment kèm cảnh báo khi posterior dưới 0,9,
xác suất heat pump/EV và các rule đếm lại trên lịch sử hộ. Toàn bộ hệ thống có thể huấn luyện lại bằng một lệnh
`sdgmm train`. *Chỉ hình:* kết quả hiển thị thực tế cho hộ 2222.

## 14. Kết luận, hạn chế và hướng phát triển (50 giây)

Tóm lại có ba kết luận chính: activity atom không âm giúp biểu diễn load curve gọn, dễ đọc và hiệu quả cho cả clustering,
association rule lẫn classification; covariance type quyết định mạnh độ ổn định của GMM nên cần chọn bằng held-out BIC
thay vì BIC trên tập train; và hai segment tạo thành một dải liên tục nên cần kết hợp posterior với atom, còn nhận diện
thiết bị nên dùng trực tiếp atom cùng feature thủ công.

Về hạn chế và hướng mở rộng, dữ liệu mới có năm 2024 và chọn mẫu đều theo thiết bị, đồng thời chưa có cột điện phát lên
lưới nên cần mở rộng sang các năm sau, mẫu ngẫu nhiên và bổ sung dữ liệu phát lưới để tách PV. Nếu triển khai thực tế tại
DSO, cần tuân thủ quyền riêng tư dữ liệu 15 phút (quy định EU) và chỉ dùng dự đoán EV (AUC 0,84) cho quy hoạch lưới cấp
khu vực. Em cảm ơn thầy và các bạn đã lắng nghe ạ.

## Câu hỏi có thể gặp khi vấn đáp

**Vì sao không dùng thẳng PCA cho gọn?** PCA tối ưu sai số tái tạo tuyến tính nhưng component có cả dấu âm dương và trải
đều cả ngày nên không đọc ra hoạt động được. Ở cùng 5 hệ số mỗi ngày, PCA chỉ giải thích 39,3% phương sai so với 70,0%
của atom (slide 5).

**Vì sao LASSO lại cho nghiệm thưa?** Hình học của chuẩn L1 có các đỉnh nhọn nằm trên trục toạ độ nên nghiệm tối ưu dễ rơi
đúng vào 0 ở nhiều hệ số; về mặt xác suất đây là ước lượng MAP khi nhiễu Gaussian và prior dạng mũ.

**GMM khác k-means ở điểm nào?** k-means gán cứng theo khoảng cách Euclid (ngầm định cụm hình cầu đều nhau). GMM mô hình
hoá hỗn hợp Gaussian học bằng EM, gán mềm qua posterior và linh hoạt hình dạng cụm nhờ ma trận covariance.

**Vì sao chọn covariance tied thay vì diag hay full?** Các atom tương quan khá rõ (trị tuyệt đối tương quan TB 0,22; nhóm
atom đêm A03–A07 đạt 0,40; 3 trục chính đầu giải thích 46% phương sai) nên diag/spherical bỏ sót (ARI 0,748 và 0,751 thấp
hơn tied 0,778). Còn full cần 1.176 tham số covariance mỗi cụm nên dễ overfit khi k = 10 mỗi cụm chỉ khoảng 167 hộ train.

**Đồ án có dùng thuật toán KNN không?** Dạ không. KNN là thuật toán phân lớp có giám sát; chữ k trong bài là số cụm của
k-means.

**Vì sao chấm BIC trên tập train lại chọn sai?** Trên tập đã huấn luyện, GMM full đẩy log-likelihood tăng nhanh hơn mức
phạt $p \ln n$ của BIC; khi chấm trên held-out fold, hiện tượng overfit mới bộc lộ rõ.

**ARI khác accuracy ở chỗ nào?** Nhãn cụm không có thứ tự cố định nên không so khớp trực tiếp như accuracy. ARI so từng
cặp hộ có nằm chung cụm ở hai lần gán hay không và trừ đi phần trùng khớp do ngẫu nhiên.

**Vì sao chia train/test theo hộ thay vì chia theo ngày?** Các ngày của cùng một hộ rất giống nhau; chia theo ngày sẽ gây
rò rỉ dữ liệu vì mô hình đã thấy hộ test trong lúc train.

**Vì sao không dùng cột điện năng phát lên lưới?** Fluvius xác định nhãn PV trực tiếp từ việc công tơ có phát điện lên
lưới hay không, nên dùng cột này sẽ làm lộ nhãn.

**Agglomerative clustering gán hộ mới bằng cách nào?** Do không có hàm gán sẵn, nhóm tính centroid từng cụm trên tập train
rồi gán hộ test vào centroid gần nhất.

**Tại sao Apriori lại chạy nhanh hơn FP-Growth ở bài này?** Tập từ vựng chỉ có 66 item và luật dài tối đa 3 item nên số
ứng viên nhỏ; Apriori tận dụng tốt phép toán vector trên ma trận Boolean, còn FP-Growth mất chi phí dựng và duyệt cây
FP-tree.
