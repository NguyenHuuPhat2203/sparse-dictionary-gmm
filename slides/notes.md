# Lời thoại cho slides.pdf

20 trang, thời lượng khoảng 15 đến 16 phút (trung bình khoảng 45 đến 50 giây mỗi trang). Gợi ý chia cho nhóm 4 thành
viên (mỗi bạn 5 trang):
- Thành viên 1 (trang 1–5): Tiêu đề, bối cảnh, vấn đề & hướng tiếp cận, dữ liệu và chuẩn hoá ngày.
- Thành viên 2 (trang 6–10): Sparse dictionary learning, so sánh PCA/VQ/NMF, atom fingerprint, lý do chọn GMM tied và cách đo stability.
- Thành viên 3 (trang 11–15): So sánh thuật toán, chi phí tính toán, GridSearchCV, hai segment và association rule.
- Thành viên 4 (trang 16–20): Nhận diện thiết bị, ứng dụng minh hoạ, tổng kết 7 giả thuyết, hạn chế & ràng buộc thực tế, kết luận & hướng phát triển.

Ví dụ theo suốt bài trình bày là hộ 2222 (meter 2222 trong `app/samples/`): hộ có heat pump và EV, không có PV. Các
đoạn in nghiêng là gợi ý thao tác chỉ vào hình hoặc bảng trên slide.

## 1. Tiêu đề (15 giây)

Em chào thầy và các bạn. Hôm nay nhóm em xin trình bày bài tập lớn môn Khai phá dữ liệu với đề tài phân nhóm hộ gia đình
ở vùng Flanders theo hành vi dùng điện, sử dụng sparse dictionary learning và Gaussian Mixture Model.

## 2. Bối cảnh thực tế (50 giây)

Trước khi đi vào thuật toán, nhóm em xin dẫn nhanh từ bối cảnh thực tế của bài toán. Trước đây thói quen dùng điện của
hộ gia đình khá dễ đoán, chủ yếu dồn vào buổi sáng và buổi tối. Nhưng gần đây, khi nhiều hộ lắp bơm nhiệt (heat pump),
sạc xe điện (EV) tại nhà hoặc gắn điện mặt trời áp mái (PV), lượng điện lấy từ lưới thay đổi mạnh cả về độ lớn lẫn khung
giờ. *Chỉ hình phía dưới:* như ba biểu đồ so sánh ở đây, heat pump kéo tải tăng vào ban đêm và sáng sớm, EV tạo khối
tiêu thụ cuối tối và nửa đêm, còn hộ có PV gần như không lấy điện lưới vào buổi trưa.

Cùng với đó, đồng hồ điện thông minh ghi số liệu mỗi 15 phút cho phép phân tích thói quen tiêu thụ chi tiết từng hộ.
Vùng Flanders của Bỉ là một bối cảnh rất rõ nét: từ ngày 1/1/2023, phí dùng lưới ở đây tính theo công suất đỉnh hằng
tháng (capacity tariff), nên thời điểm dùng điện tác động trực tiếp tới hoá đơn. Vì vậy Fluvius, công ty vận hành lưới
phân phối địa phương, cần hiểu các hộ đang dùng điện theo những nhóm hành vi nào để quy hoạch lưới và thiết kế các chương
trình demand response.

## 3. Vấn đề và hướng tiếp cận (50 giây)

Hướng làm quen thuộc là gom cụm trực tiếp đường cong phụ tải 48 nửa giờ. Tuy nhiên cách này vướng hai điểm: thứ nhất,
đường cong từng ngày khá nhiễu và clustering trực tiếp ép cả một ngày rơi vào đúng một khuôn mẫu, trong khi thực tế một
ngày gồm nhiều hoạt động cộng lại như dậy sớm, nấu ăn, sưởi hay sạc xe; thứ hai, đường cong liên tục không đưa thẳng vào
khai phá luật kết hợp được.

Do đó, nhóm học từ dữ liệu 48 "activity atom" không âm rồi viết mỗi ngày thành tổng của khoảng 5 atom. *Chỉ sơ đồ:* từ
dữ liệu 15 phút thô, mỗi ngày được tách thành tổng lượng điện và hình dạng, mã hoá bằng vài atom, gộp lên cấp hộ thành
atom fingerprint rồi đưa vào GMM để phân nhóm. Cùng bộ atom này, nhóm dùng luôn cho association rule và bài toán nhận
diện thiết bị. Xuyên suốt bài hôm nay, nhóm sẽ theo sát một ví dụ cụ thể là hộ 2222, một hộ trong tập test có heat pump
và EV nhưng không lắp PV.

## 4. Dữ liệu và tiền xử lý (50 giây)

Về dữ liệu, nhóm sử dụng bộ dữ liệu mở năm 2024 của Fluvius gồm 2.400 công tơ hộ gia đình, ghi điện năng lấy từ lưới mỗi
15 phút với tổng cộng 84,3 triệu dòng. Fluvius chọn đều 300 hộ cho mỗi tổ hợp của heat pump, EV và PV, nên mỗi thiết bị
xuất hiện ở đúng một nửa số hộ; mẫu này không đại diện cho toàn bộ dân cư Flanders nhưng rất thuận tiện để kiểm chứng mối
liên hệ giữa phân khúc và thiết bị.

Nhóm bổ sung nhiệt độ trung bình ngày từ Open-Meteo (dựa trên ERA5) cùng 10 ngày lễ của Bỉ, và cố tình không dùng cột
điện phát lên lưới để tránh lộ nhãn PV. Ở bước làm sạch, nhóm giữ giờ địa phương, bỏ 2 ngày đổi giờ, các ngày dùng dưới
0,1 kWh và 10 hộ có ít hơn 180 ngày sạch; các outlier thống kê theo quy tắc Tukey được giữ lại vì phản ánh ngày lạnh hoặc
ngày đi vắng thật. Sau làm sạch còn 2.390 hộ với 857.022 hộ-ngày, chia train/test 70/30 theo hộ và phân tầng theo tám
nhóm thiết bị. *Chỉ hình:* biểu đồ cho thấy hộ dùng heat pump tăng mức tiêu thụ từ khoảng 11 kWh lúc trời ấm lên 48 kWh
khi trời quanh âm 3 độ.

## 5. Chuẩn hoá ngày: ví dụ hộ 2222 (45 giây)

Để hình dung bước chuẩn hoá, mình xem ngày 13/01/2024 của hộ 2222. Sau khi gộp hai khoảng 15 phút thành nửa giờ, mỗi ngày
có 48 điểm và được tách thành hai phần: T là tổng kWh tiêu thụ trong ngày, còn r là hình dạng tương đối bằng 48 nhân x
chia T sao cho trung bình của r luôn bằng 1.

Cách tách này giữ riêng mức tiêu thụ và giờ giấc sinh hoạt: hai hộ có thói quen giống hệt nhau, dù một nhà dùng gấp đôi
điện, vẫn có cùng hình dạng r. *Chỉ hình:* riêng ngày 13/01 này, hộ 2222 dùng 35,6 kWh, vượt 1,25 lần mức median 23,3 kWh
của chính hộ đó nên được gắn nhãn là ngày dùng nhiều, với tải dồn mạnh vào 0:00 đến 4:00 sáng và 21:00 đến 23:00 tối.

## 6. Sparse dictionary learning (60 giây)

Tiếp theo là bước trích xuất đặc trưng bằng sparse dictionary learning. Bài toán tối ưu tìm đồng thời bộ từ điển D gồm K
atom và ma trận hệ số thưa C sao cho C nhân D xấp xỉ ma trận hình dạng R. Số hạng phạt L1 ép phần lớn hệ số về 0 (alpha
càng lớn thì code càng thưa), còn điều kiện độ dài mỗi atom bằng 1 ngăn từ điển phình to làm nhỏ hệ số.

Điểm quan trọng là ràng buộc không âm trên cả D và C: các atom chỉ cộng gộp thêm tải chứ không triệt tiêu lẫn nhau, nên
mỗi atom đọc ra tự nhiên như một hoạt động có khung giờ cụ thể. Qua thử nghiệm trên tập hộ train theo quy tắc ghi trước
(trung bình 3 đến 6 atom mỗi ngày, lấy K nhỏ nhất có R bình phương không kém mức tốt nhất quá 0,01), nhóm chọn được K = 48
và alpha = 2.

*Chỉ hình:* quay lại ngày 13/01 của hộ 2222, đường đen thực tế được tái tạo sát bằng 5 vùng màu. Riêng atom A01 quanh nửa
đêm giải thích 43% điện năng, A02 lúc 0:30 thêm 11%, còn A44 lúc 22:00 ứng với khối tiêu thụ buổi tối.

## 7. So sánh với PCA, VQ và NMF (55 giây)

Giả thuyết 1 kiểm tra xem sparse dictionary learning có vượt trội hơn PCA và VQ khi giữ cùng số hệ số hay không, đồng
thời có gọn về thời gian hơn PCA không.

*Chỉ bảng:* trên 100.000 ngày của tập test, với khoảng 5 hệ số mỗi ngày, sparse code giải thích được 70,0% phương sai
hình dạng ngày, vượt xa PCA 5 thành phần (39,3%) và VQ 48 tâm cụm (46,0%). NMF 48 thành phần tuy đạt 99,6% nhưng phải
dùng tới 43 hệ số mỗi ngày nên chỉ để tham chiếu chứ không phải biểu diễn thưa.

Về độ tập trung theo thời gian (locality, tức phần khối lượng lớn nhất rơi vào một cửa sổ 3 giờ), median của atom đạt
0,528, cao hơn PCA 48 thành phần (0,253) là 0,276 và vượt ngưỡng 0,20. *Chỉ hình:* 4 atom phía trên đều không âm và gọn
trong vài giờ, còn 4 thành phần PCA phía dưới vừa âm vừa dương và trải cả ngày nên khó đọc thành hoạt động.

## 8. Atom fingerprint ở cấp hộ (45 giây)

Để gom nhóm ở cấp độ hộ gia đình, mỗi hộ được tóm tắt bằng một vector 48 chiều gọi là atom fingerprint: với mỗi atom,
nhóm lấy trung bình tỉ lệ điện năng nó giải thích trên mọi ngày sạch của hộ rồi lấy căn bậc hai, sau đó chuẩn hoá z-score
theo tập train. Phép lấy căn giúp những atom ít gặp không bị lấn át bởi vài atom phổ biến. Nhóm cũng tạo thêm load curve
fingerprint (hình dạng trung bình của hộ) để đối chứng.

*Chỉ hình:* nhìn vào hộ 2222 so với đường đứt trung bình của 2.390 hộ, điện năng dồn rất rõ vào các atom ban đêm: riêng
atom A01 giải thích tới 37% điện năng của hộ, so với mức trung bình toàn mẫu chỉ 9%.

## 9. Lý do chọn GMM tied (50 giây)

Sang khâu phân cụm, nhóm định hướng sử dụng GMM với covariance dạng tied. *Chỉ công thức:* GMM mô hình hoá dữ liệu như
hỗn hợp k phân bố Gaussian học bằng EM, với Sigma dùng chung cho mọi segment (tied) và gamma là posterior probability cho
biết độ chắc chắn khi xếp hộ h vào segment j.

*Chỉ bảng:* có bốn lý do xuất phát từ đặc điểm dữ liệu. Thứ nhất, các hộ trải trên dải liên tục nên DSO cần biết hộ nào
xếp nhóm chắc chắn nhờ posterior, còn k-means chỉ cho nhãn cứng. Thứ hai, các atom tương quan khá rõ (ví dụ nhóm atom
đêm cùng tăng ở hộ heat pump) nên ma trận covariance cần có phần ngoài đường chéo, điều spherical và diag bỏ qua. Thứ ba,
với k = 10 mỗi cụm chỉ có khoảng 167 hộ train, nên GMM full (1.176 tham số covariance mỗi cụm) rất dễ overfit, trong khi
tied gộp cả 1.673 hộ để học một Sigma chung. Cuối cùng, ứng dụng cần gán được cho hộ mới, điều phân cụm phân cấp không
làm trực tiếp được. Lập luận này sẽ được kiểm chứng ngay ở hai slide sau.

## 10. Cách đo stability (50 giây)

Vì bài toán phân nhóm không có nhãn đúng sẵn, nhóm chọn độ ổn định khi gán lại làm chỉ số đánh giá chính: một kết quả
phân khúc tốt không nên đổi lung tung chỉ vì ta lấy số liệu ở các tuần khác nhau.

Mô hình huấn luyện trên 1.673 hộ train sẽ gán nhãn hai lần cho mỗi hộ trong 717 hộ test: một lần từ các ngày thuộc tuần
ISO lẻ, và một lần từ các ngày thuộc tuần ISO chẵn. Mức trùng khớp đo bằng Adjusted Rand Index (ARI, bằng 1 khi khớp hoàn
toàn và gần 0 khi như ngẫu nhiên), lấy trung bình qua k từ 2 đến 10 cùng 5 seed, rồi dùng paired bootstrap để lấy khoảng
tin cậy 95% cho hiệu số so với k-means. *Chỉ hình:* đường đỏ của GMM full tụt thấp nhất ở mọi k từ 3 trở lên. Riêng hộ
2222 thì cả tuần lẻ lẫn tuần chẵn đều vào S1.

## 11. So sánh ba thuật toán clustering (60 giây)

*Chỉ bảng:* đây là kết quả trên 717 hộ test. GMM full kém ổn định nhất, thấp hơn k-means tới 0,176 và toàn bộ khoảng tin
cậy nằm dưới 0, xác nhận giả thuyết 2. Ngược lại, GMM tied đạt 0,778, nhỉnh hơn k-means 0,015 và cao hơn hẳn ngưỡng âm
0,05, xác nhận giả thuyết 3. Các dạng bỏ qua tương quan là GMM spherical (0,751) và diag (0,748) cũng thấp hơn tied. Với
Ward linkage, mức chênh là âm 0,020 nhưng cận dưới chạm âm 0,0501, lố qua ngưỡng đúng 0,0001 nên nhóm giữ nguyên tắc ghi
"chưa kết luận". Còn average và single linkage bị chaining nặng khi một cụm nuốt từ 93% đến 100% số hộ, nên không thể chỉ
nhìn ARI mà phải đọc kèm kích thước cụm lớn nhất.

Điểm xác nhận rõ giá trị của GMM tied là: 77% hộ test có posterior từ 0,9 trở lên, và nhóm xếp chắc chắn này chỉ đổi cụm
đúng 1,4% số lần giữa tuần lẻ và tuần chẵn, so với 42% ở các hộ còn lại. Ngoài ra, nếu chấm BIC hay ICL ngay trên tập
train thì cả hai đều chọn nhầm GMM full.

## 12. Chi phí tính toán (40 giây)

Nhóm cũng đo thời gian chạy và bộ nhớ trên laptop Intel i7-11800H chạy đơn luồng CPU. Ở cấp hộ gia đình (1.673 hộ train,
k = 10), mọi thuật toán đều rất nhẹ, chỉ mất từ 0,10 đến 1,42 giây nên tốc độ không ảnh hưởng tới việc chọn mô hình.

Nhưng khi chuyển sang cấp hộ-ngày, chênh lệch chi phí tăng vọt. *Chỉ bảng:* trên 100.000 ngày, mỗi vòng lặp EM của GMM
full chậm gấp 61 lần một vòng của k-means, còn GMM tied chậm gấp 36 lần. Nặng hơn nữa là agglomerative clustering do phải
lưu ma trận khoảng cách cỡ n bình phương: mới 10.000 ngày đã tốn 429 MiB, nên nếu chạy trên toàn bộ 599.598 ngày train sẽ
cần tới khoảng 1.339 GiB bộ nhớ và hoàn toàn không khả thi.

## 13. GridSearchCV chọn GMM tied với k = 2 (50 giây)

Vì BIC trên tập train chọn nhầm mô hình overfit, nhóm dùng GridSearchCV với 5-fold cross-validation trên 1.673 hộ train,
chấm BIC trên held-out fold cho k từ 2 đến 10 và bốn dạng covariance. Nhắc nhanh BIC bằng âm 2 lần log-likelihood cộng p
nhân log n, càng thấp càng tốt.

*Chỉ hình:* đường đỏ GMM full tăng dựng đứng theo k do phần phạt 1.176 tham số mỗi cụm. GridSearchCV chọn GMM tied với
k = 2, nên giả thuyết 5a đúng. Tuy nhiên 5b sai: tại k = 2, ARI của GMM tied chỉ đạt 0,665 so với 0,870 của k-means. Đồng
thời BIC của k = 3 và k = 4 cách k = 2 chưa tới một độ lệch chuẩn giữa các fold, cho thấy dữ liệu không có một mốc số cụm
rõ rệt.

## 14. Hai segment tìm được (45 giây)

Dùng đúng cấu hình GridSearchCV chọn là GMM tied với k = 2, nhóm thu được hai phân khúc. S0 "Morning and evening peaks"
chiếm 57% số hộ (11,8 kWh/ngày), nổi bật với đỉnh lúc 7 giờ sáng và 6 đến 9 giờ tối; có tới 68% hộ trong nhóm lắp PV. S1
"Late-night load" chiếm 43% số hộ (19,4 kWh/ngày), đỉnh tải dồn quanh nửa đêm, với tỉ lệ heat pump (58%) và EV (56%) cao
hơn hẳn.

Vì toàn mẫu chỉ có 57% số hộ đạt posterior từ 0,9 trở lên, hợp lý hơn là xem hai segment như hai đầu của một dải hành vi
liên tục chứ không phải hai cụm tách rời. *Chỉ hình:* hộ 2222 (đường đen) rơi chắc chắn vào S1 với posterior bằng 1,00.

## 15. Association rule và targeting rule (55 giây)

Để biết loại ngày nào dễ gây tiêu thụ cao, nhóm coi mỗi hộ-ngày là một transaction gồm các atom giải thích từ 10% điện
năng cùng bối cảnh ngày, thiết bị và mức dùng so với median của hộ (tổng 66 item). Chạy song song Apriori và FP-Growth
trên tập train cho ra đúng cùng 2.880 frequent itemset; ở quy mô 66 item và độ dài tối đa 3 này, Apriori thậm chí chạy
nhanh hơn (2,4 giây so với 3,9 giây). Đem 508 rule kiểm tra trên tập test thì 98,2% vẫn giữ lift từ 1,1 trở lên, xác nhận
giả thuyết 6.

Rule mạnh nhất là mùa đông có khối đêm A02 thì là ngày dùng nhiều (confidence 0,83, lift 2,39). *Chỉ hình:* riêng ở hộ
2222, trong 12 ngày khớp có 7 ngày dùng nhiều (58%, so với nền chỉ 17%). Khi đếm lại trong từng segment để chọn targeting
rule, S0 nhắm ngày có atom 08:00 rộng ở hộ có PV (confidence 0,77, lift 2,18), còn S1 nhắm ngày có atom 00:30 rộng ở hộ
không có PV (confidence 0,61, lift 1,84).

## 16. Nhận diện heat pump và EV (50 giây)

Đối chiếu hai segment với tám nhóm thiết bị cho NMI chỉ 0,079, nên nhóm kiểm tra tiếp xem đường cong lấy điện từ lưới
chứa bao nhiêu thông tin về thiết bị bằng ba classifier (logistic regression, random forest, gradient boosting), chọn bằng
GridSearchCV 5-fold trên tập train và đo AUC một lần trên 717 hộ test.

*Chỉ hình:* thêm atom vào mức dùng giúp AUC heat pump tăng từ 0,866 lên 0,943 và EV từ 0,767 lên 0,813, xác nhận giả
thuyết 7. Khi ghép thêm 10 feature thủ công nữa, mô hình đạt tốt nhất với AUC 0,963 cho heat pump và 0,838 cho EV. Ngược
lại, thêm posterior của hai segment hầu như không cải thiện gì (chỉ cộng 0,004 và 0,001), chứng tỏ dấu vết thiết bị nằm ở
thời điểm dùng điện chi tiết hơn là nhãn phân khúc. Với hộ 2222, mô hình dự đoán heat pump 99% và EV 61%, khớp nhãn của
Fluvius.

## 17. Ứng dụng minh hoạ (40 giây)

Nhóm đóng gói toàn bộ quy trình suy luận thành ứng dụng web bằng Streamlit. Người dùng chọn hộ mẫu hoặc tải lên tệp CSV
15 phút theo định dạng Fluvius; ứng dụng tự làm sạch đúng chuẩn huấn luyện rồi hiển thị 5 phần: tóm tắt làm sạch, phân
tích atom từng ngày, segment kèm cảnh báo khi posterior dưới 0,9, xác suất có heat pump và EV, cùng các rule đếm lại cho
hộ. Toàn bộ mô hình có thể huấn luyện lại bằng một lệnh `sdgmm train`. *Chỉ hình:* đây là kết quả chạy thực tế cho hộ
2222.

## 18. Tổng kết 7 giả thuyết (35 giây)

Bảng này tổng hợp lại toàn bộ 7 giả thuyết (tách giả thuyết 5 thành 5a và 5b nên có 8 mục kiểm định). Tất cả giả thuyết,
chỉ số và ngưỡng đều được commit vào git trước khi chạy thí nghiệm để tránh chỉnh tiêu chí theo kết quả. Tổng cộng có 6
mục đúng, 1 mục sai là 5b (GMM tied tại k = 2 kém ổn định hơn k-means) và 1 mục chưa kết luận là Ward linkage do cận dưới
chạm sát ngưỡng.

## 19. Hạn chế và ràng buộc thực tế (50 giây)

Khi nhìn nhận kết quả một cách thận trọng, đồ án còn bốn hạn chế chính: dữ liệu mới gói gọn trong năm 2024 nên chưa kiểm
tra được tính bền vững qua nhiều năm; mẫu chọn cân bằng 300 hộ mỗi tổ hợp nên chưa đại diện toàn Flanders; chưa có cột
điện phát lên lưới nên ở hộ PV còn lẫn thời tiết; và nhãn EV bằng 0 chưa chắc chắn hộ không có xe điện.

Nếu triển khai thực tế tại một DSO, còn cần lưu ý các ràng buộc ngoài dữ liệu: số liệu 15 phút là dữ liệu cá nhân theo quy
định EU nên cần tổng hợp theo nhóm và xin đồng ý khi tiếp thị; với AUC EV ở mức 0,84, sai số còn cao nên chỉ nên dùng
cho quy hoạch lưới khu vực chứ không áp biểu giá riêng cho từng hộ; cần tính đến việc hộ đã tự tránh đỉnh vì capacity
tariff; và phải huấn luyện lại mô hình hằng năm.

## 20. Kết luận và hướng phát triển (45 giây)

Tóm lại, có ba kết luận chính từ đồ án: thứ nhất, activity atom không âm giúp biến load curve thành vài hoạt động dễ đọc
và hữu ích cho cả phân cụm, luật kết hợp lẫn phân lớp thiết bị; thứ hai, covariance type quyết định độ ổn định của GMM và
cần chọn bằng held-out BIC thay vì BIC trên tập train; thứ ba, hai segment tạo thành một dải liên tục nên cần dùng kèm
posterior và atom thay vì chỉ nhìn nhãn cứng.

Về hướng phát triển, nhóm đề xuất mở rộng sang dữ liệu các năm tiếp theo và mẫu ngẫu nhiên của Fluvius, bổ sung cột điện
phát lên lưới cùng độ phân giải 15 phút gốc, và thử nghiệm mô hình phân cấp (hierarchical mixture model) thay cho phân
khúc cố định theo năm.

Phần trình bày của nhóm em đến đây là hết. Em cảm ơn thầy và các bạn đã lắng nghe, rất mong nhận được góp ý và câu hỏi
của thầy ạ.

## Câu hỏi có thể gặp khi vấn đáp

**Vì sao không dùng thẳng PCA cho gọn?** PCA tối ưu sai số tái tạo ở cùng số chiều tuyến tính, nhưng các thành phần PCA
có cả dấu âm dương và trải đều cả ngày nên không đọc ra hoạt động được. Hơn nữa ở cùng mức 5 hệ số mỗi ngày, PCA chỉ
giải thích 39,3% phương sai so với 70,0% của atom (slide 7).

**Vì sao LASSO lại cho nghiệm thưa?** Hình học của chuẩn L1 có các đỉnh nhọn nằm trên các trục toạ độ, nên khi tối ưu hoá
nghiệm rất dễ rơi đúng vào giá trị 0 ở nhiều hệ số. Xét theo góc nhìn xác suất, nghiệm LASSO không âm tương đương ước
lượng MAP với nhiễu Gaussian và phân bố tiên nghiệm dạng mũ.

**GMM khác k-means ở điểm nào?** k-means gán cứng theo khoảng cách Euclid nên mặc định các cụm hình cầu và kích thước tương
đồng. GMM xem dữ liệu là hỗn hợp các phân bố Gaussian, học bằng EM, cho phép gán mềm bằng xác suất posterior và mô tả
hình dạng cụm linh hoạt hơn qua ma trận covariance. Có thể xem k-means gần như trường hợp đặc biệt của GMM spherical có
phương sai bằng nhau và gán cứng.

**Bốn covariance type khác nhau thế nào?** Spherical chỉ dùng một phương sai chung cho mọi chiều của mỗi cụm; diag dùng ma
trận đường chéo (bỏ qua tương quan giữa các chiều); tied dùng chung một ma trận covariance đầy đủ cho tất cả các cụm; còn
full cho mỗi cụm một ma trận đầy đủ riêng. Với 48 chiều, mỗi cụm của GMM full có tới 1.176 tham số covariance.

**Vì sao chọn covariance tied thay vì diag?** Các chiều của atom fingerprint có tương quan khá rõ: trên 1.673 hộ train,
trị tuyệt đối tương quan trung bình giữa hai atom là 0,22, riêng nhóm atom đêm A03 đến A07 đạt 0,40 và ba trục chính đầu
đã giải thích 46% phương sai. Diag và spherical bỏ qua hoàn toàn tương quan này, nên ARI của chúng (0,748 và 0,751) cũng
thấp hơn tied (0,778).

**Đồ án có dùng thuật toán KNN không?** Dạ không. KNN là thuật toán phân lớp có giám sát (cần nhãn), còn chữ k trong bài
là của k-means (thuật toán phân cụm không giám sát), trong đó k ký hiệu số cụm.

**Vì sao chấm BIC trên tập train lại chọn sai?** Ngay trên dữ liệu đã huấn luyện, mô hình quá linh hoạt như GMM full đẩy
log-likelihood tăng nhanh hơn mức phạt $p \ln n$ của BIC. Khi đem chấm trên held-out fold, hiện tượng overfit mới bộc lộ
ra rõ.

**ARI khác accuracy ở chỗ nào?** Trong phân cụm không có thứ tự nhãn cố định (nhãn cụm 0 hay cụm 1 đổi chỗ cho nhau vẫn là
một kết quả như nhau), nên không so trực tiếp từng nhãn như accuracy được. ARI kiểm tra trên từng cặp hộ xem chúng có cùng
nằm chung cụm ở hai lần gán hay không, đồng thời trừ đi phần trùng khớp kỳ vọng do ngẫu nhiên.

**Vì sao phải chia train/test theo hộ thay vì chia theo ngày?** Các ngày trong năm của cùng một hộ có thói quen rất giống
nhau. Nếu chia ngẫu nhiên theo ngày, mô hình sẽ nhìn thấy hộ đó ngay lúc huấn luyện, làm kết quả đánh giá tốt giả tạo do
rò rỉ dữ liệu.

**Vì sao không dùng cột điện năng phát lên lưới?** Do Fluvius xác định nhãn PV trực tiếp từ việc công tơ có phát điện lên
lưới hay không. Đưa cột này vào mô hình sẽ làm lộ thẳng nhãn PV.

**Agglomerative clustering gán nhãn cho hộ mới bằng cách nào?** Thuật toán phân cấp không có sẵn hàm dự đoán cho điểm
mới, nên nhóm tính centroid của từng cụm trên tập train rồi gán hộ test vào cụm có centroid gần nhất.

**Tại sao chọn ngưỡng atom giải thích từ 10% điện năng trở lên mới tính là item?** Đây là ngưỡng nhóm đặt trước trong
protocol để lọc bớt nhiễu nhỏ: một atom phải đóng góp ít nhất 10% lượng điện của ngày thì mới xem là hoạt động thực sự
diễn ra trong ngày hôm đó.

**Tại sao Apriori lại chạy nhanh hơn FP-Growth ở bài này?** Vì tập từ vựng chỉ có 66 item và luật giới hạn độ dài tối đa
3 item, nên số ứng viên sinh ra không lớn và Apriori tận dụng rất tốt phép tính vector trên ma trận Boolean của mlxtend,
trong khi FP-Growth tốn chi phí dựng và duyệt cây FP-tree. Ưu thế của FP-Growth chỉ thể hiện rõ khi có rất nhiều item, mẫu
dài hoặc minimum support rất thấp.
