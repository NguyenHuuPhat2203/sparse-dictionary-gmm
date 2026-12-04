# Lời thoại cho slides.pdf

17 trang, khoảng 14 đến 15 phút, trung bình 50 giây mỗi trang. Ví dụ xuyên suốt là hộ 2222 (meter 2222 trong
`app/samples/`): có heat pump và EV, không có PV. Chữ in nghiêng là chỗ chỉ vào hình.

## 1. Tiêu đề (15 giây)

Chào thầy. Nhóm em trình bày đồ án household segmentation ở Flanders theo hành vi dùng điện, dùng sparse dictionary
learning và Gaussian Mixture Model.

## 2. Ý tưởng (60 giây)

Fluvius là công ty vận hành lưới điện phân phối ở Flanders. Họ cần biết các hộ dùng điện theo những kiểu nào để
thiết kế chương trình cho từng nhóm, ví dụ khuyến khích hộ dời tải khỏi giờ cao điểm.

Cách thường làm là clustering các load curve. Vấn đề là load curve rất nhiễu, và clustering thẳng ép mỗi ngày vào
đúng một dạng, trong khi một ngày thật là vài hoạt động cộng lại: dậy sớm, nấu ăn, sạc xe, sưởi.

Nên nhóm học từ dữ liệu 48 "activity atom" không âm, rồi viết mỗi ngày thành tổng của khoảng 5 atom. *Chỉ sơ đồ:*
từ số liệu 15 phút, mỗi ngày được tách thành lượng điện và hình dạng, hình dạng được mã hoá bằng vài atom, gộp
theo hộ thành fingerprint, rồi GMM chia hộ thành segment. Atom còn được dùng làm item cho association rule và làm
feature để nhận ra heat pump, EV.

Suốt bài em sẽ theo một hộ cụ thể là hộ 2222.

## 3. Dữ liệu (50 giây)

Bộ dữ liệu mở của Fluvius: điện năng lấy từ lưới theo từng 15 phút của 2.400 hộ trong năm 2024, 84,3 triệu dòng.
Fluvius chọn 300 công tơ cho mỗi tổ hợp của heat pump, EV và PV, nên mỗi thiết bị có ở đúng một nửa số hộ. Mẫu này
không đại diện cho cả Flanders, nhưng rất tiện để kiểm tra xem segment có liên quan tới thiết bị hay không.

Sau data cleaning còn 2.390 hộ và 857.022 hộ-ngày. Chia train và test theo hộ, không theo ngày, để các ngày của
cùng một hộ không nằm ở cả hai phía.

*Chỉ hình:* hộ có heat pump dùng từ 11 kWh mỗi ngày khi trời ấm lên 48 kWh khi trời khoảng âm 3 độ. Thiết bị làm
thay đổi cả lượng điện lẫn hình dạng ngày.

## 4. Ví dụ một ngày (50 giây)

Đây là ngày 13/1 của hộ 2222. Mỗi ngày có 48 giá trị nửa giờ. Nhóm tách ra hai phần: T là tổng kWh của ngày, r là
hình dạng tương đối, bằng 48 nhân x chia T, nên trung bình của r bằng 1.

Tách như vậy để lượng điện và thời điểm dùng không lẫn vào nhau: hai hộ cùng thói quen nhưng một hộ dùng gấp đôi
vẫn có cùng r.

*Chỉ hình:* ngày này dùng 35,6 kWh, hơn 1,25 lần ngày median của hộ, nên được tính là ngày dùng nhiều. Tải dồn vào
nửa đêm tới 4 giờ sáng và cuối buổi tối.

## 5. Sparse dictionary learning (70 giây)

Bài toán: tìm dictionary D và sparse code C sao cho R xấp xỉ C nhân D. Số hạng đầu là sai số tái tạo, số hạng
sau phạt tổng trị tuyệt đối các coefficient để code thưa; alpha càng lớn thì càng ít atom khác 0. Mỗi atom có độ
dài bằng 1 để dictionary không phình ra làm nhỏ coefficient.

Điểm khác với dictionary learning thông thường là ràng buộc không âm. Atom chỉ được cộng thêm tải, không trừ, nên
mỗi atom đọc được như một hoạt động có giờ.

K = 48 và alpha = 2 được chọn bằng pilot chỉ trên hộ train, theo quy tắc ghi trước: trung bình 3 đến 6 atom mỗi ngày,
lấy K nhỏ nhất mà R bình phương cách tốt nhất không quá 0,01.

*Chỉ hình:* ngày 13/1 được tái tạo bằng 5 atom. A01 quanh nửa đêm giải thích 43% điện năng, A02 lúc 0:30 thêm 11%,
A44 lúc 22:00 là khối buổi tối.

## 6. So với PCA, VQ, NMF (60 giây)

Giả thuyết 1: với cùng số coefficient, atom tái tạo hình dạng ngày tốt hơn PCA và VQ, và gọn về thời gian hơn PCA.

*Chỉ bảng:* trên 100.000 ngày của hộ test, atom giải thích 70,0% variance với khoảng 5 coefficient; PCA 5
component chỉ 39,3%; VQ, tức mỗi ngày thay bằng một centroid, 46,0%. NMF đạt 99,6% nhưng dùng 43 coefficient mỗi
ngày, nên chỉ là tham chiếu, không so cùng hạng.

Locality là phần khối lượng lớn nhất của một component nằm trong một cửa sổ 3 giờ. Median locality của atom là 0,528,
của PCA 48 component là 0,253: cao hơn 0,276, vượt ngưỡng 0,20 đã ghi trước, nên phần (b) cũng đúng. *Chỉ hình:* atom
dương và tập trung trong vài giờ, còn component của PCA có cả dấu âm và dương, trải khắp ngày, nên khó đọc thành một
hoạt động.

## 7. Atom fingerprint (50 giây)

Để chia hộ, cần một vector cho mỗi hộ. Với mỗi atom, lấy phần điện năng trung bình mà atom đó giải thích qua mọi
ngày của hộ, rồi lấy căn bậc hai. Căn bậc hai giúp các atom ít gặp không bị các atom phổ biến lấn át. Vector 48
chiều này được chuẩn hoá z-score bằng trung bình và standard deviation của hộ train.

Để so sánh, nhóm cũng dùng load curve fingerprint, tức hình dạng trung bình 48 nửa giờ của hộ.

*Chỉ hình:* hộ 2222 dồn điện năng vào các atom đêm. A01 giải thích 37% điện năng của hộ, trong khi ở hộ trung bình
chỉ 9%.

## 8. Vì sao chọn GMM tied (50 giây)

GMM xem dữ liệu là mixture của k Gaussian distribution. *Chỉ công thức:* pi j là tỉ lệ hộ của segment j, mu j là
trung bình của segment, Sigma là covariance dùng chung cho mọi segment, đó là nghĩa của "tied". Gamma là posterior,
xác suất hộ h thuộc segment j. Mô hình học bằng thuật toán EM.

*Chỉ bảng:* ba lý do.

- Hộ không chia thành nhóm tách rời mà nằm trên một dải liên tục. Trước khi gửi một đề nghị hay biểu giá cho từng
  hộ, DSO cần biết hộ nào chắc chắn thuộc nhóm nào. GMM cho posterior, k-means chỉ cho một nhãn.
- Các atom tương quan với nhau, ví dụ các atom đêm cùng tăng ở hộ có heat pump, nên covariance cần có phần ngoài
  đường chéo; GMM spherical và diag bỏ qua phần này. Nhưng GMM full cần 1.176 tham số covariance cho mỗi cluster,
  trong khi với k = 10 mỗi cluster chỉ có khoảng 167 hộ train. Tied dùng một covariance chung, học từ cả 1.673 hộ.
- Ứng dụng phải gán được hộ mới. GMM và k-means làm được, agglomerative thì không có quy tắc gán.

Đây mới là lý do chọn. Hai trang tiếp theo kiểm tra nó bằng stability.

## 9. Đo stability (60 giây)

Không có nhãn đúng cho segment, nên nhóm đo stability: một segment có ích thì phải lặp lại được.

Mô hình học trên hộ train. Với mỗi hộ test, tính hai fingerprint, một từ các ngày của tuần ISO lẻ, một từ tuần ISO
chẵn, rồi cho cùng mô hình gán hộ hai lần. Adjusted Rand Index đo hai phép gán trùng nhau tới đâu: 1 là trùng hoàn
toàn, khoảng 0 là như gán ngẫu nhiên.

Trung bình theo k từ 2 đến 10 và 5 seed, và báo chênh lệch với k-means kèm confidence interval 95% bằng paired
bootstrap theo hộ.

*Chỉ hình:* GMM full, đường đỏ, thấp nhất ở mọi k từ 3 trở lên. Hộ 2222 thì cả tuần lẻ và tuần chẵn đều vào S1.

## 10. So sánh ba thuật toán (70 giây)

*Chỉ bảng:* mũi tên lên là càng cao càng tốt, mũi tên xuống là càng thấp càng tốt.

- GMM full kém k-means 0,176, interval nằm hẳn dưới 0: giả thuyết 2 đúng. Covariance full có 1.176 tham số mỗi
  cluster, ước lượng từ vài trăm hộ nên overfit.
- GMM tied, mọi cluster chung một covariance, hơn k-means 0,015: giả thuyết 3 đúng.
- Ward kém k-means 0,020, cận dưới là âm 0,0501, thấp hơn ngưỡng âm 0,05 đúng 0,0001. Nhóm ghi "chưa kết luận" chứ
  không làm tròn thành "đúng".
- Average và single linkage bị chaining: ở mọi k, một cluster chứa từ 93% đến 100% số hộ test, các cluster còn lại
  chỉ vài hộ khác thường. Average linkage có ARI 0,774 chỉ vì gần như mọi hộ nằm chung một cluster, nên nhóm không xét
  chênh lệch của hai phương pháp này. Vì vậy stability luôn đọc kèm cột cluster lớn nhất.

Điểm quan trọng: BIC tính ngay trên training set chọn GMM full, đúng mô hình kém ổn định nhất. Về chi phí, một vòng
EM của GMM full bằng 61 vòng k-means, còn Ward cần ma trận khoảng cách cỡ n bình phương.

## 11. GridSearchCV (60 giây)

Vì BIC trên training set chọn sai, nhóm chọn hyperparameter bằng GridSearchCV: k từ 2 đến 10 và bốn covariance type,
5-fold cross-validation trên hộ train, và chấm bằng BIC trên fold giữ lại.

BIC bằng âm 2 lần log-likelihood cộng số tham số nhân log số hộ; phần sau phạt mô hình nhiều tham số.

*Chỉ hình:* đường đỏ GMM full tăng rất nhanh theo k vì phần phạt. Cấu hình được chọn là GMM tied với k = 2, nên phần
(a) của giả thuyết 5 đúng. Nhưng phần (b) sai: mô hình này có ARI 0,665, còn k-means cùng k = 2 đạt 0,870. Thêm nữa,
k = 3 và 4 cách k = 2 chưa tới một standard deviation giữa các fold, nên số cluster gần như không được xác định.

## 12. Hai segment (50 giây)

S0 "Morning and evening peaks" có 57% số hộ: đỉnh lúc 7 giờ và từ 18 đến 21 giờ, phần lớn có PV. S1 "Late-night load"
có 43% số hộ: tải lên cao quanh nửa đêm, nhiều heat pump và EV hơn.

Chỉ 57% số hộ được xếp với posterior từ 0,9 trở lên. Vì vậy nên xem hai segment là hai đầu của một dải liên tục, từ
hộ dùng điện sáng và tối tới hộ dùng điện về đêm, chứ không phải hai nhóm tách rời.

*Chỉ hình:* hộ 2222, đường đen, thuộc S1 với posterior 1,00; đỉnh lúc 1 giờ sáng còn cao hơn trung bình của S1.

## 13. Association rule (60 giây)

Mỗi hộ-ngày là một transaction. Item gồm các atom giải thích từ 10% điện năng của ngày, cộng với mùa, loại ngày,
bậc nhiệt độ, thiết bị của hộ, và mức dùng so với ngày median của chính hộ đó.

Confidence là xác suất có Y khi đã có X; lift so confidence với tỉ lệ nền của Y, lớn hơn 1 là cùng xuất hiện nhiều
hơn ngẫu nhiên.

Apriori và FP-Growth cho đúng cùng 2.880 frequent itemset. Rule khai phá trên ngày của hộ train, đếm lại trên ngày
của hộ test: 98,2% trong 508 rule vẫn có lift từ 1,1, nên giả thuyết 6 đúng.

Rule mạnh nhất: có atom A02 vào mùa đông thì là ngày dùng nhiều, confidence 0,83. *Chỉ hình:* với hộ 2222, rule khớp
12 ngày, 7 ngày trong đó là ngày dùng nhiều, tức 58%, so với 17% trên mọi ngày của hộ. Đây là loại ngày nên nhắm
khi làm demand response.

## 14. Nhận ra heat pump và EV (50 giây)

Câu hỏi: từ load curve điện lấy từ lưới, có nhận ra hộ có heat pump hay EV không. Nhóm dùng logistic regression,
random forest và gradient boosting, chọn hyperparameter bằng GridSearchCV trên hộ train, đo AUC một lần trên hộ
test.

*Chỉ hình:* thêm atom vào feature mức dùng làm AUC heat pump tăng từ 0,866 lên 0,943 và EV từ 0,767 lên 0,813, cả hai
interval nằm trên 0: giả thuyết 7 đúng. Thêm posterior của segment thì gần như không đổi. Nghĩa là thiết bị lộ ra ở
thời điểm dùng điện, mà hai segment thì quá thô để giữ thông tin đó.

Hộ 2222 được cho xác suất 0,99 có heat pump và 0,61 có EV; Fluvius ghi hộ có cả hai.

## 15. Ứng dụng minh hoạ (40 giây)

Các mô hình được đóng gói thành ứng dụng Streamlit. Người dùng tải lên tệp CSV 15 phút của một hộ, ứng dụng làm sạch
đúng như lúc train rồi trả về atom từng ngày, segment kèm posterior, xác suất heat pump và EV, và các rule được đếm
lại trên ngày của hộ. *Chỉ hình:* đây là kết quả cho chính hộ 2222.

## 16. Bảy giả thuyết (40 giây)

Bảy giả thuyết, chỉ số và ngưỡng đều được commit vào git trước khi chạy thí nghiệm tương ứng, để kết quả không làm
thay đổi cách đánh giá. Sáu kết luận đúng, một sai là 5b, và một chưa kết luận là Ward.

## 17. Kết luận và hạn chế (50 giây)

Ba điều rút ra: atom biến một load curve thành vài hoạt động có giờ và dùng được cho cả clustering, rule và
classification; covariance type quyết định stability của GMM, và phải chọn trên dữ liệu giữ lại chứ không trên
training set; hai segment là một dải liên tục, nên chương trình cho từng hộ nên dựa vào posterior và atom.

Hạn chế: chỉ có một năm, mẫu chọn theo thiết bị, không dùng điện phát lên lưới, và nhãn EV bằng 0 không chắc chắn.

Em cảm ơn thầy đã lắng nghe.

## Câu hỏi có thể gặp khi vấn đáp

**Vì sao không dùng thẳng PCA?** PCA tối ưu cho reconstruction với số chiều cố định, nhưng component có dấu và trải
cả ngày. Với cùng 5 coefficient, PCA chỉ giải thích 39,3% so với 70,0% của atom (slide 6).

**Vì sao lasso cho nghiệm thưa?** Phạt L1 có góc tại 0, nên nghiệm tối ưu thường nằm đúng tại 0 ở nhiều coefficient.
Nghiệm lasso cũng là ước lượng MAP khi nhiễu Gaussian và coefficient có prior mũ.

**GMM khác k-means ở đâu?** k-means gán cứng theo khoảng cách Euclid. GMM là mixture của các Gaussian, học bằng EM,
gán mềm qua posterior, và covariance cho phép cluster có hình dạng khác nhau. k-means gần giống GMM spherical với
variance bằng nhau và gán cứng.

**Bốn covariance type khác nhau thế nào?** spherical: một variance mỗi cluster; diag: ma trận đường chéo; tied: một
ma trận đầy đủ dùng chung; full: mỗi cluster một ma trận đầy đủ. Với 48 chiều, full có 1.176 tham số covariance mỗi
cluster.

**Vì sao chọn covariance tied mà không phải diag?** Các chiều của atom fingerprint tương quan với nhau: trên 1.673 hộ
train, trị tuyệt đối correlation giữa hai atom trung bình là 0,22, correlation trung bình giữa các atom đêm A03 đến
A07 là 0,40, và ba trục chính đầu tiên giải thích 46% variance. Diag và spherical bỏ qua các tương quan này; ARI của
chúng (0,748 và 0,751) thấp hơn tied (0,778).

**Đồ án có dùng KNN không?** Không. KNN (k-nearest neighbors) là classifier, cần nhãn. Chữ k trong đồ án là của
k-means, thuật toán clustering không cần nhãn, và k là số cluster.

**Vì sao BIC trên training set chọn sai?** Trên dữ liệu đã học, likelihood của GMM full tăng nhanh hơn phần phạt
p ln n. Chấm trên fold giữ lại thì overfit bị lộ ra.

**ARI khác accuracy thế nào?** Nhãn cluster không có thứ tự cố định, nên không so trực tiếp được. ARI so từng cặp hộ
có cùng cluster ở cả hai phép gán hay không, và trừ phần trùng do ngẫu nhiên.

**Vì sao chia train/test theo hộ?** Các ngày của cùng một hộ rất giống nhau. Chia theo ngày sẽ để mô hình thấy hộ
test lúc train, làm kết quả đẹp hơn thực tế.

**Vì sao không dùng điện phát lên lưới?** Fluvius gán nhãn PV từ chính việc hộ có phát điện hay không, nên dùng cột
này sẽ làm lộ nhãn.

**Agglomerative clustering gán hộ mới thế nào?** Phương pháp này không có hàm gán sẵn. Nhóm tính centroid của từng
cluster trên hộ train rồi gán hộ test vào centroid gần nhất.

**Tại sao chọn atom ≥ 10% làm item?** Ngưỡng ghi trong protocol trước khi chạy: atom phải giải thích một phần đáng kể
điện năng của ngày mới được tính là hoạt động đã xảy ra.
