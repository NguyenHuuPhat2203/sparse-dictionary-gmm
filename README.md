# Học từ điển thưa + GMM: khai phá hành vi dùng điện hộ gia đình London

Đồ án Data Mining. Dữ liệu công tơ thông minh nửa giờ của dự án Low Carbon London
(UK Power Networks, 5.566 hộ, 2011-2014; bản Kaggle `jeanmidev/smart-meters-in-london`).
Chỉ dùng tập con: 28 trong 112 block thô (block 0, 4, ..., 108; khoảng 25% số hộ, 1,9 GB CSV
thay vì 7,9 GB). Block được xếp theo chữ cái ACORN nên lấy cách 4 vẫn giữ đủ các nhóm.
Mỗi ngày của một hộ (48 giá trị kWh) được tách thành mức (kWh/ngày) và hình dạng tương đối,
rồi biểu diễn bằng vài "atom hoạt động" không âm học từ dữ liệu (học từ điển thưa).
Trên biểu diễn đó:

| Nhóm kỹ thuật | Thí nghiệm | So sánh |
|---|---|---|
| Clustering | E3: phân khúc hộ | GMM vs k-means, trên mã thưa vs hình dạng thô |
| Classification | E4: dự đoán nhóm ACORN (Affluent / Comfortable / Adversity) | hồi quy logistic, random forest, gradient boosting; các tập đặc trưng |
| Association rules | E5: luật giữa atom, mức dùng và bối cảnh (thứ, mùa, nhiệt độ) | FP-Growth vs Apriori; atom vs khối 3 giờ |

E1 là tiền xử lý (thiếu, nhiễu, chuẩn hoá, chọn thuộc tính), E2 so atom thưa với PCA / VQ / NMF.
Giả thuyết và tiêu chí quyết định được chốt trước khi chạy trong `experiments/*/protocol.md`.

## Cài đặt

Python 3.12, chỉ CPU, không dùng Docker.

```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
```

`.env` (mẫu `.env.example`): `KAGGLEHUB_CACHE=data/raw/kaggle`, `SDGMM_MAX_RAM_GB` (giới hạn RAM
mỗi tiến trình, chỉ Windows).

## Chạy

```bash
.venv/Scripts/python -m sparse_dictionary_gmm prepare        # tải 28 block (~150 MB nén), làm sạch 2013, chia hộ 70/30
.venv/Scripts/python experiments/e1-preprocessing/code/run.py
.venv/Scripts/python experiments/e2-dictionary/code/pilot.py   # chọn K, alpha trên hộ train
.venv/Scripts/python experiments/e2-dictionary/code/run.py --atoms K --alpha A
.venv/Scripts/python experiments/e3-clustering/code/run.py
.venv/Scripts/python experiments/e4-classification/code/run.py
.venv/Scripts/python experiments/e5-association-rules/code/run.py
```

## Cấu trúc

```
src/sparse_dictionary_gmm/
  lcl.py        tải + làm sạch dữ liệu LCL, cache data/processed/lcl2013_*
  features.py   hình dạng tương đối, học từ điển không âm, mã thưa, đặc trưng hộ
  resources.py  giới hạn RAM (Windows job object)
  settings.py   đường dẫn, nạp .env
  cli.py        lệnh `prepare`
experiments/<eN-...>/  protocol.md (chốt trước), code/, results/, analysis.md
literature/            tóm tắt tài liệu, survey.md, references.bib
research-state.yaml, findings.md, research-log.md   trạng thái nghiên cứu
```
