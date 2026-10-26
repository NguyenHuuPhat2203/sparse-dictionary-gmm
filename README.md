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
| Biểu diễn | E2: từ điển thưa không âm | PCA, VQ (k-means), NMF |
| Clustering | E3, E3b, E3c, E3d: phân khúc hộ | GMM (spherical, diag, tied, full) vs k-means; mã thưa vs hình dạng thô; kiểm tra lại trên năm 2012 |
| Classification | E4: đoán nhóm ACORN (Affluent / Comfortable / Adversity) | hồi quy logistic, random forest, gradient boosting; 6 tập đặc trưng |
| Association rules | E5: luật giữa atom, mức dùng và bối cảnh (thứ, mùa, nhiệt độ) | Apriori vs FP-Growth; atom vs khối 3 giờ |

E1 là tiền xử lý (thiếu, nhiễu, chuẩn hoá, chọn thuộc tính). Giả thuyết và tiêu chí quyết định được
chốt (commit git) trước khi chạy, trong `experiments/*/protocol.md`; kết quả và diễn giải trong
`experiments/*/analysis.md`; tổng hợp trong `findings.md`.

Báo cáo môn học: `latex/Data-Mining-Report.pdf` (tiếng Việt, theo 5 yêu cầu của đề).

## Kết quả chính

| | Kết quả |
|---|---|
| Biểu diễn (E2) | ~6 atom/ngày giải thích 59,6% phương sai hình dạng ngày của hộ test, PCA cùng số hệ số 40,2%, VQ 32,9% |
| Gom cụm (E3-E3c) | GMM full kém tin cậy nhất (ARI tuần lẻ/chẵn 0,61 vs k-means 0,83; năm 2012: -0,32); GMM tied ít nhất ngang k-means, gán có hậu nghiệm >= 0,9 chỉ đổi 1,8% |
| Phân lớp (E4) | ACORN chỉ đoán được yếu: 0,487 balanced accuracy (ngẫu nhiên 0,333; chỉ mức dùng 0,442) |
| Luật kết hợp (E5) | luật lặp lại 98,8-100% trên hộ test, ví dụ "sự kiện 15:00 + mùa đông -> ngày dùng nhiều" (lift 2,4); Apriori = FP-Growth về tập phổ biến |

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
.venv/Scripts/python -m sparse_dictionary_gmm prepare              # tải 28 block, làm sạch 2013, chia hộ 70/30
.venv/Scripts/python experiments/e1-preprocessing/code/run.py
.venv/Scripts/python experiments/e2-dictionary/code/pilot.py         # chọn K, alpha trên hộ train
.venv/Scripts/python experiments/e2-dictionary/code/run.py --atoms 24 --alpha 1
.venv/Scripts/python experiments/e3-clustering/code/run.py
.venv/Scripts/python experiments/e3b-gmm-reliability/code/run.py
.venv/Scripts/python -m sparse_dictionary_gmm prepare --year 2012  # dữ liệu kiểm tra lại, giữ cách chia 2013
.venv/Scripts/python experiments/e3c-replication-2012/code/run.py
.venv/Scripts/python experiments/e3d-segments/code/run.py
.venv/Scripts/python experiments/e3e-compute-cost/code/run.py      # thời gian, bộ nhớ: k-means vs GMM (~36 phút)
.venv/Scripts/python experiments/e4-classification/code/run.py
.venv/Scripts/python experiments/e5-association-rules/code/run.py
.venv/Scripts/python latex/build.py                                # latex/Data-Mining-Report.pdf (cần XeLaTeX, BibTeX)
```

Thứ tự là bắt buộc: E3-E5 dùng `data/processed/sd_codes.npz` của E2, E4 dùng `segments.npz` của E3.

## Cấu trúc

```
src/sparse_dictionary_gmm/
  lcl.py        tải + làm sạch dữ liệu LCL theo năm (giờ địa phương), cache data/processed/lcl<năm>_*
  features.py   hình dạng tương đối, học từ điển không âm, mã thưa, đặc trưng hộ
  resources.py  giới hạn RAM (Windows job object)
  settings.py   đường dẫn, nạp .env
  cli.py        lệnh `prepare`
experiments/<eN-...>/  protocol.md (chốt trước), code/, results/, analysis.md
literature/            tóm tắt tài liệu, survey.md, references.bib
latex/                 Data-Mining-Report.tex, build.py, Data-Mining-Report.pdf
to_human/              bản trình bày tiến độ (HTML)
research-state.yaml, findings.md, research-log.md   trạng thái nghiên cứu
```

## Kiểm thử

```bash
.venv/Scripts/python -m pytest
```
