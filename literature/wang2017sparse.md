# Sparse and Redundant Representation-Based Smart Meter Data Compression and Pattern Extraction
- **Key:** wang2017sparse
- **Title:** Sparse and Redundant Representation-Based Smart Meter Data Compression and Pattern Extraction
- **Authors:** Yi Wang, Qixin Chen, Chongqing Kang, Qing Xia, Min Luo
- **Year:** 2017
- **Venue:** IEEE Transactions on Power Systems, 32(3)
- **DOI / URL (verified):** https://doi.org/10.1109/TPWRS.2016.2604389

## Key findings
- Uses K-SVD (dictionary learning + sparse coding) to decompose load profiles into linear combinations of partial usage patterns (PUPs).
- Enables compression of smart meter data and extraction of hidden consumption patterns.
- A linear SVM on the sparse codes separates residential customers from SMEs.
- On Irish data it beats k-means, DWT, PCA and PAA in compression ratio and classification accuracy.

## Relevance to this project
- Closest published method: sparse dictionary learning on load curves, sparse codes as classification features.
- Differs from our plan: K-SVD without non-negativity, Irish data, no GMM, no association rules.

## How we use it
Primary related-work citation for sparse-coding of smart meter data.

## Verification notes
Abstract/landing page read; full text not read.
