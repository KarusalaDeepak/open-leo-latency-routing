#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
destination="${1:-${repo_root}/data/external/wetlinks_dataset}"
temporary_root="$(mktemp -d)"
trap 'rm -rf "${temporary_root}"' EXIT

base="https://raw.githubusercontent.com/sys-uos/WetLinks/3ed54f99765cf13100e9f502cc96a05d52c7247f"
fetch() {
  curl -L --fail --retry 5 --retry-delay 3 -o "${temporary_root}/$2" "${base}/$1"
}
fetch Preprocessed_Data/analysis_data_Enschede.csv analysis_data_Enschede.csv
# Keep the existing local filename for compatibility with previous downloads.
fetch Preprocessed_Data/analysis_data_Osnabr%C3%BCck.csv analysis_data_Osnabr++ck.csv
fetch README.md DATASET_README.md

(cd "${temporary_root}" && shasum -a 256 -c <<'SUMS'
a9bcdf7c1d54f91332b884b1b58aa24b0f746bb9b54d65709d59bb8006fbe816  analysis_data_Enschede.csv
80528a056c5947e31f1922d5ef9e259d1b8d99a983e355a561868d1060b4a321  analysis_data_Osnabr++ck.csv
SUMS
)
mkdir -p "${destination}/Preprocessed_Data"
cp "${temporary_root}"/analysis_data_*.csv "${destination}/Preprocessed_Data/"
cp "${temporary_root}/DATASET_README.md" "${destination}/"
printf 'Verified WetLinks source tables written to %s\n' "${destination}"
