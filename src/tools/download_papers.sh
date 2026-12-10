#!/usr/bin/env bash
# 批量下载项目相关论文 PDF，并校验文件头是否为有效 PDF
set -u
BASE="/d/CodeProjects/Workbuddy_Projects/yolov8_underwater_detection/papers"
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"

# name|url
PAPERS=(
  "method/SPDConv_2208.03641|https://arxiv.org/pdf/2208.03641"
  "method/CARAFE_1905.02188|https://arxiv.org/pdf/1905.02188"
  "method/EfficientDet_BiFPN_1911.09070|https://arxiv.org/pdf/1911.09070"
  "method/InnerIoU_2311.02877|https://arxiv.org/pdf/2311.02877"
  "method/WiseIoU_2301.10051|https://arxiv.org/pdf/2301.10051"
  "method/SIoU_2205.12740|https://arxiv.org/pdf/2205.12740"
  "underwater/DUO_dataset_2106.05681|https://arxiv.org/pdf/2106.05681"
  "underwater/BSE-YOLO_Sensors2025|https://www.mdpi.com/1424-8220/25/13/3890/pdf"
)

for entry in "${PAPERS[@]}"; do
  name="${entry%%|*}"
  url="${entry#*|}"
  out="$BASE/$name.pdf"
  code=$(curl -sL -A "$UA" -o "$out" -w "%{http_code}" -m 120 "$url")
  # 校验是否为有效 PDF（文件头 %PDF）
  head=$(head -c 4 "$out" 2>/dev/null)
  size=$(stat -c%s "$out" 2>/dev/null || echo 0)
  if [ "$head" = "%PDF" ] && [ "$size" -gt 10000 ]; then
    echo "OK   $name.pdf  ($((size/1024)) KB, http $code)"
  else
    echo "FAIL $name.pdf  (http $code, size $size, head='$head')"
    rm -f "$out"
  fi
done
