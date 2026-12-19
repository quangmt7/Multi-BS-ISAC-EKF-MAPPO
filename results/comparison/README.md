# Kết quả so sánh 3 phương pháp (`compare.py`, seed 42)

Thư mục này là kết quả chạy `benchmark/compare.py` bằng code `main` tại commit `53f621f`, chỉ thêm phần sửa `compare.py` trong cùng commit với thư mục này. Code trong lúc chạy chưa được commit, nên `comparison.json` ghi `dirty: true`.

- Lệnh chạy: `python main.py --algo compare` (sau mỗi lần mất kết nối thì chạy lại với `--resume`)
- Số episode: mỗi phương pháp dùng `total_episodes` trong file config của nó, mỗi episode 100 bước
  - MAPPO: 5000 episode
  - Hierarchical Multi-BWP: 14000 episode
  - Hierarchical Single-BWP: 14000 episode
- Seed train: 42. Seed đánh giá: 1042, 1043.
- Thời gian: 17/12/2026 đến 19/12/2026, xong lúc 22:20 (giờ VN). Phần train bị ngắt 2 lần do remote ngắt kết nối và được chạy tiếp từ checkpoint. Đã kiểm tra rằng chạy tiếp cho kết quả giống hệt khi chạy liền một mạch.
- Checkpoint (khoảng 25,7 GB) không đưa lên Git.

## Nội dung

- `comparison.json`: config, kết quả đánh giá từng episode (`records`) và giá trị trung bình (`summary`)
- `compare_*.png`: 17 ảnh so sánh 3 phương pháp, mỗi ảnh một tiêu chí trong `comparison.json` (trừ `episode_length`)
- `seed_42/<phương pháp>/metrics/*.jsonl`: log train, mỗi episode một dòng
- `seed_42/<phương pháp>/figures/`: hình quá trình train của từng phương pháp

## Kết quả đánh giá (trung bình trên 2 seed đánh giá)

| Tiêu chí | MAPPO | Hierarchical Multi-BWP | Hierarchical Single-BWP |
|---|---|---|---|
| Tỉ lệ đạt QoS eMBB | 0,304 | 0,294 | 0,114 |
| Tỉ lệ đạt QoS URLLC | 0,208 | 0,349 | 0,109 |
| Tỉ lệ đạt QoS chung | 0,256 | 0,321 | 0,112 |
| Tốc độ eMBB trung bình (Mbps) | 3,01 | 1,20 | 0,94 |
| Độ trễ URLLC trung bình (ms) | 2,55 | 1,22 | 1,07 |
| Xác suất sensing thành công | 0,230 | 0,293 | 0,113 |
| AoI trung bình | 6,23 | 13,04 | 26,67 |
| Sai số vị trí (m) | 0,81 | 0,90 | 1,84 |
| Sai số vận tốc (m/s) | 3,27 | 2,69 | 2,74 |
| Độ bất định vị trí (`u_pos_mean`) | 1,92 | 2,61 | 6,49 |
| Độ bất định vận tốc (`u_vel_mean`) | 10,58 | 10,61 | 11,63 |
| Chi phí năng lượng | 0,00110 | 0,00074 | 0,00039 |
| Chi phí chuyển BWP | 46,7 | 1,33 | 0,45 |
| Terminal failure | 0 | 0 | 0 |

Kết quả này chỉ có 1 seed train, nên chưa có khoảng tin cậy (`ci95` là `null`).

## Thay đổi trong `benchmark/compare.py`

- Bỏ `--episodes` thì mỗi phương pháp dùng số episode trong config của nó. Truyền `--episodes N` thì cả 3 phương pháp cùng chạy N episode.
- `--log-interval` (mặc định 1): in log sau mỗi episode.
- `--resume`: chạy tiếp từ checkpoint mới nhất của từng phương pháp. Phương pháp đã xong thì không train lại.
- Vẽ ảnh so sánh cho mọi tiêu chí đánh giá thay vì chỉ 6 tiêu chí như trước. Các ảnh này được vẽ lại từ `comparison.json`, không train lại.
- Log có thêm mốc thời gian đầu mỗi giai đoạn. Đầu ra in bằng UTF-8 để cảnh báo tiếng Việt không làm chương trình bị lỗi trên Windows.
