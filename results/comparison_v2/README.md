# Kết quả so sánh 3 phương pháp với EKF mới (`compare.py`, seed 42)

Thư mục này là kết quả chạy `benchmark/compare.py` bằng code `main` tại commit `58de567` ("Upgrade the EKF for lower vel uncertainty and add some metrics"). Phần sửa `compare.py` nằm cùng commit với thư mục này. Lúc chạy, phần sửa này chưa được commit, nên `comparison.json` ghi `dirty: true`.

Kết quả của code cũ (commit `53f621f`) vẫn nằm trên nhánh `Long`, trong `results/comparison/`, để đối chiếu.

- Lệnh chạy: `python main.py --algo compare --output-dir results/comparison_v2`. Sau mỗi lần mất kết nối thì chạy lại lệnh này với `--resume`.
- Số episode: mỗi phương pháp dùng `total_episodes` trong file config của nó, mỗi episode 100 bước.
  - MAPPO: 5000 episode
  - Hierarchical Multi-BWP: 14000 episode
  - Hierarchical Single-BWP: 14000 episode
- Seed train: 42. Seed đánh giá: 1042, 1043.
- Thời gian: từ 20/12/2026 14:30 đến 23/12/2026 15:25 (giờ VN).
- Remote bị ngắt kết nối 4 lần. Mỗi lần code được chạy tiếp từ checkpoint gần nhất. Lần đầu dừng trước checkpoint đầu tiên của Multi-BWP, nên phần Multi-BWP được train lại từ đầu.
- Checkpoint (khoảng 25 GB) không đưa lên Git.

So với code cũ, các thay đổi trong config là `sigma_range_0` 5.0 → 2.5 và `nPrb` [25,12] → [40,20]. Ngoài ra EKF có thêm NIS, và môi trường có thêm các metric RMSE, NEES, NIS.

## Nội dung

- `comparison.json`: config, kết quả đánh giá từng episode (`records`) và giá trị trung bình (`summary`)
- `compare_*.png`: 22 ảnh so sánh 3 phương pháp, mỗi ảnh một tiêu chí trong `comparison.json` (trừ `episode_length`)
- `seed_42/<phương pháp>/metrics/*.jsonl`: log train, mỗi episode một dòng
- `seed_42/<phương pháp>/figures/`: hình quá trình train của từng phương pháp

## Kết quả đánh giá (trung bình trên 2 seed đánh giá)

| Tiêu chí | MAPPO | Hierarchical Multi-BWP | Hierarchical Single-BWP |
|---|---|---|---|
| Tỉ lệ đạt QoS eMBB | 0,505 | 0,685 | 0,134 |
| Tỉ lệ đạt QoS URLLC | 0,309 | 0,749 | 0,238 |
| Tỉ lệ đạt QoS chung | 0,407 | 0,717 | 0,186 |
| Tốc độ eMBB trung bình (Mbps) | 7,44 | 4,08 | 1,20 |
| Độ trễ URLLC trung bình (ms) | 2,00 | 1,18 | 1,00 |
| Xác suất sensing thành công | 0,309 | 0,455 | 0,228 |
| AoI trung bình | 3,53 | 1,50 | 19,90 |
| Sai số vị trí trung bình (m) | 0,57 | 0,36 | 1,50 |
| Sai số vận tốc trung bình (m/s) | 3,14 | 2,76 | 3,06 |
| RMSE vị trí (m) | 0,93 | 0,65 | 1,99 |
| RMSE vận tốc (m/s) | 5,10 | 4,54 | 4,91 |
| Độ bất định vị trí (`u_pos_mean`) | 1,23 | 0,52 | 5,38 |
| Độ bất định vận tốc (`u_vel_mean`) | 10,17 | 9,50 | 10,81 |
| Độ lệch chuẩn vận tốc (`vel_uncertainty_std_mean_mps`) | 3,11 | 2,99 | 3,22 |
| NEES vận tốc (`vel_nees_mean`) | 64,2 | 35,9 | 45,1 |
| NIS chuẩn hóa (`nis_normalized_mean`) | 2,83 | 2,23 | 4,32 |
| Chi phí năng lượng | 0,0018 | 0,0017 | 0,0007 |
| Chi phí chuyển BWP | 26,5 | 1,88 | 0,51 |
| Chi phí guard band | 12 | 12 | 12 |
| Terminal failure | 0 | 0 | 0 |

Các tiêu chí RMSE, NEES và NIS được tính dồn trên cả episode đánh giá: cộng tử số và số mẫu trước, rồi mới chia hoặc lấy căn.

Nếu EKF khớp với nhiễu thật, NEES vận tốc (3 chiều) phải xấp xỉ 3 và NIS chuẩn hóa phải xấp xỉ 1. Các giá trị ở trên lớn hơn nhiều, nghĩa là độ bất định EKF báo ra nhỏ hơn sai số thực.

Kết quả này chỉ có 1 seed train, nên chưa có khoảng tin cậy (`ci95` là `null`).

## Thay đổi trong `benchmark/compare.py`

- Bỏ `--episodes` thì mỗi phương pháp dùng số episode trong config của nó. Truyền `--episodes N` thì cả 3 phương pháp cùng chạy N episode.
- `--log-interval` (mặc định 1): in log sau mỗi episode.
- `--resume`: chạy tiếp từ checkpoint mới nhất của từng phương pháp. Phương pháp đã xong thì không train lại.
- Thêm 5 metric vào phần đánh giá: `vel_uncertainty_std_mean_mps`, `pos_rmse_m`, `vel_rmse_mps`, `vel_nees_mean`, `nis_normalized_mean`.
- Vẽ ảnh so sánh cho mọi tiêu chí đánh giá. Tiêu chí nào không xác định được cho một phương pháp thì bỏ qua ảnh đó, thay vì báo lỗi.
- Log có thêm mốc thời gian đầu mỗi giai đoạn. Đầu ra in bằng UTF-8 để cảnh báo tiếng Việt không làm chương trình bị lỗi trên Windows.
