# Kết quả MAPPO chạy bằng code nhánh `main` / `Tien` (commit `bce59e1`)

Thư mục này chứa kết quả MAPPO **không được tạo từ code trên nhánh `Long`**. Nó được chạy bằng code của commit
`bce59e1` ("Add cost figure and fix floating point error", nhánh `main` = `Tien`), không sửa gì thêm.

- Lệnh chạy: `python main.py --algo ppo --output-dir results_mappo`
- Thời gian: 17/12/2026, 18:06 → 20:38 (giờ VN), chạy hết 2000/2000 episode × 100 bước, không lỗi
- `config/`: 4 file config đúng như lúc chạy (lấy từ commit `bce59e1`)
- `metrics/mappo.jsonl`: mỗi episode một dòng; `figures/mappo/`: 27 hình
- Checkpoint (500 file, khoảng 7 GB) không đưa lên Git, vẫn còn ở máy chạy

## Không so sánh trực tiếp với `results/` hierarchical

Hai kết quả hierarchical trong `results/` được chạy bằng code và config trên nhánh `Long`. Config của `bce59e1` khác ở:

| Tham số | `Long` (hierarchical) | `bce59e1` (MAPPO này) |
|---|---|---|
| `nPrb` | [51, 25] | [25, 12] |
| Vận tốc target | 5–25 m/s | 0–60 m/s |
| `sigma_range_0` | 1,0 m | 5,0 m |
| `u_pos_max` / `u_vel_max` (EKF) | 20 / 20 | 25 / 25 |
| Trọng số reward, chuẩn hóa | khác nhau | khác nhau |
| Vị trí 6 BS | vòng tròn | bố trí cố định cho B=6 |
| Số episode | 12000 × 100 | 2000 × 100 |

Muốn so sánh 3 phương pháp cần chạy lại cả 3 bằng cùng một config.

## Tóm tắt

| | 100 episode đầu | 100 episode cuối |
|---|---|---|
| Return trung bình | 69,33 | 72,83 |
| QoS satisfaction | | 0,422 |
| Sai số vị trí (m) | | 1,178 |
| AoI trung bình | | 10,09 |

PPO vẫn chưa ổn định: 450/2000 episode có `ratio_std` > 100, cao nhất khoảng 2,6 × 10¹⁰. Bản sửa ở `bce59e1` chỉ
thêm kiểm tra NaN/Inf cho `logp` và `ratio`, chưa chặn được việc tỉ số chính sách tăng vọt. Lần này chạy hết là nhờ
không có giá trị nào tràn thành Inf.
