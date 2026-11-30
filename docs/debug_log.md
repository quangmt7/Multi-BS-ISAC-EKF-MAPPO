# Debug Log — Tích hợp ba slice và kết quả training (29/11/2026)

**Mục tiêu** — dùng một slice sensing chứa toàn bộ target, một slice eMBB và một slice URLLC; SAC phân bổ quota giữa các slice, DQN/PPO cấp PRB tới từng target hoặc UE.

**Trạng thái** — đã pull kết quả trên nhánh Khang tại commit `9b5ed3c`. Ba file metrics hiện có thuộc mô hình trước khi gom slice, với source tại `fbd5c63`. Code ba slice đã qua kiểm thử chức năng và training ngắn; kết quả hội tụ của mô hình mới cần một lượt training riêng.

Chạy trong thư mục `D:\ISAC_BWP\Multi-BS-ISAC-EKF-MAPPO`, với môi trường Python đã cài thư viện dự án.

```powershell
python main.py --algo ppo
python main.py --algo hierarchical
python main.py --algo hierarchical --single-bwp
```

Các lệnh dùng thư mục kết quả mặc định. Trainer từ chối ghi đè metrics của lượt chạy đã có. Cần lưu trữ kết quả hiện tại và chuẩn bị chỗ cho run mới trước khi chạy.

---

## Tổng quan

```text
MAPPO → PPOISACEnv → PRB đích target/UE → kiểm tra ràng buộc slice
SAC → quota [BS, BWP, 3 slice] → DQN → PRB đích target/UE
                              ↓
                [sensing, eMBB, URLLC]
```

Trong cấu hình hiện tại, slice sensing chứa 5 target, slice eMBB chứa 6 UE và slice URLLC chứa 6 UE. Tổng số BS, target và UE được giữ theo run cũ để tránh đồng thời đổi tải. Dữ liệu PHY vẫn có trục target riêng và trục UE riêng.

---

## Env — nhóm target thành slice

### #1 — Quota và trạng thái slice

- **File** — `ppo/utils/slice_layout.py`, `ppo/envs/env.py`, `config/system.yaml`.
- **Trước sửa** — mỗi target có một cột quota riêng; hai slice eMBB và hai slice URLLC tạo tổng cộng 9 cột tài nguyên.
- **Thay đổi** — thêm `num_sensing_slices: 1`, gom các target vào cùng cột sensing. Quota/BWP_slice có thứ tự sensing, eMBB, URLLC. Env cộng số PRB của mọi target trước khi kiểm tra quota sensing.
- **Kiểm tra** — hai target nhận mỗi target một PRB bị từ chối khi quota sensing chỉ bằng 1. Chuyển một PRB từ target này sang target khác trong cùng slice và BWP vẫn hợp lệ.

### #2 — Switching và single-BWP theo slice

- **File** — `ppo/envs/env.py`, `ppo/agents/allocation.py`.
- **Thay đổi** — switching sensing tính khi trạng thái hoạt động BWP của slice đổi. Đổi target bên trong slice không phát sinh switching mới. Mẫu số chuẩn hóa switching cũng dùng số slice sensing.
- **Single-BWP** — toàn bộ target của cùng slice sensing tại một BS dùng chung một BWP. Ràng buộc này được áp dụng cả lúc sinh action lẫn lúc tính lại log-probability PPO và DQN target.
- **Kiểm tra** — Env từ chối hai target ở hai BWP khác nhau trong chế độ single-BWP; decoder sinh action hợp lệ và log-probability tính lại khớp khi lấy mẫu.

---

## Agent và trainer — kích thước dữ liệu

### #3 — SAC và decoder PRB dùng cùng ánh xạ slice

- **File** — `ppo/agents/SACagent.py`, `ppo/agents/allocation.py`, `ppo/envs/HIERenv.py`.
- SAC sinh 30 giá trị raw action, reshape thành `[5,2,3]`. Tỷ lệ được chuẩn hóa riêng từng BWP và làm tròn bằng largest remainder.
- DQN/PPO vẫn có 18 lựa chọn cho mỗi PRB gồm idle, 5 target và 12 UE. Tất cả target trừ quota của cùng slice sensing.
- Replay DQN lưu quota hiện tại/kế tiếp dạng `[2,3]` cho mỗi BS. State DQN/PPO có 69 chiều mỗi BS, global state có 345 chiều. State SAC có 20 chiều, vẫn chứa thông tin riêng của từng target.
- Đã chạy cập nhật optimizer cho cả MAPPO, hierarchical multi-BWP và hierarchical single-BWP.

### #4 — Tương thích cấu hình cũ và benchmark

- **File** — `ppo/utils/slice_layout.py`, `ppo/utils/project_config.py`, `benchmark/tracking_benchmark.py`.
- Cấu hình cũ thiếu `num_sensing_slices` được hiểu theo cách cũ, mỗi target có một cột tài nguyên. Tương thích này áp dụng cho ánh xạ slice; cấu hình reward cũng phải phù hợp với phiên bản code.
- Khi chạy ba slice, cấu hình và kích thước mạng đã đổi; cần bắt đầu run mới. CheckpointManager kiểm tra cấu hình trước khi load.
- Checkpoint MAPPO local tại `results/checkpoints/mappo/episode_002000.pt` còn dùng `c3_service`; loader hiện tại yêu cầu `c3_sensing` và từ chối file này. Khi phân tích checkpoint đó cần dùng code tương ứng với reward cũ.
- Heuristic single-BWP của benchmark dùng cùng ánh xạ slice với Env để cấp mọi target cùng slice vào cùng BWP.

---

## Quyết định thiết kế

- `num_embb = num_urllc = num_sensing_slices = 1`. Giữ 6 UE eMBB, 6 UE URLLC và 5 target.
- SAC cấp quota giữa các slice. DQN/PPO vẫn quyết định target/UE cụ thể.
- Quota được giữ suốt frame, áp dụng ở mỗi subframe, reset ở frame kế tiếp. Single-BWP áp dụng theo slice tại từng BS.
- Reward và ba hệ số penalty dùng quyết định đã tích hợp từ Tiến. SAC có trọng số `(0.25,0.50,0.15,0.30)`; DQN `(0.30,0.40,0.15,0.20)`; MAPPO `(0.25,0.25,0.25,0.25)`. Do đó reward thô giữa MAPPO và hierarchical có thang đo khác nhau.
- Hierarchical cấu hình 12.000 × 50 = 600.000 bước; MAPPO 2.000 × 100 = 200.000 bước. So sánh thuật toán cần thống nhất ngân sách và đánh giá trên seed giữ riêng.

---

## Kiểm tra đã chạy

| Kiểm tra | Kết quả |
|---|---|
| Quota chung cho target và switching theo slice | Đạt |
| Single-BWP cho toàn bộ slice sensing | Đạt ở Env, decoder và heuristic |
| PPO lấy mẫu action và tính lại log-probability | Khớp |
| Cấu hình cũ với 9 cột tài nguyên | Khởi tạo đúng state cũ |
| Số PRB không đều [3,4], số UE eMBB/URLLC khác nhau | Step và kết thúc frame thành công |
| Hierarchical multi/single, 3 episode × 11 bước, batch/warmup nhỏ để kiểm tra optimizer | Có cập nhật DQN, SAC critic và actor; output hữu hạn |
| Chạy liên tục 3 episode so với 1 episode rồi resume tới 3 | Trọng số, optimizer, RNG, replay và metrics khớp trên CPU ở cả hai chế độ hierarchical |
| MAPPO, 2 episode × 11 bước | Huấn luyện và đánh giá policy đóng băng thành công |
| Policy đóng băng của cả ba phương pháp, seed 3042 | Đánh giá đủ 11 bước |

Các lượt ngắn dùng tham số test trong bộ nhớ và thư mục tạm đã xóa. Các kết quả training trong repo giữ nguyên nội dung vừa pull.

---

## Kết quả training vừa pull — mô hình trước khi gom slice

Nguồn là `results/metrics/mappo.jsonl`, `hierarchical.jsonl`, `hierarchical_single_bwp.jsonl` tại commit `9b5ed3c`. Đã kiểm tra thứ tự episode liên tiếp và bộ đếm bước. Mỗi phương pháp có một lượt training với seed khởi đầu 42.

| Phương pháp | Episode | Bước/episode | Tổng bước |
|---|---:|---:|---:|
| MAPPO | 2.000 | 100 | 200.000 |
| Hierarchical multi-BWP | 12.000 | 50 | 600.000 |
| Hierarchical single-BWP | 12.000 | 50 | 600.000 |

Trung bình cửa sổ 100 episode đầu → 100 episode cuối của từng phương pháp.

| Chỉ số | MAPPO | Hier multi-BWP | Hier single-BWP |
|---|---:|---:|---:|
| Reward / slot | 2,2646 → 3,7517 | 4,9880 → 5,3898 | 4,9446 → 5,3213 |
| Xác suất sensing thành công | 0,0122 → 0,5847 | 0,4273 → 0,8090 | 0,4085 → 0,7201 |
| AoI trung bình (slot) | 40,507 → 0,770 | 1,909 → 0,277 | 2,484 → 0,564 |
| Sai số vị trí (m) | 2,633 → 0,154 | 0,344 → 0,117 | 0,410 → 0,148 |
| Sai số vận tốc (m/s) | 3,512 → 2,709 | 3,598 → 3,500 | 3,876 → 4,218 |
| Throughput eMBB (Mbps/UE) | 50,246 → 43,620 | 33,245 → 19,869 | 33,735 → 24,200 |
| Tỷ lệ UE–bước eMBB đạt QoS | 1,0000 → 0,9864 | 0,9997 → 0,9757 | 0,9996 → 0,9932 |
| Tỷ lệ UE–bước URLLC hoàn thành đúng hạn | 1,0000 → 0,9747 | 0,9996 → 0,9666 | 0,9998 → 0,9970 |
| Penalty / slot | 0,4939 → 0,2077 | 0,2864 → 0,0955 | 0,2958 → 0,1399 |
| Guardband cost | 10 → 10 | 10 → 10 | 9,968 → 9,740 |
| Episode báo mất target, toàn run | 0 | 0 | 0 |

Sensing và AoI cải thiện trong training; throughput eMBB giảm, đặc biệt ở hierarchical multi-BWP. Các số này mô tả lịch sử huấn luyện của mô hình cũ. Chưa có kết quả training dài cho mô hình ba slice.

---

## Còn tồn tại cần theo dõi

### C1 — Reward communication ít nhạy với tốc độ vượt ngưỡng

Ở hierarchical multi-BWP, throughput eMBB giảm từ 33,245 xuống 19,869 Mbps/UE nhưng `r_comm` chỉ giảm từ 0,63209 xuống 0,62624. Cần chốt throughput vượt ngưỡng có phải mục tiêu tối ưu trước khi đổi reward.

### C2 — Guardband cost ít biến thiên

MAPPO và hierarchical multi-BWP ghi guardband cost bằng 10 trong run vừa pull. Single-BWP cuối run có trung bình 9,740. Cần đối chiếu số BWP hoạt động khi đánh giá mô hình ba slice; single-BWP theo slice vẫn cho phép các slice khác nhau sử dụng các BWP khác nhau.

### C3 — PPO có đuôi lớn của tỷ số xác suất

`clip_fraction` trung bình đầu/cuối là 0,73568 và 0,62861. `ratio_std` đạt 349.586,81 tại episode 55, còn trung bình 100 episode cuối là 0,68160. Cần xem phân bố log-prob theo minibatch trước khi kết luận nguyên nhân và chỉnh siêu tham số.

### C5 — Sai số vận tốc cao ở một số episode

| Phương pháp | Episode | Scenario seed | Sai số vận tốc trung bình episode (m/s) |
|---|---:|---:|---:|
| MAPPO | 1.824 | 1.865 | 55,99 |
| Hier multi-BWP | 5.905 | 5.946 | 102,67 |
| Hier single-BWP | 4.153 | 4.194 | 147,08 |

Cờ mất target dùng uncertainty của EKF. Giá trị này có thể thấp dù sai số so với ground truth cao. Cần tái hiện từng quỹ đạo và đối chiếu innovation, covariance, số lần đo và sai số theo target. Gom slice chưa giải quyết vấn đề bộ lọc này.
