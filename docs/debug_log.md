# Debug Log — Đồng bộ sensing slice ST (03/12/2026)

Đã khôi phục local và GitHub Khang về main mới nhất `dab754c` trước khi sửa. Lịch sử trước khi khôi phục được giữ trong `D:\ISAC_BWP\backups\before-main-reset-20261203\repository.bundle`; phần local chưa commit được giữ trong stash `974863d`.

Chạy từ `D:\ISAC_BWP\Multi-BS-ISAC-EKF-MAPPO`:

```powershell
python main.py --algo ppo
python main.py --algo hierarchical
python main.py --algo hierarchical --single-bwp
```

## Những phần đã sửa theo hội thoại 30/11–02/12

| Phần | Trạng thái hiện tại |
|---|---|
| Sensing slice ST | Scenario trả state `[ST,M,6]`, vị trí `[ST,M,3]`; Channel nhận allocation/gain `[B,W,ST,M,R]`, trả effective SINR `[B,ST,M]`. |
| Env, state và agent | Mapping target theo thứ tự slice rồi target; mỗi slice có quota riêng. State mạng/replay dùng vector và ID toàn cục, tổng số target tính bằng `ST*M`. |
| EKF và PCRB | Nhận state theo `target_shape`; uncertainty `[ST,M]`, lịch sử covariance `[T,ST,M,6,6]`, kể cả T=0. Predict/update nội bộ dùng ID target toàn cục. |
| RCS, Km, aperture | Hỗ trợ scalar/range hoặc danh sách tương ứng; RNG theo seed, Scenario và Channel dùng cùng đặc tính target. |
| Reward | Sửa tên hệ số cũ không tồn tại, dùng trọng số riêng SAC/DQN/MAPPO và trừ penalty vượt ngưỡng; giữ cost `3 - tổng 3 cost chuẩn hóa`. |
| Ổn định EKF | Solve thay inverse, đối xứng hóa covariance; sửa công thức RMSE vị trí. Không tự đổi các tham số mô hình vật lý. |
| Hình uncertainty | Tracking benchmark hỗ trợ 30 hoặc 40 frame, mặc định 40; hình uncertainty training lấy trung bình episode tại các mốc cách nhau 40 frame theo global_step. |
| Checkpoint | MAPPO mỗi 4 episode × 100 bước; hierarchical mỗi 8 episode × 50 bước. Cả ba cùng cách 400 bước = 40 frame = 0,4 s mô phỏng. |

Phép reshape phẳng dùng bên trong phép tính và vector đầu vào mạng giữ thứ tự slice-major; các giao diện dữ liệu sensing nêu trên có trục ST rõ ràng.

## Kịch bản hiện tại

- 10 BS; 5 slice eMBB × 5 UE và 5 slice URLLC × 5 UE (50 UE).
- 4 slice sensing × 5 target (20 target). `num_target: 5` là số target mỗi slice, không phải tổng.
- Không gian 1.000 × 1.000 × 500 m; giữ độ cao khởi tạo target 10–50 m và các tham số vật lý còn lại.
- BWP_slice/quota `[10,2,14]`, SAC action 280 chiều; PRB có 71 lựa chọn gồm idle, 20 target và 50 UE.
- Delta t = 1 ms; mỗi frame gồm 10 bước. Giữ tổng ngân sách cũ: MAPPO 2.000 × 100; hierarchical 12.000 × 50. Khi so sánh hiệu năng cần dùng cùng ngân sách bước và seed đánh giá.

## Kiểm tra đã hoàn thành

| Kiểm tra | Kết quả |
|---|---|
| Ba CLI với mạng mặc định, 3 episode × 11 bước, giảm batch/warmup riêng trong cấu hình test | Có cập nhật optimizer, metrics và checkpoint hữu hạn. Mỗi hierarchical có 32 cập nhật DQN, 5 cập nhật SAC critic. |
| Chạy liền so với 1 episode rồi resume tới 3, cả ba phương pháp trên CPU | Checkpoint (trọng số, optimizer, RNG, replay) và file metrics khớp hoàn toàn. |
| B=3, ST=2, M=3, PRB=[3,5], số UE hai loại khác nhau | Step, cost, quota và EKF/PCRB hữu hạn; không nhầm trục BS/slice/target. |
| PCRB covariance history rỗng và có dữ liệu | Giữ đúng ST/M; dùng chung Q từ Scenario. |
| Đồ thị tracking | Đối chiếu tọa độ mẫu thực sự là frame 40, 80. |
| Đồ thị training với 5 hoặc 10 bước/frame | Mốc lấy mẫu giữ khoảng cách 40 frame. |
| AST toàn bộ source và git diff check | Đạt. |

Output/script kiểm thử tạm đã xóa. Chưa chạy training dài để đánh giá hội tụ. Kết quả main được phục hồi khi reset đã chuyển sang `D:\ISAC_BWP\backups\results-main-baseline-20261203`; không commit việc xóa results local. Bản cũ ngày 02/12 vẫn nằm trong backup trước đó.

## Những phần cần theo dõi khi chạy thí nghiệm

- Bắt đầu run mới; checkpoint trước khi đồng bộ ST có cấu hình khác và không dùng để resume bản này.
- Tracking benchmark cần trajectory ít nhất 400 bước để có một mốc 40 frame (300 bước nếu chọn 30 frame); số bước thực chạy có thể ít hơn nếu episode kết thúc sớm. Đồ thị không có mẫu sẽ hiển thị thông báo, không nội suy dữ liệu.
- Hình training dùng trung bình episode tại mốc frame, khác với uncertainty tức thời của trajectory trong tracking benchmark. Không diễn giải chúng như cùng một phép đo.
- Nếu thay độ dài episode bằng CLI, tính lại save_interval để giữ khoảng checkpoint 40 frame. Tổng số bước/frame được lấy từ metadata cho đồ thị training; log cũ thiếu metadata dùng mặc định 10.
- Cần quan sát hội tụ, QoS, sai số vận tốc thực và đánh giá policy trên seed giữ riêng; việc các kiểm tra chức năng đã qua chưa chứng minh hiệu năng nghiên cứu.

## State SAC trung bình theo sensing slice — cập nhật 03/12/2026

- AoI, uncertainty vị trí và vận tốc trong state SAC được lấy trung bình các target trong từng slice, sau đó mới chuẩn hóa/clipping. Sau frame, lấy dữ liệu trung bình theo thời gian từ frame summary rồi gộp theo slice.
- State SAC gồm 5 tỷ lệ eMBB + 5 tỷ lệ URLLC + 3 cost + 4 AoI + 4 uncertainty vị trí + 4 uncertainty vận tốc = 25 chiều (trước là 73).
- State DQN/PPO giữ chi tiết từng target; action SAC vẫn phân bổ quota theo 14 slice, 280 chiều. Reward và metric không đổi.
- Cần run mới: checkpoint/replay SAC 73 chiều không dùng để resume mạng 25 chiều.
- Kiểm tra: fixture trung bình đúng trước clipping ở reset/frame summary; hierarchical multi và single 2 × 11 bước có SAC critic 3/DQN 21 cập nhật; state 25, action 280. Cấu hình batch/warmup giảm riêng trong test, output tạm đã xóa. Bản sửa đã kiểm tra và được cập nhật cùng source.
