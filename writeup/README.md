# Write-up — Team 10, GStar Bootcamp 2026

**"Supervised Fine-Tuning on Expert Solutions Optimizes an Implicit Reward That Only Partly Reflects Correctness"**

Đây là **bản chính** của write-up. Mọi người sửa thẳng vào `team10_capstone_report.tex` trong thư mục này rồi commit.
Bản PDF mới nhất: [`team10_capstone_report.pdf`](team10_capstone_report.pdf).

## Build

```bash
cd writeup
latexmk -pdf team10_capstone_report.tex     # dọn file phụ: latexmk -C
```

Dùng template ICLR 2027 (`iclr2027_conference.sty`), có sẵn trong thư mục. File phụ của LaTeX (`.aux`, `.log`, …) đã được
bỏ qua bằng `.gitignore`. Sau khi sửa, nhớ build lại và commit cả file PDF.

## Cấu trúc

| Phần | Nội dung | Người nắm |
|---|---|---|
| §1–2 | Introduction, Related Work | cả nhóm |
| §3 | Vì sao SFT trên lời giải chuyên gia làm giảm accuracy (implicit reward, phân rã gradient) | Quý |
| §4.1, §5.3, Phụ lục G, đoạn đầu Phụ lục K | Counterfactual pairs (Protocol A) | Quý |
| §4.2, §5.4, Phụ lục H, đoạn Forced Prefix trong Phụ lục K | **Forced Prefix (Protocol B)** | **nhóm Forced Prefix** |
| §6 | Phân tích bài model chưa bao giờ giải được | Quý |
| §7–8 | Limitations, Conclusion | cả nhóm |
| Phụ lục A–F, I, J | Chứng minh, baseline Qwen3-0.6B, setup (C), bảng SFT phụ (D), so sánh hai phương pháp (F), tín hiệu từ teacher (J) | |

Chữ cái phụ lục ở trên đúng với bản PDF ngày 19/12. Nếu thêm hoặc bớt mục thì chữ cái sẽ đổi, nên khi trao đổi hãy gọi theo tên mục.

## Cần các anh kiểm và sửa luôn

Các chỗ dưới đây được suy ra từ `FP.pdf`, chưa ai xác nhận. Nếu sai thì sửa thẳng trong `.tex`:

1. **Nguồn của ±trong Protocol B.** Bài đang ghi "standard deviation over 3 evaluation runs" (§5.1, bảng kết quả chính,
   bảng setup ở Phụ lục C, bảng theo benchmark ở Phụ lục H). Nếu thực ra là 3 seed huấn luyện thì sửa cả bốn chỗ.
2. **Reward của Forced Prefix.** Bảng setup ở Phụ lục C đang ghi "binary correctness reward, with an extra penalty for overlong
   rollouts". Cần ghi đúng dạng phạt (bao nhiêu, áp dụng khi nào).
3. **Bảng Qwen3.5-2B** (Phụ lục D, bảng rollout sau SFT). Caption đang ghi "measured on 192 rollouts for training problems".
   Cần xác nhận 192 rollout này lấy trên bài train hay bài test.
4. **Phần Forced Prefix nói chung** (§4.2, §5.4): kiểm lại mô tả thuật toán (G = 8, m = 2, k = 4, prefix ≤ 2 bước,
   ≤ 96 token) và các con số có khớp với log của nhóm không.

## Quy ước khi sửa

- **Giới hạn 8 trang phần chính.** Conclusion đang kết thúc ở trang 8. Thêm nội dung thì chuyển bảng hoặc đoạn chi tiết
  xuống phụ lục, chỉ giữ câu kết luận kèm số chính ở phần chính.
- **Abstract và phần Methods không có số liệu thí nghiệm.** Số liệu chỉ đặt ở Experiments và phụ lục.
- **Văn trang trọng:** tránh "it"/"this" đứng trơ, nối câu bằng từ nối, không đặt tiêu đề kiểu khẩu hiệu.
- **Không để `\todo` hay chữ đỏ** trong bản nộp.
- Các dòng `%` tiếng Việt là ghi chú nội bộ, không in ra PDF. Trước khi nộp source `.tex` thì xoá chúng.
