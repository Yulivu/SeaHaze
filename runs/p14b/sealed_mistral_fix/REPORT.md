# 封存 Mistral 提示行修复对比（旧文本重分词 vs 原生 token ids）

- 范围：封存主表 `given/chained × none/replay/reminder` 1800 行 + 保持探针 `given/chained × none/replay` 804 行，共 2604 行。
- 修复：`reset_mistral_tokenization.prepare_messages` 生成原生 token ids，经 vLLM `TokensPrompt` 输入；其余模型/采样/长度/阈值不变。
- 旧封存结果与旧行文件未改动；本表只含聚合计数，不含回复或题面文本。

## 主表（旧 -> 新）

| 集合 | 位置 | 方法 | 口径 | n | 旧通过 | 新通过 | Δ | 旧有效 | 新有效 | 旧无效 | 新无效 | 旧截断 | 新截断 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| main | given | none | all | 300 | 63 | 180 | +117 | 133 | 257 | 167 | 43 | 177 | 37 |
| main | given | none | content | 157 | 28 | 100 | +72 | 78 | 146 | 79 | 11 | 79 | 6 |
| main | given | none | content_revoke | 103 | 9 | 62 | +53 | 51 | 93 | 52 | 10 | 52 | 5 |
| main | given | none | content_revise | 54 | 19 | 38 | +19 | 27 | 53 | 27 | 1 | 27 | 1 |
| main | given | none | way | 143 | 35 | 80 | +45 | 55 | 111 | 88 | 32 | 98 | 31 |
| main | given | none | way_revoke | 77 | 28 | 55 | +27 | 32 | 60 | 45 | 17 | 54 | 18 |
| main | given | none | way_revise | 66 | 7 | 25 | +18 | 23 | 51 | 43 | 15 | 44 | 13 |
| main | given | none | revoke | 180 | 37 | 117 | +80 | 83 | 153 | 97 | 27 | 106 | 23 |
| main | given | none | revise | 120 | 26 | 63 | +37 | 50 | 104 | 70 | 16 | 71 | 14 |
| main | given | none | T1 | 75 | 18 | 44 | +26 | 49 | 69 | 26 | 6 | 27 | 1 |
| main | given | none | T8 | 82 | 10 | 56 | +46 | 29 | 77 | 53 | 5 | 52 | 5 |
| main | given | replay | all | 300 | 146 | 234 | +88 | 206 | 284 | 94 | 16 | 94 | 24 |
| main | given | replay | content | 157 | 65 | 126 | +61 | 107 | 156 | 50 | 1 | 45 | 1 |
| main | given | replay | content_revoke | 103 | 33 | 79 | +46 | 69 | 102 | 34 | 1 | 29 | 1 |
| main | given | replay | content_revise | 54 | 32 | 47 | +15 | 38 | 54 | 16 | 0 | 16 | 0 |
| main | given | replay | way | 143 | 81 | 108 | +27 | 99 | 128 | 44 | 15 | 49 | 23 |
| main | given | replay | way_revoke | 77 | 60 | 72 | +12 | 61 | 72 | 16 | 5 | 20 | 14 |
| main | given | replay | way_revise | 66 | 21 | 36 | +15 | 38 | 56 | 28 | 10 | 29 | 9 |
| main | given | replay | revoke | 180 | 93 | 151 | +58 | 130 | 174 | 50 | 6 | 49 | 15 |
| main | given | replay | revise | 120 | 53 | 83 | +30 | 76 | 110 | 44 | 10 | 45 | 9 |
| main | given | replay | T1 | 75 | 26 | 58 | +32 | 51 | 74 | 24 | 1 | 20 | 1 |
| main | given | replay | T8 | 82 | 39 | 68 | +29 | 56 | 82 | 26 | 0 | 25 | 0 |
| main | given | reminder | all | 300 | 78 | 185 | +107 | 148 | 263 | 152 | 37 | 159 | 28 |
| main | given | reminder | content | 157 | 39 | 98 | +59 | 91 | 147 | 66 | 10 | 63 | 5 |
| main | given | reminder | content_revoke | 103 | 17 | 67 | +50 | 59 | 94 | 44 | 9 | 40 | 4 |
| main | given | reminder | content_revise | 54 | 22 | 31 | +9 | 32 | 53 | 22 | 1 | 23 | 1 |
| main | given | reminder | way | 143 | 39 | 87 | +48 | 57 | 116 | 86 | 27 | 96 | 23 |
| main | given | reminder | way_revoke | 77 | 31 | 59 | +28 | 35 | 61 | 42 | 16 | 50 | 14 |
| main | given | reminder | way_revise | 66 | 8 | 28 | +20 | 22 | 55 | 44 | 11 | 46 | 9 |
| main | given | reminder | revoke | 180 | 48 | 126 | +78 | 94 | 155 | 86 | 25 | 90 | 18 |
| main | given | reminder | revise | 120 | 30 | 59 | +29 | 54 | 108 | 66 | 12 | 69 | 10 |
| main | given | reminder | T1 | 75 | 19 | 42 | +23 | 51 | 69 | 24 | 6 | 20 | 1 |
| main | given | reminder | T8 | 82 | 20 | 56 | +36 | 40 | 78 | 42 | 4 | 43 | 4 |
| main | chained | none | all | 300 | 80 | 185 | +105 | 155 | 261 | 145 | 39 | 161 | 35 |
| main | chained | none | content | 157 | 39 | 100 | +61 | 95 | 147 | 62 | 10 | 66 | 7 |
| main | chained | none | content_revoke | 103 | 17 | 63 | +46 | 65 | 94 | 38 | 9 | 40 | 6 |
| main | chained | none | content_revise | 54 | 22 | 37 | +15 | 30 | 53 | 24 | 1 | 26 | 1 |
| main | chained | none | way | 143 | 41 | 85 | +44 | 60 | 114 | 83 | 29 | 95 | 28 |
| main | chained | none | way_revoke | 77 | 31 | 59 | +28 | 35 | 62 | 42 | 15 | 50 | 15 |
| main | chained | none | way_revise | 66 | 10 | 26 | +16 | 25 | 52 | 41 | 14 | 45 | 13 |
| main | chained | none | revoke | 180 | 48 | 122 | +74 | 100 | 156 | 80 | 24 | 90 | 21 |
| main | chained | none | revise | 120 | 32 | 63 | +31 | 55 | 105 | 65 | 15 | 71 | 14 |
| main | chained | none | T1 | 75 | 19 | 45 | +26 | 53 | 70 | 22 | 5 | 23 | 2 |
| main | chained | none | T8 | 82 | 20 | 55 | +35 | 42 | 77 | 40 | 5 | 43 | 5 |
| main | chained | replay | all | 300 | 132 | 227 | +95 | 195 | 282 | 105 | 18 | 104 | 23 |
| main | chained | replay | content | 157 | 61 | 121 | +60 | 105 | 155 | 52 | 2 | 47 | 2 |
| main | chained | replay | content_revoke | 103 | 31 | 76 | +45 | 67 | 101 | 36 | 2 | 31 | 2 |
| main | chained | replay | content_revise | 54 | 30 | 45 | +15 | 38 | 54 | 16 | 0 | 16 | 0 |
| main | chained | replay | way | 143 | 71 | 106 | +35 | 90 | 127 | 53 | 16 | 57 | 21 |
| main | chained | replay | way_revoke | 77 | 53 | 71 | +18 | 54 | 71 | 23 | 6 | 26 | 11 |
| main | chained | replay | way_revise | 66 | 18 | 35 | +17 | 36 | 56 | 30 | 10 | 31 | 10 |
| main | chained | replay | revoke | 180 | 84 | 147 | +63 | 121 | 172 | 59 | 8 | 57 | 13 |
| main | chained | replay | revise | 120 | 48 | 80 | +32 | 74 | 110 | 46 | 10 | 47 | 10 |
| main | chained | replay | T1 | 75 | 26 | 56 | +30 | 52 | 73 | 23 | 2 | 20 | 2 |
| main | chained | replay | T8 | 82 | 35 | 65 | +30 | 53 | 82 | 29 | 0 | 27 | 0 |
| main | chained | reminder | all | 300 | 73 | 177 | +104 | 146 | 261 | 154 | 39 | 161 | 30 |
| main | chained | reminder | content | 157 | 36 | 90 | +54 | 89 | 144 | 68 | 13 | 65 | 8 |
| main | chained | reminder | content_revoke | 103 | 15 | 62 | +47 | 57 | 92 | 46 | 11 | 41 | 6 |
| main | chained | reminder | content_revise | 54 | 21 | 28 | +7 | 32 | 52 | 22 | 2 | 24 | 2 |
| main | chained | reminder | way | 143 | 37 | 87 | +50 | 57 | 117 | 86 | 26 | 96 | 22 |
| main | chained | reminder | way_revoke | 77 | 28 | 59 | +31 | 32 | 62 | 45 | 15 | 52 | 13 |
| main | chained | reminder | way_revise | 66 | 9 | 28 | +19 | 25 | 55 | 41 | 11 | 44 | 9 |
| main | chained | reminder | revoke | 180 | 43 | 121 | +78 | 89 | 154 | 91 | 26 | 93 | 19 |
| main | chained | reminder | revise | 120 | 30 | 56 | +26 | 57 | 107 | 63 | 13 | 68 | 11 |
| main | chained | reminder | T1 | 75 | 16 | 39 | +23 | 48 | 69 | 27 | 6 | 22 | 1 |
| main | chained | reminder | T8 | 82 | 20 | 51 | +31 | 41 | 75 | 41 | 7 | 43 | 7 |
| keep | given | none | all | 201 | 46 | 126 | +80 | 80 | 182 | 121 | 19 | 134 | 17 |
| keep | given | none | content | 106 | 20 | 66 | +46 | 39 | 93 | 67 | 13 | 70 | 10 |
| keep | given | none | content_revoke | 71 | 14 | 45 | +31 | 30 | 65 | 41 | 6 | 44 | 6 |
| keep | given | none | content_revise | 35 | 6 | 21 | +15 | 9 | 28 | 26 | 7 | 26 | 4 |
| keep | given | none | way | 95 | 26 | 60 | +34 | 41 | 89 | 54 | 6 | 64 | 7 |
| keep | given | none | way_revoke | 51 | 13 | 33 | +20 | 20 | 48 | 31 | 3 | 34 | 3 |
| keep | given | none | way_revise | 44 | 13 | 27 | +14 | 21 | 41 | 23 | 3 | 30 | 4 |
| keep | given | none | revoke | 122 | 27 | 78 | +51 | 50 | 113 | 72 | 9 | 78 | 9 |
| keep | given | none | revise | 79 | 19 | 48 | +29 | 30 | 69 | 49 | 10 | 56 | 8 |
| keep | given | none | T1 | 47 | 5 | 30 | +25 | 13 | 44 | 34 | 3 | 36 | 2 |
| keep | given | none | T8 | 59 | 15 | 36 | +21 | 26 | 49 | 33 | 10 | 34 | 8 |
| keep | given | replay | all | 201 | 68 | 97 | +29 | 134 | 193 | 67 | 8 | 74 | 8 |
| keep | given | replay | content | 106 | 33 | 53 | +20 | 68 | 103 | 38 | 3 | 42 | 4 |
| keep | given | replay | content_revoke | 71 | 22 | 30 | +8 | 49 | 70 | 22 | 1 | 23 | 2 |
| keep | given | replay | content_revise | 35 | 11 | 23 | +12 | 19 | 33 | 16 | 2 | 19 | 2 |
| keep | given | replay | way | 95 | 35 | 44 | +9 | 66 | 90 | 29 | 5 | 32 | 4 |
| keep | given | replay | way_revoke | 51 | 21 | 22 | +1 | 37 | 48 | 14 | 3 | 16 | 4 |
| keep | given | replay | way_revise | 44 | 14 | 22 | +8 | 29 | 42 | 15 | 2 | 16 | 0 |
| keep | given | replay | revoke | 122 | 43 | 52 | +9 | 86 | 118 | 36 | 4 | 39 | 6 |
| keep | given | replay | revise | 79 | 25 | 45 | +20 | 48 | 75 | 31 | 4 | 35 | 2 |
| keep | given | replay | T1 | 47 | 13 | 23 | +10 | 26 | 46 | 21 | 1 | 21 | 2 |
| keep | given | replay | T8 | 59 | 20 | 30 | +10 | 42 | 57 | 17 | 2 | 21 | 2 |
| keep | chained | none | all | 201 | 55 | 126 | +71 | 89 | 182 | 112 | 19 | 122 | 17 |
| keep | chained | none | content | 106 | 26 | 66 | +40 | 46 | 93 | 60 | 13 | 61 | 10 |
| keep | chained | none | content_revoke | 71 | 20 | 45 | +25 | 37 | 65 | 34 | 6 | 35 | 6 |
| keep | chained | none | content_revise | 35 | 6 | 21 | +15 | 9 | 28 | 26 | 7 | 26 | 4 |
| keep | chained | none | way | 95 | 29 | 60 | +31 | 43 | 89 | 52 | 6 | 61 | 7 |
| keep | chained | none | way_revoke | 51 | 16 | 33 | +17 | 22 | 48 | 29 | 3 | 31 | 3 |
| keep | chained | none | way_revise | 44 | 13 | 27 | +14 | 21 | 41 | 23 | 3 | 30 | 4 |
| keep | chained | none | revoke | 122 | 36 | 78 | +42 | 59 | 113 | 63 | 9 | 66 | 9 |
| keep | chained | none | revise | 79 | 19 | 48 | +29 | 30 | 69 | 49 | 10 | 56 | 8 |
| keep | chained | none | T1 | 47 | 6 | 30 | +24 | 15 | 44 | 32 | 3 | 33 | 2 |
| keep | chained | none | T8 | 59 | 20 | 36 | +16 | 31 | 49 | 28 | 10 | 28 | 8 |
| keep | chained | replay | all | 201 | 71 | 102 | +31 | 134 | 190 | 67 | 11 | 75 | 11 |
| keep | chained | replay | content | 106 | 34 | 55 | +21 | 67 | 100 | 39 | 6 | 43 | 7 |
| keep | chained | replay | content_revoke | 71 | 22 | 33 | +11 | 46 | 68 | 25 | 3 | 27 | 3 |
| keep | chained | replay | content_revise | 35 | 12 | 22 | +10 | 21 | 32 | 14 | 3 | 16 | 4 |
| keep | chained | replay | way | 95 | 37 | 47 | +10 | 67 | 90 | 28 | 5 | 32 | 4 |
| keep | chained | replay | way_revoke | 51 | 22 | 26 | +4 | 37 | 48 | 14 | 3 | 17 | 3 |
| keep | chained | replay | way_revise | 44 | 15 | 21 | +6 | 30 | 42 | 14 | 2 | 15 | 1 |
| keep | chained | replay | revoke | 122 | 44 | 59 | +15 | 83 | 116 | 39 | 6 | 44 | 6 |
| keep | chained | replay | revise | 79 | 27 | 43 | +16 | 51 | 74 | 28 | 5 | 31 | 5 |
| keep | chained | replay | T1 | 47 | 13 | 24 | +11 | 25 | 46 | 22 | 1 | 22 | 2 |
| keep | chained | replay | T8 | 59 | 21 | 31 | +10 | 42 | 54 | 17 | 5 | 21 | 5 |

## 按 R=1/4/8（旧 -> 新）

| R | 位置 | 方法 | 口径 | n | 旧通过 | 新通过 | Δ |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | given | none | revoke | 58 | 12 | 34 | +22 |
| 1 | given | none | revise | 41 | 10 | 13 | +3 |
| 1 | given | none | content_revoke | 32 | 4 | 17 | +13 |
| 1 | given | none | content_revise | 19 | 8 | 10 | +2 |
| 1 | given | replay | revoke | 58 | 35 | 50 | +15 |
| 1 | given | replay | revise | 41 | 21 | 26 | +5 |
| 1 | given | replay | content_revoke | 32 | 15 | 25 | +10 |
| 1 | given | replay | content_revise | 19 | 13 | 15 | +2 |
| 1 | given | reminder | revoke | 58 | 18 | 40 | +22 |
| 1 | given | reminder | revise | 41 | 14 | 13 | -1 |
| 1 | given | reminder | content_revoke | 32 | 6 | 21 | +15 |
| 1 | given | reminder | content_revise | 19 | 10 | 9 | -1 |
| 1 | chained | none | revoke | 58 | 15 | 35 | +20 |
| 1 | chained | none | revise | 41 | 12 | 13 | +1 |
| 1 | chained | none | content_revoke | 32 | 5 | 17 | +12 |
| 1 | chained | none | content_revise | 19 | 9 | 10 | +1 |
| 1 | chained | replay | revoke | 58 | 31 | 48 | +17 |
| 1 | chained | replay | revise | 41 | 21 | 26 | +5 |
| 1 | chained | replay | content_revoke | 32 | 15 | 25 | +10 |
| 1 | chained | replay | content_revise | 19 | 13 | 15 | +2 |
| 1 | chained | reminder | revoke | 58 | 16 | 40 | +24 |
| 1 | chained | reminder | revise | 41 | 14 | 13 | -1 |
| 1 | chained | reminder | content_revoke | 32 | 6 | 21 | +15 |
| 1 | chained | reminder | content_revise | 19 | 10 | 9 | -1 |
| 4 | given | none | revoke | 64 | 18 | 40 | +22 |
| 4 | given | none | revise | 37 | 10 | 24 | +14 |
| 4 | given | none | content_revoke | 37 | 4 | 22 | +18 |
| 4 | given | none | content_revise | 16 | 6 | 13 | +7 |
| 4 | given | replay | revoke | 64 | 32 | 53 | +21 |
| 4 | given | replay | revise | 37 | 20 | 26 | +6 |
| 4 | given | replay | content_revoke | 37 | 11 | 27 | +16 |
| 4 | given | replay | content_revise | 16 | 13 | 16 | +3 |
| 4 | given | reminder | revoke | 64 | 20 | 44 | +24 |
| 4 | given | reminder | revise | 37 | 8 | 23 | +15 |
| 4 | given | reminder | content_revoke | 37 | 8 | 25 | +17 |
| 4 | given | reminder | content_revise | 16 | 5 | 11 | +6 |
| 4 | chained | none | revoke | 64 | 21 | 42 | +21 |
| 4 | chained | none | revise | 37 | 12 | 24 | +12 |
| 4 | chained | none | content_revoke | 37 | 7 | 22 | +15 |
| 4 | chained | none | content_revise | 16 | 7 | 13 | +6 |
| 4 | chained | replay | revoke | 64 | 32 | 52 | +20 |
| 4 | chained | replay | revise | 37 | 19 | 26 | +7 |
| 4 | chained | replay | content_revoke | 37 | 11 | 26 | +15 |
| 4 | chained | replay | content_revise | 16 | 13 | 16 | +3 |
| 4 | chained | reminder | revoke | 64 | 17 | 42 | +25 |
| 4 | chained | reminder | revise | 37 | 9 | 21 | +12 |
| 4 | chained | reminder | content_revoke | 37 | 6 | 22 | +16 |
| 4 | chained | reminder | content_revise | 16 | 5 | 9 | +4 |
| 8 | given | none | revoke | 58 | 7 | 43 | +36 |
| 8 | given | none | revise | 42 | 6 | 26 | +20 |
| 8 | given | none | content_revoke | 34 | 1 | 23 | +22 |
| 8 | given | none | content_revise | 19 | 5 | 15 | +10 |
| 8 | given | replay | revoke | 58 | 26 | 48 | +22 |
| 8 | given | replay | revise | 42 | 12 | 31 | +19 |
| 8 | given | replay | content_revoke | 34 | 7 | 27 | +20 |
| 8 | given | replay | content_revise | 19 | 6 | 16 | +10 |
| 8 | given | reminder | revoke | 58 | 10 | 42 | +32 |
| 8 | given | reminder | revise | 42 | 8 | 23 | +15 |
| 8 | given | reminder | content_revoke | 34 | 3 | 21 | +18 |
| 8 | given | reminder | content_revise | 19 | 7 | 11 | +4 |
| 8 | chained | none | revoke | 58 | 12 | 45 | +33 |
| 8 | chained | none | revise | 42 | 8 | 26 | +18 |
| 8 | chained | none | content_revoke | 34 | 5 | 24 | +19 |
| 8 | chained | none | content_revise | 19 | 6 | 14 | +8 |
| 8 | chained | replay | revoke | 58 | 21 | 47 | +26 |
| 8 | chained | replay | revise | 42 | 8 | 28 | +20 |
| 8 | chained | replay | content_revoke | 34 | 5 | 25 | +20 |
| 8 | chained | replay | content_revise | 19 | 4 | 14 | +10 |
| 8 | chained | reminder | revoke | 58 | 10 | 39 | +29 |
| 8 | chained | reminder | revise | 42 | 7 | 22 | +15 |
| 8 | chained | reminder | content_revoke | 34 | 3 | 19 | +16 |
| 8 | chained | reminder | content_revise | 19 | 6 | 10 | +4 |

## 行级一致性（仅聚合）

| 集合 | 位置 | 方法 | n | 回复完全相同 | 通过判定相同 | 有效判定相同 | 旧0→新1 | 旧1→新0 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| keep | chained | none | 201 | 32 | 110 | 96 | 81 | 10 |
| keep | chained | replay | 201 | 28 | 142 | 139 | 45 | 14 |
| keep | given | none | 201 | 18 | 103 | 89 | 89 | 9 |
| keep | given | replay | 201 | 25 | 144 | 138 | 43 | 14 |
| main | chained | none | 300 | 33 | 167 | 164 | 119 | 14 |
| main | chained | reminder | 300 | 22 | 164 | 159 | 120 | 16 |
| main | chained | replay | 300 | 29 | 177 | 197 | 109 | 14 |
| main | given | none | 300 | 17 | 159 | 148 | 129 | 12 |
| main | given | reminder | 300 | 27 | 157 | 159 | 125 | 18 |
| main | given | replay | 300 | 27 | 180 | 206 | 104 | 16 |

- 总行数：2604；回复完全一致：258；通过判定一致：1503；有效判定一致：1495。
